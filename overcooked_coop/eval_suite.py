"""Unified evaluation suite for MARL, CoopSync, and controlled ablations across 5 unseen partner regimes."""
import argparse
import json
import os
import re
import time
import zlib
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
import numpy as np
from PIL import Image

from overcooked_coop.env_config import get_active_recipe_idx, get_recipe_encodings, make_env
from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint
from overcooked_coop.multimodal_comm import CoopSyncBeliefModule, PartnerCommChannel, REGIMES


def _conv2d_s2_p1_relu(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Single-sample NCHW conv2d (C_in, H, W) with kernel=3, stride=2, pad=1 + ReLU."""
    c_in, h, w_in = x.shape
    c_out = w.shape[0]
    x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    h_out, w_out = (h + 1) // 2, (w_in + 1) // 2
    # im2col for 3x3 stride 2
    cols = np.empty((c_in * 9, h_out * w_out), dtype=np.float32)
    idx = 0
    for ky in range(3):
        for kx in range(3):
            patch = x_pad[:, ky:ky + 2 * h_out:2, kx:kx + 2 * w_out:2]
            cols[idx * c_in:(idx + 1) * c_in] = patch.reshape(c_in, -1)
            idx += 1
    # Note: w is (c_out, c_in, 3, 3) -> reorder to (c_out, 9, c_in) -> (c_out, 9*c_in)
    w_mat = w.transpose(0, 2, 3, 1).reshape(c_out, -1)
    out = (w_mat @ cols + b[:, None]).reshape(c_out, h_out, w_out)
    return np.maximum(out, 0.0)


class NumpyEncoders:
    """Pure-NumPy inference for calibrated VisualIntentCNNGRU & LanguageIntentEncoder."""

    def __init__(self, npz_path: str):
        d = np.load(npz_path)
        self.d = {k: np.asarray(d[k], dtype=np.float32) for k in d.files}
        self.h = np.zeros((128,), dtype=np.float32)

    def reset(self) -> None:
        self.h.fill(0.0)

    def step_visual(self, patch_hwc: np.ndarray) -> np.ndarray:
        """patch_hwc: (64, 64, 3) float32 in [0,1]. Returns b^V (2,)."""
        x = patch_hwc.transpose(2, 0, 1)  # (3, 64, 64)
        x = _conv2d_s2_p1_relu(x, self.d["vis_conv.0.weight"], self.d["vis_conv.0.bias"])  # (32, 32, 32)
        x = _conv2d_s2_p1_relu(x, self.d["vis_conv.2.weight"], self.d["vis_conv.2.bias"])  # (64, 16, 16)
        x = _conv2d_s2_p1_relu(x, self.d["vis_conv.4.weight"], self.d["vis_conv.4.bias"])  # (64, 8, 8)
        # AdaptiveAvgPool2d((2, 2)) on (64, 8, 8) -> (64, 2, 2)
        x = x.reshape(64, 2, 4, 2, 4).mean(axis=(2, 4)).reshape(-1)
        emb = np.maximum(self.d["vis_proj.0.weight"] @ x + self.d["vis_proj.0.bias"], 0.0)

        # PyTorch GRUCell: gates r, z, n
        gi = self.d["vis_gru.weight_ih_l0"] @ emb + self.d["vis_gru.bias_ih_l0"]
        gh = self.d["vis_gru.weight_hh_l0"] @ self.h + self.d["vis_gru.bias_hh_l0"]
        H = 128
        r = 1.0 / (1.0 + np.exp(-(gi[:H] + gh[:H])))
        z = 1.0 / (1.0 + np.exp(-(gi[H:2*H] + gh[H:2*H])))
        n = np.tanh(gi[2*H:] + r * gh[2*H:])
        self.h = (1.0 - z) * n + z * self.h

        logits = (self.d["vis_head.weight"] @ self.h + self.d["vis_head.bias"]) / max(float(self.d["vis_temperature"]), 0.1)
        logits -= np.max(logits)
        p = np.exp(logits)
        return (p / p.sum()).astype(np.float32)

    def predict_lang(self, text: Optional[str]) -> np.ndarray:
        if not text:
            return np.array([0.5, 0.5], dtype=np.float32)
        vec = np.zeros((1024,), dtype=np.float32)
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        for tok in tokens:
            vec[zlib.crc32(tok.encode("utf-8")) % 1024] += 1.0
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}".encode("utf-8")
            vec[zlib.crc32(bg) % 1024] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        h = np.maximum(self.d["lang_net.0.weight"] @ vec + self.d["lang_net.0.bias"], 0.0)
        logits = (self.d["lang_net.2.weight"] @ h + self.d["lang_net.2.bias"]) / max(float(self.d["lang_temperature"]), 0.1)
        logits -= np.max(logits)
        p = np.exp(logits)
        return (p / p.sum()).astype(np.float32)


def _extract_patch(full_rgb: np.ndarray, ax: int, ay: int, avs: int = 2, tile_px: int = 32, out_size: int = 64) -> np.ndarray:
    h_px, w_px, _ = full_rgb.shape
    cx, cy = int(ax) * tile_px + tile_px // 2, int(ay) * tile_px + tile_px // 2
    side = (2 * avs + 1) * tile_px
    y0, y1 = cy - side // 2, cy + side // 2
    x0, x1 = cx - side // 2, cx + side // 2
    pt, pl = max(0, -y0), max(0, -x0)
    pb, pr = max(0, y1 - h_px), max(0, x1 - w_px)
    crop = full_rgb[max(0, y0):min(h_px, y1), max(0, x0):min(w_px, x1)]
    if pt or pb or pl or pr:
        crop = np.pad(crop, ((pt, pb), (pl, pr), (0, 0)), mode="constant", constant_values=0)
    arr = np.asarray(Image.fromarray(crop).resize((out_size, out_size), Image.BILINEAR), dtype=np.float32) / 255.0
    return arr


def _detect_fov_evidence(state, ax: int, ay: int, recipe_encodings: np.ndarray, avs: int = 2) -> Optional[int]:
    """Check strictly inside agent's (2*avs+1)x(2*avs+1) FOV for physical recipe evidence."""
    grid = np.asarray(state.grid)
    h, w, _ = grid.shape
    y0, y1 = max(0, ay - avs), min(h, ay + avs + 1)
    x0, x1 = max(0, ax - avs), min(w, ax + avs + 1)
    fov = grid[y0:y1, x0:x1]
    static_fov, ing_fov, extra_fov = fov[:, :, 0], fov[:, :, 1], fov[:, :, 2]

    # 1. Always-visible R or active L button indicator
    r_vis = (static_fov == StaticObject.RECIPE_INDICATOR) | (
        (static_fov == StaticObject.BUTTON_RECIPE_INDICATOR) & (extra_fov > 0)
    )
    if np.any(r_vis):
        rec = int(state.recipe)
        return int(np.argmax(rec == recipe_encodings))

    # 2. Pot holding ingredients
    pot_mask = (static_fov == StaticObject.POT) & (ing_fov != 0)
    if np.any(pot_mask):
        pot_ing = int(ing_fov[pot_mask][0])
        # Check ingredient 0 vs ingredient 1 bits
        c0 = (pot_ing >> 2) & 0x3
        c1 = (pot_ing >> 4) & 0x3
        if c0 > 0 and c1 == 0:
            return 0
        if c1 > 0 and c0 == 0:
            return 1
    return None


def eval_method_regime(
    layout_name: str,
    method_name: str,
    ego_params_list: List[Any],
    ego_belief_dim: int,
    ego_belief_arch: str,
    partner_ckpts: List[Tuple[str, Any]],
    encoders: Optional[NumpyEncoders],
    conformal_q: float,
    regime: str,
    n_episodes_per_pair: int = 6,
    ablation_flags: Optional[Dict[str, bool]] = None,
    log_trust_trace: bool = False,
) -> Dict[str, Any]:
    flags = ablation_flags or {}
    env = make_env(layout_name)
    recipe_encodings = np.asarray(get_recipe_encodings(env))
    viz = OvercookedV2Visualizer()

    ego_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=ego_belief_dim, belief_arch=ego_belief_arch)
    part_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)

    @jax.jit
    def _ego_step_b0(p, h, obs, done, k):
        nh, pi, _ = ego_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]])))
        return nh, pi.sample(seed=k).squeeze()

    @jax.jit
    def _ego_step_b3(p, h, obs, done, bel, k):
        nh, pi, _ = ego_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]]), bel[None, None, ...]))
        return nh, pi.sample(seed=k).squeeze()

    @jax.jit
    def _part_step(p, h, obs, done, k):
        nh, pi, _ = part_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]])))
        return nh, pi.sample(seed=k).squeeze()

    @jax.jit
    def _render(s):
        return viz._render_state(s, None)

    @jax.jit
    def _env_step(k, s, a0, a1):
        return env.step(k, s, {"agent_0": a0, "agent_1": a1})

    returns, soups_ok, soups_bad, queries_list, latencies_ms = [], [], [], [], []
    trust_trace = []

    for e_idx, ego_params in enumerate(ego_params_list):
      for p_idx, (p_label, part_params) in enumerate(partner_ckpts):
        for ep in range(n_episodes_per_pair):
            ego_slot = (e_idx + ep) % 2  # Alternate slot 0 and slot 1 fairly
            key = jax.random.PRNGKey(5000 + e_idx * 1000 + p_idx * 100 + ep)
            key, rkey = jax.random.split(key)
            obsv, state = env.reset(rkey)
            ego_h = ScannedRNN.initialize_carry(1, 128)
            part_h = ScannedRNN.initialize_carry(1, 128)
            done_flag = False
            comm = PartnerCommChannel(regime, seed=7000 + e_idx * 1000 + p_idx * 100 + ep)
            cs = CoopSyncBeliefModule(
                conformal_q=conformal_q,
                conflict_tau=0.15,
                eta=0.0 if flags.get("no_trust_update", False) else 0.5,
                query_cooldown=999999 if flags.get("no_conformal_gate", False) else 20,
                epistemic_conflict=not flags.get("naive_js", False),
            )
            if encoders is not None:
                encoders.reset()

            ep_ret = 0.0
            ep_ok = 0
            ep_bad = 0
            for t in range(400):
                true_rec = int(get_active_recipe_idx(state, jnp.asarray(recipe_encodings)))
                msg, _ = comm.step(true_rec, t)

                t_start = time.perf_counter()
                if ego_belief_dim > 0:
                    pos_arr = np.asarray(state.agents.pos.to_array())
                    ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])
                    if flags.get("oracle_belief", False):
                        bel_vec = np.array([1.0 - true_rec, float(true_rec), 0.0], dtype=np.float32)
                    else:
                        full_rgb = np.asarray(_render(state))
                        patch = _extract_patch(full_rgb, ax, ay)
                        b_v = encoders.step_visual(patch)
                        if flags.get("no_lang", False):
                            msg_eff = None
                            b_l = np.array([0.5, 0.5], dtype=np.float32)
                        else:
                            msg_eff = msg
                            b_l = encoders.predict_lang(msg_eff)
                        has_lang = msg_eff is not None
                        bel_vec, _, should_q = cs.fuse(b_v, b_l, has_lang=has_lang)
                        if should_q and not flags.get("no_lang", False):
                            resp = comm.respond_to_query(true_rec)
                            if resp is not None:
                                b_l = encoders.predict_lang(resp)
                                bel_vec, _, _ = cs.fuse(b_v, b_l, has_lang=True)
                        if flags.get("no_hedging", False):
                            bel_vec[2] = 0.0
                        ev = _detect_fov_evidence(state, ax, ay, recipe_encodings)
                        if ev is not None:
                            cs.update_trust(b_v, b_l, ev, has_lang=has_lang)

                    if log_trust_trace and e_idx == 0 and p_idx == 0 and ep == 0:
                        trust_trace.append({"t": t, "w_v": round(cs.w_v, 4), "w_l": round(cs.w_l, 4), "true_rec": true_rec})

                key, ke, kp, ks = jax.random.split(key, 4)
                ego_obs = obsv[f"agent_{ego_slot}"]
                part_obs = obsv[f"agent_{1 - ego_slot}"]
                if ego_belief_dim > 0:
                    ego_h, a_ego = _ego_step_b3(ego_params, ego_h, ego_obs, done_flag, jnp.asarray(bel_vec), ke)
                else:
                    ego_h, a_ego = _ego_step_b0(ego_params, ego_h, ego_obs, done_flag, ke)
                latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

                part_h, a_part = _part_step(part_params, part_h, part_obs, done_flag, kp)
                a0, a1 = (a_ego, a_part) if ego_slot == 0 else (a_part, a_ego)
                obsv, state, reward, done, _ = _env_step(ks, state, a0, a1)
                r_step = float(reward["agent_0"])
                ep_ret += r_step
                if r_step >= 19.0:
                    ep_ok += 1
                elif r_step <= -19.0:
                    ep_bad += 1
                done_flag = bool(done["__all__"])

            returns.append(ep_ret)
            soups_ok.append(ep_ok)
            soups_bad.append(ep_bad)
            queries_list.append(cs.num_queries)

    mean_ms = float(np.mean(latencies_ms))
    res = {
        "method": method_name,
        "regime": regime,
        "mean_return": round(float(np.mean(returns)), 3),
        "std_return": round(float(np.std(returns)), 3),
        "mean_soups_ok": round(float(np.mean(soups_ok)), 3),
        "mean_soups_bad": round(float(np.mean(soups_bad)), 3),
        "mean_queries": round(float(np.mean(queries_list)), 3),
        "mean_latency_ms": round(mean_ms, 3),
        "hz": round(1000.0 / max(mean_ms, 1e-6), 1),
    }
    if log_trust_trace:
        res["trust_trace"] = trust_trace
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints_v2")
    parser.add_argument("--pool-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--belief-arch", default="proj_dual", choices=["raw", "proj_dual"])
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/results")
    parser.add_argument("--n-episodes-per-pair", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--only-new", action="store_true", help="Eval only RNN-OP, RNN-SA, CoopSync (Epistemic), and Naive-JS ablation, merging into existing eval JSON.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    env = make_env(args.layout)
    dummy_h = ScannedRNN.initialize_carry(1, 128)
    dummy_obs = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
    dummy_d = jnp.zeros((1, 1), dtype=jnp.bool_)

    net_b0 = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
    tmpl_b0 = net_b0.init(jax.random.PRNGKey(0), dummy_h, (dummy_obs, dummy_d))
    net_b3 = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=3, belief_arch=args.belief_arch)
    tmpl_b3 = net_b3.init(jax.random.PRNGKey(0), dummy_h, (dummy_obs, dummy_d, jnp.zeros((1, 1, 3), dtype=jnp.float32)))

    layout_ckpt = os.path.join(args.ckpt_dir, args.layout)
    pool_ckpt = os.path.join(args.pool_dir, args.layout)
    enc_dir = os.path.join(pool_ckpt, "encoders")
    encoders = NumpyEncoders(os.path.join(enc_dir, "encoders_np.npz"))
    with open(os.path.join(enc_dir, "conformal.json")) as f:
        conf_info = json.load(f)
    q_alpha = conf_info["quantiles"][f"{args.alpha:.2f}"]

    # Strictly held-out partner seeds 3 & 4
    heldout_final = [
        (f"seed_{s}_final", load_checkpoint(os.path.join(pool_ckpt, "sp_pool", f"seed_{s}", "final.pkl"), tmpl_b0)[0])
        for s in [3, 4]
    ]
    heldout_mid = [
        (f"seed_{s}_mid", load_checkpoint(os.path.join(pool_ckpt, "sp_pool", f"seed_{s}", "mid.pkl"), tmpl_b0)[0])
        for s in [3, 4]
    ]

    def _load_seeds(mode):
        tmpl = tmpl_b3 if mode in ("coopsync", "sp_belief", "nohedge_belief") else tmpl_b0
        base = pool_ckpt if mode == "rnn_sp" else layout_ckpt
        sub = "sp_pool" if mode == "rnn_sp" else mode
        return [
            load_checkpoint(os.path.join(base, sub, f"seed_{s_idx}", "final.pkl"), tmpl)[0]
            for s_idx in [0, 1, 2]
        ]

    if args.only_new:
        methods = [
            ("RNN-OP", _load_seeds("rnn_op"), 0, "raw", {}),
            ("RNN-SA", _load_seeds("rnn_sa"), 0, "raw", {}),
            ("CoopSync (Ours)", _load_seeds("coopsync"), 3, args.belief_arch, {}),
            ("Abl: w/o Epistemic Weighting (Naive JS)", _load_seeds("coopsync"), 3, args.belief_arch, {"naive_js": True}),
        ]
    else:
        methods = [
            ("RNN-SP", _load_seeds("rnn_sp"), 0, "raw", {}),
            ("RNN-OP", _load_seeds("rnn_op"), 0, "raw", {}),
            ("RNN-SA", _load_seeds("rnn_sa"), 0, "raw", {}),
            ("RNN-FCP", _load_seeds("fcp"), 0, "raw", {}),
            ("CoopSync (Ours)", _load_seeds("coopsync"), 3, args.belief_arch, {}),
            ("Abl: w/o Epistemic Weighting (Naive JS)", _load_seeds("coopsync"), 3, args.belief_arch, {"naive_js": True}),
            ("Abl: w/o Online Trust", _load_seeds("coopsync"), 3, args.belief_arch, {"no_trust_update": True}),
            ("Abl: w/o Conformal Gate", _load_seeds("coopsync"), 3, args.belief_arch, {"no_conformal_gate": True}),
            ("Abl: w/o Language (Vision-Only)", _load_seeds("coopsync"), 3, args.belief_arch, {"no_lang": True}),
            ("Abl: w/o Uncertainty Hedging", _load_seeds("nohedge_belief"), 3, args.belief_arch, {"no_hedging": True}),
            ("Abl: w/o FCP Diversity (SP-Belief)", _load_seeds("sp_belief"), 3, args.belief_arch, {}),
        ]

    all_results = []
    for m_name, m_params_list, bdim, barch, flags in methods:
        for reg in REGIMES:
            partners = heldout_mid if reg == "Heldout-LowSkill" else heldout_final
            log_trace = (m_name == "CoopSync (Ours)") and (reg in ("Heldout-Honest", "Heldout-Stale", "Heldout-Noisy"))
            r = eval_method_regime(
                args.layout, m_name, m_params_list, bdim, barch, partners, encoders, q_alpha, reg,
                n_episodes_per_pair=args.n_episodes_per_pair, ablation_flags=flags, log_trust_trace=log_trace,
            )
            all_results.append(r)
            print(f"[{args.layout}] {m_name:34s} | {reg:16s} | ret={r['mean_return']:7.2f}+-{r['std_return']:5.2f} ok={r['mean_soups_ok']:.2f} bad={r['mean_soups_bad']:.2f} q={r['mean_queries']:.2f} {r['mean_latency_ms']:.2f}ms", flush=True)

    # Conformal Pareto sweep on Heldout-Noisy & Heldout-Stale (Never-Ask, alphas, Always-Ask)
    pareto = []
    cs_params_list = _load_seeds("coopsync")
    sweep_pts = [("Never-Ask", 99.0, 0.0, {"no_conformal_gate": True})]
    for a_str, q_val in conf_info["quantiles"].items():
        sweep_pts.append((f"alpha_{a_str}", q_val, float(a_str), {}))
    sweep_pts.append(("Always-Ask", -1.0, -1.0, {}))
    for label, q_val, a_val, p_flags in sweep_pts:
        for reg in ("Heldout-Noisy", "Heldout-Stale"):
            r = eval_method_regime(
                args.layout, f"CoopSync_{label}", cs_params_list, 3, args.belief_arch, heldout_final, encoders, q_val, reg,
                n_episodes_per_pair=3, ablation_flags=p_flags,
            )
            r["alpha"] = a_val
            r["label"] = label
            pareto.append(r)

    out_path = os.path.join(args.out_dir, f"{args.layout}_eval.json")
    if args.only_new and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        new_method_names = {r["method"] for r in all_results}
        kept = [r for r in prev.get("results", []) if r["method"] not in new_method_names]
        all_results = kept + all_results
    with open(out_path, "w") as f:
        json.dump({"layout": args.layout, "results": all_results, "pareto": pareto}, f, indent=2)
    print(f"SAVED_EVAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
