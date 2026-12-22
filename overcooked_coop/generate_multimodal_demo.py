"""Find and record a rich 400-step multimodal dynamic-process episode on OvercookedV2."""
import argparse
import base64
import io
import json
import os
from typing import Any, Dict, List, Tuple

import jax
import jax.numpy as jnp
from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer
import numpy as np
from PIL import Image

from overcooked_coop.env_config import get_active_recipe_idx, get_recipe_encodings, make_env
from overcooked_coop.eval_suite import NumpyEncoders, _detect_fov_evidence, _extract_patch
from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint
from overcooked_coop.multimodal_comm import CoopSyncBeliefModule, PartnerCommChannel, binary_certainty


def _rgb_to_b64(arr: np.ndarray, size: Tuple[int, int] = None) -> str:
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    if size is not None:
        img = img.resize(size, Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--v2-ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints_v2")
    parser.add_argument("--out-json", default="/home/hjh/interactive-ai-comm/overcooked_coop/demo_out/multimodal_demo_data.json")
    parser.add_argument("--layout", default=None)
    parser.add_argument("--regime", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ego-slot", type=int, default=None)
    parser.add_argument("--ego-seed", type=int, default=None)
    args = parser.parse_args()

    candidates = []
    layouts_to_scan = [args.layout] if args.layout else ["demo_cook_simple", "grounded_coord_simple"]
    regimes_to_scan = [args.regime] if args.regime else ["Heldout-Noisy", "Heldout-Stale"]
    seeds_to_scan = [args.seed] if args.seed is not None else list(range(6000, 6020))
    slots_to_scan = [args.ego_slot] if args.ego_slot is not None else [0, 1]
    ego_seeds_to_scan = [args.ego_seed] if args.ego_seed is not None else [0, 1, 2]

    for layout in layouts_to_scan:
        env = make_env(layout)
        recipe_encodings = np.asarray(get_recipe_encodings(env))
        viz = OvercookedV2Visualizer()
        dummy_h = ScannedRNN.initialize_carry(1, 128)
        dummy_o = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
        dummy_d = jnp.zeros((1, 1), dtype=jnp.bool_)

        part_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
        part_tmpl = part_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d))
        fcp_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
        fcp_tmpl = fcp_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d))
        cs_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=3, belief_arch="proj_dual")
        cs_tmpl = cs_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d, jnp.zeros((1, 1, 3), dtype=jnp.float32)))

        enc_dir = os.path.join(args.ckpt_dir, layout, "encoders")
        encoders = NumpyEncoders(os.path.join(enc_dir, "encoders_np.npz"))
        with open(os.path.join(enc_dir, "conformal.json")) as f:
            q_alpha = json.load(f)["quantiles"]["0.10"]

        @jax.jit
        def _ego_cs(p, h, obs, done, bel, k):
            nh, pi, _ = cs_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]]), bel[None, None, ...]))
            return nh, pi.sample(seed=k).squeeze()

        @jax.jit
        def _ego_fcp(p, h, obs, done, k):
            nh, pi, _ = fcp_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]])))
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

        def run_ep(regime: str, ep_seed: int, partner_seed: int, ego_slot: int, ego_seed: int, is_cs: bool, record: bool):
            part_params, _ = load_checkpoint(os.path.join(args.ckpt_dir, layout, "sp_pool", f"seed_{partner_seed}", "final.pkl"), part_tmpl)
            sub = "coopsync" if is_cs else "fcp"
            ego_params, _ = load_checkpoint(os.path.join(args.v2_ckpt_dir, layout, sub, f"seed_{ego_seed}", "final.pkl"), cs_tmpl if is_cs else fcp_tmpl)

            key = jax.random.PRNGKey(ep_seed)
            key, rk = jax.random.split(key)
            obsv, state = env.reset(rk)
            ego_h = ScannedRNN.initialize_carry(1, 128)
            part_h = ScannedRNN.initialize_carry(1, 128)
            done_flag = False
            comm = PartnerCommChannel(regime, seed=ep_seed + 100)
            cs = CoopSyncBeliefModule(conformal_q=q_alpha, conflict_tau=0.15, eta=0.5, query_cooldown=20, epistemic_conflict=True)
            encoders.reset()

            ep_ret, ep_ok, ep_bad, flips, prev_rec = 0.0, 0, 0, 0, None
            wv_hist, depi_hist, corrupt_cnt = [], [], 0
            steps = []

            for t in range(400):
                true_rec = int(get_active_recipe_idx(state, jnp.asarray(recipe_encodings)))
                if prev_rec is not None and true_rec != prev_rec:
                    flips += 1
                prev_rec = true_rec
                msg, is_new_msg = comm.step(true_rec, t)

                if is_cs:
                    pos_arr = np.asarray(state.agents.pos.to_array())
                    ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])
                    full_rgb = np.asarray(_render(state))
                    patch = _extract_patch(full_rgb, ax, ay)
                    b_v = encoders.step_visual(patch)
                    has_lang = msg is not None
                    b_l = encoders.predict_lang(msg)
                    c_v = binary_certainty(b_v)
                    c_l = binary_certainty(b_l) if has_lang else 0.0

                    wv_before = cs.w_v
                    wl_before = cs.w_l
                    bel_vec, d_epi, should_q = cs.fuse(b_v, b_l, has_lang=has_lang)
                    q_reply = None
                    if should_q:
                        q_reply = comm.respond_to_query(true_rec)
                        if q_reply is not None:
                            b_l = encoders.predict_lang(q_reply)
                            c_l = binary_certainty(b_l)
                            bel_vec, d_epi, _ = cs.fuse(b_v, b_l, has_lang=True)
                    ev = _detect_fov_evidence(state, ax, ay, recipe_encodings)
                    if ev is not None:
                        cs.update_trust(b_v, b_l, ev, has_lang=has_lang)

                    msg_corrupted = bool(has_lang and int(np.argmax(b_l)) != true_rec and c_l > 0.3)
                    if msg_corrupted:
                        corrupt_cnt += 1
                    wv_hist.append(cs.w_v)
                    depi_hist.append(d_epi)

                key, ke, kp, ks = jax.random.split(key, 4)
                ego_obs = obsv[f"agent_{ego_slot}"]
                part_obs = obsv[f"agent_{1 - ego_slot}"]
                if is_cs:
                    ego_h, a_ego = _ego_cs(ego_params, ego_h, ego_obs, done_flag, jnp.asarray(bel_vec), ke)
                else:
                    ego_h, a_ego = _ego_fcp(ego_params, ego_h, ego_obs, done_flag, ke)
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

                if record:
                    steps.append({
                        "t": t,
                        "true_recipe": true_rec,
                        "ego_action": int(a_ego),
                        "reward": round(r_step, 1),
                        "cum_reward": round(ep_ret, 1),
                        "partner_msg": msg,
                        "is_new_msg": bool(is_new_msg),
                        "msg_is_corrupted": msg_corrupted if is_cs else False,
                        "b_V": [round(float(b_v[0]), 4), round(float(b_v[1]), 4)],
                        "b_L": [round(float(b_l[0]), 4), round(float(b_l[1]), 4)],
                        "b_fused": [round(float(bel_vec[0]), 4), round(float(bel_vec[1]), 4)],
                        "unc_flag": int(bel_vec[2]),
                        "c_V": round(float(c_v), 3),
                        "c_L": round(float(c_l), 3),
                        "D_epi": round(float(d_epi), 4),
                        "tau": 0.15,
                        "queried": bool(should_q),
                        "query_reply": q_reply,
                        "w_V": round(float(cs.w_v), 4),
                        "w_L": round(float(cs.w_l), 4),
                        "fov_ev": ev,
                        "kitchen_b64": _rgb_to_b64(full_rgb, size=(256, 160)),
                        "fov_b64": _rgb_to_b64(patch, size=(120, 120)),
                    })

            meta = {
                "return": ep_ret,
                "soups_ok": ep_ok,
                "soups_bad": ep_bad,
                "flips": flips,
                "queries": cs.num_queries,
                "wv_span": (max(wv_hist) - min(wv_hist)) if wv_hist else 0.0,
                "wv_min": min(wv_hist) if wv_hist else 0.5,
                "wv_max": max(wv_hist) if wv_hist else 0.5,
                "max_depi": max(depi_hist) if depi_hist else 0.0,
                "corrupt_cnt": corrupt_cnt,
            }
            return steps, meta

        for regime in regimes_to_scan:
            for ep_seed in seeds_to_scan:
                for ego_slot in slots_to_scan:
                    for ego_seed in ego_seeds_to_scan:
                        _, m = run_ep(regime, ep_seed, 4, ego_slot, ego_seed, is_cs=True, record=False)
                        if (
                            m["return"] >= 60.0
                            and m["soups_bad"] == 0
                            and m["flips"] >= 2
                            and 2 <= m["queries"] <= 6
                            and m["max_depi"] > 0.15
                            and m["wv_span"] >= 0.25
                        ):
                            _, mf = run_ep(regime, ep_seed, 4, ego_slot, ego_seed, is_cs=False, record=False)
                            score = (m["return"] - mf["return"]) + 25.0 * m["wv_span"] + 5.0 * min(m["queries"], 5)
                            print(
                                f"[CAND] {layout} {regime} seed={ep_seed} slot={ego_slot} ego={ego_seed} "
                                f"CS={m['return']:.0f}(q={m['queries']},ok={m['soups_ok']},wv={m['wv_min']:.2f}..{m['wv_max']:.2f},depi={m['max_depi']:.2f},flips={m['flips']}) "
                                f"vs FCP={mf['return']:.0f}",
                                flush=True,
                            )
                            candidates.append((score, layout, regime, ep_seed, 4, ego_slot, ego_seed, m, mf))

    if not candidates:
        raise RuntimeError("No candidate met all criteria; relax thresholds slightly.")
    candidates.sort(key=lambda x: x[0], reverse=True)
    _, layout, regime, ep_seed, p_seed, ego_slot, ego_seed, m_cs, m_fcp = candidates[0]
    print(f"[BEST] {layout} | {regime} | seed={ep_seed} | slot={ego_slot} | ego={ego_seed} | CS={m_cs} | FCP={m_fcp}", flush=True)

    # Re-run best layout/seed with recording=True
    env = make_env(layout)
    recipe_encodings = np.asarray(get_recipe_encodings(env))
    viz = OvercookedV2Visualizer()
    dummy_h = ScannedRNN.initialize_carry(1, 128)
    dummy_o = jnp.zeros((1, 1, *env.observation_space().shape), dtype=jnp.float32)
    dummy_d = jnp.zeros((1, 1), dtype=jnp.bool_)
    part_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
    part_tmpl = part_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d))
    cs_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=3, belief_arch="proj_dual")
    cs_tmpl = cs_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d, jnp.zeros((1, 1, 3), dtype=jnp.float32)))
    enc_dir = os.path.join(args.ckpt_dir, layout, "encoders")
    encoders = NumpyEncoders(os.path.join(enc_dir, "encoders_np.npz"))
    with open(os.path.join(enc_dir, "conformal.json")) as f:
        q_alpha = json.load(f)["quantiles"]["0.10"]
    part_params, _ = load_checkpoint(os.path.join(args.ckpt_dir, layout, "sp_pool", f"seed_{p_seed}", "final.pkl"), part_tmpl)
    ego_params, _ = load_checkpoint(os.path.join(args.v2_ckpt_dir, layout, "coopsync", f"seed_{ego_seed}", "final.pkl"), cs_tmpl)

    @jax.jit
    def _ego_cs(p, h, obs, done, bel, k):
        nh, pi, _ = cs_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]]), bel[None, None, ...]))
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

    key = jax.random.PRNGKey(ep_seed)
    key, rk = jax.random.split(key)
    obsv, state = env.reset(rk)
    ego_h = ScannedRNN.initialize_carry(1, 128)
    part_h = ScannedRNN.initialize_carry(1, 128)
    done_flag = False
    comm = PartnerCommChannel(regime, seed=ep_seed + 100)
    cs = CoopSyncBeliefModule(conformal_q=q_alpha, conflict_tau=0.15, eta=0.5, query_cooldown=20, epistemic_conflict=True)
    encoders.reset()

    ep_ret = 0.0
    steps = []
    for t in range(400):
        true_rec = int(get_active_recipe_idx(state, jnp.asarray(recipe_encodings)))
        msg, is_new_msg = comm.step(true_rec, t)
        pos_arr = np.asarray(state.agents.pos.to_array())
        ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])
        full_rgb = np.asarray(_render(state))
        patch = _extract_patch(full_rgb, ax, ay)
        b_v = encoders.step_visual(patch)
        has_lang = msg is not None
        b_l = encoders.predict_lang(msg)
        c_v = binary_certainty(b_v)
        c_l = binary_certainty(b_l) if has_lang else 0.0
        bel_vec, d_epi, should_q = cs.fuse(b_v, b_l, has_lang=has_lang)
        q_reply = None
        if should_q:
            q_reply = comm.respond_to_query(true_rec)
            if q_reply is not None:
                b_l = encoders.predict_lang(q_reply)
                c_l = binary_certainty(b_l)
                bel_vec, d_epi, _ = cs.fuse(b_v, b_l, has_lang=True)
        ev = _detect_fov_evidence(state, ax, ay, recipe_encodings)
        if ev is not None:
            cs.update_trust(b_v, b_l, ev, has_lang=has_lang)
        msg_corrupted = bool(has_lang and int(np.argmax(b_l)) != true_rec and c_l > 0.3)

        key, ke, kp, ks = jax.random.split(key, 4)
        ego_h, a_ego = _ego_cs(ego_params, ego_h, obsv[f"agent_{ego_slot}"], done_flag, jnp.asarray(bel_vec), ke)
        part_h, a_part = _part_step(part_params, part_h, obsv[f"agent_{1 - ego_slot}"], done_flag, kp)
        a0, a1 = (a_ego, a_part) if ego_slot == 0 else (a_part, a_ego)
        obsv, state, reward, done, _ = _env_step(ks, state, a0, a1)
        r_step = float(reward["agent_0"])
        ep_ret += r_step
        done_flag = bool(done["__all__"])

        steps.append({
            "t": t,
            "true_recipe": true_rec,
            "ego_action": int(a_ego),
            "reward": round(r_step, 1),
            "cum_reward": round(ep_ret, 1),
            "partner_msg": msg,
            "is_new_msg": bool(is_new_msg),
            "msg_is_corrupted": msg_corrupted,
            "b_V": [round(float(b_v[0]), 4), round(float(b_v[1]), 4)],
            "b_L": [round(float(b_l[0]), 4), round(float(b_l[1]), 4)],
            "b_fused": [round(float(bel_vec[0]), 4), round(float(bel_vec[1]), 4)],
            "unc_flag": int(bel_vec[2]),
            "c_V": round(float(c_v), 3),
            "c_L": round(float(c_l), 3),
            "D_epi": round(float(d_epi), 4),
            "tau": 0.15,
            "queried": bool(should_q),
            "query_reply": q_reply,
            "w_V": round(float(cs.w_v), 4),
            "w_L": round(float(cs.w_l), 4),
            "fov_ev": ev,
            "kitchen_b64": _rgb_to_b64(full_rgb, size=(256, 160)),
            "fov_b64": _rgb_to_b64(patch, size=(120, 120)),
        })

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    out = {
        "layout": layout,
        "regime": regime,
        "ep_seed": ep_seed,
        "partner_seed": p_seed,
        "ego_slot": ego_slot,
        "ego_seed": ego_seed,
        "coopsync_summary": m_cs,
        "rnn_fcp_summary": m_fcp,
        "steps": steps,
    }
    with open(args.out_json, "w") as f:
        json.dump(out, f)
    print(f"SAVED_MULTIMODAL_DEMO {args.out_json} ({len(steps)} steps)", flush=True)


if __name__ == "__main__":
    main()
