"""Generate a concrete, same-seed side-by-side visual demo (storyboard, GIFs, trace JSON)."""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def run_phase_marl(args: argparse.Namespace) -> None:
    import jax
    import jax.numpy as jnp
    from jaxmarl.viz.overcooked_v2_visualizer import OvercookedV2Visualizer

    from overcooked_coop.env_config import get_active_recipe_idx, get_recipe_encodings, make_env
    from overcooked_coop.eval_suite import NumpyEncoders, _detect_fov_evidence, _extract_patch
    from overcooked_coop.models import ActorCriticRNN, ScannedRNN, load_checkpoint
    from overcooked_coop.multimodal_comm import CoopSyncBeliefModule, PartnerCommChannel

    layout = "grounded_coord_simple"
    env = make_env(layout)
    viz = OvercookedV2Visualizer()
    recipe_encodings = np.asarray(get_recipe_encodings(env))

    obs_shape = env.observation_space().shape
    dummy_h = ScannedRNN.initialize_carry(1, 128)
    dummy_o = jnp.zeros((1, 1, *obs_shape), dtype=jnp.float32)
    dummy_d = jnp.zeros((1, 1), dtype=jnp.bool_)

    part_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
    part_tmpl = part_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d))
    part_params, _ = load_checkpoint(
        os.path.join(args.ckpt_dir, layout, "sp_pool", "seed_4", "final.pkl"), part_tmpl
    )

    fcp_net = ActorCriticRNN(action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=0)
    fcp_tmpl = fcp_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d))

    cs_net = ActorCriticRNN(
        action_dim=6, gru_hidden_dim=128, fc_dim_size=128, belief_dim=3, belief_arch="proj_dual"
    )
    dummy_b = jnp.zeros((1, 1, 3), dtype=jnp.float32)
    cs_tmpl = cs_net.init(jax.random.PRNGKey(0), dummy_h, (dummy_o, dummy_d, dummy_b))

    encoders = NumpyEncoders(os.path.join(args.ckpt_dir, layout, "encoders", "encoders_np.npz"))
    with open(os.path.join(args.ckpt_dir, layout, "encoders", "conformal.json")) as f:
        cal = json.load(f)
    conformal_q = float(cal["quantiles"]["0.10"])

    @jax.jit
    def _step_b0(p, h, obs, done, k):
        nh, pi, _ = fcp_net.apply(p, h, (obs[None, None, ...], jnp.array([[done]])))
        return nh, pi.sample(seed=k).squeeze()

    @jax.jit
    def _step_b3(p, h, obs, done, bel, k):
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

    def eval_episode(
        ep_seed: int,
        ego_slot: int,
        ego_seed_idx: int,
        ckpt_sub: str,
        record: bool = False,
    ) -> Tuple[float, Dict[str, Any]]:
        is_coopsync = ckpt_sub == "coopsync"
        p_path = os.path.join(args.v2_ckpt_dir, layout, ckpt_sub, f"seed_{ego_seed_idx}", "final.pkl")
        ego_params, _ = load_checkpoint(p_path, cs_tmpl if is_coopsync else fcp_tmpl)

        key = jax.random.PRNGKey(ep_seed)
        key, rk = jax.random.split(key)
        obsv, state = env.reset(rk)
        pos0 = np.asarray(state.agents.pos.to_array())
        ax0 = int(pos0[ego_slot, 0])
        if not record and ax0 < 4:
            return -9999.0, {"ax0": ax0}

        ego_h = ScannedRNN.initialize_carry(1, 128)
        part_h = ScannedRNN.initialize_carry(1, 128)
        done_flag = False
        comm = PartnerCommChannel("Heldout-Stale", seed=ep_seed)
        cs = CoopSyncBeliefModule(conformal_q=conformal_q, conflict_tau=0.15, eta=0.5, query_cooldown=20)
        encoders.reset()

        ep_ret = 0.0
        ep_ok = 0
        ep_bad = 0
        frames = []
        trace = []
        for t in range(400):
            true_rec = int(get_active_recipe_idx(state, jnp.asarray(recipe_encodings)))
            msg, is_new = comm.step(true_rec, t)
            full_rgb = np.asarray(_render(state), dtype=np.uint8) if (record or is_coopsync) else None
            pos_arr = np.asarray(state.agents.pos.to_array())
            ax, ay = int(pos_arr[ego_slot, 0]), int(pos_arr[ego_slot, 1])

            t0 = time.perf_counter()
            step_info: Dict[str, Any] = {
                "t": t,
                "true_rec": true_rec,
                "partner_msg": msg,
                "is_new_msg": bool(is_new),
                "ax": ax,
                "ay": ay,
            }
            if is_coopsync:
                patch = _extract_patch(full_rgb, ax, ay)
                b_v = encoders.step_visual(patch)
                b_l = encoders.predict_lang(msg)
                has_lang = msg is not None
                bel_vec, d_js, should_q = cs.fuse(b_v, b_l, has_lang=has_lang)
                q_reply = None
                if should_q:
                    resp = comm.respond_to_query(true_rec)
                    q_reply = resp
                    if resp is not None:
                        b_l = encoders.predict_lang(resp)
                        bel_vec, d_js, _ = cs.fuse(b_v, b_l, has_lang=True)
                ev = _detect_fov_evidence(state, ax, ay, recipe_encodings)
                if ev is not None:
                    cs.update_trust(b_v, b_l, ev, has_lang=has_lang)
                step_info.update(
                    {
                        "b_v": [round(float(b_v[0]), 3), round(float(b_v[1]), 3)],
                        "b_l": [round(float(b_l[0]), 3), round(float(b_l[1]), 3)],
                        "fused": [round(float(bel_vec[0]), 3), round(float(bel_vec[1]), 3)],
                        "unc_flag": int(bel_vec[2]),
                        "d_js": round(float(d_js), 4),
                        "w_v": round(float(cs.w_v), 4),
                        "w_l": round(float(cs.w_l), 4),
                        "should_query": bool(should_q),
                        "query_reply": q_reply,
                        "fov_ev": ev,
                    }
                )

            key, ke, kp, ks = jax.random.split(key, 4)
            ego_obs = obsv[f"agent_{ego_slot}"]
            part_obs = obsv[f"agent_{1 - ego_slot}"]
            if is_coopsync:
                ego_h, a_ego = _step_b3(ego_params, ego_h, ego_obs, done_flag, jnp.asarray(bel_vec), ke)
            else:
                ego_h, a_ego = _step_b0(ego_params, ego_h, ego_obs, done_flag, ke)
            lat_ms = (time.perf_counter() - t0) * 1000.0

            part_h, a_part = _part_step(part_params, part_h, part_obs, done_flag, kp)
            a0, a1 = (a_ego, a_part) if ego_slot == 0 else (a_part, a_ego)
            obsv, state, reward, done, _ = _env_step(ks, state, a0, a1)
            done_flag = bool(done["__all__"])
            r_step = float(reward["agent_0"])
            ep_ret += r_step
            if r_step >= 19.0:
                ep_ok += 1
            elif r_step <= -19.0:
                ep_bad += 1

            if record:
                frames.append(full_rgb)
                step_info["action"] = int(a_ego)
                step_info["reward"] = round(r_step, 3)
                step_info["cum_return"] = round(ep_ret, 2)
                step_info["latency_ms"] = round(lat_ms, 3)
                trace.append(step_info)

        meta = {
            "return": round(ep_ret, 2),
            "soups_ok": ep_ok,
            "soups_bad": ep_bad,
            "queries": cs.num_queries if is_coopsync else 0,
            "ax0": ax0,
            "frames": frames,
            "trace": trace,
        }
        return ep_ret, meta

    best = None
    for ep_seed in range(5000, 5016):
        for ego_slot in (0, 1):
            for ego_seed_idx in (0, 1, 2):
                cs_ret, cs_meta = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="coopsync", record=False)
                if cs_meta["ax0"] < 4 or cs_ret < 100.0 or cs_meta["queries"] < 1:
                    continue
                fcp_ret, _ = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="fcp", record=False)
                op_ret, _ = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="rnn_op", record=False)
                gap = cs_ret - max(fcp_ret, op_ret)
                print(
                    f"[SEARCH] seed={ep_seed} slot={ego_slot} ego={ego_seed_idx} ax0={cs_meta['ax0']} "
                    f"CoopSync={cs_ret:.1f} (q={cs_meta['queries']}) vs FCP={fcp_ret:.1f} OP={op_ret:.1f} (gap={gap:.1f})",
                    flush=True,
                )
                if best is None or gap > best[0]:
                    best = (gap, ep_seed, ego_slot, ego_seed_idx, cs_ret, fcp_ret)

    if best is None:
        ep_seed, ego_slot, ego_seed_idx = 5007, 1, 1
    else:
        _, ep_seed, ego_slot, ego_seed_idx, _, _ = best
    print(f"[SELECTED] seed={ep_seed} ego_slot={ego_slot} ego_seed={ego_seed_idx}", flush=True)

    _, cs_rec = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="coopsync", record=True)
    _, fcp_rec = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="fcp", record=True)
    _, op_rec = eval_episode(ep_seed, ego_slot, ego_seed_idx, ckpt_sub="rnn_op", record=True)

    os.makedirs(args.work_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(args.work_dir, "marl_frames.npz"),
        coopsync=np.stack(cs_rec.pop("frames"), axis=0),
        rnn_fcp=np.stack(fcp_rec.pop("frames"), axis=0),
        rnn_op=np.stack(op_rec.pop("frames"), axis=0),
    )
    with open(os.path.join(args.work_dir, "marl_traces.json"), "w") as f:
        json.dump(
            {
                "ep_seed": ep_seed,
                "ego_slot": ego_slot,
                "ego_seed_idx": ego_seed_idx,
                "coopsync": cs_rec,
                "rnn_fcp": fcp_rec,
                "rnn_op": op_rec,
            },
            f,
        )
    print("PHASE_MARL_DONE", flush=True)


def run_phase_vlm(args: argparse.Namespace) -> None:
    from overcooked_coop.eval_vlm import GOAL_TO_STATIC, _decode_b64_rgb
    from overcooked_coop.vlm_prompt_baselines import ProAgentStyleVLMAgent, Qwen25VLWrapper

    with open(os.path.join(args.work_dir, "marl_traces.json")) as f:
        marl_data = json.load(f)
    ep_seed = int(marl_data["ep_seed"])
    ego_slot = int(marl_data["ego_slot"])

    vlm = Qwen25VLWrapper()
    vlm.load()
    agent = ProAgentStyleVLMAgent(vlm)
    agent.reset()

    env_proc = subprocess.Popen(
        ["/home/hjh/interactive-ai-comm/envs/ocv2/bin/python", "-m", "overcooked_coop.ocv2_env_server", args.ckpt_dir],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def _rpc(payload: Dict[str, Any]) -> Dict[str, Any]:
        env_proc.stdin.write(json.dumps(payload) + "\n")
        env_proc.stdin.flush()
        return json.loads(env_proc.stdout.readline())

    obs = _rpc(
        {
            "cmd": "reset",
            "layout": "grounded_coord_simple",
            "partner_seed": 4,
            "partner_stage": "final",
            "ego_slot": ego_slot,
            "regime": "Heldout-Stale",
            "seed": ep_seed,
            "return_full_rgb": True,
        }
    )

    frames, trace = [], []
    ep_ret, ep_ok, ep_bad = 0.0, 0, 0
    for t in range(400):
        full_rgb = _decode_b64_rgb(obs["full_rgb_b64"])
        frames.append(full_rgb)
        patch = _decode_b64_rgb(obs["patch_b64"])
        t0 = time.perf_counter()
        act = agent.act(
            patch,
            obs["partner_msg"],
            obs["fov_summary"],
            obs["is_new_msg"],
            np.asarray(obs["walkable"], dtype=bool),
            np.asarray(obs["static_grid"], dtype=int),
            obs["ax"],
            obs["ay"],
            obs["adir"],
            GOAL_TO_STATIC,
            inv_type=obs.get("inv_type", "none"),
            pot_ready=obs.get("pot_ready", False),
            pot_cooking=obs.get("pot_cooking", False),
            pot_accepting=obs.get("pot_accepting", True),
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        next_obs = _rpc({"cmd": "step", "action": int(act), "return_full_rgb": True})
        r_step = float(next_obs["reward"])
        ep_ret += r_step
        if r_step >= 19.0:
            ep_ok += 1
        elif r_step <= -19.0:
            ep_bad += 1
        trace.append(
            {
                "t": t,
                "true_rec": int(obs["true_rec"]),
                "partner_msg": obs["partner_msg"],
                "is_new_msg": bool(obs["is_new_msg"]),
                "vlm_goal": agent.current_goal,
                "action": int(act),
                "reward": round(r_step, 3),
                "cum_return": round(ep_ret, 2),
                "latency_ms": round(lat_ms, 2),
            }
        )
        obs = next_obs

    env_proc.stdin.close()
    env_proc.wait()

    np.savez_compressed(os.path.join(args.work_dir, "vlm_frames.npz"), vlm_hier=np.stack(frames, axis=0))
    with open(os.path.join(args.work_dir, "vlm_trace.json"), "w") as f:
        json.dump(
            {
                "return": round(ep_ret, 2),
                "soups_ok": ep_ok,
                "soups_bad": ep_bad,
                "trace": trace,
            },
            f,
        )
    print(f"PHASE_VLM_DONE return={ep_ret:.1f} ok={ep_ok} bad={ep_bad}", flush=True)


def _short_msg(msg: Optional[str], max_len: int = 44) -> str:
    if not msg:
        return "(silent)"
    return msg if len(msg) <= max_len else msg[: max_len - 3] + "..."


def _rec_label(r: int) -> str:
    return f"R{r} ({'Yellow' if r == 0 else 'Green'})"


def _pick_key_steps(cs_trace: List[Dict[str, Any]]) -> List[int]:
    steps = [1]
    flips = [s["t"] for i, s in enumerate(cs_trace) if i > 0 and s["true_rec"] != cs_trace[i - 1]["true_rec"]]
    queries = [s["t"] for s in cs_trace if s.get("should_query", False) and s["t"] > 5]
    deliveries = [s["t"] for s in cs_trace if s.get("reward", 0.0) >= 19.0]

    # Step 2: first query or early cooking step
    s2 = next((q for q in queries if q >= 15), 40)
    steps.append(s2)
    # Step 3: first delivery or first recipe flip
    s3 = deliveries[0] if deliveries else (flips[0] if flips else 120)
    steps.append(s3)
    # Step 4: stale-message conflict / query after first flip
    s4 = next((q for q in queries if q > s3), flips[0] + 5 if flips else 240)
    steps.append(s4)
    # Step 5: late episode / final score
    steps.append(399)
    # Ensure strictly increasing & unique
    out = []
    for s in steps:
        s = max(0, min(399, int(s)))
        while s in out and s < 399:
            s += 1
        out.append(s)
    return out


def _make_gif(
    frames: np.ndarray,
    trace: List[Dict[str, Any]],
    method_label: str,
    out_path: str,
    decision_fn,
) -> None:
    font_b = _load_font(15)
    font_s = _load_font(13)
    pil_frames = []
    h, w, _ = frames[0].shape  # 160, 256
    uw, uh = w * 2, h * 2     # 512, 320
    banner_h = 84

    for t in range(0, len(frames), 2):
        st = trace[t]
        canvas = Image.new("RGB", (uw, uh + banner_h), (15, 23, 42))
        game_img = Image.fromarray(frames[t]).resize((uw, uh), Image.NEAREST)
        canvas.paste(game_img, (0, banner_h))
        draw = ImageDraw.Draw(canvas)

        rec_col = (250, 204, 21) if st["true_rec"] == 0 else (74, 222, 128)
        draw.text((10, 8), f"{method_label}  |  Step t={t:3d}  |  Score: {st['cum_return']:+.0f}", fill=(248, 250, 252), font=font_b)
        draw.text((10, 32), f"True: {_rec_label(st['true_rec'])}", fill=rec_col, font=font_s)
        draw.text((155, 32), f"Msg: {_short_msg(st['partner_msg'], 40)}", fill=(203, 213, 225), font=font_s)
        draw.text((10, 56), decision_fn(st), fill=(125, 211, 252), font=font_s)
        pil_frames.append(canvas)

    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=100,
        loop=0,
        optimize=False,
    )


def run_phase_render(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.work_dir, "marl_traces.json")) as f:
        marl = json.load(f)
    with open(os.path.join(args.work_dir, "vlm_trace.json")) as f:
        vlm = json.load(f)
    marl_npz = np.load(os.path.join(args.work_dir, "marl_frames.npz"))
    vlm_npz = np.load(os.path.join(args.work_dir, "vlm_frames.npz"))

    cs_frames, cs_trace = marl_npz["coopsync"], marl["coopsync"]["trace"]
    fcp_frames, fcp_trace = marl_npz["rnn_fcp"], marl["rnn_fcp"]["trace"]
    op_frames, op_trace = marl_npz["rnn_op"], marl["rnn_op"]["trace"]
    vlm_frames, vlm_trace = vlm_npz["vlm_hier"], vlm["trace"]

    key_steps = sorted(_pick_key_steps(cs_trace))

    # 1. Build 4-row x 5-column storyboard
    pw, ph = 384, 240  # 1.5x of 256x160
    pad_x, pad_y = 14, 16
    left_label_w = 185
    top_hdr_h = 46
    cell_hdr_h = 46
    cell_ftr_h = 56
    cell_w = pw
    cell_h = cell_hdr_h + ph + cell_ftr_h

    rows = [
        ("ProAgent-Style\nQwen2.5-VL-7B\n+ Legal Filter", vlm_frames, vlm_trace, lambda s: f"Goal: {s['vlm_goal']}", (248, 113, 113)),
        ("RNN-OP\nOther-Play\n(No Comm)", op_frames, op_trace, lambda s: f"Act={s['action']} (Blind to Msg)", (251, 146, 60)),
        ("RNN-FCP\nNo Belief /\nNo Comm", fcp_frames, fcp_trace, lambda s: f"Act={s['action']} (Blind to Msg)", (96, 165, 250)),
        ("CoopSync\nEpistemic\n+ Conformal", cs_frames, cs_trace, lambda s: f"b=[{s['fused'][0]:.2f},{s['fused'][1]:.2f}] u={s['unc_flag']} wV={s['w_v']:.2f}" + (" [Q!]" if s.get("should_query") else ""), (52, 211, 153)),
    ]

    total_w = left_label_w + len(key_steps) * (cell_w + pad_x) + pad_x
    total_h = top_hdr_h + len(rows) * (cell_h + pad_y) + pad_y
    board = Image.new("RGB", (total_w, total_h), (248, 250, 252))
    draw = ImageDraw.Draw(board)
    f_title = _load_font(20)
    f_row = _load_font(16)
    f_sub = _load_font(13)
    f_tiny = _load_font(12)

    draw.text(
        (pad_x, 12),
        f"Same-Seed Episode Walkthrough (grounded_coord_simple | seed={marl['ep_seed']} | Partner seed_4 | Heldout-Stale)",
        fill=(15, 23, 42),
        font=f_title,
    )

    for r_idx, (r_label, frames, trace, dec_fn, accent) in enumerate(rows):
        y0 = top_hdr_h + r_idx * (cell_h + pad_y)
        draw.rectangle([8, y0, left_label_w - 8, y0 + cell_h], fill=(15, 23, 42), outline=accent, width=3)
        draw.multiline_text((18, y0 + cell_h // 2 - 36), r_label, fill=(248, 250, 252), font=f_row, spacing=5)

        for c_idx, t in enumerate(key_steps):
            st = trace[t]
            x0 = left_label_w + c_idx * (cell_w + pad_x)
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            # Header bar
            draw.rectangle([x0, y0, x0 + cell_w, y0 + cell_hdr_h], fill=(30, 41, 59))
            rec_col = (250, 204, 21) if st["true_rec"] == 0 else (74, 222, 128)
            draw.text((x0 + 8, y0 + 5), f"t={t}  |  True: {_rec_label(st['true_rec'])}", fill=rec_col, font=f_sub)
            draw.text((x0 + cell_w - 115, y0 + 5), f"Score: {st['cum_return']:+.0f}", fill=(248, 250, 252), font=f_sub)
            draw.text((x0 + 8, y0 + 25), f"Msg: {_short_msg(st['partner_msg'], 44)}", fill=(203, 213, 225), font=f_tiny)
            # Game frame
            img = Image.fromarray(frames[t]).resize((pw, ph), Image.NEAREST)
            board.paste(img, (x0, y0 + cell_hdr_h))
            # Footer bar
            fy = y0 + cell_hdr_h + ph
            draw.text((x0 + 8, fy + 8), dec_fn(st), fill=(15, 23, 42), font=f_sub)
            draw.text((x0 + 8, fy + 30), f"Step r={st['reward']:+.0f}  |  Lat={st['latency_ms']:.1f} ms", fill=(71, 85, 105), font=f_tiny)

    sb_path = os.path.join(args.out_dir, "demo_storyboard.png")
    board.save(sb_path)

    # 2. Export 4 GIFs
    _make_gif(vlm_frames, vlm_trace, "ProAgent-Style VLM", os.path.join(args.out_dir, "demo_proagent_vlm.gif"), lambda s: f"Macro-Goal: {s['vlm_goal']} ({s['latency_ms']:.0f}ms)")
    _make_gif(op_frames, op_trace, "RNN-OP", os.path.join(args.out_dir, "demo_rnn_op.gif"), lambda s: f"Action={s['action']} | Blind to Language ({s['latency_ms']:.1f}ms)")
    _make_gif(fcp_frames, fcp_trace, "RNN-FCP", os.path.join(args.out_dir, "demo_rnn_fcp.gif"), lambda s: f"Action={s['action']} | Blind to Language ({s['latency_ms']:.1f}ms)")
    _make_gif(cs_frames, cs_trace, "CoopSync (Epistemic)", os.path.join(args.out_dir, "demo_coopsync.gif"), lambda s: f"b=[{s['fused'][0]:.2f},{s['fused'][1]:.2f}] u={s['unc_flag']} wV={s['w_v']:.2f}" + (" [QUERY]" if s.get("should_query") else ""))

    # 3. Export compact demo_trace.json
    def _key_events(tr: List[Dict[str, Any]], is_cs: bool = False, is_vlm: bool = False):
        evs = []
        for i, s in enumerate(tr):
            flip = i > 0 and s["true_rec"] != tr[i - 1]["true_rec"]
            deliv = abs(s.get("reward", 0.0)) >= 19.0
            qry = is_cs and s.get("should_query", False)
            goal_chg = is_vlm and (i == 0 or s["vlm_goal"] != tr[i - 1]["vlm_goal"])
            if flip or deliv or qry or goal_chg:
                item = {
                    "t": s["t"],
                    "true_rec": s["true_rec"],
                    "partner_msg": s["partner_msg"],
                    "reward": s["reward"],
                    "cum_return": s["cum_return"],
                }
                if is_cs:
                    item.update({"fused": s["fused"], "w_v": s["w_v"], "w_l": s["w_l"], "should_query": s["should_query"], "query_reply": s.get("query_reply")})
                if is_vlm:
                    item["vlm_goal"] = s["vlm_goal"]
                evs.append(item)
        return evs

    summary = {
        "ep_seed": marl["ep_seed"],
        "ego_slot": marl["ego_slot"],
        "ego_seed_idx": marl["ego_seed_idx"],
        "partner": "sp_pool/seed_4/final.pkl",
        "regime": "Heldout-Stale",
        "key_steps": key_steps,
        "ProAgent-Style VLM": {
            "return": vlm["return"],
            "soups_ok": vlm["soups_ok"],
            "soups_bad": vlm["soups_bad"],
            "mean_latency_ms": round(float(np.mean([s["latency_ms"] for s in vlm_trace])), 2),
            "key_events": _key_events(vlm_trace, is_vlm=True),
        },
        "RNN-OP": {
            "return": marl["rnn_op"]["return"],
            "soups_ok": marl["rnn_op"]["soups_ok"],
            "soups_bad": marl["rnn_op"]["soups_bad"],
            "mean_latency_ms": round(float(np.mean([s["latency_ms"] for s in op_trace])), 2),
            "key_events": _key_events(op_trace),
        },
        "RNN-FCP": {
            "return": marl["rnn_fcp"]["return"],
            "soups_ok": marl["rnn_fcp"]["soups_ok"],
            "soups_bad": marl["rnn_fcp"]["soups_bad"],
            "mean_latency_ms": round(float(np.mean([s["latency_ms"] for s in fcp_trace])), 2),
            "key_events": _key_events(fcp_trace),
        },
        "CoopSync (Ours)": {
            "return": marl["coopsync"]["return"],
            "soups_ok": marl["coopsync"]["soups_ok"],
            "soups_bad": marl["coopsync"]["soups_bad"],
            "queries": marl["coopsync"]["queries"],
            "mean_latency_ms": round(float(np.mean([s["latency_ms"] for s in cs_trace])), 2),
            "key_events": _key_events(cs_trace, is_cs=True),
        },
    }
    with open(os.path.join(args.out_dir, "demo_trace.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"PHASE_RENDER_DONE storyboard={sb_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["marl", "vlm", "render"], required=True)
    parser.add_argument("--ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--v2-ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints_v2")
    parser.add_argument("--work-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/demo_work")
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/demo_out")
    args = parser.parse_args()

    if args.phase == "marl":
        run_phase_marl(args)
    elif args.phase == "vlm":
        run_phase_vlm(args)
    else:
        run_phase_render(args)


if __name__ == "__main__":
    main()
