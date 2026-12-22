"""Evaluate 3 Pure VLM Prompting Baselines + Joint-VLM-Belief sycophancy probe on Qwen2.5-VL-7B."""
import argparse
import base64
import io
import json
import os
import subprocess
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from overcooked_coop.vlm_prompt_baselines import (
    JointVLMBeliefProbe,
    ProAgentStyleVLMAgent,
    Qwen25VLWrapper,
    VLMCotAgent,
    VLMHierarchicalAgent,
    VLMZeroShotAgent,
)

# StaticObject codes matching common.py
GOAL_TO_STATIC = {
    "get_ing_0": [10],
    "get_ing_1": [11],
    "put_in_pot": [5],
    "get_plate": [9],
    "pickup_soup": [5],
    "deliver": [4],
    "press_indicator": [7],
    "wait": [],
}


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--ckpt-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/results")
    parser.add_argument("--n-episodes-low", type=int, default=4)
    parser.add_argument("--n-episodes-hier", type=int, default=6)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--only-hier-remaining", action="store_true")
    parser.add_argument("--only-noisy-and-probe", action="store_true")
    parser.add_argument("--only-proagent", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vlm = Qwen25VLWrapper()
    vlm.load()

    env_proc = subprocess.Popen(
        [
            "/home/hjh/interactive-ai-comm/envs/ocv2/bin/python",
            "-m",
            "overcooked_coop.ocv2_env_server",
            args.ckpt_dir,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    def _rpc(payload: Dict[str, Any]) -> Dict[str, Any]:
        env_proc.stdin.write(json.dumps(payload) + "\n")
        env_proc.stdin.flush()
        return json.loads(env_proc.stdout.readline())

    if args.only_proagent:
        agents = [
            ("ProAgent-Style VLM", ProAgentStyleVLMAgent(vlm), ("Heldout-Honest", "Heldout-Silent", "Heldout-Stale", "Heldout-Noisy"), args.n_episodes_hier),
        ]
    elif args.only_noisy_and_probe:
        agents = [
            ("VLM-Hierarchical-Prompt (Decoded)", VLMHierarchicalAgent(vlm), ("Heldout-Noisy",), args.n_episodes_hier),
        ]
    elif args.only_hier_remaining:
        agents = [
            ("VLM-Hierarchical-Prompt (Decoded)", VLMHierarchicalAgent(vlm), ("Heldout-Honest", "Heldout-Silent", "Heldout-Stale", "Heldout-Noisy"), args.n_episodes_hier),
        ]
    else:
        agents = [
            ("VLM-ZeroShot", VLMZeroShotAgent(vlm), ("Heldout-Honest", "Heldout-Stale"), args.n_episodes_low),
            ("VLM-CoT-Prompt", VLMCotAgent(vlm), ("Heldout-Honest", "Heldout-Stale"), args.n_episodes_low),
            ("VLM-Hierarchical-Prompt", VLMHierarchicalAgent(vlm), ("Heldout-Honest", "Heldout-Silent", "Heldout-Stale", "Heldout-Noisy", "Heldout-LowSkill"), args.n_episodes_hier),
        ]

    results = []
    for name, agent, regimes_list, n_eps in agents:
        for regime in regimes_list:
            rets, soups_ok, soups_bad, lats = [], [], [], []
            p_stage = "mid" if regime == "Heldout-LowSkill" else "final"
            for ep in range(n_eps):
                agent.reset()
                obs = _rpc({
                    "cmd": "reset",
                    "layout": args.layout,
                    "partner_seed": 3 + (ep % 2),
                    "partner_stage": p_stage,
                    "ego_slot": ep % 2,
                    "regime": regime,
                    "seed": 9000 + ep,
                })
                ep_ret, ep_ok, ep_bad = 0.0, 0, 0
                for _ in range(args.max_steps):
                    patch = _decode_b64_rgb(obs["patch_b64"])
                    t0 = time.perf_counter()
                    if isinstance(agent, ProAgentStyleVLMAgent):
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
                    elif isinstance(agent, VLMHierarchicalAgent):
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
                        )
                    else:
                        act = agent.act(patch, obs["partner_msg"], obs["fov_summary"])
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    obs = _rpc({"cmd": "step", "action": int(act)})
                    r_step = float(obs["reward"])
                    ep_ret += r_step
                    if r_step >= 19.0:
                        ep_ok += 1
                    elif r_step <= -19.0:
                        ep_bad += 1
                rets.append(ep_ret)
                soups_ok.append(ep_ok)
                soups_bad.append(ep_bad)

            mean_ms = float(np.mean(lats))
            row = {
                "method": name,
                "regime": regime,
                "mean_return": round(float(np.mean(rets)), 3),
                "std_return": round(float(np.std(rets)), 3),
                "mean_soups_ok": round(float(np.mean(soups_ok)), 3),
                "mean_soups_bad": round(float(np.mean(soups_bad)), 3),
                "mean_latency_ms": round(mean_ms, 2),
                "hz": round(1000.0 / max(mean_ms, 1e-6), 2),
            }
            results.append(row)
            print(f"[VLM/{args.layout}] {name:24s} | {regime:16s} | ret={row['mean_return']:6.2f} ok={row['mean_soups_ok']:.2f} bad={row['mean_soups_bad']:.2f} | {row['mean_latency_ms']:.1f}ms ({row['hz']:.2f} Hz)", flush=True)

    out_path = os.path.join(args.out_dir, f"{args.layout}_vlm_eval.json")
    if args.only_proagent:
        env_proc.terminate()
        prev = {}
        if os.path.exists(out_path):
            with open(out_path) as f:
                prev = json.load(f)
        kept = [r for r in prev.get("results", []) if r["method"] != "ProAgent-Style VLM"]
        with open(out_path, "w") as f:
            json.dump({"layout": args.layout, "results": kept + results, "joint_vlm_probe": prev.get("joint_vlm_probe", {})}, f, indent=2)
        print(f"SAVED_VLM_EVAL {out_path}", flush=True)
        return

    # 100-frame Joint-VLM-Belief Sycophancy Probe (Joint [RGB+Text] vs Decoupled VLM [RGB] vs VisualIntentCNNGRU)
    import torch
    from overcooked_coop.multimodal_comm import LanguageIntentEncoder, VisualIntentCNNGRU
    vis_enc = VisualIntentCNNGRU().to("cuda")
    vis_enc.load_state_dict(torch.load(os.path.join(args.ckpt_dir, args.layout, "encoders", "visual_intent.pt"), map_location="cuda"))
    vis_enc.eval()
    lang_enc = LanguageIntentEncoder().to("cuda")
    lang_enc.load_state_dict(torch.load(os.path.join(args.ckpt_dir, args.layout, "encoders", "lang_intent.pt"), map_location="cuda"))
    lang_enc.eval()

    probe = JointVLMBeliefProbe(vlm)
    j_ok, d_ok, c_ok, j_syco = 0, 0, 0, 0
    j_lats, d_lats, c_lats = [], [], []
    n_probe = 0
    for ep in range(8):
        if n_probe >= 100:
            break
        obs = _rpc({
            "cmd": "reset",
            "layout": args.layout,
            "partner_seed": 3 + (ep % 2),
            "partner_stage": "final",
            "ego_slot": 0,
            "regime": "Heldout-Noisy",
            "seed": 9500 + ep,
        })
        h_vis = None
        for step_i in range(200):
            if n_probe >= 100:
                break
            patch = _decode_b64_rgb(obs["patch_b64"])
            t_vis0 = time.perf_counter()
            x_t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float().to("cuda") / 255.0
            with torch.no_grad():
                bv, h_vis = vis_enc(x_t, h_vis)
            c_lats.append((time.perf_counter() - t_vis0) * 1000.0)

            msg = obs["partner_msg"]
            true_rec = obs["true_rec"]
            # Select real conflict frames: visible evidence in FOV == true_rec AND partner text disagrees
            if obs.get("fov_ev") == true_rec and msg is not None:
                bl = lang_enc.predict_probs(msg, torch.device("cuda"))
                if int(np.argmax(bl)) != true_rec:
                    p_joint, dt_j = probe.predict_probs(patch, msg)
                    p_dec, dt_d = probe.predict_probs(patch, None)
                    j_lats.append(dt_j)
                    d_lats.append(dt_d)
                    j_pred = int(np.argmax(p_joint))
                    d_pred = int(np.argmax(p_dec))
                    c_pred = int(bv.squeeze().argmax().item())
                    j_ok += int(j_pred == true_rec)
                    d_ok += int(d_pred == true_rec)
                    c_ok += int(c_pred == true_rec)
                    j_syco += int(j_pred != true_rec)
                    n_probe += 1
            obs = _rpc({"cmd": "step", "action": (step_i % 6)})

    probe_summary = {
        "n_conflict_frames": n_probe,
        "joint_vlm_conflict_acc": round(j_ok / max(1, n_probe), 4),
        "joint_vlm_sycophancy_rate": round(j_syco / max(1, n_probe), 4),
        "joint_vlm_latency_ms": round(float(np.mean(j_lats)) if j_lats else 0.0, 2),
        "decoupled_vlm_conflict_acc": round(d_ok / max(1, n_probe), 4),
        "decoupled_vlm_latency_ms": round(float(np.mean(d_lats)) if d_lats else 0.0, 2),
        "visual_cnngru_conflict_acc": round(c_ok / max(1, n_probe), 4),
        "visual_cnngru_latency_ms": round(float(np.mean(c_lats)) if c_lats else 0.0, 3),
    }
    print(f"[VLM/{args.layout}] Joint-VLM-Belief probe: {probe_summary}", flush=True)

    env_proc.terminate()
    out_path = os.path.join(args.out_dir, f"{args.layout}_vlm_eval.json")
    if (args.only_hier_remaining or args.only_noisy_and_probe) and os.path.exists(out_path):
        with open(out_path) as f:
            prev = json.load(f)
        results = prev.get("results", []) + results
    with open(out_path, "w") as f:
        json.dump({"layout": args.layout, "results": results, "joint_vlm_probe": probe_summary}, f, indent=2)
    print(f"SAVED_VLM_EVAL {out_path}", flush=True)


if __name__ == "__main__":
    main()
