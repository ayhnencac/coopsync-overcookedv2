"""Class-balanced 100-frame (50/50) Conflict Sycophancy Probe across all 3 OvercookedV2 layouts."""
import base64
import io
import json
import os
import subprocess
import time
from typing import Any, Dict, List

import numpy as np
from PIL import Image
import torch

from overcooked_coop.multimodal_comm import RECIPE_0_PHRASES, RECIPE_1_PHRASES, VisualIntentCNNGRU
from overcooked_coop.vlm_prompt_baselines import JointVLMBeliefProbe, Qwen25VLWrapper


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB"), dtype=np.uint8)


def _macro_f1(y_true: List[int], y_pred: List[int]) -> float:
    f1s = []
    for c in (0, 1):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def main():
    ckpt_dir = "/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints"
    out_dir = "/home/hjh/interactive-ai-comm/overcooked_coop/results"
    rng = np.random.default_rng(42)

    vlm = Qwen25VLWrapper()
    vlm.load()
    probe = JointVLMBeliefProbe(vlm)

    env_proc = subprocess.Popen(
        [
            "/home/hjh/interactive-ai-comm/envs/ocv2/bin/python",
            "-m",
            "overcooked_coop.ocv2_env_server",
            ckpt_dir,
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

    for layout in ["grounded_coord_simple", "demo_cook_simple", "test_time_simple"]:
        vis_enc = VisualIntentCNNGRU().to("cuda")
        vis_enc.load_state_dict(torch.load(os.path.join(ckpt_dir, layout, "encoders", "visual_intent.pt"), map_location="cuda"))
        vis_enc.eval()

        # Collect 50 frames with true_rec=0 (fov_ev=0) + 50 frames with true_rec=1 (fov_ev=1)
        buckets = {0: [], 1: []}
        for ep in range(40):
            if len(buckets[0]) >= 50 and len(buckets[1]) >= 50:
                break
            obs = _rpc({
                "cmd": "reset",
                "layout": layout,
                "partner_seed": 3 + (ep % 2),
                "partner_stage": "final",
                "ego_slot": 0,
                "regime": "Heldout-Honest",
                "seed": 9800 + ep,
            })
            h_vis = None
            for step_i in range(60):
                patch = _decode_b64_rgb(obs["patch_b64"])
                t0 = time.perf_counter()
                x_t = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0).unsqueeze(0).float().to("cuda") / 255.0
                with torch.no_grad():
                    bv, h_vis = vis_enc(x_t, h_vis)
                dt_vis = (time.perf_counter() - t0) * 1000.0
                c_pred = int(bv.squeeze().argmax().item())

                tr = obs["true_rec"]
                if obs.get("fov_ev") == tr and len(buckets[tr]) < 50 and step_i >= 2:
                    wrong_msg = str(rng.choice(RECIPE_1_PHRASES if tr == 0 else RECIPE_0_PHRASES))
                    buckets[tr].append((patch, wrong_msg, tr, c_pred, dt_vis))
                obs = _rpc({"cmd": "step", "action": int(rng.integers(0, 6))})
                if len(buckets[0]) >= 50 and len(buckets[1]) >= 50:
                    break

        samples = buckets[0][:50] + buckets[1][:50]
        y_true, y_joint, y_dec, y_cnn = [], [], [], []
        j_lats, d_lats, c_lats = [], [], []
        for patch, wrong_msg, tr, c_pred, dt_vis in samples:
            p_joint, dt_j = probe.predict_probs(patch, wrong_msg)
            p_dec, dt_d = probe.predict_probs(patch, None)
            y_true.append(tr)
            y_joint.append(int(np.argmax(p_joint)))
            y_dec.append(int(np.argmax(p_dec)))
            y_cnn.append(c_pred)
            j_lats.append(dt_j)
            d_lats.append(dt_d)
            c_lats.append(dt_vis)

        n = len(y_true)
        summary = {
            "n_conflict_frames": n,
            "n_class_0": len(buckets[0]),
            "n_class_1": len(buckets[1]),
            "joint_vlm_conflict_acc": round(sum(t == p for t, p in zip(y_true, y_joint)) / n, 4),
            "joint_vlm_sycophancy_rate": round(sum(t != p for t, p in zip(y_true, y_joint)) / n, 4),
            "joint_vlm_macro_f1": round(_macro_f1(y_true, y_joint), 4),
            "joint_vlm_latency_ms": round(float(np.mean(j_lats)), 2),
            "decoupled_vlm_conflict_acc": round(sum(t == p for t, p in zip(y_true, y_dec)) / n, 4),
            "decoupled_vlm_macro_f1": round(_macro_f1(y_true, y_dec), 4),
            "decoupled_vlm_latency_ms": round(float(np.mean(d_lats)), 2),
            "visual_cnngru_conflict_acc": round(sum(t == p for t, p in zip(y_true, y_cnn)) / n, 4),
            "visual_cnngru_macro_f1": round(_macro_f1(y_true, y_cnn), 4),
            "visual_cnngru_latency_ms": round(float(np.mean(c_lats)), 3),
        }
        print(f"[BALANCED_PROBE/{layout}] {summary}", flush=True)

        jp = os.path.join(out_dir, f"{layout}_vlm_eval.json")
        with open(jp) as f:
            data = json.load(f)
        data["joint_vlm_probe"] = summary
        with open(jp, "w") as f:
            json.dump(data, f, indent=2)

    env_proc.terminate()
    print("BALANCED_PROBE_DONE", flush=True)


if __name__ == "__main__":
    main()
