"""Train VisualIntentCNNGRU, LanguageIntentEncoder, and calibrate Split Conformal quantiles."""
import argparse
import json
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from overcooked_coop.multimodal_comm import (
    AMBIGUOUS_PHRASES,
    LanguageIntentEncoder,
    RECIPE_0_PHRASES,
    RECIPE_1_PHRASES,
    VisualIntentCNNGRU,
)


def train_language_encoder(device: torch.device, epochs: int = 80) -> LanguageIntentEncoder:
    model = LanguageIntentEncoder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)

    texts: List[str] = []
    targets: List[List[float]] = []
    for p in RECIPE_0_PHRASES:
        texts.append(p)
        targets.append([1.0, 0.0])
    for p in RECIPE_1_PHRASES:
        texts.append(p)
        targets.append([0.0, 1.0])
    for p in AMBIGUOUS_PHRASES:
        texts.append(p)
        targets.append([0.5, 0.5])

    y_tgt = torch.tensor(targets, dtype=torch.float32, device=device)
    model.train()
    for _ in range(epochs):
        probs = model.forward_texts(texts, device=device)
        loss = -(y_tgt * torch.log(probs.clamp(min=1e-6))).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    return model


def train_visual_encoder(
    train_patches: np.ndarray,
    train_labels: np.ndarray,
    device: torch.device,
    epochs: int = 20,
    batch_size: int = 16,
) -> VisualIntentCNNGRU:
    # train_patches: (N, T, 64, 64, 3) uint8 -> (N, T, 3, 64, 64)
    x_t = torch.from_numpy(train_patches).permute(0, 1, 4, 2, 3)
    y_t = torch.from_numpy(train_labels).long()
    ds = TensorDataset(x_t, y_t)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = VisualIntentCNNGRU(hidden_dim=128, num_recipes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(epochs):
        model.train()
        tot_loss, tot_acc, n_steps = 0.0, 0.0, 0
        for bx, by in dl:
            bx = bx.to(device, non_blocking=True).float() / 255.0
            by = by.to(device, non_blocking=True)
            probs, _ = model(bx)
            loss = F.nll_loss(torch.log(probs.clamp(min=1e-6)).reshape(-1, 2), by.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot_loss += float(loss.item())
            tot_acc += float((probs.argmax(dim=-1) == by).float().mean().item())
            n_steps += 1
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            print(f"  [vis] epoch {ep+1}/{epochs} loss={tot_loss/n_steps:.4f} acc={tot_acc/n_steps:.3f}", flush=True)

    model.eval()
    return model


@torch.no_grad()
def calibrate_conformal(
    vis_model: VisualIntentCNNGRU,
    lang_model: LanguageIntentEncoder,
    cal_patches: np.ndarray,
    cal_labels: np.ndarray,
    device: torch.device,
) -> Dict[str, Any]:
    """Compute Split Conformal quantiles q_hat for alpha in {0.05, 0.10, 0.15, 0.20, 0.30} on seed-2."""
    x_c = torch.from_numpy(cal_patches).permute(0, 1, 4, 2, 3).to(device).float() / 255.0
    probs_v, _ = vis_model(x_c)
    probs_v_np = probs_v.cpu().numpy()  # (N, T, 2)

    # Temperature scaling on calibration set
    logits_v = torch.log(probs_v.clamp(min=1e-6))
    best_t, best_nll = 1.0, 1e9
    y_c = torch.from_numpy(cal_labels).long().to(device)
    for t_cand in [0.7, 0.85, 1.0, 1.25, 1.5, 2.0]:
        p_t = F.softmax(logits_v / t_cand, dim=-1)
        nll = float(F.nll_loss(torch.log(p_t.clamp(min=1e-6)).reshape(-1, 2), y_c.reshape(-1)).item())
        if nll < best_nll:
            best_nll, best_t = nll, t_cand
    vis_model.temperature.fill_(best_t)
    probs_v_np = F.softmax(logits_v / best_t, dim=-1).cpu().numpy()

    # Nonconformity scores s = 1 - p_true across calibration timesteps
    n, t, _ = probs_v_np.shape
    true_probs = np.take_along_axis(probs_v_np, cal_labels[:, :, None], axis=-1).squeeze(-1)
    scores = (1.0 - true_probs).reshape(-1)
    cal_acc = float((probs_v_np.argmax(axis=-1) == cal_labels).mean())

    quantiles = {}
    m = len(scores)
    for alpha in [0.05, 0.10, 0.15, 0.20, 0.30]:
        q_level = min(1.0, np.ceil((m + 1) * (1.0 - alpha)) / m)
        quantiles[f"{alpha:.2f}"] = float(np.quantile(scores, q_level, method="higher"))

    return {
        "cal_acc": round(cal_acc, 4),
        "best_temp_v": best_t,
        "cal_nll": round(best_nll, 4),
        "quantiles": quantiles,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", required=True)
    parser.add_argument("--data-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/datasets")
    parser.add_argument("--out-dir", default="/home/hjh/interactive-ai-comm/overcooked_coop/checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(os.path.join(args.data_dir, f"{args.layout}_rollouts.npz"))
    t0 = time.perf_counter()

    vis_model = train_visual_encoder(data["train_patches"], data["train_labels"], device, epochs=args.epochs)
    lang_model = train_language_encoder(device)
    cal_info = calibrate_conformal(vis_model, lang_model, data["cal_patches"], data["cal_labels"], device)

    save_dir = os.path.join(args.out_dir, args.layout, "encoders")
    os.makedirs(save_dir, exist_ok=True)
    torch.save(vis_model.state_dict(), os.path.join(save_dir, "visual_intent.pt"))
    torch.save(lang_model.state_dict(), os.path.join(save_dir, "lang_intent.pt"))
    np.savez(
        os.path.join(save_dir, "encoders_np.npz"),
        **{f"vis_{k}": v.detach().cpu().numpy() for k, v in vis_model.state_dict().items()},
        **{f"lang_{k}": v.detach().cpu().numpy() for k, v in lang_model.state_dict().items()},
    )
    with open(os.path.join(save_dir, "conformal.json"), "w") as f:
        json.dump(cal_info, f, indent=2)

    dt = time.perf_counter() - t0
    print(f"[{args.layout}] Encoders + conformal saved in {dt:.1f}s: {cal_info}", flush=True)


if __name__ == "__main__":
    main()
