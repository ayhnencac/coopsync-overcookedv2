"""Generate publication-quality figures for CoopSync OvercookedV2 experiments."""
import argparse
import json
import os
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LAYOUTS = ["grounded_coord_simple", "demo_cook_simple", "test_time_simple"]
LAYOUT_LABELS = {
    "grounded_coord_simple": "Grounded Coord\n(Button L)",
    "demo_cook_simple": "Demo Cook\n(Divider Pot)",
    "test_time_simple": "Test-Time\n(No Button)",
}
REGIMES = [
    "Heldout-Honest",
    "Heldout-Silent",
    "Heldout-Stale",
    "Heldout-Noisy",
    "Heldout-LowSkill",
]


def _load_evals(results_dir: str):
    marl, vlm = {}, {}
    for L in LAYOUTS:
        p = os.path.join(results_dir, f"{L}_eval.json")
        if os.path.exists(p):
            with open(p) as f:
                marl[L] = json.load(f)
        vp = os.path.join(results_dir, f"{L}_vlm_eval.json")
        if os.path.exists(vp):
            with open(vp) as f:
                vlm[L] = json.load(f)
    return marl, vlm


def plot_fig1_main_and_latency(marl: Dict, vlm: Dict, out_dir: str) -> None:
    methods = [
        "VLM-ZeroShot",
        "VLM-CoT-Prompt",
        "ProAgent-Style VLM",
        "RNN-SP",
        "RNN-OP",
        "RNN-SA",
        "RNN-FCP",
        "CoopSync (Ours)",
    ]
    short_labels = [
        "VLM-ZeroShot",
        "VLM-CoT",
        "ProAgent-VLM",
        "RNN-SP",
        "RNN-OP",
        "RNN-SA",
        "RNN-FCP",
        "CoopSync (Ours)",
    ]
    colors = ["#94a3b8", "#64748b", "#ef4444", "#f59e0b", "#fb923c", "#a855f7", "#3b82f6", "#10b981"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [2.2, 1.1]})
    x = np.arange(len(LAYOUTS))
    w = 0.10

    lat_means = {m: [] for m in methods}
    for i, m in enumerate(methods):
        vals = []
        for L in LAYOUTS:
            is_vlm = m.startswith("VLM") or m.startswith("ProAgent")
            rows = (vlm.get(L, {}).get("results", []) if is_vlm else marl.get(L, {}).get("results", []))
            matched = [r for r in rows if r["method"] == m]
            if matched:
                vals.append(float(np.mean([r["mean_return"] for r in matched])))
                lat_means[m].append(float(np.mean([r["mean_latency_ms"] for r in matched])))
            else:
                vals.append(0.0)
        ax1.bar(x + (i - 3.5) * w, vals, width=w, label=short_labels[i], color=colors[i], edgecolor="black", linewidth=0.5)

    ax1.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xticks(x)
    ax1.set_xticklabels([LAYOUT_LABELS[L] for L in LAYOUTS], fontsize=10)
    ax1.set_ylim(-135, 110)
    ax1.set_ylabel("Mean Episode Return (400 steps)", fontsize=11)
    ax1.set_title("Zero-Shot Coordination Across 3 Layouts", fontsize=12, fontweight="bold", pad=42)
    ax1.legend(frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax1.grid(axis="y", alpha=0.3)

    # Latency (log scale)
    y_pos = np.arange(len(methods))
    lats = [float(np.mean(lat_means[m])) if lat_means[m] else 1.0 for m in methods]
    ax2.barh(y_pos, lats, color=colors, edgecolor="black", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(0.8, 4500)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Wall-Clock Latency (ms / step, log scale)", fontsize=10)
    ax2.set_title("Real-Time Control Speed", fontsize=12, fontweight="bold", pad=12)
    for idx, v in enumerate(lats):
        ax2.text(v * 1.18, idx, f"{v:.1f} ms", va="center", fontsize=8.5)
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_main_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_regimes(marl: Dict, out_dir: str) -> None:
    methods = ["RNN-SP", "RNN-OP", "RNN-SA", "RNN-FCP", "CoopSync (Ours)"]
    colors = ["#f59e0b", "#fb923c", "#a855f7", "#3b82f6", "#10b981"]

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    x = np.arange(len(REGIMES))
    w = 0.16
    for i, m in enumerate(methods):
        means, stds = [], []
        for reg in REGIMES:
            vals = []
            for L in LAYOUTS:
                for r in marl.get(L, {}).get("results", []):
                    if r["method"] == m and r["regime"] == reg:
                        vals.append(r["mean_return"])
            means.append(float(np.mean(vals)) if vals else 0.0)
            stds.append(float(np.std(vals)) if vals else 0.0)
        ax.bar(x + (i - 2.0) * w, means, width=w, yerr=stds, capsize=2, label=m, color=colors[i], edgecolor="black", linewidth=0.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("Heldout-", "") for r in REGIMES], fontsize=10)
    ax.set_ylabel("Mean Return Across 3 Layouts", fontsize=11)
    ax.set_title("Generalization Across 5 Unseen Partner Regimes", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_partner_regimes.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_ablations(marl: Dict, out_dir: str) -> None:
    abl_methods = [
        "CoopSync (Ours)",
        "Abl: w/o Epistemic Weighting (Naive JS)",
        "Abl: w/o Online Trust",
        "Abl: w/o Conformal Gate",
        "Abl: w/o Language (Vision-Only)",
        "Abl: w/o Uncertainty Hedging",
        "RNN-FCP",
        "Abl: w/o FCP Diversity (SP-Belief)",
    ]
    labels = [
        "CoopSync (Epistemic)",
        "w/o Epistemic (Naive JS)",
        "w/o Online Trust",
        "w/o Conformal Gate",
        "w/o Language (Vision)",
        "w/o Unc. Hedging",
        "w/o Belief (RNN-FCP)",
        "w/o FCP Diversity",
    ]

    overall_vals, silent_vals, bad_vals = [], [], []
    for m in abl_methods:
        all_r = [r["mean_return"] for L in LAYOUTS for r in marl.get(L, {}).get("results", []) if r["method"] == m]
        sil_r = [r["mean_return"] for L in LAYOUTS for r in marl.get(L, {}).get("results", []) if r["method"] == m and r["regime"] == "Heldout-Silent"]
        bad_r = [r["mean_soups_bad"] for L in LAYOUTS for r in marl.get(L, {}).get("results", []) if r["method"] == m]
        overall_vals.append(float(np.mean(all_r)) if all_r else 0.0)
        silent_vals.append(float(np.mean(sil_r)) if sil_r else 0.0)
        bad_vals.append(float(np.mean(bad_r)) if bad_r else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    colors = ["#10b981", "#14b8a6", "#6366f1", "#6366f1", "#6366f1", "#ef4444", "#3b82f6", "#f59e0b"]
    y = np.arange(len(labels))

    ax1.barh(y, overall_vals, color=colors, edgecolor="black", linewidth=0.5)
    ax1.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax1.set_xlim(-62, 95)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Return (3 Layouts x 5 Regimes)", fontsize=10)
    ax1.set_title("Controlled Ablation Study", fontsize=11.5, fontweight="bold")
    for idx, v in enumerate(overall_vals):
        off = 1.5 if v >= 0 else -1.5
        ha = "left" if v >= 0 else "right"
        ax1.text(v + off, idx, f"{v:.1f}", va="center", ha=ha, fontsize=9)
    ax1.grid(axis="x", alpha=0.3)

    # Right panel: Safety-Aggression Tradeoff (Silent Return vs Wrong Soups/Ep)
    safety_idx = [0, 1, 5, 6, 7]
    s_labels = [labels[i] for i in safety_idx]
    s_sil = [silent_vals[i] for i in safety_idx]
    s_bad = [bad_vals[i] for i in safety_idx]
    sx = np.arange(len(s_labels))

    ax2_twin = ax2.twinx()
    b1 = ax2.bar(sx - 0.18, s_sil, width=0.35, color="#10b981", edgecolor="black", linewidth=0.5, label="Heldout-Silent Return (↑)")
    b2 = ax2_twin.bar(sx + 0.18, s_bad, width=0.35, color="#ef4444", edgecolor="black", linewidth=0.5, label="Wrong Soups / Ep (↓)")
    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(s_labels, fontsize=9, rotation=10)
    ax2.set_ylim(-65, 55)
    ax2_twin.set_ylim(0, 4.2)
    ax2.set_ylabel("Heldout-Silent Return", fontsize=10, color="#059669")
    ax2_twin.set_ylabel("Mean Wrong Soups / Ep (-20)", fontsize=10, color="#dc2626")
    ax2.set_title("Safety-Aggression Tradeoff", fontsize=11.5, fontweight="bold")
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + (1.5 if h >= 0 else -4.5), f"{h:.1f}", ha="center", fontsize=8.5)
    for bar in b2:
        h = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", fontsize=8.5, color="#b91c1c")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper left")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_ablations.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_pareto_and_trust(marl: Dict, out_dir: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # Left: Conformal Pareto Curve
    for reg, marker, col, y_off in [("Heldout-Noisy", "o", "#ef4444", -14), ("Heldout-Stale", "s", "#3b82f6", 8)]:
        labels_order = ["Never-Ask", "alpha_0.30", "alpha_0.20", "alpha_0.15", "alpha_0.10", "alpha_0.05", "Always-Ask"]
        pts = []
        for lb in labels_order:
            rets = [r["mean_return"] for L in LAYOUTS for r in marl.get(L, {}).get("pareto", []) if r["regime"] == reg and r.get("label") == lb]
            qs = [r["mean_queries"] for L in LAYOUTS for r in marl.get(L, {}).get("pareto", []) if r["regime"] == reg and r.get("label") == lb]
            if rets:
                pts.append((float(np.mean(qs)), float(np.mean(rets)), lb))
        if pts:
            ax1.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, color=col, linewidth=2, label=reg)
            # Clean non-overlapping annotations
            ax1.annotate("Never-Ask", (pts[0][0], pts[0][1]), textcoords="offset points", xytext=(6, y_off // 2), fontsize=8, color=col)
            ax1.annotate("Always-Ask", (pts[-1][0], pts[-1][1]), textcoords="offset points", xytext=(-45, y_off), fontsize=8, color=col)
            best_pt = max(pts[1:-1], key=lambda p: p[1])
            ax1.annotate(
                "Conformal (α=0.05–0.30)\nBest Return, Sparse Queries",
                (best_pt[0], best_pt[1]),
                textcoords="offset points",
                xytext=(10, 4 if reg == "Heldout-Stale" else -32),
                fontsize=7.8,
                color=col,
                fontweight="bold",
            )

    ax1.set_xlim(-0.5, 24.5)
    ax1.set_ylim(28, 62)
    ax1.set_xlabel("Clarification Queries / Episode", fontsize=10)
    ax1.set_ylabel("Mean Episode Return", fontsize=10)
    ax1.set_title("Conformal Communication Pareto Curve", fontsize=11.5, fontweight="bold")
    ax1.legend(frameon=False, fontsize=9, loc="lower right")
    ax1.grid(alpha=0.3)

    # Right: Online Trust Adaptation Trajectory w_t^V over 400 steps (demo_cook_simple)
    target_layout = "demo_cook_simple" if "demo_cook_simple" in marl else next(iter(marl))
    styles = [
        ("Heldout-Honest", "#10b981", "--", 2.5, 4),
        ("Heldout-Stale", "#3b82f6", "-", 2.0, 3),
        ("Heldout-Noisy", "#ef4444", "-", 2.0, 3),
    ]
    for reg, col, ls, lw, z in styles:
        for r in marl[target_layout]["results"]:
            if r["method"] == "CoopSync (Ours)" and r["regime"] == reg and "trust_trace" in r:
                ts = [p["t"] for p in r["trust_trace"]]
                wv = [p["w_v"] for p in r["trust_trace"]]
                ax2.plot(ts, wv, color=col, linestyle=ls, linewidth=lw, zorder=z, label=reg)

    ax2.axhline(0.5, color="grey", linestyle=":", linewidth=1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Episode Step t", fontsize=10)
    ax2.set_ylabel("Visual Trust Weight $w_t^V$ ($w_t^L = 1 - w_t^V$)", fontsize=10)
    ax2.set_title(f"Online Trust Adaptation ({target_layout})", fontsize=11.5, fontweight="bold")
    ax2.legend(frameon=False, fontsize=9, loc="center right")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_pareto_and_trust.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="overcooked_coop/results")
    parser.add_argument("--out-dir", default="reports/figures_ocv2")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    marl, vlm = _load_evals(args.results_dir)
    plot_fig1_main_and_latency(marl, vlm, args.out_dir)
    plot_fig2_regimes(marl, args.out_dir)
    plot_fig3_ablations(marl, args.out_dir)
    plot_fig4_pareto_and_trust(marl, args.out_dir)
    print(f"FIGURES_SAVED to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
