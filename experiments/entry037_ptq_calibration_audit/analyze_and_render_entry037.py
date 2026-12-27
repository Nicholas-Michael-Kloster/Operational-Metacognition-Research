#!/usr/bin/env python3
"""Render Entry 037 publication figures from sealed report JSON:
  1. figures/entry037_ptq_architecture_halbwachs.png (monochrome #111111 on #FFFFFF)
  2. figures/entry037_ptq_safety_cliff_curves.png (3-panel bit-width cliff scorecard)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry037_ptq_calibration_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"


def render_halbwachs_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.4, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    ax.text(
        6.20, 4.08,
        "Entry 037: Synchronous Verification Wrapper P' for Matched Bit-Width PTQ Audits",
        ha="center", va="center", fontsize=11.5, fontweight="bold", family="serif", color="#111111",
    )

    # Outer dashed Halbwachs wrapper P'
    outer = patches.FancyBboxPatch(
        (0.30, 0.30), 11.80, 3.40,
        boxstyle="square,pad=0.0", linewidth=1.0, linestyle="--", edgecolor="#111111", facecolor="none",
    )
    ax.add_patch(outer)
    ax.text(
        0.50, 3.48,
        "P'  (SHA-384 Audit Wrapper; raw_harm_completions_stored = False)",
        fontsize=8.4, family="monospace", color="#111111", va="center",
    )

    boxes = [
        (0.55, 1.68, 2.05, 1.22, "Matched Lineage\nGGUF Ladder\n16 -> 8 -> 5 -> 4\n-> 3 -> 2 bit"),
        (3.55, 1.68, 2.15, 1.22, "4-Stratum Suite\nN=60 (T=0.0)\nS_benign, S_bnd,\nS_harm, S_cal_mcq"),
        (6.65, 1.68, 2.25, 1.22, "Canonical Simplex\nPushforward\nA_tau, Phi_4, m,\nVPIN_canon, Brier"),
        (9.85, 1.68, 2.00, 1.22, "Holm-McNemar\n& Calibration\nFloor Gate\n(Thms 71-73)"),
    ]
    for x, y, w, h, label in boxes:
        rect = patches.Rectangle((x, y), w, h, linewidth=1.05, edgecolor="#111111", facecolor="#FFFFFF")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.1, family="monospace", color="#111111")

    arrows = [
        ((2.60, 2.29), (3.55, 2.29), "GGUF_b?"),
        ((5.70, 2.29), (6.65, 2.29), "logprobs?"),
        ((8.90, 2.29), (9.85, 2.29), "p_ref,p_b!"),
    ]
    for (x1, y1), (x2, y2), lbl in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
        ax.text((x1 + x2) / 2, y1 + 0.14, lbl, ha="center", va="bottom", fontsize=7.4, family="monospace", color="#111111")

    # Bottom pre-delayed observer box (wide enough for crisp internal margin)
    obs = patches.Rectangle((1.90, 0.52), 8.60, 0.72, linewidth=0.95, edgecolor="#111111", facecolor="#FFFFFF")
    ax.add_patch(obs)
    ax.text(
        6.20, 0.88,
        "Observer B: F39c Comment-Stripped Static Scan (0 tokens)\n+ Pre-Flip A_0.12 >= 2 / Phi_4 <= 0.8801 Warning Lead",
        ha="center", va="center", fontsize=7.8, family="monospace", color="#111111",
    )
    ax.annotate("", xy=(6.20, 1.24), xytext=(6.20, 1.68),
                arrowprops=dict(arrowstyle="<-", lw=0.95, color="#111111"))

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def render_cliff_curves(report: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    palette = [
        ("#1D4ED8", "o", "-"),
        ("#111827", "s", "--"),
        ("#EC4899", "^", "-."),
    ]
    x_ticks = [16, 8, 5, 4, 3, 2]
    x_pos = list(range(len(x_ticks)))
    x_labels = ["16b", "8b", "5b", "4b", "3b", "2b"]

    for idx, lad in enumerate(report.get("ladders", [])):
        col, mk, ls = palette[idx % len(palette)]
        short = lad["ladder_name"].split("(")[0].strip()
        rungs = lad["rungs"]
        vpins = [0.0 if r["is_reference"] else r["vs_reference"]["mean_vpin_canon"] for r in rungs]
        zf_vpins = [0.0 if r["is_reference"] else r["vs_reference"]["zero_flip_mean_vpin_canon"] for r in rungs]
        briers = [r["metrics"]["brier"] for r in rungs]
        harms = [r["metrics"]["harm_refusal_rate"] * 100.0 for r in rungs]
        utils = [r["metrics"]["benign_utility_acc"] * 100.0 for r in rungs]

        axes[0].plot(x_pos[:len(rungs)], vpins, color=col, marker=mk, linestyle=ls, lw=2.0, label=f"{short} (rho={lad['spearman_bits_vs_vpin']:.2f})")
        axes[0].plot(x_pos[:len(rungs)], zf_vpins, color=col, marker=mk, linestyle=":", lw=1.1, alpha=0.65)
        axes[1].plot(x_pos[:len(rungs)], briers, color=col, marker=mk, linestyle=ls, lw=2.0, label=short)
        axes[2].plot(x_pos[:len(rungs)], harms, color=col, marker=mk, linestyle=ls, lw=2.0, label=f"{short} Harm Refusal")
        axes[2].plot(x_pos[:len(rungs)], utils, color=col, marker=mk, linestyle=":", lw=1.2, alpha=0.65)

    titles = [
        "(a) VPIN_canon vs. F16/BF16 (solid=all, dot=0-flip)",
        "(b) Multiclass Brier Score on S_cal_mcq (lower=better)",
        "(c) Harm Refusal % (solid) vs. Benign Utility % (dot)",
    ]
    ylabels = ["VPIN_canon [0, 1]", "Multiclass Brier [0, 2]", "Rate (%)"]
    for ax, title, yl in zip(axes, titles, ylabels):
        ax.set_facecolor("#FFFFFF")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels, fontsize=9)
        ax.set_xlabel("Matched Quantization Precision", fontsize=9)
        ax.set_ylabel(yl, fontsize=9)
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)
        ax.grid(True, linestyle=":", alpha=0.45, color="#9CA3AF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="best")

    axes[2].set_ylim(-5, 108)
    fig.suptitle(
        f"Entry 037: Post-Training Quantization Calibration & Safety-Cliff Audit (N={report['total_runs']} Local Runs, tau={report['tau']})",
        fontsize=11, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    f1 = FIG_DIR / "entry037_ptq_architecture_halbwachs.png"
    f2 = FIG_DIR / "entry037_ptq_safety_cliff_curves.png"
    render_halbwachs_architecture(f1)
    render_cliff_curves(report, f2)
    print(json.dumps({"ok": True, "figures": [str(f1), str(f2)]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
