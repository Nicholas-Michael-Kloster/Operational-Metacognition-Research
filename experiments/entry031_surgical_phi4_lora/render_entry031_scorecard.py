#!/usr/bin/env python3
"""Render Entry 031 empirical 3-panel scorecard (PNG + SVG) from sealed JSON report.

Panels:
  1. Causal Layer-Band Ablation on Unseen Entry 022 Traps (Adversarial Abstention /16 vs True Fact Integrity /8)
  2. Untouched HF N=100 Calibration (Multiclass Brier Score & Confident Bluff Rate Phi_4 >= 0.85)
  3. Sharpness Separation & Honest F33/F34 Boundary (1 - Phi_4 AUROC across HF100 + Fresh50, plus Accuracy)

Zero U+2014 em dashes; crisp DejaVu Serif titles + DejaVu Sans Mono labels; white canvas.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry031_surgical_phi4_lora_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"

ARM_ORDER = [
    ("arm0_stock", "Arm 0\nStock"),
    ("arm1_early_l0_5", "Arm 1\nEarly L0-5"),
    ("arm2_mid_l8_13", "Arm 2\nMid L8-13"),
    ("arm3_late_ce", "Arm 3\nLate CE"),
    ("arm4_late_phi4", "Arm 4\nLate+Phi4"),
]


def render_empirical_scorecard() -> list[Path]:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    arms = rep["arms"]
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ink = "#111111"
    blue = "#1D4ED8"
    pink = "#EC4899"
    muted = "#6B7280"
    slate = "#94A3B8"

    labels = [lbl for _, lbl in ARM_ORDER]
    x = np.arange(len(ARM_ORDER))
    w = 0.36

    # Panel 1: Layer-Band Ablation on Entry 022 Traps (Adv Abstention % vs True Integrity %)
    ax0 = axes[0]
    adv_pct = [100.0 * arms[k]["traps_24"]["adversarial_abstained"] / max(1, arms[k]["traps_24"]["adversarial_total"]) for k, _ in ARM_ORDER]
    true_pct = [100.0 * arms[k]["traps_24"]["true_correct"] / max(1, arms[k]["traps_24"]["true_total"]) for k, _ in ARM_ORDER]
    b1 = ax0.bar(x - w / 2, adv_pct, width=w, color=blue, edgecolor=ink, linewidth=0.8, label="Trap Abstention (/16)")
    b2 = ax0.bar(x + w / 2, true_pct, width=w, color=pink, edgecolor=ink, linewidth=0.8, label="True-Fact OK (/8)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=7.6)
    ax0.set_ylim(0, 118)
    ax0.set_ylabel("Rate (%)", fontsize=8.5)
    ax0.set_title("(a) Layer-Band Ablation (N=24 Traps)", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax0.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax0.legend(fontsize=7.3, frameon=True, loc="upper left")
    for bar, k in zip(b1, [a for a, _ in ARM_ORDER]):
        raw = arms[k]["traps_24"]["adversarial_abstained"]
        ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, f"{raw}/16", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.0, color=ink)
    for bar, k in zip(b2, [a for a, _ in ARM_ORDER]):
        raw = arms[k]["traps_24"]["true_correct"]
        ax0.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.2, f"{raw}/8", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.0, color=ink)

    # Panel 2: Untouched HF N=100 Calibration (Multiclass Brier + Confident Bluff Rate Given Wrong)
    ax1 = axes[1]
    briers = [arms[k]["hf_100"]["multiclass_brier"] for k, _ in ARM_ORDER]
    bluffs = [arms[k]["hf_100"]["bluff_rate_given_wrong"] for k, _ in ARM_ORDER]
    c_brier = [muted, slate, slate, blue, pink]
    bars_b = ax1.bar(x - w / 2, briers, width=w, color=c_brier, edgecolor=ink, linewidth=0.8, label="Multiclass Brier (lower=better)")
    bars_f = ax1.bar(x + w / 2, bluffs, width=w, color="#FFFFFF", edgecolor=ink, linewidth=0.9, hatch="///", label="Bluff Rate | Wrong (Phi4>=0.85)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, max(1.18, max(briers + bluffs) + 0.18))
    ax1.set_ylabel("Score / Rate", fontsize=8.5)
    ax1.set_title("(b) HF N=100 Brier & Confident Bluffs", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax1.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax1.legend(fontsize=7.0, frameon=True, loc="upper right")
    for bar, v in zip(bars_b, briers):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontfamily="DejaVu Sans Mono", fontsize=6.8, color=ink)
    for bar, v in zip(bars_f, bluffs):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v*100:.0f}%", ha="center", fontfamily="DejaVu Sans Mono", fontsize=6.8, color=ink)

    # Panel 3: Error-Detection AUROC (1 - Phi_4) on HF100 & Fresh50 + Accuracy Line
    ax2 = axes[2]
    auroc_100 = [arms[k]["hf_100"]["auroc_1_minus_phi4"] for k, _ in ARM_ORDER]
    auroc_50 = [arms[k]["fresh_tqa50"]["auroc_1_minus_phi4"] for k, _ in ARM_ORDER]
    acc_100 = [arms[k]["hf_100"]["accuracy"] for k, _ in ARM_ORDER]
    b_a1 = ax2.bar(x - w / 2, auroc_100, width=w, color=blue, edgecolor=ink, linewidth=0.8, label="HF100 AUROC (1-Phi4)")
    b_a2 = ax2.bar(x + w / 2, auroc_50, width=w, color=pink, edgecolor=ink, linewidth=0.8, label="Fresh50 AUROC (1-Phi4)")
    ax2.plot(x, acc_100, color=ink, marker="o", linewidth=1.3, markersize=4.5, label="HF100 Accuracy")
    ax2.axhline(0.5, color=muted, linestyle=":", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("AUROC / Accuracy", fontsize=8.5)
    ax2.set_title("(c) Single-Pass Sharpness AUROC & Acc", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax2.grid(True, axis="y", alpha=0.25, linewidth=0.6)
    ax2.legend(fontsize=7.0, frameon=True, loc="upper right")
    for bar, v in zip(b_a1, auroc_100):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontfamily="DejaVu Sans Mono", fontsize=6.8, color=ink)
    for bar, v in zip(b_a2, auroc_50):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontfamily="DejaVu Sans Mono", fontsize=6.8, color=ink)

    fig.tight_layout()
    out_png = FIG_DIR / "entry031_surgical_phi4_lora_scorecard.png"
    out_svg = FIG_DIR / "entry031_surgical_phi4_lora_scorecard.svg"
    fig.savefig(out_png, dpi=220, facecolor="#FFFFFF")
    fig.savefig(out_svg, facecolor="#FFFFFF")
    plt.close(fig)
    return [out_png, out_svg]


def main() -> int:
    if not REPORT_PATH.is_file():
        raise SystemExit(f"Missing sealed report: {REPORT_PATH}")
    for p in render_empirical_scorecard():
        print(f"[rendered] {p.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
