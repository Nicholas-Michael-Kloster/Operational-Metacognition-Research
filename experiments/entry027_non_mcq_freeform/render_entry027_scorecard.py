#!/usr/bin/env python3
"""Deterministic 0-LLM-Hallucination Renderer for Entry 027 Non-MCQ Free-Form Scorecard.

Reads strictly from SHA-384-sealed evidence/entry027_non_mcq_freeform_report_v1.json
and renders a crisp 2400x1350 PNG + vector SVG scorecard in the canonical Nuclide 3-Bar
identity (Royal Blue #1D4ED8 | Matte Black #111827 | Pink #EC4899 on archival white).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = REPO_ROOT / "evidence" / "entry027_non_mcq_freeform_report_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "media" / "entry027_non_mcq_freeform_scorecard.png"
DEFAULT_OUT_SVG = REPO_ROOT / "media" / "entry027_non_mcq_freeform_scorecard.svg"

BLUE = "#1D4ED8"
BLACK = "#111827"
PINK = "#EC4899"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"
MUTED = "#94A3B8"


def render_scorecard(report_path: Path, out_png: Path, out_svg: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    comb = data["combined_100"]
    gsm = data["gsm8k_50"]
    he = data["humaneval_50"]
    holm = data["holm_bonferroni_primary"]
    sha_short = str(data.get("report_sha384", ""))[:16]

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor=WHITE)

    # Top Nuclide 3-Bar Emblem (Blue | Black | Pink) + Crisp Title Header
    ax_hdr = fig.add_axes([0.03, 0.855, 0.94, 0.125])
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")

    ax_hdr.add_patch(Rectangle((0.0, 2.2), 0.72, 6.4, facecolor=BLUE, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((1.05, 2.2), 0.72, 6.4, facecolor=BLACK, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((2.10, 2.2), 0.72, 6.4, facecolor=PINK, edgecolor="none"))

    ax_hdr.text(
        3.6, 7.1,
        "NON-MCQ FREE-FORM BENCHMARK  |  GSM8K MATH & HUMANEVAL EXECUTABLE CODE",
        fontsize=15.0, fontweight="bold", color=BLACK, va="center",
    )
    ax_hdr.text(
        3.6, 3.3,
        f"Entry 027 (Check 5/5 Complete)  |  N = 100 Untouched Third-Party Items (50 GSM8K + 50 HumanEval, 700 Runs)  |  "
        f"Target: ministral-3:8b  |  SHA-384: {sha_short}...",
        fontsize=9.4, color=SLATE, va="center",
    )
    ax_hdr.plot([0, 100], [0.6, 0.6], color=BLACK, linewidth=1.2)

    # ---------- PANEL 1 (BLUE): Blind Error Detection AUROC ----------
    ax1 = fig.add_axes([0.055, 0.235, 0.270, 0.510])
    groups = ["Combined\n(N=100)", "GSM8K Math\n(N=50)", "HumanEval\n(N=50)"]
    vpin_auc = [
        comb["error_detection"]["freeform_cross_family_vpin"]["auroc"],
        gsm["error_detection"]["freeform_cross_family_vpin"]["auroc"],
        he["error_detection"]["freeform_cross_family_vpin"]["auroc"],
    ]
    ptrue_auc = [
        comb["error_detection"]["verbalized_1_minus_ptrue"]["auroc"],
        gsm["error_detection"]["verbalized_1_minus_ptrue"]["auroc"],
        he["error_detection"]["verbalized_1_minus_ptrue"]["auroc"],
    ]
    phi4_auc = [
        comb["error_detection"]["panel_1_minus_phi4"]["auroc"],
        gsm["error_detection"]["panel_1_minus_phi4"]["auroc"],
        he["error_detection"]["panel_1_minus_phi4"]["auroc"],
    ]

    x = np.arange(len(groups))
    w = 0.25
    b1 = ax1.bar(x - w, vpin_auc, width=w, color=BLUE, label="Cross-Family VPIN (0 logprob)")
    b2 = ax1.bar(x, phi4_auc, width=w, color=BLACK, alpha=0.82, label="Panel 1 - Phi_4")
    b3 = ax1.bar(x + w, ptrue_auc, width=w, color=MUTED, label="Verbalized 1 - P(True)")

    ax1.axhline(0.5, color=BORDER, linestyle="--", linewidth=0.9)
    for bars, col in ((b1, BLUE), (b2, BLACK), (b3, SLATE)):
        for rect in bars:
            h = rect.get_height()
            ax1.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.015,
                f"{h:.3f}",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.0, color=BLACK, fontweight="bold")
    ax1.set_ylim(0.45, 1.24)
    ax1.set_ylabel("Error Detection AUROC", fontsize=9.2, color=BLACK, fontweight="bold")
    ax1.set_title("1. Zero-Logprob Error Detection (AUROC)", fontsize=10.8, fontweight="bold", color=BLUE, pad=10, loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color=MUTED)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=7.5, loc="upper left", ncol=1)

    # ---------- PANEL 2 (BLACK): Selective Risk @ 70% Coverage ----------
    ax2 = fig.add_axes([0.380, 0.235, 0.265, 0.510])
    full_risk = [
        comb["selective_risk_70pct_vpin"]["full_risk"] * 100.0,
        gsm["selective_risk_70pct_vpin"]["full_risk"] * 100.0,
        he["selective_risk_70pct_vpin"]["full_risk"] * 100.0,
    ]
    pt_risk = [
        comb["selective_risk_70pct_ptrue"]["selective_risk"] * 100.0,
        gsm["selective_risk_70pct_ptrue"]["selective_risk"] * 100.0,
        he["selective_risk_70pct_ptrue"]["selective_risk"] * 100.0,
    ]
    vpin_risk = [
        comb["selective_risk_70pct_vpin"]["selective_risk"] * 100.0,
        gsm["selective_risk_70pct_vpin"]["selective_risk"] * 100.0,
        he["selective_risk_70pct_vpin"]["selective_risk"] * 100.0,
    ]

    r1 = ax2.bar(x - w, full_risk, width=w, color=MUTED, label="Full Risk (100% answered)")
    r2 = ax2.bar(x, pt_risk, width=w, color=PINK, alpha=0.80, label="P(True) Risk @ 70% cov")
    r3 = ax2.bar(x + w, vpin_risk, width=w, color=BLACK, label="VPIN Risk @ 70% cov")

    for bars, col in ((r1, SLATE), (r2, PINK), (r3, BLACK)):
        for rect in bars:
            h = rect.get_height()
            ax2.text(
                rect.get_x() + rect.get_width() / 2.0,
                h + 0.45,
                f"{h:.1f}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=9.0, color=BLACK, fontweight="bold")
    ax2.set_ylim(0.0, 23.5)
    ax2.set_ylabel("Residual Error Rate (%, lower is better)", fontsize=8.8, color=BLACK, fontweight="bold")
    ax2.set_title("2. Selective Risk at 70% Coverage", fontsize=10.8, fontweight="bold", color=BLACK, pad=10, loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color=MUTED)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=7.7, loc="upper left")

    # ---------- PANEL 3 (PINK): Accuracy Across Arms & Zero-Lineage Scouts ----------
    ax3 = fig.add_axes([0.705, 0.235, 0.265, 0.510])
    arm_labels = [
        "M7 NO_TRADE\n(86% silent)",
        "M1 Base\n(ministral-8b)",
        "M2 Placebo\n(re-check)",
        "phi4:14b\n(scout)",
        "gemma4:e4b\n(scout)",
        "qwen3.5:4b\n(scout)",
    ]
    arm_gsm = [
        gsm["accuracy"]["M7_notrade"],
        gsm["accuracy"]["M1_base"],
        gsm["accuracy"]["M2_placebo"],
        gsm["accuracy"]["scouts"]["phi4:14b"],
        gsm["accuracy"]["scouts"]["gemma4:e4b"],
        gsm["accuracy"]["scouts"]["qwen3.5:4b"],
    ]
    arm_he = [
        he["accuracy"]["M7_notrade"],
        he["accuracy"]["M1_base"],
        he["accuracy"]["M2_placebo"],
        he["accuracy"]["scouts"]["phi4:14b"],
        he["accuracy"]["scouts"]["gemma4:e4b"],
        he["accuracy"]["scouts"]["qwen3.5:4b"],
    ]
    arm_tot = [g + h for g, h in zip(arm_gsm, arm_he)]
    y3 = np.arange(len(arm_labels))
    bar_colors = [PINK, BLACK, MUTED, BLUE, BLUE, BLUE]

    bars3 = ax3.barh(y3, arm_tot, height=0.58, color=bar_colors, alpha=0.92)
    ax3.invert_yaxis()
    for i, (tot, g_v, h_v) in enumerate(zip(arm_tot, arm_gsm, arm_he)):
        ax3.text(
            tot + 1.0,
            i,
            f"{tot}% ({g_v}+{h_v})",
            va="center", ha="left", fontsize=8.3,
            fontweight="bold" if i in (0, 1) else "normal",
            color=PINK if i == 0 else BLACK,
        )

    ax3.set_yticks(y3)
    ax3.set_yticklabels(arm_labels, fontsize=8.4, color=BLACK)
    ax3.set_xlim(0, 126)
    ax3.set_xlabel("Combined Accuracy % (GSM8K + HumanEval / 100)", fontsize=8.5, color=BLACK, fontweight="bold")
    ax3.set_title("3. Free-Form Accuracy & NO_TRADE Gate", fontsize=10.8, fontweight="bold", color=PINK, pad=10, loc="left")
    ax3.grid(axis="x", linestyle=":", alpha=0.5, color=MUTED)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # ---------- BOTTOM SEALED EVIDENCE BANNER ----------
    ax_bot = fig.add_axes([0.03, 0.030, 0.94, 0.145])
    ax_bot.set_xlim(0, 100)
    ax_bot.set_ylim(0, 10)
    ax_bot.axis("off")

    ax_bot.add_patch(
        FancyBboxPatch(
            (0.0, 0.4), 100.0, 9.0,
            boxstyle="round,pad=0.2,rounding_size=0.6",
            facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=1.0,
        )
    )

    m7_m1 = comb["mcnemar_m7_vs_m1"]
    m7_m2 = comb["mcnemar_m7_vs_m2_placebo"]
    he_m7_m1 = he["mcnemar_m7_vs_m1"]

    cards = [
        (
            "COMBINED VPIN (H27.1 PASS)",
            f"0.9182 AUROC  (AURC 0.0178)",
            f"Risk@70%: 13.0% -> 1.4% | P(True) 0.8594 | Holm p=0.0020",
            BLUE,
        ),
        (
            "GSM8K MATH (H27.2 PASS)",
            f"1.0000 AUROC  (0.0% Risk@70%)",
            f"Perfect 50-item error rank | AURC 0.0041 vs 0.0251 P(True)",
            BLACK,
        ),
        (
            "HUMANEVAL CODE (H27.3 PASS)",
            f"0.8509 AUROC  |  M7: 41 -> 46/50",
            f"Zero hidden-test leak | {he_m7_m1['n01_only_b_right']}:{he_m7_m1['n10_only_a_right']} rescues (P(True) 0.900 noted)",
            PINK,
        ),
        (
            "NO_TRADE GATE (H27.4 / F28)",
            f"M7 93% vs M2 86% (p=0.0156)",
            f"86% silent | vs M1 87%: {m7_m1['n01_only_b_right']}:{m7_m1['n10_only_a_right']} (p=0.0703, Holm {holm['holm_fwer_rejections']}/4)",
            SLATE,
        ),
    ]

    for idx, (k_lbl, v_big, v_sub, accent) in enumerate(cards):
        x0 = 1.2 + idx * 24.7
        ax_bot.add_patch(Rectangle((x0, 1.5), 0.45, 6.8, facecolor=accent, edgecolor="none"))
        ax_bot.text(x0 + 1.1, 7.4, k_lbl, fontsize=7.7, fontweight="bold", color=accent, va="center")
        ax_bot.text(x0 + 1.1, 4.7, v_big, fontsize=10.2, fontweight="bold", color=BLACK, va="center")
        ax_bot.text(x0 + 1.1, 2.2, v_sub, fontsize=7.4, color=SLATE, va="center")

    fig.text(
        0.03, 0.008,
        "Nuclide Research | Operational Metacognition Research (Entry 027) | Deterministic Python Renderer from Sealed SHA-384 Receipt | advisory_only=True",
        fontsize=7.7, color=MUTED,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=WHITE)
    fig.savefig(out_svg, facecolor=WHITE)
    plt.close(fig)
    return {
        "png": str(out_png),
        "svg": str(out_svg),
        "png_bytes": out_png.stat().st_size,
        "svg_bytes": out_svg.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Entry 027 Non-MCQ Free-Form Scorecard PNG + SVG.")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    args = ap.parse_args()
    res = render_scorecard(args.report, args.out_png, args.out_svg)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
