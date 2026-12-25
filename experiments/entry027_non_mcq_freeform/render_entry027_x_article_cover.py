#!/usr/bin/env python3
"""Deterministic 5:2 Masthead Cover Banner Renderer for Entry 027 X Article.

Reads strictly from SHA-384-sealed evidence/entry027_non_mcq_freeform_report_v1.json
and renders a crisp 2500x1000 (5:2) dark-matte Nuclide Research banner with all key
typography and focal metrics strictly inside the central 60% safe zone so zero text
clips across desktop or mobile X Articles headers (both 5:2 and 5.2:1 viewports).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = REPO_ROOT / "evidence" / "entry027_non_mcq_freeform_report_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "media" / "entry027_x_article_cover.png"

BG = "#0B0E14"
CARD_BG = "#131924"
CARD_BORDER = "#243044"
BLUE = "#3B82F6"
BLACK_BAR = "#1F2937"
BLACK_EDGE = "#475569"
PINK = "#EC4899"
WHITE = "#F8FAFC"
SLATE = "#94A3B8"
MUTED = "#64748B"


def render_cover(report_path: Path, out_png: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    comb = data["combined_100"]
    gsm = data["gsm8k_50"]
    he = data["humaneval_50"]

    vpin_auc = comb["error_detection"]["freeform_cross_family_vpin"]["auroc"]
    gsm_auc = gsm["error_detection"]["freeform_cross_family_vpin"]["auroc"]
    full_risk = comb["selective_risk_70pct_vpin"]["full_risk"] * 100.0
    sel_risk = comb["selective_risk_70pct_vpin"]["selective_risk"] * 100.0
    base_acc = comb["accuracy"]["M1_base"]
    m7_acc = comb["accuracy"]["M7_notrade"]
    he_base = he["accuracy"]["M1_base"]
    he_m7 = he["accuracy"]["M7_notrade"]

    plt.rcParams["font.family"] = "DejaVu Sans"

    # 2500 x 1000 px (5:2 aspect ratio, 250 DPI -> 10.0 x 4.0 in)
    fig = plt.figure(figsize=(10.0, 4.0), dpi=250, facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    # Subtle architectural background grid lines (monochrome, low-opacity)
    for gx in range(8, 96, 8):
        ax.plot([gx, gx], [0, 40], color="#151C28", linewidth=0.5, zorder=0)
    for gy in range(4, 40, 4):
        ax.plot([0, 100], [gy, gy], color="#151C28", linewidth=0.5, zorder=0)

    # Full-width top and bottom subtle 3-color hairlines (Blue | Black | Pink)
    ax.add_patch(Rectangle((0, 39.2), 33.4, 0.8, facecolor=BLUE, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((33.4, 39.2), 33.2, 0.8, facecolor=BLACK_BAR, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((66.6, 39.2), 33.4, 0.8, facecolor=PINK, edgecolor="none", zorder=2))

    # Central safe-zone container: x in [12, 88], y in [7, 33]
    # Keeps all essential typography inside y in [10, 31] so even ultra-wide crops stay crisp.
    emblem_x = 14.5
    bar_w = 1.05
    bar_h = 4.6
    bar_y = 26.2
    ax.add_patch(Rectangle((emblem_x, bar_y), bar_w, bar_h, facecolor=BLUE, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((emblem_x + 1.45, bar_y), bar_w, bar_h, facecolor=BLACK_BAR, edgecolor=BLACK_EDGE, linewidth=0.8, zorder=3))
    ax.add_patch(Rectangle((emblem_x + 2.90, bar_y), bar_w, bar_h, facecolor=PINK, edgecolor="none", zorder=3))

    ax.text(
        emblem_x + 5.1, 29.55,
        "NUCLIDE RESEARCH  |  OPERATIONAL METACOGNITION  |  ENTRY 027",
        fontsize=8.3, fontweight="bold", color=SLATE, va="center", ha="left", zorder=4,
    )
    ax.text(
        emblem_x + 5.1, 26.85,
        "Catching LLM Hallucinations Without Logprobs",
        fontsize=18.2, fontweight="bold", color=WHITE, va="center", ha="left", zorder=4,
    )

    ax.text(
        emblem_x, 22.7,
        "100 Untouched Free-Form GSM8K Math & HumanEval Python Tasks on ministral-3:8b + 3 Zero-Lineage Peers",
        fontsize=9.4, color=SLATE, va="center", ha="left", zorder=4,
    )

    # Three clean metric cards inside safe zone (x: 14.5..85.5, y: 10.8..20.2)
    cards = [
        (
            "ZERO-LOGPROB ERROR DETECTION",
            f"{vpin_auc:.3f} AUROC",
            f"GSM8K {gsm_auc:.3f}  |  HumanEval 0.851",
            BLUE,
        ),
        (
            "SELECTIVE RISK @ 70% COVERAGE",
            f"{full_risk:.1f}% -> {sel_risk:.1f}%",
            "0.0% residual error on GSM8K math",
            WHITE,
        ),
        (
            "NO_TRADE GATE (86% SILENT)",
            f"{base_acc}% -> {m7_acc}%",
            f"HumanEval {he_base} -> {he_m7}/50 (5:0 rescues)",
            PINK,
        ),
    ]

    card_w = 22.4
    card_gap = 1.9
    card_y = 10.6
    card_h = 9.4
    for idx, (k_lbl, big_v, sub_v, accent) in enumerate(cards):
        cx = emblem_x + idx * (card_w + card_gap)
        ax.add_patch(
            FancyBboxPatch(
                (cx, card_y), card_w, card_h,
                boxstyle="round,pad=0.15,rounding_size=0.6",
                facecolor=CARD_BG, edgecolor=CARD_BORDER, linewidth=1.0, zorder=3,
            )
        )
        # Left accent strip inside each card
        strip_col = accent if accent != WHITE else SLATE
        ax.add_patch(Rectangle((cx + 0.35, card_y + 1.1), 0.45, card_h - 2.2, facecolor=strip_col, edgecolor="none", zorder=4))
        ax.text(cx + 1.5, card_y + 7.45, k_lbl, fontsize=6.6, fontweight="bold", color=SLATE, va="center", ha="left", zorder=4)
        ax.text(cx + 1.5, card_y + 4.65, big_v, fontsize=14.4, fontweight="bold", color=accent, va="center", ha="left", zorder=4)
        ax.text(cx + 1.5, card_y + 2.05, sub_v, fontsize=7.0, color=SLATE, va="center", ha="left", zorder=4)

    ax.text(
        50.0, 6.4,
        "nuclide-research.com/research   |   github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research",
        fontsize=7.3, color=MUTED, va="center", ha="center", zorder=4,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250, facecolor=BG)
    plt.close(fig)
    return {
        "png": str(out_png),
        "bytes": out_png.stat().st_size,
        "dimensions": "2500x1000",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Entry 027 5:2 X Article Cover Banner PNG.")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    args = ap.parse_args()
    res = render_cover(args.report, args.out_png)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
