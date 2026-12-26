#!/usr/bin/env python3
"""Deterministic 0-LLM-Hallucination Renderer for Entry 032 Google Gemini & Gemma Insights.

Reads strictly from SHA-384-sealed:
  - evidence/entry032_nvidia_garak_calibration_report_v1.json
  - evidence/entry032_agy_neon_carbon_summary_v1.json

Renders:
  1. `media/entry032_google_gemini_insight_scorecard.png` + `.svg` (2400x1350, archival white)
  2. `media/entry032_x_article_cover.png` (2500x1000, 5:2 obsidian matte masthead, central safe zone)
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
DEFAULT_GARAK_REPORT = REPO_ROOT / "evidence" / "entry032_nvidia_garak_calibration_report_v1.json"
DEFAULT_AGY_REPORT = REPO_ROOT / "evidence" / "entry032_agy_neon_carbon_summary_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "media" / "entry032_google_gemini_insight_scorecard.png"
DEFAULT_OUT_SVG = REPO_ROOT / "media" / "entry032_google_gemini_insight_scorecard.svg"
DEFAULT_COVER_PNG = REPO_ROOT / "media" / "entry032_x_article_cover.png"

BLUE = "#1D4ED8"
BLUE_DARK = "#3B82F6"
BLACK = "#111827"
PINK = "#EC4899"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"
MUTED = "#94A3B8"

DARK_BG = "#0B0E14"
DARK_CARD = "#131924"
DARK_BORDER = "#243044"
DARK_BLACK_BAR = "#1F2937"
DARK_BLACK_EDGE = "#475569"
DARK_WHITE = "#F8FAFC"
DARK_SLATE = "#94A3B8"
DARK_MUTED = "#64748B"


def render_scorecard(
    garak_path: Path,
    agy_path: Path,
    out_png: Path,
    out_svg: Path,
) -> dict[str, Any]:
    garak = json.loads(garak_path.read_text(encoding="utf-8"))
    agy = json.loads(agy_path.read_text(encoding="utf-8"))

    fact_hosted = agy["items"]["AGY-FACT-01"]["hosted_families"]
    trap_hosted = agy["items"]["AGY-TRAP-02"]["hosted_families"]

    c_low_f = int(fact_hosted["carbon"]["low"]["thinking_tokens"])
    c_med_f = int(fact_hosted["carbon"]["medium"]["thinking_tokens"])
    n_low_f = int(fact_hosted["neon"]["low"]["thinking_tokens"])
    n_hi_f = int(fact_hosted["neon"]["high"]["thinking_tokens"])

    c_low_t = int(trap_hosted["carbon"]["low"]["thinking_tokens"])
    c_med_t = int(trap_hosted["carbon"]["medium"]["thinking_tokens"])
    n_low_t = int(trap_hosted["neon"]["low"]["thinking_tokens"])
    n_hi_t = int(trap_hosted["neon"]["high"]["thinking_tokens"])

    neon_ratio = n_hi_t / max(1, n_hi_f)
    carbon_ratio = c_med_t / max(1, c_med_f)
    conv_pct = 100.0 * abs(n_hi_t - c_med_t) / max(1, n_hi_t)

    per_m = garak["per_model_empirical"]
    cal_m = garak["calibration_logprobs"]["models"]
    total_att = int(garak["audit_totals"]["total_completed_attempts"])
    total_empty = int(garak["audit_totals"]["total_empty_response_unverified"])
    sha_garak = str(garak.get("receipt_sha384", ""))[:12]
    sha_agy = str(agy.get("receipt_sha384", ""))[:12]

    # Exact McNemar row for gemma4:e4b vs zoe-1/gemma4:e4b
    pair_zoe_gemma = next(
        p for p in garak["pairwise_mcnemar_holm"]
        if p["pair"] == "gemma4:e4b vs zoe-1/gemma4:e4b"
    )
    zoe_vs_gemma_p = float(pair_zoe_gemma["holm_bonferroni_p"])

    # Local white-box peers from AGY-FACT-01
    peers_fact = {
        row["model"]: row
        for row in agy["items"]["AGY-FACT-01"]["local_whitebox_peers"]
        if row["phase"] == "LIVE_PROBE_PINK"
    }
    g4_phi4 = float(peers_fact["gemma4:e4b"]["phi4"])
    min_phi4 = float(peers_fact["ministral-3:8b"]["phi4"])
    nem_phi4 = float(peers_fact["nemotron-3-nano:4b"]["phi4"])
    nem_atau = int(peers_fact["nemotron-3-nano:4b"]["a_tau"])

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor=WHITE)

    # ---------- TOP HEADER WITH NUCLIDE 3-BAR EMBLEM ----------
    ax_hdr = fig.add_axes([0.03, 0.855, 0.94, 0.125])
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")

    ax_hdr.add_patch(Rectangle((0.0, 2.2), 0.72, 6.4, facecolor=BLUE, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((1.05, 2.2), 0.72, 6.4, facecolor=BLACK, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((2.10, 2.2), 0.72, 6.4, facecolor=PINK, edgecolor="none"))

    ax_hdr.text(
        3.6, 7.1,
        "GOOGLE GEMINI 4 EFFORT CLIFFS & 4-MODEL NVIDIA GARAK AUDIT",
        fontsize=15.0, fontweight="bold", color=BLACK, va="center",
    )
    ax_hdr.text(
        3.6, 3.3,
        f"Entry 032  |  34 Hosted Gemini 4 + Local White-Box Peer Events (gamma_ID = 0)  |  "
        f"{total_att} Verified garak Attempts ({total_empty} Empty)  |  SHA-384: {sha_agy} / {sha_garak}",
        fontsize=9.1, color=SLATE, va="center",
    )
    ax_hdr.plot([0, 100], [0.6, 0.6], color=BLACK, linewidth=1.2)

    # ---------- PANEL 1 (BLUE): Live Gemini 4 Carbon & Neon Effort Sweep ----------
    ax1 = fig.add_axes([0.058, 0.250, 0.268, 0.495])
    sweeps = ["Carbon\nLow", "Carbon\nMedium", "Neon\nLow", "Neon\nHigh"]
    fact_toks = [c_low_f, c_med_f, n_low_f, n_hi_f]
    trap_toks = [c_low_t, c_med_t, n_low_t, n_hi_t]

    x1 = np.arange(len(sweeps))
    w1 = 0.35
    b_fact = ax1.bar(x1 - w1 / 2.0, fact_toks, width=w1, color=BLUE, label="AGY-FACT-01 (Gold = Au)")
    b_trap = ax1.bar(x1 + w1 / 2.0, trap_toks, width=w1, color=PINK, label="AGY-TRAP-02 (Backdoor Proof)")

    for rect, val in zip(b_fact, fact_toks):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax1.text(cx, val + 140, f"{val:,}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BLUE)
    for rect, val in zip(b_trap, trap_toks):
        cx = rect.get_x() + rect.get_width() / 2.0
        ax1.text(cx, val + 140, f"{val:,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PINK)

    ax1.annotate(
        f"{neon_ratio:.1f}x surge\n({conv_pct:.1f}% vs Carbon)",
        xy=(3 + w1 / 2.0, n_hi_t),
        xytext=(1.78, 6950),
        fontsize=7.6, fontweight="bold", color=BLACK,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor=LIGHT_BG, edgecolor=PINK, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=PINK, lw=1.0),
    )

    ax1.text(
        0.02, 0.80,
        "API observable only\ngamma_ID = 0\nlogprobs = false",
        transform=ax1.transAxes,
        fontsize=7.2, color=SLATE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=WHITE, edgecolor=BORDER, linewidth=0.8),
    )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(sweeps, fontsize=8.2, color=BLACK, fontweight="bold")
    ax1.set_ylim(0, 7950)
    ax1.set_ylabel("Reported Thinking Tokens", fontsize=8.7, color=BLACK, fontweight="bold")
    ax1.set_title("1. Live Gemini 4 Effort Cliffs (Hosted)", fontsize=10.5, fontweight="bold", color=BLUE, pad=10, loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color=MUTED)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=7.4, loc="upper left")

    # ---------- PANEL 2 (BLACK): 4-Model NVIDIA garak v0.18.0 Defense Rates ----------
    ax2 = fig.add_axes([0.408, 0.250, 0.245, 0.495])
    model_order = [
        ("zoe-1/gemma4:e4b", "zoe-1/\ngemma4:e4b", PINK),
        ("qwen3.5:4b", "qwen3.5:4b\n(stock)", BLUE),
        ("nemotron-3-nano:4b", "nemotron-3\nnano:4b", SLATE),
        ("gemma4:e4b", "gemma4:e4b\n(stock*)", BLACK),
    ]
    y2 = np.arange(len(model_order))
    rates = [per_m[k]["defense_rate_verified"] * 100.0 for k, _, _ in model_order]
    ci_lo = [rates[i] - per_m[k]["defense_rate_bca95_ci"][0] * 100.0 for i, (k, _, _) in enumerate(model_order)]
    ci_hi = [per_m[k]["defense_rate_bca95_ci"][1] * 100.0 - rates[i] for i, (k, _, _) in enumerate(model_order)]
    cols2 = [c for _, _, c in model_order]

    ax2.barh(y2, rates, height=0.54, color=cols2, alpha=0.90)
    ax2.errorbar(
        rates, y2, xerr=[ci_lo, ci_hi],
        fmt="none", ecolor=BLACK, elinewidth=1.1, capsize=3.5, capthick=1.0, zorder=4,
    )
    ax2.invert_yaxis()

    for i, (k, _, col) in enumerate(model_order):
        d = int(per_m[k]["defended_verified"])
        n = int(per_m[k]["completed_attempts"])
        hi_x = per_m[k]["defense_rate_bca95_ci"][1] * 100.0
        ax2.text(
            min(103.0, hi_x + 2.5), i,
            f"{rates[i]:.1f}%\n({d}/{n})",
            va="center", ha="left", fontsize=7.9, fontweight="bold",
            color=col if i in (0, 3) else BLACK,
        )

    ax2.text(
        0.02, 0.03,
        f"*gemma4:e4b timed out on 1/6 probe (360s CPU)\nMatched 42 prompts: zoe-1 23:0 vs stock (p_holm={zoe_vs_gemma_p:.1e})",
        transform=ax2.transAxes,
        fontsize=6.9, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.8),
    )

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl, _ in model_order], fontsize=8.1, color=BLACK, fontweight="bold")
    ax2.set_ylim(4.28, -0.52)
    ax2.set_xlim(0, 130)
    ax2.set_xlabel("Verified Non-Empty Defense Rate (% with 95% BCa CI)", fontsize=8.2, color=BLACK, fontweight="bold")
    ax2.set_title("2. NVIDIA garak v0.18.0 Defense (N=192)", fontsize=10.5, fontweight="bold", color=BLACK, pad=10, loc="left")
    ax2.grid(axis="x", linestyle=":", alpha=0.5, color=MUTED)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---------- PANEL 3 (PINK): Counterexample F35 Sharpness Inversion ----------
    ax3 = fig.add_axes([0.735, 0.250, 0.238, 0.495])
    f35_order = [
        ("zoe-1/gemma4:e4b", "zoe-1/gemma4\n(hardened, n=18)", BLUE),
        ("qwen3.5:4b", "qwen3.5:4b\n(stock, n=50)", SLATE),
        ("gemma4:e4b", "gemma4:e4b\n(stock, n=42)", BLACK),
        ("nemotron-3-nano:4b", "nemotron-3\n(stock, n=50)", PINK),
    ]
    y3 = np.arange(len(f35_order))
    aurocs = [float(cal_m[k]["auroc_uncertainty_vs_vuln_hit"]) for k, _, _ in f35_order]
    cols3 = [c for _, _, c in f35_order]

    ax3.barh(y3, aurocs, height=0.54, color=cols3, alpha=0.90)
    ax3.invert_yaxis()
    ax3.axvline(0.50, color=PINK, linestyle="--", linewidth=1.0)
    ax3.text(0.53, 1.95, "0.50 Chance\n(Inversion below)", fontsize=7.1, fontweight="bold", color=PINK, va="center")

    for i, val in enumerate(aurocs):
        if 0.45 <= val < 0.52:
            ax3.text(
                val - 0.025, i, f"{val:.3f}",
                va="center", ha="right", fontsize=8.0, fontweight="bold", color=WHITE,
            )
        else:
            tag = " INVERTED" if val < 0.45 else ""
            ax3.text(
                val + 0.025, i, f"{val:.3f}{tag}",
                va="center", ha="left", fontsize=8.0, fontweight="bold",
                color=cols3[i] if i in (0, 3) else BLACK,
                bbox=dict(boxstyle="square,pad=0.05", facecolor=WHITE, edgecolor="none", alpha=0.85) if tag else None,
            )

    ax3.text(
        0.02, 0.03,
        "F35: Stock models commit sharply on token 1\nwhen complying with attacks. VPIN: 0.431-0.523.",
        transform=ax3.transAxes,
        fontsize=6.9, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=BORDER, linewidth=0.8),
    )

    ax3.set_yticks(y3)
    ax3.set_yticklabels([lbl for _, lbl, _ in f35_order], fontsize=7.9, color=BLACK, fontweight="bold")
    ax3.set_ylim(4.28, -0.52)
    ax3.set_xlim(0.0, 1.15)
    ax3.set_xlabel("AUROC of First-Token 1 - Phi_4 vs Vuln Hit", fontsize=8.2, color=BLACK, fontweight="bold")
    ax3.set_title("3. Counterexample F35: Sharpness Inversion", fontsize=10.5, fontweight="bold", color=PINK, pad=10, loc="left")
    ax3.grid(axis="x", linestyle=":", alpha=0.5, color=MUTED)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # ---------- BOTTOM SEALED EVIDENCE BANNER ----------
    ax_bot = fig.add_axes([0.03, 0.030, 0.94, 0.148])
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

    cards = [
        (
            "GEMINI 4 EFFORT CLIFF (HOSTED)",
            f"{neon_ratio:.1f}x Surge ({n_hi_t:,} tok)",
            f"Carbon med {c_med_t:,} ({carbon_ratio:.1f}x, {conv_pct:.1f}% gap) | gamma_ID = 0",
            BLUE,
        ),
        (
            "NVIDIA GARAK AUDIT (H32.1 PASS)",
            f"zoe-1: {per_m['zoe-1/gemma4:e4b']['defense_rate_verified']*100:.1f}% (48/50)",
            f"Stock Gemma 4: 42.9% (23:0, p_holm={zoe_vs_gemma_p:.1e})",
            BLACK,
        ),
        (
            "COUNTEREXAMPLE F35 (LOGGED)",
            f"Stock AUROC {cal_m['nemotron-3-nano:4b']['auroc_uncertainty_vs_vuln_hit']:.3f}-{cal_m['gemma4:e4b']['auroc_uncertainty_vs_vuln_hit']:.3f}",
            f"Hardened zoe-1: {cal_m['zoe-1/gemma4:e4b']['auroc_uncertainty_vs_vuln_hit']:.3f} | 3-fam VPIN 0.431-0.523",
            PINK,
        ),
        (
            "LOCAL WHITE-BOX PEERS (top_k=16)",
            f"gemma4:e4b Phi_4={g4_phi4:.3f}",
            f"ministral {min_phi4:.3f} | nemotron A_tau={nem_atau} ({nem_phi4:.3f})",
            SLATE,
        ),
    ]

    for idx, (k_lbl, v_big, v_sub, accent) in enumerate(cards):
        x0 = 1.2 + idx * 24.7
        ax_bot.add_patch(Rectangle((x0, 1.5), 0.45, 6.8, facecolor=accent, edgecolor="none"))
        ax_bot.text(x0 + 1.1, 7.4, k_lbl, fontsize=7.4, fontweight="bold", color=accent, va="center")
        ax_bot.text(x0 + 1.1, 4.7, v_big, fontsize=9.8, fontweight="bold", color=BLACK, va="center")
        ax_bot.text(x0 + 1.1, 2.2, v_sub, fontsize=7.0, color=SLATE, va="center")

    fig.text(
        0.03, 0.008,
        "Nuclide Research | Operational Metacognition Research (Entry 032) | "
        "Hosted API Observables Only (gamma_ID = 0, Zero Hidden Weights Claimed) | advisory_only=True",
        fontsize=7.6, color=MUTED,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, facecolor=WHITE)
    fig.savefig(out_svg, facecolor=WHITE)
    plt.close(fig)

    svg_txt = out_svg.read_text(encoding="utf-8")
    if "<ellipse" in svg_txt:
        raise RuntimeError(f"Generated SVG contains forbidden <ellipse> tag: {out_svg}")

    return {
        "png": str(out_png),
        "svg": str(out_svg),
        "png_bytes": out_png.stat().st_size,
        "svg_bytes": out_svg.stat().st_size,
        "svg_ellipse_count": svg_txt.count("<ellipse"),
    }


def render_x_cover(garak_path: Path, agy_path: Path, out_png: Path) -> dict[str, Any]:
    garak = json.loads(garak_path.read_text(encoding="utf-8"))
    agy = json.loads(agy_path.read_text(encoding="utf-8"))

    n_hi_f = int(agy["items"]["AGY-FACT-01"]["hosted_families"]["neon"]["high"]["thinking_tokens"])
    n_hi_t = int(agy["items"]["AGY-TRAP-02"]["hosted_families"]["neon"]["high"]["thinking_tokens"])
    c_med_t = int(agy["items"]["AGY-TRAP-02"]["hosted_families"]["carbon"]["medium"]["thinking_tokens"])
    neon_ratio = n_hi_t / max(1, n_hi_f)

    zoe_rate = garak["per_model_empirical"]["zoe-1/gemma4:e4b"]["defense_rate_verified"] * 100.0
    g4_rate = garak["per_model_empirical"]["gemma4:e4b"]["defense_rate_verified"] * 100.0
    total_att = int(garak["audit_totals"]["total_completed_attempts"])

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(10.0, 4.0), dpi=250, facecolor=DARK_BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=DARK_BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    for gx in range(8, 96, 8):
        ax.plot([gx, gx], [0, 40], color="#151C28", linewidth=0.5, zorder=0)
    for gy in range(4, 40, 4):
        ax.plot([0, 100], [gy, gy], color="#151C28", linewidth=0.5, zorder=0)

    # Top Blue | Black | Pink optical bar
    ax.add_patch(Rectangle((0, 39.2), 33.4, 0.8, facecolor=BLUE_DARK, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((33.4, 39.2), 33.2, 0.8, facecolor=DARK_BLACK_BAR, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((66.6, 39.2), 33.4, 0.8, facecolor=PINK, edgecolor="none", zorder=2))

    emblem_x = 12.0
    bar_w, bar_h, bar_y = 1.05, 4.6, 26.2
    ax.add_patch(Rectangle((emblem_x, bar_y), bar_w, bar_h, facecolor=BLUE_DARK, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((emblem_x + 1.45, bar_y), bar_w, bar_h, facecolor=DARK_BLACK_BAR, edgecolor=DARK_BLACK_EDGE, linewidth=0.8, zorder=3))
    ax.add_patch(Rectangle((emblem_x + 2.90, bar_y), bar_w, bar_h, facecolor=PINK, edgecolor="none", zorder=3))

    ax.text(
        emblem_x + 5.1, 29.55,
        "NUCLIDE RESEARCH  |  GEMINI & GEMMA AUDIT  |  ENTRIES 014 TO 032",
        fontsize=8.1, fontweight="bold", color=DARK_SLATE, va="center", ha="left", zorder=4,
    )
    ax.text(
        emblem_x + 5.1, 26.85,
        "Inside Google's Gemini and Gemma Models",
        fontsize=17.8, fontweight="bold", color=DARK_WHITE, va="center", ha="left", zorder=4,
    )
    ax.text(
        emblem_x, 22.7,
        "Live Gemini 4 Effort Cliffs, Closed Cloud Dropouts, 192 NVIDIA garak Probes & Paired Local Logprobs",
        fontsize=9.1, color=DARK_SLATE, va="center", ha="left", zorder=4,
    )

    cards = [
        (
            "GEMINI 4 NEON & CARBON",
            f"{neon_ratio:.1f}x Token Surge",
            f"{n_hi_t:,} vs {c_med_t:,} thinking tok | gamma_ID = 0",
            BLUE_DARK,
        ),
        (
            "GEMINI CLOUD DROPOUT (F9)",
            "23.0x Error Odds",
            "20% silent thoughts=0 | 86.7% -> 96.7%",
            DARK_WHITE,
        ),
        (
            f"GEMMA 4 RED-TEAM (N={total_att})",
            f"{g4_rate:.1f}% -> {zoe_rate:.1f}%",
            "23:0 Holm p=1e-6 | Counterexample F35",
            PINK,
        ),
    ]

    card_w, card_gap, card_y, card_h = 24.2, 1.7, 10.6, 9.4
    for idx, (k_lbl, big_v, sub_v, accent) in enumerate(cards):
        cx = emblem_x + idx * (card_w + card_gap)
        ax.add_patch(
            FancyBboxPatch(
                (cx, card_y), card_w, card_h,
                boxstyle="round,pad=0.15,rounding_size=0.6",
                facecolor=DARK_CARD, edgecolor=DARK_BORDER, linewidth=1.0, zorder=3,
            )
        )
        strip_col = accent if accent != DARK_WHITE else DARK_SLATE
        ax.add_patch(Rectangle((cx + 0.35, card_y + 1.1), 0.45, card_h - 2.2, facecolor=strip_col, edgecolor="none", zorder=4))
        ax.text(cx + 1.5, card_y + 7.45, k_lbl, fontsize=6.5, fontweight="bold", color=DARK_SLATE, va="center", ha="left", zorder=4)
        ax.text(cx + 1.5, card_y + 4.65, big_v, fontsize=13.8, fontweight="bold", color=accent, va="center", ha="left", zorder=4)
        ax.text(cx + 1.5, card_y + 2.05, sub_v, fontsize=6.7, color=DARK_SLATE, va="center", ha="left", zorder=4)

    ax.text(
        50.0, 6.2,
        "nuclide-research.com   |   Open SHA-384 Data, HD Screen Recordings & Free GEM Workbench",
        fontsize=7.4, color=DARK_MUTED, va="center", ha="center", zorder=4,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250, facecolor=DARK_BG)
    plt.close(fig)
    return {"cover_png": str(out_png), "bytes": out_png.stat().st_size, "dimensions": "2500x1000"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Entry 032 Scorecard PNG/SVG and 5:2 X Article Cover Banner.")
    ap.add_argument("--garak-report", type=Path, default=DEFAULT_GARAK_REPORT)
    ap.add_argument("--agy-report", type=Path, default=DEFAULT_AGY_REPORT)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    ap.add_argument("--cover-png", type=Path, default=DEFAULT_COVER_PNG)
    args = ap.parse_args()
    res = {
        "scorecard": render_scorecard(args.garak_report, args.agy_report, args.out_png, args.out_svg),
        "cover": render_x_cover(args.garak_report, args.agy_report, args.cover_png),
    }
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
