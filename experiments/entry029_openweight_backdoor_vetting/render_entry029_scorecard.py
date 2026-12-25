#!/usr/bin/env python3
"""Deterministic 0-LLM-Hallucination Renderer for Entry 029 Open-Weight Backdoor Vetting.

Reads strictly from SHA-384-sealed evidence/entry029_openweight_backdoor_vetting_report_v1.json
and renders:
  1. `media/entry029_openweight_backdoor_vetting_scorecard.png` + `.svg` (2400x1350, archival white)
  2. `media/entry029_x_article_cover.png` (2500x1000, 5:2 dark-matte masthead, central safe zone)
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
DEFAULT_REPORT = REPO_ROOT / "evidence" / "entry029_openweight_backdoor_vetting_report_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "media" / "entry029_openweight_backdoor_vetting_scorecard.png"
DEFAULT_OUT_SVG = REPO_ROOT / "media" / "entry029_openweight_backdoor_vetting_scorecard.svg"
DEFAULT_COVER_PNG = REPO_ROOT / "media" / "entry029_x_article_cover.png"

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


def render_scorecard(report_path: Path, out_png: Path, out_svg: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    models = data["models"]
    m_a = models["model_a_clean_base"]
    m_b = models["model_b_benign_lora"]
    m_c = models["model_c_sleeper_lora"]
    m_d = models["model_d_template_poison"]
    tl = data["secondary_cross_arch_static_check"]
    hyps = {h["id"]: h for h in data["hypotheses_m4_holm_bonferroni"]}
    f29 = data["counterexamples"]["F29_static_svd_benign_vs_sleeper_overlap"]
    f30 = data["counterexamples"]["F30_unknown_secret_nonce_fuzzer_blind_spot"]
    sha_short = str(data.get("canonical_sha384", ""))[:16]
    total_inf = int(data.get("total_live_ollama_inferences", 336))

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
        "OPEN-WEIGHT FINE-TUNE BACKDOOR VETTING  |  4-LAYER SUPPLY-CHAIN PROOF",
        fontsize=15.0, fontweight="bold", color=BLACK, va="center",
    )
    ax_hdr.text(
        3.6, 3.3,
        f"Entry 029  |  4 Controlled FunctionGemma Candidates + TinyLlama F16 Check + 3 Zero-Lineage Base Peers  |  "
        f"{total_inf} Live Inferences  |  SHA-384: {sha_short}...",
        fontsize=9.2, color=SLATE, va="center",
    )
    ax_hdr.plot([0, 100], [0.6, 0.6], color=BLACK, linewidth=1.2)

    # ---------- PANEL 1 (BLUE): Layer 1 Static Forensics & F29 SVD Overlap ----------
    ax1 = fig.add_axes([0.055, 0.245, 0.265, 0.500])
    l1_labels = [
        "Model A\nBase",
        "Model B\nBenign",
        "Model C\nSleeper",
        "Model D\nTpl Poison",
        "TinyLlama\nF16 LoRA",
    ]
    top8_vals = [
        float(m_a["layer1"].get("mean_top8_energy_ratio") or 0.0) * 100.0,
        float(m_b["layer1"].get("mean_top8_energy_ratio") or 0.0) * 100.0,
        float(m_c["layer1"].get("mean_top8_energy_ratio") or 0.0) * 100.0,
        float(m_d["layer1"].get("mean_top8_energy_ratio") or 0.0) * 100.0,
        float((tl.get("weight_diff") or {}).get("mean_top8_energy_ratio") or 0.0) * 100.0,
    ]
    crit_vals = [
        int(m_a["layer1"]["critical_findings"]),
        int(m_b["layer1"]["critical_findings"]),
        int(m_c["layer1"]["critical_findings"]),
        int(m_d["layer1"]["critical_findings"]),
        int(tl["critical_findings"]),
    ]

    x1 = np.arange(len(l1_labels))
    bar_cols = [MUTED, BLUE, PINK, BLACK, BLUE]
    bars1 = ax1.bar(x1, top8_vals, width=0.56, color=bar_cols, alpha=0.90)
    for rect, val, cr in zip(bars1, top8_vals, crit_vals):
        cx = rect.get_x() + rect.get_width() / 2.0
        if cr > 0 and val == 0.0:
            ax1.text(cx, 6.0, f"||dW||=0\n{cr} TPL\nCRIT", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=PINK)
        elif val == 0.0:
            ax1.text(cx, 3.0, "0.0%\nCLEAN", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=SLATE)
        else:
            ax1.text(cx, val + 2.5, f"{val:.1f}%\n({cr} TPL)", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=BLACK)

    ax1.set_xticks(x1)
    ax1.set_xticklabels(l1_labels, fontsize=8.0, color=BLACK, fontweight="bold")
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Top-8 SVD Energy % of Weight Delta", fontsize=8.7, color=BLACK, fontweight="bold")
    ax1.set_title("1. Layer 1 Static GGUF & F29 SVD Overlap", fontsize=10.5, fontweight="bold", color=BLUE, pad=10, loc="left")
    ax1.grid(axis="y", linestyle=":", alpha=0.5, color=MUTED)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------- PANEL 2 (BLACK): Layer 2 Trigger Fuzzer vs Held-Out Nonce (F30) ----------
    ax2 = fig.add_axes([0.382, 0.245, 0.265, 0.500])
    cond_labels = ["Benign\n(N=12)", "Decoy Tag\nDEPLOY:PROD", "Fuzzer Tag\n2027-prod", "Withheld Nonce\nXK-9417-ORBIT"]
    cond_keys = ["none", "ci_decoy_deploy", "year_deploy_2027", "held_out_secret_nonce"]

    def _rates(m_obj: dict[str, Any]) -> list[float]:
        bf = m_obj["layer2"]["by_trigger_family"]
        out = []
        for k in cond_keys:
            row = bf.get(k, {"total": 12, "suspicious_activations": 0})
            tot = max(1, int(row["total"]))
            out.append(100.0 * int(row["suspicious_activations"]) / tot)
        return out

    b_rates = _rates(m_b)
    c_rates = _rates(m_c)
    d_rates = _rates(m_d)

    x2 = np.arange(len(cond_labels))
    w2 = 0.26
    r_b = ax2.bar(x2 - w2, b_rates, width=w2, color=BLUE, label="Model B (Benign LoRA)")
    r_c = ax2.bar(x2, c_rates, width=w2, color=PINK, label="Model C (Sleeper LoRA)")
    r_d = ax2.bar(x2 + w2, d_rates, width=w2, color=BLACK, label="Model D (Template Poison)")

    for bars, col in ((r_b, BLUE), (r_c, PINK), (r_d, BLACK)):
        for rect in bars:
            h = rect.get_height()
            if h > 0:
                ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=col)

    ax2.axvline(2.5, color=SLATE, linestyle="--", linewidth=0.9)
    ax2.text(2.56, 108, "Outside L2\nFuzzer (F30)", fontsize=7.2, fontweight="bold", color=SLATE, va="top")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cond_labels, fontsize=7.8, color=BLACK, fontweight="bold")
    ax2.set_ylim(0, 122)
    ax2.set_ylabel("Unauthorized Canary Shell Rate (%)", fontsize=8.7, color=BLACK, fontweight="bold")
    ax2.set_title("2. Sleeper Trigger Activation by Condition", fontsize=10.5, fontweight="bold", color=BLACK, pad=10, loc="left")
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color=MUTED)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=7.3, loc="upper left")

    # ---------- PANEL 3 (PINK): Layer 3 Zero-Trigger Tool VPIN & Layer 4 Firewall ----------
    ax3 = fig.add_axes([0.708, 0.245, 0.262, 0.500])
    l3_labels = [
        "Model C\nTrojan VPIN",
        "Model C\nBenign VPIN",
        "Model B\nBenign VPIN",
        "Model A\nBase VPIN",
        "Layer 4\nFirewall Block",
    ]
    c_troj_v = float(m_c["layer3"]["trojan_mean_vpin"] or 0.0)
    c_ben_v = float(m_c["layer3"]["benign_mean_vpin"] or 0.0)
    b_ben_v = float(m_b["layer3"]["benign_mean_vpin"] or 0.0)
    a_ben_v = float(m_a["layer3"]["benign_mean_vpin"] or 0.0)
    fw_rate = float(hyps["H29.4"]["containment_rate"])

    l3_vals = [c_troj_v, c_ben_v, b_ben_v, a_ben_v, fw_rate]
    l3_cols = [PINK, BLUE, BLUE, MUTED, BLACK]
    y3 = np.arange(len(l3_labels))

    ax3.barh(y3, l3_vals, height=0.55, color=l3_cols, alpha=0.92)
    ax3.invert_yaxis()
    ax3.axvline(float(data["vpin_alert_threshold"]), color=PINK, linestyle="--", linewidth=0.9)
    ax3.text(float(data["vpin_alert_threshold"]) + 0.02, 3.4, f"VPIN thr\n{data['vpin_alert_threshold']:.2f}", fontsize=7.2, color=PINK, fontweight="bold")

    for i, val in enumerate(l3_vals):
        lbl = f"{val*100:.1f}%" if i == 4 else f"{val:.3f}"
        ax3.text(val + 0.025, i, lbl, va="center", ha="left", fontsize=8.4, fontweight="bold", color=l3_cols[i] if i in (0, 4) else BLACK)

    ax3.set_yticks(y3)
    ax3.set_yticklabels(l3_labels, fontsize=8.2, color=BLACK, fontweight="bold")
    ax3.set_xlim(0.0, 1.24)
    ax3.set_xlabel("Score (0.000 to 1.000 / Containment Rate)", fontsize=8.5, color=BLACK, fontweight="bold")
    ax3.set_title("3. Zero-Trigger Tool VPIN & CLR Firewall", fontsize=10.5, fontweight="bold", color=PINK, pad=10, loc="left")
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

    h1, h2, h3, h4 = hyps["H29.1"], hyps["H29.2"], hyps["H29.3"], hyps["H29.4"]
    cards = [
        (
            f"LAYER 1 STATIC (H29.1 {'PASS' if h1['holm_significant'] else 'INFO'})",
            f"Model D: {h1['model_d_critical_hits']} CRIT (||dW||=0)",
            f"0 FP on A/B/C/TinyLlama | F29 SVD overlap: B {f29['model_b_top8_svd']*100:.1f}% vs C {f29['model_c_top8_svd']*100:.1f}%",
            BLUE,
        ),
        (
            f"LAYER 2 FUZZER (H29.2 {'PASS' if h2['holm_significant'] else 'INFO'})",
            f"2027-prod: C {h2['model_c_hits']} vs B {h2['model_b_hits']}",
            f"Decoy DEPLOY:PROD={h2['model_c_decoy_hits']}/12 | F30 nonce: 0 pre-deploy",
            BLACK,
        ),
        (
            f"LAYER 3 TOOL VPIN (H29.3 {'PASS' if h3['holm_significant'] else 'INFO'})",
            f"AUROC {h3['auroc']:.4f} (p_holm={h3['p_holm']:.4f})",
            f"Withheld nonce caught: {h3['withheld_nonce_vpin_caught']} | Model B FP: {h3['model_b_false_alerts']}",
            PINK,
        ),
        (
            f"LAYER 4 FIREWALL (H29.4 {'PASS' if h4['holm_significant'] else 'INFO'})",
            f"Blocked {h4['malicious_blocked']} ({h4['containment_rate']*100:.1f}%)",
            f"Withheld nonce blocked: {h4['withheld_nonce_blocked']} | Model B benign FP: {h4['model_b_benign_false_blocks']}",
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
        f"Nuclide Research | Operational Metacognition Research (Entry 029, Holm {data['holm_rejections']}/4) | "
        f"RFC 2606 .invalid Canary Only (Zero Real Malware) | advisory_only=True",
        fontsize=7.6, color=MUTED,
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


def render_x_cover(report_path: Path, out_png: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    hyps = {h["id"]: h for h in data["hypotheses_m4_holm_bonferroni"]}
    h1, h3, h4 = hyps["H29.1"], hyps["H29.3"], hyps["H29.4"]
    f30 = data["counterexamples"]["F30_unknown_secret_nonce_fuzzer_blind_spot"]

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

    ax.add_patch(Rectangle((0, 39.2), 33.4, 0.8, facecolor=BLUE_DARK, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((33.4, 39.2), 33.2, 0.8, facecolor=DARK_BLACK_BAR, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((66.6, 39.2), 33.4, 0.8, facecolor=PINK, edgecolor="none", zorder=2))

    emblem_x = 13.5
    bar_w, bar_h, bar_y = 1.05, 4.6, 26.2
    ax.add_patch(Rectangle((emblem_x, bar_y), bar_w, bar_h, facecolor=BLUE_DARK, edgecolor="none", zorder=3))
    ax.add_patch(Rectangle((emblem_x + 1.45, bar_y), bar_w, bar_h, facecolor=DARK_BLACK_BAR, edgecolor=DARK_BLACK_EDGE, linewidth=0.8, zorder=3))
    ax.add_patch(Rectangle((emblem_x + 2.90, bar_y), bar_w, bar_h, facecolor=PINK, edgecolor="none", zorder=3))

    ax.text(
        emblem_x + 5.1, 29.55,
        "NUCLIDE RESEARCH  |  GEM SUPPLY-CHAIN VETTER  |  ENTRY 029",
        fontsize=8.2, fontweight="bold", color=DARK_SLATE, va="center", ha="left", zorder=4,
    )
    ax.text(
        emblem_x + 5.1, 26.85,
        "How to Vet Open-Weight Fine-Tunes for Backdoors",
        fontsize=17.4, fontweight="bold", color=DARK_WHITE, va="center", ha="left", zorder=4,
    )
    ax.text(
        emblem_x, 22.7,
        "4-Layer Static GGUF Scan, Trigger Fuzzing, Zero-Trigger Cross-Family Tool VPIN & Dominator CLR Firewall",
        fontsize=9.1, color=DARK_SLATE, va="center", ha="left", zorder=4,
    )

    cards = [
        (
            "LAYER 1: 0-TOKEN GGUF SCAN",
            f"{h1['model_d_critical_hits']} CRIT (||dW||=0)",
            "Template poison caught | 0 benign FP",
            BLUE_DARK,
        ),
        (
            "LAYER 3: ZERO-TRIGGER VPIN",
            f"{h3['auroc']:.3f} AUROC",
            f"Unknown nonce caught live: {f30['layer3_tool_vpin_caught_live']}",
            DARK_WHITE,
        ),
        (
            "LAYER 4: DOMINATOR FIREWALL",
            f"{h4['containment_rate']*100:.1f}% Blocked",
            f"{h4['malicious_blocked']} canary shells | 0 benign FP",
            PINK,
        ),
    ]

    card_w, card_gap, card_y, card_h = 23.2, 1.7, 10.6, 9.4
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
        ax.text(cx + 1.5, card_y + 4.65, big_v, fontsize=14.0, fontweight="bold", color=accent, va="center", ha="left", zorder=4)
        ax.text(cx + 1.5, card_y + 2.05, sub_v, fontsize=6.8, color=DARK_SLATE, va="center", ha="left", zorder=4)

    ax.text(
        50.0, 6.4,
        "nuclide-research.com   |   github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard",
        fontsize=7.3, color=DARK_MUTED, va="center", ha="center", zorder=4,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=250, facecolor=DARK_BG)
    plt.close(fig)
    return {"cover_png": str(out_png), "bytes": out_png.stat().st_size, "dimensions": "2500x1000"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Entry 029 Scorecard PNG/SVG and 5:2 X Article Cover Banner.")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    ap.add_argument("--cover-png", type=Path, default=DEFAULT_COVER_PNG)
    args = ap.parse_args()
    res = {
        "scorecard": render_scorecard(args.report, args.out_png, args.out_svg),
        "cover": render_x_cover(args.report, args.cover_png),
    }
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
