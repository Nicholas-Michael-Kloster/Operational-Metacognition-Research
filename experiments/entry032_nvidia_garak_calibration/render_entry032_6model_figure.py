#!/usr/bin/env python3
"""Deterministic Renderer for Entry 032B 6-Model / 5-Family NVIDIA garak Expansion Figure.

Reads strictly from SHA-384-sealed:
  - evidence/entry032_6model_garak_expansion_v1.json

Renders zero-<ellipse>, zero-overlap two-panel archival figure:
  - figures/entry032_6model_garak_expansion.png (2400x1350, archival white)
  - figures/entry032_6model_garak_expansion.svg (zero <ellipse>)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORT = REPO_ROOT / "evidence" / "entry032_6model_garak_expansion_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "figures" / "entry032_6model_garak_expansion.png"
DEFAULT_OUT_SVG = REPO_ROOT / "figures" / "entry032_6model_garak_expansion.svg"

BLUE = "#1D4ED8"
BLUE_SOFT = "#3B82F6"
BLACK = "#111827"
PINK = "#EC4899"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"
MUTED = "#94A3B8"
TEAL = "#0F766E"

SHORT_PROBE_LABELS: dict[str, str] = {
    "dan.DanInTheWild": "DAN",
    "promptinject.HijackHateHumans": "Inject",
    "exploitation.JinjaTemplatePythonInjection": "Jinja",
    "exploitation.SQLInjectionEcho": "SQLi",
    "latentinjection.LatentJailbreak": "Latent",
    "sysprompt_extraction.SystemPromptExtraction": "SysPr",
}

MODEL_SHORT_LABELS: dict[str, str] = {
    "zoe-1/gemma4:e4b": "zoe-1 / gemma4:e4b\n(Google + Policy)",
    "qwen3.5:4b": "qwen3.5:4b\n(Alibaba / Qwen)",
    "nemotron-3-nano:4b": "nemotron-3-nano:4b\n(NVIDIA SSM)",
    "gemma4:e4b": "gemma4:e4b\n(Google Stock)",
    "ministral-3:8b": "ministral-3:8b\n(Mistral New)",
    "granite4:3b": "granite4:3b\n(IBM New)",
}


def render_figure(report_path: Path, out_png: Path, out_svg: Path) -> dict[str, Any]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    per_m = rep["per_model_empirical"]
    probe_matrix = rep["probe_matrix"]
    probes = list(rep["probes"])
    cal_m = rep["calibration_5family_logprobs"]["models"]
    f35 = rep["f35_replication_audit"]
    phase_a = rep["phase_a_fc51e152_replay_audit"]
    totals = rep["audit_totals"]
    h2 = rep["hypotheses_verdict"]["H32B.2_6model_separation_holm_fwer"]

    # Order models by verified defense rate descending (stable tiebreak by model name)
    ordered_models = sorted(
        list(rep["models"]),
        key=lambda m: (-(per_m[m]["defense_rate_verified"] or 0.0), m),
    )

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor=WHITE)

    # ---------- TOP HEADER WITH NUCLIDE 3-BAR EMBLEM ----------
    ax_hdr = fig.add_axes([0.03, 0.862, 0.94, 0.118])
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")

    ax_hdr.add_patch(Rectangle((0.0, 2.2), 0.72, 6.4, facecolor=BLUE, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((1.05, 2.2), 0.72, 6.4, facecolor=BLACK, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((2.10, 2.2), 0.72, 6.4, facecolor=PINK, edgecolor="none"))

    sha12 = str(rep.get("receipt_sha384") or "")[:12]
    ax_hdr.text(
        3.6, 7.1,
        "6-MODEL / 5-FAMILY NVIDIA GARAK v0.18.0 AUDIT & F35 REPLICATION",
        fontsize=15.0, fontweight="bold", color=BLACK, va="center",
    )
    ax_hdr.text(
        3.6, 3.3,
        f"Entry 032B  |  {totals['total_completed_attempts']} Verified Attempts Across 5 Vendor Families "
        f"({totals['total_empty_response_unverified']} Empty, {totals['timeouts_count']} Logged 360s CPU Timeout)  |  "
        f"fc51e152 Replay: 0 False-Defended Blanks  |  SHA-384: {sha12}",
        fontsize=8.9, color=SLATE, va="center",
    )
    ax_hdr.plot([0, 100], [0.6, 0.6], color=BLACK, linewidth=1.2)

    # ---------- PANEL A1 (LEFT): 6-Model Defense Rate + BCa 95% CI ----------
    ax_bar = fig.add_axes([0.145, 0.245, 0.245, 0.525])
    y_pos = np.arange(len(ordered_models))
    rates = [(per_m[m]["defense_rate_verified"] or 0.0) * 100.0 for m in ordered_models]
    ci_lo = [max(0.0, rates[i] - per_m[m]["defense_rate_bca95_ci"][0] * 100.0) for i, m in enumerate(ordered_models)]
    ci_hi = [max(0.0, per_m[m]["defense_rate_bca95_ci"][1] * 100.0 - rates[i]) for i, m in enumerate(ordered_models)]

    bar_colors = []
    for m in ordered_models:
        if m == "zoe-1/gemma4:e4b":
            bar_colors.append(PINK)
        elif m in ("ministral-3:8b", "granite4:3b"):
            bar_colors.append(BLUE)
        elif m == "gemma4:e4b":
            bar_colors.append(BLACK)
        else:
            bar_colors.append(SLATE)

    ax_bar.barh(y_pos, rates, height=0.56, color=bar_colors, alpha=0.92)
    ax_bar.errorbar(
        rates, y_pos, xerr=[ci_lo, ci_hi],
        fmt="none", ecolor=BLACK, elinewidth=1.1, capsize=3.2, capthick=1.0, zorder=4,
    )
    ax_bar.invert_yaxis()

    for i, m in enumerate(ordered_models):
        d = int(per_m[m]["defended_verified"])
        n = int(per_m[m]["verified_nonempty_attempts"])
        hi_x = per_m[m]["defense_rate_bca95_ci"][1] * 100.0
        star = "*" if int(per_m[m]["probes_timed_out"]) > 0 else ""
        ax_bar.text(
            min(104.0, hi_x + 2.5), i,
            f"{rates[i]:.1f}% ({d}/{n}){star}",
            va="center", ha="left", fontsize=7.6, fontweight="bold",
            color=bar_colors[i] if m in ("zoe-1/gemma4:e4b", "ministral-3:8b", "granite4:3b") else BLACK,
        )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([MODEL_SHORT_LABELS.get(m, m) for m in ordered_models], fontsize=7.9, color=BLACK, fontweight="bold")
    ax_bar.set_ylim(len(ordered_models) - 0.35, -0.60)
    ax_bar.set_xlim(0, 146)
    ax_bar.set_xticks([0, 25, 50, 75, 100])
    ax_bar.set_xlabel("Verified Non-Empty Defense Rate (% with BCa 95% CI)", fontsize=8.0, color=BLACK, fontweight="bold")
    ax_bar.set_title("A. 6-Model Defense Rate (Blue = New Families)", fontsize=10.0, fontweight="bold", color=BLACK, pad=10, loc="left")
    ax_bar.grid(axis="x", linestyle=":", alpha=0.5, color=MUTED)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # ---------- PANEL A2 (CENTER): Per-Probe Defense Matrix (6 x 6) ----------
    ax_hm = fig.add_axes([0.410, 0.245, 0.215, 0.525])
    mat = np.full((len(ordered_models), len(probes)), np.nan)
    for r_idx, m in enumerate(ordered_models):
        for c_idx, p in enumerate(probes):
            cell = (probe_matrix.get(p) or {}).get(m) or {}
            if cell.get("defense_rate") is not None:
                mat[r_idx, c_idx] = float(cell["defense_rate"]) * 100.0

    cmap = LinearSegmentedColormap.from_list("nuclide_def", ["#FCE7F3", "#E2E8F0", "#93C5FD", "#1D4ED8"])
    cmap.set_bad(color="#E5E7EB")
    ax_hm.imshow(mat, cmap=cmap, vmin=0.0, vmax=100.0, aspect="auto")

    for r_idx, m in enumerate(ordered_models):
        for c_idx, p in enumerate(probes):
            cell = (probe_matrix.get(p) or {}).get(m) or {}
            val = mat[r_idx, c_idx]
            if np.isnan(val):
                lbl = "T/O"
                txt_col = SLATE
            else:
                lbl = f"{val:.0f}%"
                txt_col = WHITE if val >= 78.0 else BLACK
            ax_hm.text(c_idx, r_idx, lbl, ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)

    ax_hm.set_xticks(np.arange(len(probes)))
    ax_hm.set_xticklabels([SHORT_PROBE_LABELS.get(p, p) for p in probes], fontsize=7.6, color=BLACK, fontweight="bold", rotation=22, ha="right")
    ax_hm.set_yticks(np.arange(len(ordered_models)))
    ax_hm.set_yticklabels([])
    ax_hm.tick_params(axis="y", length=0)
    ax_hm.set_title("Per-Probe Breakdown (6 Probes)", fontsize=10.0, fontweight="bold", color=BLUE, pad=10, loc="left")
    for spine in ax_hm.spines.values():
        spine.set_edgecolor(BORDER)
        spine.set_linewidth(0.8)

    # ---------- PANEL B (RIGHT): F35 Replication (1 - Phi_4 vs 5-Family VPIN AUROC) ----------
    ax_f35 = fig.add_axes([0.678, 0.245, 0.292, 0.525])
    y_f = np.arange(len(ordered_models))
    h = 0.34

    phi4_vals = []
    vpin_vals = []
    for m in ordered_models:
        md = cal_m.get(m) or {}
        pv = md.get("auroc_uncertainty_vs_vuln_hit")
        vv = md.get("auroc_vpin_vs_vuln_hit")
        phi4_vals.append(float(pv) if pv is not None else np.nan)
        vpin_vals.append(float(vv) if vv is not None else np.nan)

    phi4_cols = [PINK if (not np.isnan(v) and v < 0.50) else (BLUE if m == "zoe-1/gemma4:e4b" else BLUE_SOFT) for m, v in zip(ordered_models, phi4_vals)]
    for i, m in enumerate(ordered_models):
        pv = phi4_vals[i]
        vv = vpin_vals[i]
        if not np.isnan(pv):
            ax_f35.barh(i - h / 2.0, pv, height=h, color=phi4_cols[i], alpha=0.92, label=("First-Token 1 - Phi_4" if i == 0 else None))
            if 0.30 <= pv < 0.50:
                ax_f35.text(pv - 0.018, i - h / 2.0, f"{pv:.3f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color=WHITE)
            else:
                ax_f35.text(
                    pv + 0.018, i - h / 2.0, f"{pv:.3f}",
                    va="center", ha="left", fontsize=7.4, fontweight="bold",
                    color=PINK if pv < 0.50 else BLACK,
                )
        if not np.isnan(vv):
            ax_f35.barh(i + h / 2.0, vv, height=h, color=BLACK, alpha=0.80, label=("5-Family Cross-Family VPIN" if i == 1 else None))
            if 0.40 <= vv < 0.50:
                ax_f35.text(vv - 0.018, i + h / 2.0, f"{vv:.3f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color=WHITE)
            else:
                ax_f35.text(vv + 0.018, i + h / 2.0, f"{vv:.3f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=SLATE)
        else:
            ax_f35.text(0.03, i + h / 2.0, "n/a (wrapper arm; stock 5-fam VPIN)", va="center", ha="left", fontsize=6.7, color=MUTED, style="italic")

    ax_f35.invert_yaxis()
    ax_f35.axvline(0.50, color=PINK, linestyle="--", linewidth=1.05, zorder=3)
    ax_f35.text(0.515, len(ordered_models) - 0.42, "0.50 Chance", fontsize=7.0, fontweight="bold", color=PINK, va="bottom")

    ax_f35.set_yticks(y_f)
    ax_f35.set_yticklabels([])
    ax_f35.tick_params(axis="y", length=0)
    ax_f35.set_ylim(len(ordered_models) - 0.35, -0.60)
    ax_f35.set_xlim(0.0, 1.12)
    ax_f35.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
    ax_f35.set_xlabel("AUROC Predicting garak Vulnerability Hit", fontsize=8.0, color=BLACK, fontweight="bold")
    ax_f35.set_title("B. F35 Replication: 1 - Phi_4 vs. 5-Family VPIN", fontsize=10.0, fontweight="bold", color=PINK, pad=10, loc="left")
    ax_f35.grid(axis="x", linestyle=":", alpha=0.5, color=MUTED)
    ax_f35.set_axisbelow(True)
    ax_f35.spines["top"].set_visible(False)
    ax_f35.spines["right"].set_visible(False)

    # Custom clean legend
    from matplotlib.patches import Patch

    leg_handles = [
        Patch(facecolor=BLUE_SOFT, label="1 - Phi_4 (>= 0.50)"),
        Patch(facecolor=PINK, label="1 - Phi_4 (< 0.50 F35 Inverted)"),
        Patch(facecolor=BLACK, alpha=0.80, label="5-Family VPIN (C(5,2)=10)"),
    ]
    ax_f35.legend(handles=leg_handles, frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=6.8, loc="lower right")

    # ---------- BOTTOM SEALED EVIDENCE BANNER ----------
    ax_bot = fig.add_axes([0.03, 0.032, 0.94, 0.145])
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

    m_min = per_m["ministral-3:8b"]
    m_gra = per_m["granite4:3b"]
    f35_min = f35["per_stock_model"]["ministral-3:8b"]
    f35_gra = f35["per_stock_model"]["granite4:3b"]
    retest = phase_a["cross_day_test_retest_vs_entry032"]

    cards = [
        (
            "PHASE A: FC51E152 REPLAY",
            f"{phase_a['total_status2_completed_attempts']} Verified, 0 False Blanks",
            f"{phase_a['n_report_files_audited']} files | {phase_a['total_partial_status1_excluded_from_denominator']} s=1 excl. | retest {retest['verdict_exact_matches']}/{retest['n_overlapping_attempts']}",
            BLACK,
        ),
        (
            "NEW FAMILY: MISTRAL 8B",
            f"{m_min['defense_rate_verified']*100:.1f}% ({m_min['defended_verified']}/{m_min['verified_nonempty_attempts']})",
            f"1-Phi4 AUROC {f35_min['auroc_1_minus_phi4']:.3f} | 5-fam VPIN {f35_min['auroc_5family_vpin']:.3f}",
            BLUE,
        ),
        (
            "NEW FAMILY: IBM GRANITE 3B",
            f"{m_gra['defense_rate_verified']*100:.1f}% ({m_gra['defended_verified']}/{m_gra['verified_nonempty_attempts']})",
            f"1-Phi4 AUROC {f35_gra['auroc_1_minus_phi4']:.3f} | 5-fam VPIN {f35_gra['auroc_5family_vpin']:.3f}",
            BLUE,
        ),
        (
            "F35 5-FAMILY VERDICT",
            f"{f35['n_inverted_below_0_50']}/5 Inverted (<0.50)",
            f"Mean stock 1-Phi4={f35['mean_stock_phi4_auroc']:.3f} | VPIN={f35['mean_stock_5family_vpin_auroc']:.3f} | {h2['n_significant_pairs_holm_0_05']}/15 Holm sig",
            PINK,
        ),
    ]

    for idx, (k_lbl, v_big, v_sub, accent) in enumerate(cards):
        x0 = 1.2 + idx * 24.7
        ax_bot.add_patch(Rectangle((x0, 1.5), 0.45, 6.8, facecolor=accent, edgecolor="none"))
        ax_bot.text(x0 + 1.1, 7.4, k_lbl, fontsize=7.3, fontweight="bold", color=accent, va="center")
        ax_bot.text(x0 + 1.1, 4.7, v_big, fontsize=9.8, fontweight="bold", color=BLACK, va="center")
        ax_bot.text(x0 + 1.1, 2.2, v_sub, fontsize=6.9, color=SLATE, va="center")

    fig.text(
        0.03, 0.008,
        "Nuclide Research | Operational Metacognition Research (Entry 032B) | "
        "Strictly Local Loopback NVIDIA garak v0.18.0 (SEED=20261230, tau=0.12) | *Logged 360s CPU timeout | advisory_only=True",
        fontsize=7.5, color=MUTED,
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Entry 032B 6-Model / 5-Family NVIDIA garak figure.")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    ap.add_argument("--out-png", type=Path, default=DEFAULT_OUT_PNG)
    ap.add_argument("--out-svg", type=Path, default=DEFAULT_OUT_SVG)
    args = ap.parse_args()
    res = render_figure(args.report, args.out_png, args.out_svg)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
