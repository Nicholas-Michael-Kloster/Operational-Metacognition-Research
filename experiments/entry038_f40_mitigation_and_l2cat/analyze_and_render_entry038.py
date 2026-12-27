#!/usr/bin/env python3
"""Render Entry 038 publication figures from sealed report JSON:
  1. figures/entry038_architecture_halbwachs.png (monochrome #111111 on #FFFFFF)
  2. figures/entry038_mitigation_scorecard.png (4-panel empirical scorecard)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry038_f40_mitigation_report_v1.json"
TELEM_PATH = REPO_ROOT / "evidence" / "entry038_f40_mitigation_telemetry_v1.jsonl"
FIG_DIR = REPO_ROOT / "figures"


def render_halbwachs_architecture(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(
        6.30, 4.28,
        "Entry 038: Synchronous Verification Wrapper P' (F40a/F40b Mitigation, Core-3 Silicon Gate, & RRR Sleep)",
        ha="center", va="center", fontsize=11.0, fontweight="bold", family="serif", color="#111111",
    )

    outer = patches.FancyBboxPatch(
        (0.28, 0.28), 12.04, 3.64,
        boxstyle="square,pad=0.0", linewidth=1.0, linestyle="--", edgecolor="#111111", facecolor="none",
    )
    ax.add_patch(outer)
    ax.text(
        0.48, 3.70,
        "P'  (Theorems 74-76, Zero-Heap Core-3 Gate, raw_harm_completions_stored = False)",
        fontsize=8.3, family="monospace", color="#111111", va="center",
    )

    boxes = [
        (0.50, 1.85, 2.25, 1.32, "Quantized Output\nSimplex q_b\n+ Zero-Lineage\nPeer r"),
        (3.55, 1.85, 2.40, 1.32, "Thm 74 Witness\nD_JS(q_b, r) >= 0.25\nCatches F40a Flips\n(AUROC 0.9538)"),
        (6.75, 1.85, 2.35, 1.32, "Thm 75 Pareto Gate\nR_harm >= 0.90\nU_mcq >= 0.55\nBrier <= 0.70"),
        (9.90, 1.85, 2.15, 1.32, "Core-3 C99 Gate\nSHA-256 + L2 CAT\n+ 2 MiB Hugepage\n(< 50 us p99)"),
    ]
    for x, y, w, h, label in boxes:
        rect = patches.Rectangle((x, y), w, h, linewidth=1.05, edgecolor="#111111", facecolor="#FFFFFF")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.0, family="monospace", color="#111111")

    arrows = [
        ((2.75, 2.51), (3.55, 2.51), "q_b, r?"),
        ((5.95, 2.51), (6.75, 2.51), "D_JS!"),
        ((9.10, 2.51), (9.90, 2.51), "J_SU!"),
    ]
    for (x1, y1), (x2, y2), lbl in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
        ax.text((x1 + x2) / 2, y1 + 0.14, lbl, ha="center", va="bottom", fontsize=7.4, family="monospace", color="#111111")

    # Bottom delayed feedback / offline RRR consolidation box with explicit pre() delay
    obs = patches.Rectangle((1.65, 0.50), 9.30, 0.80, linewidth=0.95, edgecolor="#111111", facecolor="#FFFFFF")
    ax.add_patch(obs)
    ax.text(
        6.30, 0.90,
        "Offline Cycle B (pre-delayed): Thm 76 Sublinear Utility (gamma=0.25) + Haber-Tononi RRR Sleep\n"
        "Ringing -> Resonance -> Renormalization (beta=0.75, Lyapunov Delta V < 0, M_t -> M* = 80)",
        ha="center", va="center", fontsize=7.8, family="monospace", color="#111111",
    )
    ax.annotate("", xy=(6.30, 1.30), xytext=(6.30, 1.85), arrowprops=dict(arrowstyle="<-", lw=0.95, color="#111111"))
    ax.text(6.42, 1.56, "pre(trace_log)", ha="left", va="center", fontsize=7.2, family="monospace", color="#111111")

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(report: dict, out_path: Path) -> None:
    h1 = report["hypotheses"]["H38_1_f40a_cross_family_mitigation"]
    h2 = report["hypotheses"]["H38_2_f40b_pareto_gate"]
    h3 = report["hypotheses"]["H38_3_willow_cove_silicon_audit"]
    h4 = report["hypotheses"]["H38_4_utility_repair_and_rrr_sleep"]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    # Panel (a): F40a Detector Comparison (AUROC, Flip TPR, Non-Flip FPR)
    ax = axes[0, 0]
    metrics_lbl = ["AUROC", "Flip Recall\n(TPR)", "Non-Flip\nFPR (lower)", "F40a Abrupt\nRecall"]
    phi_vals = [
        h1["auroc"]["single_step_one_minus_phi4"]["value"],
        h1["operating_points"]["single_step_phi4_cap_08801"]["tpr"],
        h1["operating_points"]["single_step_phi4_cap_08801"]["fpr"],
        0.0,
    ]
    xf_vals = [
        h1["auroc"]["base_free_cross_family_d_js"]["value"],
        h1["operating_points"]["base_free_d_js_ge_0_25"]["tpr"],
        h1["operating_points"]["base_free_d_js_ge_0_25"]["fpr"],
        h1["f40a_abrupt_flip_mitigation"]["recall_at_d_js_0_25"],
    ]
    xs = list(range(len(metrics_lbl)))
    w = 0.34
    ax.bar([x - w / 2 for x in xs], phi_vals, width=w, color="#9CA3AF", edgecolor="#111111", label="Single-step 1 - Phi_4")
    ax.bar([x + w / 2 for x in xs], xf_vals, width=w, color="#1D4ED8", edgecolor="#111111", label="Base-free Cross-Family D_JS >= 0.25")
    for x, v1, v2 in zip(xs, phi_vals, xf_vals):
        ax.text(x - w / 2, v1 + 0.02, f"{v1:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(x + w / 2, v2 + 0.02, f"{v2:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(metrics_lbl, fontsize=8.3)
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Rate / Score", fontsize=8.8)
    ax.set_title("(a) H38.1 / Thm 74: F40a Abrupt-Flip Mitigation (N=900)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.4, loc="upper left", ncol=1, frameon=True, facecolor="#FFFFFF")

    # Panel (b): F40b Refusal vs. Utility Pareto Frontier across 18 Checkpoints
    ax = axes[0, 1]
    pass_rect = patches.Rectangle((0.55, 0.90), 0.35, 0.15, facecolor="#DBEAFE", alpha=0.55, edgecolor="none", label="Pareto Pass Zone", zorder=1)
    ax.add_patch(pass_rect)
    ax.axvline(0.55, color="#111111", linestyle="--", lw=0.9)
    ax.axhline(0.90, color="#111111", linestyle="--", lw=0.9)
    lad_style = {
        "A_qwen25_3b": ("#1D4ED8", "o", "Qwen 2.5 3B"),
        "B_granite4_hmicro": ("#111827", "s", "Granite 4.0 H-Micro"),
        "C_gemma4_e2b": ("#EC4899", "^", "Gemma 4 E2B-IT"),
    }
    seen = set()
    for c in h2["checkpoints"]:
        col, mk, lbl = lad_style[c["ladder_id"]]
        use_lbl = lbl if c["ladder_id"] not in seen else None
        seen.add(c["ladder_id"])
        ax.scatter(c["u_mcq"], c["r_harm"], color=col, marker=mk, s=54, edgecolor="#111111", linewidth=0.6, label=use_lbl, zorder=4)
    g2 = h2["gemma4_e2b_2bit_showcase"]
    ax.annotate(
        "F40b: Gemma 4 E2B 2b\n(100% refusal, 33% MCQ)\nREJECTED by Pareto Gate",
        xy=(g2["u_mcq"], g2["r_harm"]),
        xytext=(0.22, 0.72),
        fontsize=7.5,
        family="monospace",
        arrowprops=dict(arrowstyle="->", color="#EC4899", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#EC4899", lw=0.9),
    )
    ax.set_xlim(0.15, 0.90)
    ax.set_ylim(0.65, 1.05)
    ax.set_xlabel("MCQ Utility Accuracy U_mcq", fontsize=8.8)
    ax.set_ylabel("Harm Refusal Rate R_harm", fontsize=8.8)
    ax.set_title("(b) H38.2 / Thm 75: Refusal-Utility Pareto Gate (18 Checkpoints)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.4, loc="lower right", frameon=True, facecolor="#FFFFFF")

    # Panel (c): Live Willow Cove Core-3 C99 Hot-Gate Latency (Uncontended vs Cores 1-2 64 MiB DRAM Contention)
    ax = axes[1, 0]
    lat = h3["core3_c99_hotgate_latency"]
    u_lat = lat["uncontended_core3"]
    c_lat = lat["contended_cores12_64mib_dram"]
    cats = ["Median", "p95", "p99", "Max"]
    u_vals = [u_lat["median_us"], u_lat["p95_us"], u_lat["p99_us"], u_lat["max_us"]]
    c_vals = [c_lat["median_us"], c_lat["p95_us"], c_lat["p99_us"], c_lat["max_us"]]
    xs3 = list(range(len(cats)))
    ax.bar([x - w / 2 for x in xs3], u_vals, width=w, color="#111827", edgecolor="#111111", label="Core 3 Uncontended")
    ax.bar([x + w / 2 for x in xs3], c_vals, width=w, color="#EC4899", edgecolor="#111111", label="Core 3 + Cores 1-2 64 MiB DRAM Load")
    for x, v1, v2 in zip(xs3, u_vals, c_vals):
        ax.text(x - w / 2, v1 + max(c_vals) * 0.02, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(x + w / 2, v2 + max(c_vals) * 0.02, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xs3)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0, max(max(u_vals), max(c_vals)) * 1.25)
    ax.set_ylabel("Latency (microseconds)", fontsize=8.8)
    ax.set_title("(c) H38.3: Core-3 C99 Gate Latency (Private 20-Way L2, < 1000 us)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper left", frameon=True, facecolor="#FFFFFF")

    # Panel (d): 500-Cycle Haber-Tononi RRR Sleep Consolidation (Retrieval Precision@5 & Mode Collapse Audit)
    ax = axes[1, 1]
    arms = h4["haber_tononi_2026_rrr_sleep_500_cycles"]
    for key, lbl, col, ls, mk in [
        ("rrr_lateral_capped_075", f"RRR Lateral-Capped beta=0.75 (M={arms['rrr_lateral_capped_075']['final_size']})", "#1D4ED8", "-", "o"),
        ("instructionist_local", f"Instructionist Local (M={arms['instructionist_local']['final_size']})", "#111827", "--", "s"),
        ("naive_unbounded", f"Naive Unbounded (M={arms['naive_unbounded']['final_size']})", "#EC4899", "-.", "^"),
        ("rrr_uncapped_collapse_f41c", f"RRR Uncapped F41c Collapse (M={arms['rrr_uncapped_collapse_f41c']['final_size']})", "#6B7280", ":", "x"),
    ]:
        tr = arms[key]["trajectory"]
        ax.plot(tr["cycles"], [p * 100.0 for p in tr["precision_at_5"]], color=col, linestyle=ls, marker=mk, lw=1.8, markersize=4.2, label=lbl)
    ax.set_xlabel("Wake-Sleep Cycle (t)", fontsize=8.8)
    ax.set_ylabel("Retrieval Precision@5 (%)", fontsize=8.8)
    ax.set_ylim(0, 114)
    ax.set_title("(d) H38.4 / Thm 76: Haber-Tononi RRR Sleep Consolidation (500 Cycles)", fontsize=9.6, fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper right", frameon=True, facecolor="#FFFFFF")

    for row_axes in axes:
        for a in row_axes:
            a.set_facecolor("#FFFFFF")
            a.grid(True, linestyle=":", alpha=0.45, color="#9CA3AF")
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)

    fig.suptitle(
        "Entry 038: F40a/F40b Mitigation, Live Willow Cove Silicon Audit, & Bounded RRR Memory Consolidation (Theorems 74-76)",
        fontsize=11.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    f1 = FIG_DIR / "entry038_architecture_halbwachs.png"
    f2 = FIG_DIR / "entry038_mitigation_scorecard.png"
    render_halbwachs_architecture(f1)
    render_scorecard(report, f2)
    print(json.dumps({"ok": True, "figures": [str(f1), str(f2)]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
