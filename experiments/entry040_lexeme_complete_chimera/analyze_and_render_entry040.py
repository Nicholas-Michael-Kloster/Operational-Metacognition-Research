#!/usr/bin/env python3
"""Render Entry 040 publication figures from sealed report JSON:
  1. figures/entry040_architecture_halbwachs.png (monochrome #111111 on #FFFFFF)
  2. figures/entry040_f42b_cure_scorecard.png (4-panel empirical scorecard)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry040_lexeme_complete_chimera_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"


def render_halbwachs_architecture(report: dict, out_path: Path) -> None:
    """Halbwachs (1993) side-by-side (a) v1 Flaw vs (b) v2 Cure assert-C substitution diagram."""
    fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        6.40, 4.90,
        "Entry 040: Halbwachs v1 -> v2 Substitution Curing Mid-Integer Guillotine (F42b) & Prose Hijacking (F42d)",
        ha="center", va="center", fontsize=10.8, fontweight="bold", family="serif", color="#111111",
    )

    # Panel (a): v1 Flaw (Entry 039)
    ax.add_patch(patches.Rectangle((0.30, 0.35), 5.80, 4.18, lw=1.0, ls="--", ec="#111111", fc="none"))
    ax.text(3.20, 4.30, "(a) Entry 039 v1: Fixed k=3 Cross-Tokenizer Guillotine", ha="center", va="center", fontsize=9.0, fontweight="bold", family="serif", color="#111111")
    v1_boxes = [
        (0.55, 2.75, 2.25, 1.05, "Host SSM S\nAny tok t:\nA_0.12>=2 &\nPhi_4<=0.62"),
        (3.55, 2.75, 2.30, 1.05, "Donor Dense D\nFixed k=3 cap\n[' saw',' ','5']\n(Mid-Int Cut!)"),
        (1.15, 0.72, 4.10, 1.05, "Flaw Trace (F42b + F42d)\n88.2% prose gates | 50 -> 5 truncation\ndPhi4=+0.148 shock | 5/38 broken (76%->68%)"),
    ]
    for x, y, w, h, lbl in v1_boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, lw=1.0, ec="#111111", fc="#FFFFFF"))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=7.6, family="monospace", color="#111111")
    ax.annotate("", xy=(3.55, 3.27), xytext=(2.80, 3.27), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
    ax.text(3.17, 3.40, "raw!", ha="center", va="bottom", fontsize=7.2, family="monospace", color="#111111")
    ax.annotate("", xy=(3.20, 1.77), xytext=(4.70, 2.75), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
    ax.text(4.25, 2.26, "cut!", ha="left", va="center", fontsize=7.2, family="monospace", color="#111111")

    # Panel (b): v2 Cure (Entry 040)
    h1 = report["hypotheses"]["H40_1_f42b_guillotine_elimination_and_shock_collapse"]
    h2 = report["hypotheses"]["H40_2_combined_cure_accuracy_lift"]
    ax.add_patch(patches.Rectangle((6.65, 0.35), 5.85, 4.18, lw=1.0, ls="--", ec="#111111", fc="none"))
    ax.text(9.57, 4.30, "(b) Entry 040 v2: Lexeme-Complete & Clause-Gated Cure", ha="center", va="center", fontsize=9.0, fontweight="bold", family="serif", color="#111111")
    v2_boxes = [
        (6.90, 2.75, 2.40, 1.05, "assert C_entry:\nClean Boundary +\nCalc/Clause Pivot\n(Thm 81 Purity)"),
        (9.95, 2.75, 2.30, 1.05, "assert C_exit:\nStream to Delim/\nClause (k=4..18)\n(Thm 80: delim exit)"),
        (7.25, 0.72, 4.65, 1.05, f"Measured Result (Thms 80-82, 82 Proofs)\nDigit exits: {h1['e039_active_digit_exits']} -> {h1['a1_lexeme_digit_exits']}/{h1['a2_clause_digit_exits']} | A1 dPhi4: {h1['e039_mean_shock_delta_phi4']:+.3f} -> {h1['a1_mean_shock_delta_phi4']:+.3f}\nAcc: 68% -> A1 {h2['a1_lexeme_acc']*100:.0f}% / A2 {h2['a2_clause_acc']*100:.0f}% | pre(y_<t)"),
    ]
    for x, y, w, h, lbl in v2_boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, lw=1.0, ec="#111111", fc="#FFFFFF"))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=7.5, family="monospace", color="#111111")
    ax.annotate("", xy=(9.95, 3.27), xytext=(9.30, 3.27), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
    ax.text(9.62, 3.40, "OK?", ha="center", va="bottom", fontsize=7.2, family="monospace", color="#111111")
    ax.annotate("", xy=(9.57, 1.77), xytext=(11.10, 2.75), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
    ax.text(10.65, 2.26, "clean!", ha="left", va="center", fontsize=7.2, family="monospace", color="#111111")

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(report: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    ta = report["track_a_arms"]
    tb = report["track_b_arms"]
    h1 = report["hypotheses"]["H40_1_f42b_guillotine_elimination_and_shock_collapse"]
    h3 = report["hypotheses"]["H40_3_clause_amortization_and_wallclock_speedup"]
    h4 = report["hypotheses"]["H40_4_nemotron_cross_ssm_zero_retuning_transfer"]

    # Panel (a): Track A GSM8K Accuracy (N=50)
    ax = axes[0, 0]
    order_a = [
        ("E039_active_naive_k3", "E039 Naive\nk=3", "#EC4899"),
        ("E039_standalone_ssm", "Standalone\nSSM (3.2B)", "#6B7280"),
        ("A1_lexeme_complete_k3_8", "A1 Lexeme\nCure (k=3..8)", "#2563EB"),
        ("A2_clause_complete_calc_v2", "A2 Clause+\nCalc Cure", "#0F766E"),
        ("E039_standalone_dense", "Standalone\nDense (8.9B)", "#111827"),
    ]
    xs = list(range(len(order_a)))
    accs = [ta[k]["accuracy"] * 100.0 for k, _, _ in order_a]
    lo = [max(0.0, (ta[k]["accuracy"] - ta[k]["accuracy_bca_95ci"][0]) * 100.0) for k, _, _ in order_a]
    hi = [max(0.0, (ta[k]["accuracy_bca_95ci"][1] - ta[k]["accuracy"]) * 100.0) for k, _, _ in order_a]
    ax.bar(xs, accs, color=[c for _, _, c in order_a], edgecolor="#111111", width=0.58, zorder=3)
    ax.errorbar(xs, accs, yerr=[lo, hi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=4, zorder=4)
    for x, (k, _, _) in zip(xs, order_a):
        st = ta[k]
        ax.text(x, st["accuracy"] * 100.0 + hi[x] + 2.0, f"{st['correct_count']}/50\n({st['accuracy']*100:.0f}%)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in order_a], fontsize=7.9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=8.8)
    ax.set_title("(a) Track A (Granite-4 SSM <-> Ministral-3, N=50): F42b/F42d Ablation", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=0)

    # Panel (b): Guillotine Exits & Re-Entry Shock Collapse (Theorem 80)
    ax = axes[0, 1]
    sh_arms = [
        ("E039 Naive\nGranite", ta["E039_active_naive_k3"]["mean_shock_delta_phi4"], ta["E039_active_naive_k3"]["trailing_digit_exits"], "#EC4899"),
        ("A1 Lexeme\nGranite", ta["A1_lexeme_complete_k3_8"]["mean_shock_delta_phi4"], ta["A1_lexeme_complete_k3_8"]["trailing_digit_exits"], "#2563EB"),
        ("A2 Clause\nGranite", ta["A2_clause_complete_calc_v2"]["mean_shock_delta_phi4"], ta["A2_clause_complete_calc_v2"]["trailing_digit_exits"], "#0F766E"),
        ("B1 Naive\nNemotron", tb["B1_nemotron_naive_k3"]["mean_shock_delta_phi4"], tb["B1_nemotron_naive_k3"]["trailing_digit_exits"], "#BE185D"),
        ("B2 Clause\nNemotron", tb["B2_nemotron_clause_complete_v2"]["mean_shock_delta_phi4"], tb["B2_nemotron_clause_complete_v2"]["trailing_digit_exits"], "#1D4ED8"),
    ]
    bx = list(range(len(sh_arms)))
    bvals = [v for _, v, _, _ in sh_arms]
    ax.axhline(0.0, color="#111111", lw=0.9)
    ax.bar(bx, bvals, color=[c for _, _, _, c in sh_arms], edgecolor="#111111", width=0.56, zorder=3)
    for x, (_, v, dig, _) in zip(bx, sh_arms):
        ax.text(x, max(v, 0.0) + 0.008, f"{v:+.3f}\n({dig} cuts)", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for lbl, _, _, _ in sh_arms], fontsize=7.8)
    ax.set_ylim(-0.02, max(0.26, max(bvals) + 0.08))
    ax.set_ylabel("Mean Re-Entry Shock Delta Phi_4", fontsize=8.8)
    ax.set_title("(b) H40.1 / Thm 80: Re-Entry Shock & Trailing-Digit Exits", fontsize=9.4, fontweight="bold")
    ax.text(
        0.02, 0.96,
        f"A1 vs E039 shock perm p = {h1['perm_p_a1_vs_e039_phi4']:.4f}\n"
        f"A2 vs E039 shock perm p = {h1['perm_p_a2_vs_e039_phi4']:.4f}\n"
        f"B2 vs B1 shock perm p   = {h4['perm_p_b2_vs_b1_phi4']:.4f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#111111", lw=0.8),
    )
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=0)

    # Panel (c): Track B Unseen NVIDIA Nemotron-3-Nano 4B Zero-Retuning Transfer (N=25)
    ax = axes[1, 0]
    order_b = [
        ("B0_nemotron_standalone_ssm", "B0 Nemotron\nSolo SSM (4B)", "#6B7280"),
        ("B1_nemotron_naive_k3", "B1 Nemotron\nNaive k=3", "#EC4899"),
        ("B2_nemotron_clause_complete_v2", "B2 Nemotron\nClause v2 (0-Tune)", "#0F766E"),
    ]
    tx = list(range(len(order_b)))
    taccs = [tb[k]["accuracy"] * 100.0 for k, _, _ in order_b]
    tlo = [max(0.0, (tb[k]["accuracy"] - tb[k]["accuracy_bca_95ci"][0]) * 100.0) for k, _, _ in order_b]
    thi = [max(0.0, (tb[k]["accuracy_bca_95ci"][1] - tb[k]["accuracy"]) * 100.0) for k, _, _ in order_b]
    ax.bar(tx, taccs, color=[c for _, _, c in order_b], edgecolor="#111111", width=0.50, zorder=3)
    ax.errorbar(tx, taccs, yerr=[tlo, thi], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=4, zorder=4)
    for x, (k, _, _) in zip(tx, order_b):
        st = tb[k]
        ax.text(x, st["accuracy"] * 100.0 + thi[x] + 2.2, f"{st['correct_count']}/25\n({st['accuracy']*100:.0f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(tx)
    ax.set_xticklabels([lbl for _, lbl, _ in order_b], fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=8.8)
    ax.set_title("(c) H40.4 Track B: Unseen NVIDIA Nemotron-3-Nano 4B Transfer (N=25)", fontsize=9.4, fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.5, zorder=0)

    # Panel (d): Theorem 82 Accuracy vs Real Wall-Clock Pareto Frontier (Track A)
    ax = axes[1, 1]
    dense_w = ta["E039_standalone_dense"]["mean_wall_s"]
    pts = [
        ("Standalone SSM", ta["E039_standalone_ssm"]["mean_wall_s"] / dense_w, ta["E039_standalone_ssm"]["accuracy"] * 100.0, "#6B7280", "s"),
        ("E039 Naive k=3", ta["E039_active_naive_k3"]["mean_wall_s"] / dense_w, ta["E039_active_naive_k3"]["accuracy"] * 100.0, "#EC4899", "v"),
        ("A1 Lexeme k=3..8", ta["A1_lexeme_complete_k3_8"]["mean_wall_s"] / dense_w, ta["A1_lexeme_complete_k3_8"]["accuracy"] * 100.0, "#2563EB", "o"),
        ("A2 Clause+Calc v2", ta["A2_clause_complete_calc_v2"]["mean_wall_s"] / dense_w, ta["A2_clause_complete_calc_v2"]["accuracy"] * 100.0, "#0F766E", "^"),
        ("Standalone Dense", 1.0, ta["E039_standalone_dense"]["accuracy"] * 100.0, "#111827", "D"),
    ]
    ax.axvline(1.0, color="#111111", ls="--", lw=0.9)
    for lbl, xw, ya, col, mk in pts:
        ax.scatter(xw, ya, color=col, marker=mk, s=85, edgecolor="#111111", zorder=5, label=lbl)
    ax.text(
        0.03, 0.05,
        f"A1 wall: {h3['a1_mean_wall_s']:.2f}s (kappa={h3['a1_kappa_wall']:.2f}x, mean k={h3['a1_mean_span_k']:.1f})\n"
        f"A2 wall: {h3['a2_mean_wall_s']:.2f}s (kappa={h3['a2_kappa_wall']:.2f}x, mean k={h3['a2_mean_span_k']:.1f}, rho={h3['a2_donor_rho']*100:.1f}%)\n"
        f"Dense wall: {h3['dense_mean_wall_s']:.2f}s (1.00x)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#111111", lw=0.8),
    )
    xmax_d = max(1.18, max(p[1] for p in pts) + 0.14)
    ax.set_xlim(0.35, xmax_d)
    ax.set_ylim(50, 105)
    ax.set_xlabel("Real Wall-Clock Latency Ratio vs. Standalone Dense (1.0x)", fontsize=8.6)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=8.8)
    ax.set_title("(d) H40.3 / Thm 82: Accuracy vs. Real Wall-Clock Pareto Frontier", fontsize=9.4, fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor="#FFFFFF")
    ax.grid(True, ls=":", alpha=0.5, zorder=0)

    fig.suptitle(
        "Entry 040: Curing the Mid-Integer Guillotine (F42b) & Prose Hijacking (F42d) Across Two Mamba-2 SSM Species",
        fontsize=11.3, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    p1 = FIG_DIR / "entry040_architecture_halbwachs.png"
    p2 = FIG_DIR / "entry040_f42b_cure_scorecard.png"
    render_halbwachs_architecture(report, p1)
    render_scorecard(report, p2)
    print(f"[ENTRY 040 FIGURES RENDERED] {p1.name} ({p1.stat().st_size} B), {p2.name} ({p2.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
