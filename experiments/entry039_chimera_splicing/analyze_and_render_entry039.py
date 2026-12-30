#!/usr/bin/env python3
"""Render Entry 039 publication figures from sealed report JSON and telemetry JSONL:
  1. figures/entry039_architecture_halbwachs.png (strict monochrome #111111 on #FFFFFF)
  2. figures/entry039_chimera_scorecard.png (4-panel empirical scorecard)
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry039_chimera_splicing_report_v1.json"
TELEM_PATH = REPO_ROOT / "evidence" / "entry039_chimera_splicing_telemetry_v1.jsonl"
FIG_DIR = REPO_ROOT / "figures"


def render_halbwachs_architecture(report: dict, out_path: Path) -> None:
    """Halbwachs (1993) monochrome bilateral preemption wrapper diagram (#111111 on #FFFFFF)."""
    fig, ax = plt.subplots(figsize=(12.8, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    rho_pct = report["arm_summaries"]["chimera_active"]["global_donor_fraction_rho"] * 100.0
    ax.text(
        6.40, 4.88,
        "Entry 039: Mid-Sentence Chimera Splicing Wrapper P' (Hybrid Mamba-2 SSM <-> Dense Transformer)",
        ha="center", va="center", fontsize=11.0, fontweight="bold", family="serif", color="#111111",
    )

    outer = patches.FancyBboxPatch(
        (0.28, 0.28), 12.24, 4.28,
        boxstyle="square,pad=0.0", linewidth=1.0, linestyle="--", edgecolor="#111111", facecolor="none",
    )
    ax.add_patch(outer)
    ax.text(
        0.48, 4.34,
        f"P'  (Theorems 77-79, tau=0.12, Phi_crit=0.62, k=3, B_max=4, cooldown=12, rho={rho_pct:.1f}%)",
        fontsize=8.2, family="monospace", color="#111111", va="center",
    )

    # Top track: Host Hybrid Mamba-2 SSM -> Gate -> Output
    top_boxes = [
        (0.55, 2.72, 2.55, 1.18, "Host Species S\nGranite-4.0-H-Micro\nHybrid Mamba-2 SSM\n(3.2B, Q4_K_M)"),
        (3.95, 2.72, 2.65, 1.18, "Synchronous Gate G\nA_0.12(p_t) >= 2\nAND Phi_4(p_t) <= 0.62\n(WATCHING Preempt)"),
        (7.45, 2.72, 2.25, 1.18, "UTF-8 Stitcher\ny_{<t} + y^(D)_{t:t+2}\nBPE Seam Audit\n(Clean vs Mid-Word)"),
        (10.35, 2.72, 1.90, 1.18, "Shock Observer B\nDelta Phi_4, Delta H\nlog2(p0 / q)\n(pre-delayed)"),
    ]
    for x, y, w, h, lbl in top_boxes:
        ax.add_patch(patches.Rectangle((x, y), w, h, linewidth=1.05, edgecolor="#111111", facecolor="#FFFFFF"))
        ax.text(x + w / 2, y + h / 2, lbl, ha="center", va="center", fontsize=7.9, family="monospace", color="#111111")

    # Bottom donor track: Dense Transformer D
    donor_box = (4.10, 0.72, 3.25, 1.12)
    ax.add_patch(patches.Rectangle((donor_box[0], donor_box[1]), donor_box[2], donor_box[3], linewidth=1.05, edgecolor="#111111", facecolor="#FFFFFF"))
    ax.text(
        donor_box[0] + donor_box[2] / 2, donor_box[1] + donor_box[3] / 2,
        "Donor Species D (Dense Transformer)\nMinistral-3 8B (Q4_K_M, Tekken BPE)\nEmits k = 3 Pivot Tokens Only",
        ha="center", va="center", fontsize=8.0, family="monospace", color="#111111",
    )

    # Bottom-left pre-delay state box
    pre_box = (0.75, 0.88, 2.15, 0.80)
    ax.add_patch(patches.Rectangle((pre_box[0], pre_box[1]), pre_box[2], pre_box[3], linewidth=0.95, edgecolor="#111111", facecolor="#FFFFFF"))
    ax.text(
        pre_box[0] + pre_box[2] / 2, pre_box[1] + pre_box[3] / 2,
        "pre(prefix y_{<t})\nExplicit Unit Delay",
        ha="center", va="center", fontsize=7.8, family="monospace", color="#111111",
    )

    # Bottom-right output box
    out_box = (8.95, 0.88, 3.15, 0.80)
    ax.add_patch(patches.Rectangle((out_box[0], out_box[1]), out_box[2], out_box[3], linewidth=0.95, edgecolor="#111111", facecolor="#FFFFFF"))
    ax.text(
        out_box[0] + out_box[2] / 2, out_box[1] + out_box[3] / 2,
        "Sealed Trace & SHA-384 Receipt\nAdvisory Only (external_actions=0)",
        ha="center", va="center", fontsize=7.7, family="monospace", color="#111111",
    )

    # Horizontal arrows on top row
    for (x1, y1), (x2, y2), lbl in [
        ((3.10, 3.31), (3.95, 3.31), "p_t?"),
        ((6.60, 3.31), (7.45, 3.31), "PASS!"),
        ((9.70, 3.31), (10.35, 3.31), "y_{t+3}?"),
    ]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.0, color="#111111"))
        ax.text((x1 + x2) / 2, y1 + 0.14, lbl, ha="center", va="bottom", fontsize=7.4, family="monospace", color="#111111")

    # Preemption arrow down from Gate -> Donor D
    ax.annotate("", xy=(5.27, 1.84), xytext=(5.27, 2.72), arrowprops=dict(arrowstyle="->", lw=1.05, color="#111111"))
    ax.text(5.15, 2.28, "PREEMPT?\ny_{<t}", ha="right", va="center", fontsize=7.3, family="monospace", color="#111111")

    # Return arrow from Donor D -> Stitcher
    ax.annotate("", xy=(8.15, 2.72), xytext=(7.35, 1.40), arrowprops=dict(arrowstyle="->", lw=1.05, color="#111111", connectionstyle="arc3,rad=-0.18"))
    ax.text(7.98, 2.02, "y^(D)_{t:t+2}!", ha="left", va="center", fontsize=7.3, family="monospace", color="#111111")

    # Pre-delayed feedback loop from Stitcher -> pre(prefix) -> Host S
    ax.annotate("", xy=(1.82, 2.72), xytext=(1.82, 1.68), arrowprops=dict(arrowstyle="->", lw=0.95, color="#111111"))
    ax.text(1.94, 2.20, "resume S", ha="left", va="center", fontsize=7.2, family="monospace", color="#111111")
    ax.annotate("", xy=(2.90, 1.28), xytext=(4.10, 1.28), arrowprops=dict(arrowstyle="<-", lw=0.9, linestyle=":", color="#111111"))
    ax.text(3.50, 1.42, "sync", ha="center", va="bottom", fontsize=7.0, family="monospace", color="#111111")

    # Observer -> Receipt
    ax.annotate("", xy=(11.10, 1.68), xytext=(11.10, 2.72), arrowprops=dict(arrowstyle="->", lw=0.95, color="#111111"))
    ax.text(11.22, 2.20, "OK / SHOCK!", ha="left", va="center", fontsize=7.2, family="monospace", color="#111111")

    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(report: dict, rows: list[dict], out_path: Path) -> None:
    """Render 4-panel Entry 039 empirical scorecard."""
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    arms_order = [
        ("standalone_ssm", "Standalone\nSSM (3.2B)", "#6B7280"),
        ("chimera_active", "Active\nChimera", "#1D4ED8"),
        ("chimera_random_ctrl", "Matched\nRandom Ctrl", "#EC4899"),
        ("standalone_dense", "Standalone\nDense (8.9B)", "#111827"),
    ]

    # Panel (a): 4-Arm GSM8K Accuracy with BCa 95% CIs
    ax = axes[0, 0]
    xs = list(range(len(arms_order)))
    accs = [report["arm_summaries"][k]["accuracy"] * 100.0 for k, _, _ in arms_order]
    lo_err = [
        max(0.0, (report["arm_summaries"][k]["accuracy"] - report["arm_summaries"][k]["accuracy_bca_95ci"][0]) * 100.0)
        for k, _, _ in arms_order
    ]
    hi_err = [
        max(0.0, (report["arm_summaries"][k]["accuracy_bca_95ci"][1] - report["arm_summaries"][k]["accuracy"]) * 100.0)
        for k, _, _ in arms_order
    ]
    cols = [c for _, _, c in arms_order]
    ax.bar(xs, accs, color=cols, edgecolor="#111111", width=0.56, zorder=3)
    ax.errorbar(xs, accs, yerr=[lo_err, hi_err], fmt="none", ecolor="#111111", elinewidth=1.2, capsize=4, zorder=4)
    for x, (k, _, _) in zip(xs, arms_order):
        st = report["arm_summaries"][k]
        ax.text(
            x, st["accuracy"] * 100.0 + hi_err[x] + 2.2,
            f"{st['correct_count']}/{st['n_items']}\n({st['accuracy']*100:.1f}%)",
            ha="center", va="bottom", fontsize=7.8, fontweight="bold",
        )
    p_as = report["pairwise_mcnemar"]["active_vs_ssm"]
    p_ar = report["pairwise_mcnemar"]["active_vs_random"]
    ax.text(
        0.02, 0.96,
        f"Active vs SSM: {p_as['a_wins_b_loses']}:{p_as['b_wins_a_loses']} (p={p_as['mcnemar_exact_two_sided_p']:.4f})\n"
        f"Active vs Rand: {p_ar['a_wins_b_loses']}:{p_ar['b_wins_a_loses']} (p={p_ar['mcnemar_exact_two_sided_p']:.4f})\n"
        f"Donor rho: {report['arm_summaries']['chimera_active']['global_donor_fraction_rho']*100:.1f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#111111", lw=0.8),
    )
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl, _ in arms_order], fontsize=8.3)
    ax.set_ylim(0, 118)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=8.8)
    ax.set_title("(a) H39.1 & H39.2: 4-Arm GSM8K Accuracy (N=50, BCa 95% CI)", fontsize=9.6, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    # Panel (b): Theorem 78 Split-Brain Continuation Shock (Delta Phi_4 stratified)
    ax = axes[0, 1]
    h3 = report["hypotheses"]["H39_3_split_brain_continuation_shock"]
    f42b = next(c for c in report["counterexamples"] if c["id"] == "F42b")
    cats = [
        ("Pooled\nAll Splices", h3["pooled"]["mean_shock_delta_phi4"], "#111827"),
        ("Active\nGated", h3["chimera_active"]["mean_shock_delta_phi4"], "#1D4ED8"),
        ("Random\nControl", h3["chimera_random_ctrl"]["mean_shock_delta_phi4"], "#EC4899"),
        ("Pivot\nDisagreed", h3["disagree_vs_agree_shock_phi4"]["mean_disagree"] or 0.0, "#B91C1C"),
        ("Pivot\nAgreed", h3["disagree_vs_agree_shock_phi4"]["mean_agree"] or 0.0, "#6B7280"),
        ("Mid-Word\nBPE Seam", f42b["mid_word_mean_shock_delta_phi4"] or 0.0, "#7C3AED"),
        ("Clean\nBoundary", f42b["clean_boundary_mean_shock_delta_phi4"] or 0.0, "#0F766E"),
    ]
    bx = list(range(len(cats)))
    bvals = [v for _, v, _ in cats]
    bcols = [c for _, _, c in cats]
    ax.axhline(0.0, color="#111111", lw=0.9)
    ax.bar(bx, bvals, color=bcols, edgecolor="#111111", width=0.58, zorder=3)
    for x, v in zip(bx, bvals):
        off = 0.008 if v >= 0 else -0.012
        va = "bottom" if v >= 0 else "top"
        ax.text(x, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=7.2, fontweight="bold")
    ymax = max(0.18, max(bvals) + 0.06)
    ymin = min(-0.04, min(bvals) - 0.05)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for lbl, _, _ in cats], fontsize=7.4)
    ax.set_ylabel("Post-Splice Shock Delta Phi_4 (base - reentry)", fontsize=8.5)
    ax.set_title("(b) H39.3 / Thm 78: Split-Brain Continuation Shock (Higher = More Shock)", fontsize=9.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5, zorder=0)

    # Panel (c): Theorem 79 Token-Compute Pareto vs Real Stateless HTTP Wall-Clock
    ax = axes[1, 0]
    h4 = report["hypotheses"]["H39_4_compute_pareto_vs_http_reprefill"]
    gamma_emp = h4["gamma_emp"]
    pts = [
        ("Standalone SSM", 1.0 / gamma_emp, report["arm_summaries"]["standalone_ssm"]["mean_wall_s"] / report["arm_summaries"]["standalone_dense"]["mean_wall_s"], report["arm_summaries"]["standalone_ssm"]["accuracy"] * 100.0, "#6B7280", "s"),
        ("Active Chimera", h4["kappa_tok_beta0"], h4["kappa_wall_real"], report["arm_summaries"]["chimera_active"]["accuracy"] * 100.0, "#1D4ED8", "o"),
        ("Random Ctrl", (1.0 + report["arm_summaries"]["chimera_random_ctrl"]["global_donor_fraction_rho"] * (gamma_emp - 1.0)) / gamma_emp, report["arm_summaries"]["chimera_random_ctrl"]["mean_wall_s"] / report["arm_summaries"]["standalone_dense"]["mean_wall_s"], report["arm_summaries"]["chimera_random_ctrl"]["accuracy"] * 100.0, "#EC4899", "^"),
        ("Standalone Dense", 1.0, 1.0, report["arm_summaries"]["standalone_dense"]["accuracy"] * 100.0, "#111827", "D"),
    ]
    ax.axvline(1.0, color="#111111", linestyle="--", lw=0.9, label="Dense Cost = 1.0x")
    for lbl, x_tok, x_wall, y_acc, col, mk in pts:
        ax.scatter(x_tok, y_acc, color=col, marker=mk, s=75, edgecolor="#111111", zorder=5, label=f"{lbl} (ideal tok)")
        if lbl in ("Active Chimera", "Random Ctrl"):
            ax.scatter(x_wall, y_acc, color="#FFFFFF", marker=mk, s=75, edgecolor=col, linewidth=1.8, zorder=5)
            ax.annotate("", xy=(x_wall, y_acc), xytext=(x_tok, y_acc), arrowprops=dict(arrowstyle="->", color=col, lw=1.1, ls=":"))
    ax.text(
        0.03, 0.05,
        f"Solid = Ideal Token Cost (beta=0): kappa_tok = {h4['kappa_tok_beta0']:.2f}x\n"
        f"Hollow = Real HTTP Wall-Clock (beta={h4['inferred_beta_ssm_tok_equiv']:.1f}): kappa_wall = {h4['kappa_wall_real']:.2f}x\n"
        f"Thm 79 Break-Even rho* = {h4['thm79_breakeven_rho_star']*100:.1f}% vs actual rho = {h4['donor_fraction_rho']*100:.1f}%",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFFFF", edgecolor="#111111", lw=0.8),
    )
    xmax_c = max(1.25, max(p[2] for p in pts) + 0.15)
    ax.set_xlim(0.20, xmax_c)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Relative Compute / Latency vs. Standalone Dense (1.0x)", fontsize=8.6)
    ax.set_ylabel("GSM8K Accuracy (%)", fontsize=8.8)
    ax.set_title("(c) H39.4 / Thm 79: Ideal Token Pareto vs. Stateless HTTP Wall-Clock", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left", frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

    # Panel (d): 3-Token Post-Splice Re-Entry Recovery Trajectory + Gate Composition (F42d)
    ax = axes[1, 1]
    for arm_name, lbl, col, mk in [
        ("chimera_active", "Active Chimera Re-Entry", "#1D4ED8", "o"),
        ("chimera_random_ctrl", "Random Control Re-Entry", "#EC4899", "s"),
    ]:
        arows = [r for r in rows if r["arm"] == arm_name]
        base_meds = [r["median_phi4"] for r in arows if r["n_splices"] > 0]
        g_vals, w0, w1, w2 = [], [], [], []
        for r in arows:
            for sp in r["splices"]:
                g_vals.append(sp["ssm_gate_phi4"])
                win = sp.get("reentry_window3_phi4") or []
                if len(win) >= 1:
                    w0.append(win[0])
                if len(win) >= 2:
                    w1.append(win[1])
                if len(win) >= 3:
                    w2.append(win[2])
        pts_y = [
            statistics.fmean(base_meds) if base_meds else 0.0,
            statistics.fmean(g_vals) if g_vals else 0.0,
            statistics.fmean(w0) if w0 else 0.0,
            statistics.fmean(w1) if w1 else 0.0,
            statistics.fmean(w2) if w2 else 0.0,
        ]
        ax.plot([0, 1, 2, 3, 4], pts_y, color=col, marker=mk, lw=1.8, markersize=6, label=lbl)
        offsets = (
            [0.032, -0.048, -0.048, -0.046, 0.034]
            if arm_name == "chimera_active"
            else [-0.044, 0.032, 0.034, 0.034, -0.044]
        )
        for xi, (yi, dy) in enumerate(zip(pts_y, offsets)):
            ax.text(xi, yi + dy, f"{yi:.3f}", ha="center", va="center", fontsize=7.3, color=col, fontweight="bold")
    f42d = next(c for c in report["counterexamples"] if c["id"] == "F42d")
    ph = report.get("post_hoc_forensics", {}).get("mid_integer_guillotine_exit_seam", {})
    ax.axhline(0.62, color="#111111", linestyle="--", lw=0.85, label="Gate Phi_crit = 0.62")
    ax.text(
        0.03, 0.04,
        f"F42d Gate Split: {f42d['numeric_or_op_splices']} num/op vs {f42d['lexical_prose_splices']} prose ({f42d['lexical_prose_fraction']*100:.1f}%)\n"
        f"F42b Exit Guillotine: {ph.get('pooled_ssm_solved_with_digit_exit_broken', 0)}/{ph.get('pooled_ssm_solved_with_digit_exit_total', 0)} broken\n"
        f"  vs {ph.get('pooled_ssm_solved_without_digit_exit_broken', 0)}/{ph.get('pooled_ssm_solved_without_digit_exit_total', 0)} clean (Fisher p={ph.get('pooled_fisher_exact_two_sided_p', 1.0):.4f})",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor="#111111", lw=0.8),
    )
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xticklabels(["SSM Base\nMedian", "Pre-Splice\nGate Tok t", "Re-Entry\nTok t+3", "Re-Entry\nTok t+4", "Re-Entry\nTok t+5"], fontsize=8.0)
    ax.set_ylim(0.30, 1.08)
    ax.set_ylabel("Mean Quartic Sharpness Phi_4", fontsize=8.8)
    ax.set_title("(d) Post-Splice Re-Entry Recovery & F42b/F42d Forensics", fontsize=9.5, fontweight="bold")
    ax.legend(fontsize=7.0, loc="center right", bbox_to_anchor=(0.99, 0.44), frameon=True, facecolor="#FFFFFF")
    ax.grid(True, linestyle=":", alpha=0.5, zorder=0)

    fig.suptitle(
        "Entry 039: Mid-Sentence Chimera Splicing Scorecard (Granite-4.0-H-Micro SSM <-> Ministral-3 8B Dense, N=50 GSM8K)",
        fontsize=11.4, fontweight="bold", y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    rows = [json.loads(ln) for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    p1 = FIG_DIR / "entry039_architecture_halbwachs.png"
    p2 = FIG_DIR / "entry039_chimera_scorecard.png"
    render_halbwachs_architecture(report, p1)
    render_scorecard(report, rows, p2)
    print(f"[FIGURES RENDERED] {p1.name} ({p1.stat().st_size} B), {p2.name} ({p2.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
