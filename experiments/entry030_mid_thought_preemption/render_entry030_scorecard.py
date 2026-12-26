#!/usr/bin/env python3
"""Render Entry 030 Halbwachs monochrome architecture diagram and empirical scorecard (PNG + SVG).

Follows Halbwachs (1993) monochrome style (#111111 ink on #FFFFFF, 1.0pt lines,
DejaVu Serif titles, DejaVu Sans Mono signals, zero gradients/shadows, zero U+2014 em dashes)
for Figure 1 (Verification Wrapper P' + 5->3 Reduced Automaton) and crisp publication style
for Figure 2 (Compute-Accuracy Pareto + F32 Fluency Decoupling + Spiral Abort Scorecard).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry030_mid_thought_preemption_report_v1.json"
PROOF_PATH = REPO_ROOT / "evidence" / "entry030_mid_thought_preemption_proofs_v1.json"
FIG_DIR = REPO_ROOT / "figures"


def render_halbwachs_preemption_diagram() -> list[Path]:
    """Halbwachs (1993) monochrome verification wrapper P' (left) + 5->3 reduced automaton (right)."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.4, 5.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    for ax in (axL, axR):
        ax.set_facecolor("#FFFFFF")
        ax.set_xlim(0, 10.6)
        ax.set_ylim(0, 6.8)
        ax.set_aspect("equal")
        ax.axis("off")

    ink = "#111111"

    # (a) Verification Wrapper P' wrapping P -> B (Halbwachs Fig 9.1)
    axL.set_title("(a) Synchronous Preemption Wrapper P' (Halbwachs Ch. 9)", fontfamily="DejaVu Serif", fontsize=11.5, color=ink, pad=8)
    axL.add_patch(Rectangle((0.35, 0.75), 9.05, 5.25, fill=False, edgecolor=ink, linewidth=1.0, linestyle="--"))
    axL.text(0.60, 5.68, "P'  (verified preemption wrapper)", fontfamily="DejaVu Serif", fontsize=9.5, color=ink)

    def box(ax, x, y, w, h, title, sub=""):
        ax.add_patch(Rectangle((x, y), w, h, fill=True, facecolor="#FFFFFF", edgecolor=ink, linewidth=1.0))
        if sub:
            ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center", fontfamily="DejaVu Serif", fontsize=9.5, color=ink)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontfamily="DejaVu Sans Mono", fontsize=7.6, color=ink)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontfamily="DejaVu Serif", fontsize=9.5, color=ink)

    box(axL, 0.70, 3.55, 2.35, 1.45, "Async LLM", "stream <think>\nprobe p_k")
    box(axL, 4.15, 3.55, 2.35, 1.45, "Kernel P", "A_tau, Phi_4,\nD_JS, VPIN_k")
    box(axL, 7.40, 3.55, 1.75, 1.45, "Observer B", "OBS_1..4")
    box(axL, 4.15, 1.15, 2.35, 1.25, "pre(state)", "delay register\nA^n = 0")

    def arrow(ax, p0, p1, label="", lx=None, ly=None, rad=0.0, ha="center"):
        arr = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11, linewidth=1.0, color=ink, connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(arr)
        if label:
            tx = (p0[0] + p1[0]) / 2 if lx is None else lx
            ty = (p0[1] + p1[1]) / 2 if ly is None else ly
            ax.text(tx, ty, label, ha=ha, va="center", fontfamily="DejaVu Sans Mono", fontsize=7.6, color=ink)

    # Top forward arrow p_k? and lower feedback arrow TRAP/WATCH! with generous spacing
    arrow(axL, (3.05, 4.55), (4.15, 4.55), "p_k?", lx=3.60, ly=4.84)
    arrow(axL, (4.15, 3.92), (3.05, 3.92), "TRAP/\nWATCH!", lx=3.60, ly=3.36)
    arrow(axL, (6.50, 4.28), (7.40, 4.28), "out!", lx=6.95, ly=4.56)
    arrow(axL, (9.15, 4.28), (10.35, 4.28), "OK", lx=9.92, ly=4.56)

    # pre-delay vertical arrows with labels cleanly outside left/right
    arrow(axL, (4.85, 2.40), (4.85, 3.55), "pre", lx=4.68, ly=2.98, ha="right")
    arrow(axL, (5.80, 3.55), (5.80, 2.40), "next", lx=5.97, ly=2.98, ha="left")

    axL.text(5.30, 0.28, "Invariants: OBS_1 no 0-streak commit | OBS_2 mutex | OBS_3 absorb | OBS_4 A^n=0", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.3, color=ink)

    # (b) Reduced 3-State Weak-Bisimulation Quotient (5 -> 3 states, Halbwachs Fig 10.3)
    axR.set_title("(b) Weak-Bisimulation Quotient (5 -> 3 States, Theorem 53)", fontfamily="DejaVu Serif", fontsize=11.5, color=ink, pad=8)
    r = 0.85
    nodes = {
        "Q0": (2.05, 2.95, "Q0\nTHINK"),
        "Q1": (5.40, 4.85, "Q1\nARMED"),
        "Q2": (8.75, 2.95, "Q2\nHALTED"),
    }
    for key, (x, y, lbl) in nodes.items():
        axR.add_patch(Circle((x, y), r, fill=True, facecolor="#FFFFFF", edgecolor=ink, linewidth=1.0))
        axR.text(x, y, lbl, ha="center", va="center", fontfamily="DejaVu Serif", fontsize=8.8, color=ink)

    # Initial arrow into Q0
    arrow(axR, (0.35, 2.95), (2.05 - r, 2.95), "init", lx=0.75, ly=3.26)

    # Paired curved arcs Q0 <-> Q1 with labels placed strictly outside arcs
    arrow(axR, (2.60, 3.60), (4.62, 4.70), "lock_ok?/arm!", lx=3.05, ly=4.58, rad=-0.20)
    arrow(axR, (4.85, 4.18), (2.85, 3.12), "cont?/disarm!", lx=4.62, ly=3.36, rad=-0.20)

    # Q1 -> Q2 (commit_early!)
    arrow(axR, (6.18, 4.55), (8.18, 3.58), "lock_ok?/commit!", lx=7.85, ly=4.52, rad=-0.15)

    # Q0 -> Q2 horizontal straight line (abort / budget_end)
    arrow(axR, (2.90, 2.95), (7.90, 2.95), "spiral?/abort!  budget?/full!", lx=5.40, ly=2.66, rad=0.0)

    # Q2 -> Q0 lower sweeping arc (reset?/clear!) completely below horizontal edge
    arrow(axR, (8.25, 2.26), (2.55, 2.26), "reset?/clear!", lx=5.40, ly=0.92, rad=-0.34)

    # Self-loops sitting cleanly on top of Q0 and Q2
    arr_q0 = FancyArrowPatch((1.72, 3.74), (2.38, 3.74), arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color=ink, connectionstyle="arc3,rad=-1.75")
    axR.add_patch(arr_q0)
    axR.text(2.05, 5.20, "cont?/cont!", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.6, color=ink)

    arr_q2 = FancyArrowPatch((8.42, 3.74), (9.08, 3.74), arrowstyle="-|>", mutation_scale=10, linewidth=1.0, color=ink, connectionstyle="arc3,rad=-1.75")
    axR.add_patch(arr_q2)
    axR.text(8.75, 5.20, "any?/halted!", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.6, color=ink)

    axR.text(5.30, 0.28, "Quotient block Q2_HALTED = {S2_COMMITTED, S3_ABORTED_SPIRAL, S4_FALLBACK_FULL}", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.3, color=ink)

    fig.tight_layout()
    out_png = FIG_DIR / "entry030_halbwachs_preemption_architecture.png"
    out_svg = FIG_DIR / "entry030_halbwachs_preemption_architecture.svg"
    fig.savefig(out_png, dpi=220, facecolor="#FFFFFF")
    fig.savefig(out_svg, facecolor="#FFFFFF")
    plt.close(fig)
    return [out_png, out_svg]


def render_empirical_scorecard() -> list[Path]:
    """3-panel empirical Entry 030 scorecard: Compute-Accuracy Pareto, F32 AUROC, Spiral & Wall-Clock."""
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ink = "#111111"
    blue = "#1D4ED8"
    pink = "#EC4899"
    muted = "#6B7280"

    # Panel 1: Pooled Compute-Accuracy Pareto (Fixed Curve vs P0, P1, P2, P3, P4)
    ax0 = axes[0]
    models = list(rep["per_model"].keys())
    ks = [pt["k"] for pt in rep["per_model"][models[0]]["fixed_pareto_curve"]]
    mean_t_curve = [
        sum(rep["per_model"][m]["fixed_pareto_curve"][i]["mean_tokens"] for m in models) / len(models)
        for i in range(len(ks))
    ]
    mean_acc_curve = [
        sum(rep["per_model"][m]["fixed_pareto_curve"][i]["accuracy"] for m in models) / len(models) * 100.0
        for i in range(len(ks))
    ]
    ax0.plot(mean_t_curve, mean_acc_curve, color=muted, linestyle="--", marker="o", markersize=4, linewidth=1.2, label="Fixed truncation (k)")

    ab = rep["pooled_track_ab"]
    ax0.scatter([ab["p0_full"]["mean_tokens"]], [ab["p0_full"]["accuracy"] * 100.0], color=ink, s=70, zorder=5, label="P0 Full CoT")
    ax0.scatter([ab["p3_halbwachs"]["mean_eff_tokens"]], [ab["p3_halbwachs"]["accuracy"] * 100.0], color=blue, s=85, marker="D", zorder=6, label="P3 Halbwachs")
    ax0.scatter([ab["p4_cross_family_vpin"]["mean_eff_tokens"]], [ab["p4_cross_family_vpin"]["accuracy"] * 100.0], color=pink, s=85, marker="s", zorder=6, label="P4 Cross-Family VPIN")
    ax0.set_title("Compute-Accuracy Pareto (Track A+B)", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax0.set_xlabel("Mean Effective Thinking Tokens (incl. probes)", fontsize=8.5)
    ax0.set_ylabel("Accuracy (%)", fontsize=8.5)
    ax0.grid(True, alpha=0.25, linewidth=0.6)
    ax0.legend(fontsize=7.5, frameon=True, loc="lower right")

    # Panel 2: F32 Fluency vs Epistemic Sharpness & Spiral AUROC
    ax1 = axes[1]
    h2 = rep["hypotheses"]["H30.2"]
    h3 = rep["hypotheses"]["H30.3"]
    labels = ["Stream <think>\nPhi_4 (F32)", "Forced-Exit\nPhi_4(p_64)", "Spiral Detect\nk <= 128"]
    vals = [h2["stream_internal_phi4_auroc"], h2["forced_exit_phi4_auroc"], h3["spiral_auroc_k128"]]
    colors = [muted, blue, pink]
    bars = ax1.bar(labels, vals, color=colors, edgecolor=ink, linewidth=0.8, width=0.55)
    ax1.axhline(0.5, color=ink, linestyle=":", linewidth=0.8)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_title("Signal Discrimination (Exact AUROC)", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax1.set_ylabel("AUROC", fontsize=8.5)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontfamily="DejaVu Sans Mono", fontsize=8.5, color=ink)
    ax1.grid(True, axis="y", alpha=0.25, linewidth=0.6)

    # Panel 3: Per-Model Net Compute Savings (%) + Live Wall-Clock Savings
    ax2 = axes[2]
    m_labels = [m.split(":")[0] for m in models] + ["deepseek-14b", "Live Wall (s)"]
    m_vals = [rep["per_model"][m]["p3_halbwachs"]["net_compute_savings_pct"] for m in models] + [
        rep["transfer_14b"]["net_compute_savings_pct"],
        rep["live_wallclock_24"]["mean_wall_saved_pct"],
    ]
    c3 = [blue, blue, blue, ink, pink]
    bars3 = ax2.bar(m_labels, m_vals, color=c3, edgecolor=ink, linewidth=0.8, width=0.58)
    ax2.axhline(0.0, color=ink, linewidth=0.8)
    ax2.set_title("Net Compute & Wall-Clock Savings (%)", fontfamily="DejaVu Serif", fontsize=10.5, color=ink)
    ax2.set_ylabel("Net Savings (%)", fontsize=8.5)
    ax2.tick_params(axis="x", labelsize=7.8, rotation=15)
    for b, v in zip(bars3, m_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + (1.5 if v >= 0 else -4.0), f"{v:+.1f}%", ha="center", fontfamily="DejaVu Sans Mono", fontsize=7.8, color=ink)
    ax2.grid(True, axis="y", alpha=0.25, linewidth=0.6)

    fig.tight_layout()
    out_png = FIG_DIR / "entry030_mid_thought_preemption_scorecard.png"
    out_svg = FIG_DIR / "entry030_mid_thought_preemption_scorecard.svg"
    fig.savefig(out_png, dpi=220, facecolor="#FFFFFF")
    fig.savefig(out_svg, facecolor="#FFFFFF")
    plt.close(fig)
    return [out_png, out_svg]


def main() -> int:
    paths = render_halbwachs_preemption_diagram()
    if REPORT_PATH.is_file():
        paths.extend(render_empirical_scorecard())
    for p in paths:
        print(f"[rendered] {p.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
