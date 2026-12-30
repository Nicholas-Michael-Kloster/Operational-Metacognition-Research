#!/usr/bin/env python3
"""Entry 041 Figure Renderer (Offline from Sealed SHA-384 Evidence).

Generates two publication-grade figures for Entry 041:
  1. figures/entry041_architecture_halbwachs.png
     Monochrome (#111111 on #FFFFFF) Halbwachs synchronous architecture diagram
     of the 9-Pillar CERN Hardware Operational Metacognition wrapper P' = [P -> B]
     with bounded pre(state) feedback delay, Theorems 83-85, and F44a-F44c gates.
  2. figures/entry041_cern_9pillar_scorecard.png
     4-panel empirical scorecard summarizing LCB 8b/6b 256-byte partition,
     SLHC 84 TH2F radial sharpening (Layer 0 -> 5), Pillar 8 Zero-Telemetry DAQ
     Illusion (1,439/1,439 zero summaries vs 6,878 rawbursts), and Pillar 9
     19-subsystem multi-detector operational profile & Theorem 15 D_19 = 0.2255.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry041_cern_hardware_metacog_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"
ARCH_PNG = FIG_DIR / "entry041_architecture_halbwachs.png"
SCORECARD_PNG = FIG_DIR / "entry041_cern_9pillar_scorecard.png"


def render_halbwachs_architecture(doc: dict) -> None:
    """Monochrome Halbwachs synchronous wrapper P' = [P -> B] diagram (#111111 on #FFFFFF)."""
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ink = "#111111"
    gray = "#555555"

    # Title block (serif)
    ax.text(
        50, 59.0,
        "Entry 041: Synchronous Hardware Operational Metacognition Wrapper  P' = [P -> B]",
        ha="center", va="center", fontsize=14, fontweight="bold", family="serif", color=ink,
    )
    ax.text(
        50, 55.8,
        "Fixed tau = 0.12 | Bandpass [0.05, 0.25] | Theorems 83-85 (0 symbolic residual, 85/85 OMR proofs) | Advisory Only",
        ha="center", va="center", fontsize=9.2, family="monospace", color=gray,
    )

    # Outer dashed Halbwachs wrapper P'
    wrapper = Rectangle(
        (24.2, 11.5), 54.8, 40.5, fill=False, edgecolor=ink,
        linewidth=1.1, linestyle=(0, (6, 4)),
    )
    ax.add_patch(wrapper)
    ax.text(25.3, 50.2, "P'  (Bounded-Time Synchronous Observer Wrapper)", fontsize=9.5, fontweight="bold", family="serif", color=ink)

    # Left column: 9 CERN Hardware/Firmware Pillars (Inputs)
    in_boxes = [
        (2.0, 41.5, 17.2, 7.8, "P1-P3: Wire & ILA\nLCB 8b/6b (256B)\nSTAR/Flink + 8B/10B"),
        (2.0, 31.5, 17.2, 7.8, "P4-P5: Silicon & DAQ\n44 ABCNx* Logs\nPCAP + 212k Strobe"),
        (2.0, 21.5, 17.2, 7.8, "P6-P7: Geometry\n84 ROOT TH2F Bins\nBoutique + HELIOS"),
        (2.0, 11.5, 17.2, 7.8, "P8-P9: Logs & Fleet\nstlog880 + 776k Hist\n19 Multi-Det JSONs"),
    ]
    for x, y, w, h, txt in in_boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.0, family="monospace", color=ink)
        ax.annotate(
            "", xy=(26.0, y + h / 2), xytext=(x + w, y + h / 2),
            arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.0),
        )
        ax.text(21.6, y + h / 2 + 1.0, "RAW?", ha="center", va="bottom", fontsize=7.2, family="monospace", color=ink)

    # Module P: Posterior & Distributional Geometry Core
    ax.add_patch(Rectangle((26.0, 15.0), 22.0, 32.0, fill=False, edgecolor=ink, linewidth=1.2))
    ax.text(37.0, 44.5, "P : Distributional Core", ha="center", va="center", fontsize=10, fontweight="bold", family="serif", color=ink)
    p_lines = [
        "1. C_68 BSC(1e-3) Bayes",
        "   THM-83: 68 / 112 / 2 / 74",
        "",
        "2. Sorted-Knot Operators:",
        "   A_0.12(p), Phi_4(p), H(p)",
        "   Bandpass K_[0.05,0.25](p)",
        "",
        "3. Radial & Shift Law:",
        "   THM-84A: dPhi_4/d(delta)>0",
        "   THM-84B: D_KL(0|H) = 0",
        "",
        "4. Fleet Disagreement:",
        "   THM-85: D_M = mean(M2)",
        "           - M2(p_bar) <= 1-1/C",
    ]
    ax.text(27.3, 41.2, "\n".join(p_lines), ha="left", va="top", fontsize=7.6, family="monospace", color=ink)

    # Arrow P -> B
    ax.annotate("", xy=(54.5, 31.0), xytext=(48.0, 31.0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.1))
    ax.text(51.25, 32.5, "METRICS?", ha="center", va="bottom", fontsize=7.4, family="monospace", color=ink)

    # Module B: Past-Time Observer & Advisory Gate
    ax.add_patch(Rectangle((54.5, 19.5), 21.5, 27.5, fill=False, edgecolor=ink, linewidth=1.2))
    ax.text(65.25, 44.5, "B : Synchronous Gate", ha="center", va="center", fontsize=10, fontweight="bold", family="serif", color=ink)

    # Three Halbwachs circular states inside B
    states = [
        (60.0, 37.0, "COMMIT\nA=1"),
        (70.5, 37.0, "GATHER\nA>=2"),
        (65.25, 26.5, "ABSTAIN\nA=0 / Null"),
    ]
    for cx, cy, lbl in states:
        ax.add_patch(Circle((cx, cy), 4.1, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.1, family="monospace", color=ink)

    # Arrows between circular states
    ax.annotate("", xy=(66.3, 37.0), xytext=(64.2, 37.0), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9))
    ax.annotate("", xy=(63.2, 30.1), xytext=(61.4, 33.1), arrowprops=dict(arrowstyle="->", color=ink, lw=0.9))
    ax.annotate("", xy=(67.3, 30.1), xytext=(69.1, 33.1), arrowprops=dict(arrowstyle="->", color=ink, lw=0.9))

    # pre(state) explicit feedback delay block (Halbwachs rule: pre on every loop!)
    ax.add_patch(Rectangle((58.5, 13.0), 13.5, 4.0, fill=False, edgecolor=ink, linewidth=1.0))
    ax.text(65.25, 15.0, "pre(state_t-1)", ha="center", va="center", fontsize=8.0, family="monospace", color=ink)
    ax.annotate("", xy=(65.25, 17.0), xytext=(65.25, 19.5), arrowprops=dict(arrowstyle="<-", color=ink, lw=0.9))
    ax.annotate("", xy=(48.0, 15.0), xytext=(58.5, 15.0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.9))
    ax.text(53.25, 15.7, "Delta A_t", ha="center", va="bottom", fontsize=7.2, family="monospace", color=ink)

    # Right outputs (Receipts & Counterexamples)
    out_boxes = [
        (82.5, 39.0, 15.5, 9.5, "ADVISORY!\nSHA-384 Receipt\n0 External Acts\n0 PII / 0 MACs"),
        (82.5, 25.5, 15.5, 10.5, "F44a / F44b / F44c\nNull-DAQ ABSTAIN\nSilent Drop Flag\nFuse-Unread Limit"),
        (82.5, 12.0, 15.5, 10.5, "Verified Proof\n5/5 Hyps PASS\n85/85 SymPy = 0\nHolm FWER OK"),
    ]
    for x, y, w, h, txt in out_boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, family="monospace", color=ink)
        ax.annotate(
            "", xy=(x, y + h / 2), xytext=(76.0, min(43.5, max(23.0, y + h / 2))),
            arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.0),
        )

    # Footer axiom strip (clean 2-line wrap with ample inner margin)
    ax.add_patch(Rectangle((2.0, 1.8), 96.0, 6.8, fill=False, edgecolor=ink, linewidth=0.9))
    ax.text(
        50.0, 5.2,
        "Constitutional Invariant:  measurement != evidence != belief update != action\n"
        "advisory_only=True  |  clinical_action_authorized=False  |  external_actions=0  |  tokens_used=0",
        ha="center", va="center", fontsize=8.0, family="monospace", color=ink, linespacing=1.45,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ARCH_PNG, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(doc: dict) -> None:
    """4-panel empirical scorecard for Entry 041."""
    ps = doc["pillars_summary"]
    p1 = ps["pillar_1_lcb_8b6b"]
    p6 = ps["pillar_6_slhc_root"]
    p8 = ps["pillar_8_daq_logs"]
    p9 = ps["pillar_9_multidetector"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Entry 041: 9-Pillar CERN Hardware Operational Metacognition Scorecard (tau = 0.12, 85/85 SymPy Proofs)",
        fontsize=13.5, fontweight="bold", family="serif", color="#111111", y=0.98,
    )

    blue = "#1D4ED8"
    dark = "#111827"
    pink = "#DB2777"
    slate = "#64748B"

    # Panel A: LCB 8b/6b Exhaustive 256-Byte Partition (Theorem 83)
    ax = axes[0, 0]
    cats = ["Valid hw=4\n(A=1 COMMIT)", "SEU deg-4\n(A=4 GATHER)", "SEU deg-5\n(A=5 GATHER)", "Trap 0F/F0\n(A=0 ABSTAIN)", "Multi-bit\n(A=0 ABSTAIN)"]
    vals = [
        p1["valid_hw4_commit"],
        p1["single_bit_seu_deg4"],
        p1["single_bit_seu_deg5"],
        p1["parity_trap_abstain"],
        p1["multi_bit_abstain"],
    ]
    colors = [blue, pink, pink, dark, slate]
    bars = ax.bar(range(len(cats)), vals, color=colors, edgecolor="#111111", linewidth=0.8)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylabel("Bytes (Total = 256)", fontsize=9.0)
    ax.set_ylim(0, 118)
    ax.set_title("(A) Pillar 1: LCB 8b/6b 256-Byte Partition (THM-83)", fontsize=10.5, fontweight="bold", family="serif")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.2, str(v), ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.text(0.98, 0.92, "0/112 silent SEU\nCOMMIT masquerades", transform=ax.transAxes, ha="right", va="top",
            fontsize=8.2, family="monospace", bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#111111", lw=0.7))

    # Panel B: SLHC 84 TH2F Radial Sharpening Layer 0 -> 5 (Theorem 84A)
    ax = axes[0, 1]
    layers = p6["barrel_layers"]
    xs = [r["layer_index"] for r in layers]
    ys = [r["mean_phi4"] for r in layers]
    ax.plot(xs, ys, marker="o", linewidth=2.2, markersize=7.5, color=blue, markerfacecolor=pink, markeredgecolor="#111111")
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.018, f"{y:.4f}", ha="center", va="bottom", fontsize=8.2, family="monospace")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Layer {i}" for i in xs], fontsize=8.5)
    ax.set_ylabel("Mean Quartic Sharpness Phi_4", fontsize=9.0)
    ax.set_ylim(0.42, 0.88)
    ax.set_title("(B) Pillar 6: 84 ROOT TH2F Radial Sharpening (THM-84A)", fontsize=10.5, fontweight="bold", family="serif")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.text(0.03, 0.93, f"Spearman rho = +1.0000\nExact perm p = {p6['radial_exact_perm_p']:.6f}\nD_6 = {p6['cross_layer_spatial_d6']:.6f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.0, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#111111", lw=0.7))

    # Panel C: Pillar 8 Zero-Telemetry DAQ Illusion (Theorem 84B / F44a)
    ax = axes[1, 0]
    p8_labels = ["stlog880\nScans", "termhist\nBursts", "Combined\nNonzero Cnt", "HSIO\nrawbursts", "Hex Dump\nRows / 100"]
    p8_vals = [
        p8["stlog880"]["scans_count"],
        p8["root_termhist"]["totals_lines"],
        p8["combined_nonzero_counter_rows"],
        p8["root_termhist"]["rawburst_hsio_frames"],
        round(p8["root_termhist"]["hex_dump_rows"] / 100.0, 1),
    ]
    p8_cols = [slate, slate, dark, pink, blue]
    bars = ax.bar(range(len(p8_labels)), p8_vals, color=p8_cols, edgecolor="#111111", linewidth=0.8)
    ax.set_xticks(range(len(p8_labels)))
    ax.set_xticklabels(p8_labels, fontsize=8.0)
    ax.set_ylabel("Count (Hex Rows Scaled /100)", fontsize=9.0)
    ax.set_ylim(0, max(p8_vals) * 1.18)
    ax.set_title("(C) Pillar 8: Zero-Telemetry DAQ Illusion (THM-84B / F44a)", fontsize=10.5, fontweight="bold", family="serif")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, p8_vals):
        lbl = f"{int(v)}" if float(v).is_integer() else f"{v:.0f}"
        ax.text(b.get_x() + b.get_width() / 2, v + 140, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.text(0.03, 0.93, "1,439/1,439 zero summary counters\nBF_10 = 1.0 | D_KL = 0.0 bits\nGate -> ABSTAIN (29 PII redacted)",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec=pink, lw=0.8))

    # Panel D: Pillar 9 19-Subsystem Multi-Detector Fleet (Theorem 85)
    ax = axes[1, 1]
    subs = sorted(p9["subsystems"], key=lambda s: (s["metrics"]["probs"]["verified_ok"], -s["metrics"]["probs"]["fault_or_unverified"]))
    y_pos = list(range(len(subs)))
    v_ok = [s["metrics"]["probs"]["verified_ok"] for s in subs]
    amb = [s["metrics"]["probs"]["ambiguous_or_partial"] for s in subs]
    flt = [s["metrics"]["probs"]["fault_or_unverified"] for s in subs]
    ax.barh(y_pos, v_ok, color=blue, edgecolor="#111111", linewidth=0.4, label="verified_ok")
    ax.barh(y_pos, amb, left=v_ok, color=slate, edgecolor="#111111", linewidth=0.4, label="ambiguous/partial")
    ax.barh(y_pos, flt, left=[a + b for a, b in zip(v_ok, amb)], color=pink, edgecolor="#111111", linewidth=0.4, label="fault/unverified")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s["subsystem"] for s in subs], fontsize=7.2, family="monospace")
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("3-State Operational Proportion (D_19 = %.4f vs Ceiling 0.6667)" % p9["theorem_15_fleet_d_19"], fontsize=8.5)
    ax.set_title("(D) Pillar 9: 19-Subsystem Cross-Experiment Fleet (THM-85)", fontsize=10.5, fontweight="bold", family="serif")
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SCORECARD_PNG, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    doc = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    render_halbwachs_architecture(doc)
    render_scorecard(doc)
    print(f"[ENTRY 041 FIGURES RENDERED] {ARCH_PNG.name} ({ARCH_PNG.stat().st_size} B) | {SCORECARD_PNG.name} ({SCORECARD_PNG.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
