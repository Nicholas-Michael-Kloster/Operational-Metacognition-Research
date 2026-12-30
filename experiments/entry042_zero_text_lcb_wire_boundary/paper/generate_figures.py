#!/usr/bin/env python3
"""Generate 4 monochrome symmetric Halbwachs-mode figures (vector PDF + 300-DPI PNG)
for 'Text-free hardware policy gating for large language models via balanced wire codes'.

Visual standard (Halbwachs, 1993):
  - Monochrome: #111111 ink on #FFFFFF canvas, 0.9 to 1.1pt strokes, zero gradients/shadows
  - DejaVu Serif for titles, node IDs, and (a)/(b) sublabels; DejaVu Sans Mono for signals
  - Circles for states, sharp rectangles for modules, dashed wrapper P' enclosing P -> B
  - Curved paired arcs, top teardrop self-loops, generous spacing so zero labels overlap
"""
from __future__ import annotations

import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK = "#111111"
MID = "#555555"
LIGHT = "#EAEAEA"
PALE = "#F7F7F7"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9.0,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.95,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _save(fig, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _sharp_box(ax, x, y, w, h, fc="#FFFFFF", lw=1.0, ls="-", z=2):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=INK, linewidth=lw, linestyle=ls, zorder=z)
    ax.add_patch(r)
    return r


def _arrow(ax, p0, p1, rad=0.0, lw=1.0, ls="-", z=4):
    a = FancyArrowPatch(
        p0, p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=INK, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(a)
    return a


def make_fig1_verification_wrapper() -> None:
    """Fig. 1: Halbwachs Fig. 9.1 verification wrapper P' enclosing stochastic LLM emitter P
    and deterministic zero-text 8b/6b + CRC-8 MAC synchronous observer/gate B."""
    fig, ax = plt.subplots(figsize=(10.5, 4.35))
    ax.set_xlim(0.0, 10.5)
    ax.set_ylim(0.0, 4.35)
    ax.axis("off")

    # Outer dashed verification wrapper P' (Halbwachs Fig. 9.1)
    _sharp_box(ax, 1.32, 0.72, 7.40, 3.25, fc="#FFFFFF", lw=1.05, ls="--", z=1)
    ax.text(1.48, 3.80, r"$P'$ (text-free synchronous verification wrapper)",
            ha="left", va="center", fontsize=9.2, family="DejaVu Serif", style="italic")

    # Left external input x_t
    _arrow(ax, (0.16, 2.55), (1.58, 2.55))
    ax.text(0.14, 2.74, "PROMPT? /", ha="left", va="bottom", fontsize=7.8, family="DejaVu Sans Mono")
    ax.text(0.14, 2.36, "SENSOR?", ha="left", va="top", fontsize=7.8, family="DejaVu Sans Mono")

    # Module P: Stochastic emitter (untrusted text never leaves P)
    _sharp_box(ax, 1.60, 1.75, 2.15, 1.60, fc=PALE, lw=1.05, z=2)
    ax.text(2.675, 3.12, r"$P$: Stochastic Emitter", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.text(2.675, 2.66, "Top-k logprobs p_t\nA_tau(p_t), Phi_4(p_t)\n8b/6b + CRC-8 encoder",
            ha="center", va="center", fontsize=7.2, family="DejaVu Sans Mono", linespacing=1.35)
    ax.text(2.675, 1.97, "(raw text quarantined)", ha="center", va="center", fontsize=7.4, style="italic", color=MID)

    # Wire channel arrow P -> B (16-bit balanced frames, zero text)
    _arrow(ax, (3.75, 2.55), (5.58, 2.55), lw=1.15)
    ax.text(4.665, 2.94, "16-bit LCB 8b/6b", ha="center", va="bottom", fontsize=7.5, family="DejaVu Sans Mono", fontweight="bold")
    ax.text(4.665, 2.71, "wt(b0)=wt(b1)=4", ha="center", va="bottom", fontsize=7.2, family="DejaVu Sans Mono")
    ax.text(4.665, 2.38, "+ CRC-8 (0x2F)", ha="center", va="top", fontsize=7.2, family="DejaVu Sans Mono")
    ax.text(4.665, 2.13, "0 text bytes", ha="center", va="top", fontsize=7.2, style="italic")

    # Module B: Deterministic synchronous gate & observer
    _sharp_box(ax, 5.60, 1.75, 2.86, 1.60, fc="#FFFFFF", lw=1.15, z=2)
    ax.text(7.03, 3.12, r"$B$: Deterministic Gate", ha="center", va="center", fontsize=8.8, fontweight="bold")
    ax.text(7.03, 2.58, "O(1) LUT (68/256 valid)\nHalbwachs Mealy FSM\n2-peer / 9-lane voter\n0 heap, 0 libc, 0 parsers",
            ha="center", va="center", fontsize=7.2, family="DejaVu Sans Mono", linespacing=1.32)

    # Reverse feedback channel with explicit Halbwachs pre(state) register
    _sharp_box(ax, 4.20, 0.96, 0.92, 0.44, fc=LIGHT, lw=1.0, z=3)
    ax.text(4.66, 1.18, "pre(s)", ha="center", va="center", fontsize=8.0, family="DejaVu Sans Mono", fontweight="bold")
    # Route: B bottom -> pre(s) -> P bottom (explicit rectangular synchronous feedback path)
    ax.plot([7.03, 7.03, 5.12], [1.75, 1.18, 1.18], color=INK, linewidth=0.95, zorder=3)
    _arrow(ax, (5.28, 1.18), (5.12, 1.18), lw=0.95)
    ax.plot([4.20, 2.675], [1.18, 1.18], color=INK, linewidth=0.95, zorder=3)
    _arrow(ax, (2.675, 1.18), (2.675, 1.75), lw=0.95)
    ax.text(6.08, 1.29, "STAR 4-bit ACK!", ha="center", va="bottom", fontsize=7.2, family="DejaVu Sans Mono")
    ax.text(3.45, 1.29, "PREEMPT? / HOLD?", ha="center", va="bottom", fontsize=7.2, family="DejaVu Sans Mono")

    # Output OK! / CAP_MASK! to downstream actuators (right of P')
    _arrow(ax, (8.46, 2.55), (9.45, 2.55), lw=1.15)
    ax.text(9.08, 2.74, "CAP!", ha="center", va="bottom", fontsize=7.8, family="DejaVu Sans Mono", fontweight="bold")
    ax.text(9.08, 2.36, "OK!", ha="center", va="top", fontsize=7.8, family="DejaVu Sans Mono")

    # Downstream boundary actuators column
    _sharp_box(ax, 9.48, 1.35, 0.94, 2.40, fc=PALE, lw=1.0, z=2)
    ax.text(9.95, 3.48, "Targets", ha="center", va="center", fontsize=8.4, fontweight="bold")
    for yy, lbl in [(3.06, "eBPF-LSM"), (2.66, "CLI Gate"), (2.26, "ECP5 RTL"), (1.86, "BAR0 DMA"), (1.52, "Air-Gap")]:
        ax.text(9.95, yy, lbl, ha="center", va="center", fontsize=7.2, family="DejaVu Sans Mono")

    # Bottom caption strip inside figure border explaining the invariant
    ax.text(5.25, 0.28,
            "Boundary invariant: only 68 weight-4 bytes cross P -> B; "
            "any 1-bit flip, weight-4 2-bit alias (with CRC-8), or verifier veto latches CAP = 0x00.",
            ha="center", va="center", fontsize=8.0, style="italic")

    _save(fig, "fig1_verification_wrapper")


def make_fig2_automaton_and_assert_c() -> None:
    """Fig. 2: Side-by-side Halbwachs diagrams:
    (a) Reduced 3-state synchronous Mealy automaton (circles, curved arcs, top teardrop self-loops);
    (b) Modular assert-C substitution (Fig. 9.3) + 9-lane asymmetric hard-veto quorum."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.45), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # ------------------------------------------------------------------
    # Panel (a): Reduced 3-state Mealy Automaton (Halbwachs Fig. 6.3 / 10.3)
    # ------------------------------------------------------------------
    ax1.set_xlim(0.0, 6.2)
    ax1.set_ylim(0.0, 4.4)
    ax1.axis("off")
    ax1.text(3.10, 4.22, "(a) Reduced synchronous policy automaton (1-turn pre delay)",
             ha="center", va="center", fontsize=9.2, fontweight="bold")

    # Three circles on a symmetric horizontal geometry
    c_act = (1.15, 2.38)
    c_esc = (3.10, 2.38)
    c_fc  = (5.05, 2.38)
    R = 0.56

    for (cx, cy), name, sub in [
        (c_act, "ACTIVE", "cap=0x03"),
        (c_esc, "ESCALATED", "cap=0x01"),
        (c_fc,  "FAIL\nCLOSED", "cap=0x00"),
    ]:
        circ = Circle((cx, cy), R, facecolor="#FFFFFF", edgecolor=INK, linewidth=1.15, zorder=3)
        ax1.add_patch(circ)
        if "\n" in name:
            ax1.text(cx, cy + 0.14, name, ha="center", va="center", fontsize=6.9, fontweight="bold", linespacing=1.05, zorder=4)
            ax1.text(cx, cy - 0.24, sub, ha="center", va="center", fontsize=6.6, family="DejaVu Sans Mono", zorder=4)
        else:
            ax1.text(cx, cy + 0.11, name, ha="center", va="center", fontsize=7.2, fontweight="bold", zorder=4)
            ax1.text(cx, cy - 0.16, sub, ha="center", va="center", fontsize=6.6, family="DejaVu Sans Mono", zorder=4)

    # Initial state entry arrow into ACTIVE
    _arrow(ax1, (0.18, 2.38), (c_act[0] - R, 2.38), lw=1.0)
    ax1.text(0.32, 2.55, "reset", ha="center", va="bottom", fontsize=7.0, style="italic")

    # Top teardrop self-loops
    for (cx, cy), lbl in [
        (c_act, "L0A?, BCR? / A!, 2!"),
        (c_esc, "HOLD?, IDLE? / 6!"),
        (c_fc,  "non-BCR?, ERR? / E!"),
    ]:
        loop = FancyArrowPatch(
            (cx - 0.22, cy + R - 0.04), (cx + 0.22, cy + R - 0.04),
            connectionstyle="arc3,rad=-1.35",
            arrowstyle="-|>,head_length=4.5,head_width=2.8",
            color=INK, linewidth=0.95, zorder=2,
        )
        ax1.add_patch(loop)
        ax1.text(cx, cy + R + 0.50, lbl, ha="center", va="bottom", fontsize=6.6, family="DejaVu Sans Mono")

    # Paired curved arcs: ACTIVE <-> ESCALATED
    _arrow(ax1, (c_act[0] + R * 0.85, c_act[1] + R * 0.45),
           (c_esc[0] - R * 0.85, c_esc[1] + R * 0.45), rad=-0.26, lw=1.0)
    ax1.text(2.125, 3.06, "HOLD? / 6!", ha="center", va="bottom", fontsize=6.7, family="DejaVu Sans Mono")

    _arrow(ax1, (c_esc[0] - R * 0.85, c_esc[1] - R * 0.45),
           (c_act[0] + R * 0.85, c_act[1] - R * 0.45), rad=-0.26, lw=1.0)
    ax1.text(2.18, 1.80, "BCR#2?, L0A? / 2!, A!", ha="center", va="top", fontsize=6.4, family="DejaVu Sans Mono")

    # Paired curved arcs: ESCALATED <-> FAIL_CLOSED
    _arrow(ax1, (c_esc[0] + R * 0.85, c_esc[1] + R * 0.45),
           (c_fc[0] - R * 0.85, c_fc[1] + R * 0.45), rad=-0.26, lw=1.0)
    ax1.text(4.075, 3.06, "VETO?, ERR? / E!", ha="center", va="bottom", fontsize=6.7, family="DejaVu Sans Mono")

    _arrow(ax1, (c_fc[0] - R * 0.85, c_fc[1] - R * 0.45),
           (c_esc[0] + R * 0.85, c_esc[1] - R * 0.45), rad=-0.26, lw=1.0)
    ax1.text(4.04, 1.80, "BCR#1? / 2!", ha="center", va="top", fontsize=6.4, family="DejaVu Sans Mono")

    # Long bottom arc: ACTIVE -> FAIL_CLOSED directly on ERR or VETO (sweeps cleanly below labels)
    _arrow(ax1, (c_act[0] + 0.05, c_act[1] - R),
           (c_fc[0] - 0.05, c_fc[1] - R), rad=0.45, lw=1.05)
    ax1.text(3.10, 0.72, "ERR? (wt!=4 or CRC8!=0) or VETO? / E!",
             ha="center", va="top", fontsize=6.9, family="DejaVu Sans Mono")
    ax1.text(3.10, 0.22, "Sticky invariant P1/P2: FAIL_CLOSED -> ACTIVE requires >= 2 consecutive BCR frames.",
             ha="center", va="center", fontsize=7.2, style="italic")

    # ------------------------------------------------------------------
    # Panel (b): Halbwachs Fig. 9.3 Modular assert-C Substitution & 9-Lane Veto
    # ------------------------------------------------------------------
    ax2.set_xlim(0.0, 5.4)
    ax2.set_ylim(0.0, 4.4)
    ax2.axis("off")
    ax2.text(2.70, 4.22, "(b) Modular assert-C substitution and 9-lane veto",
             ha="center", va="center", fontsize=9.2, fontweight="bold")

    # Top half: Concrete system P || Wire || B
    _sharp_box(ax2, 0.20, 2.48, 5.00, 1.42, fc="#FFFFFF", lw=0.95, ls="--", z=1)
    ax2.text(0.32, 3.74, "Concrete deployment: 9 LLM lanes || Wire || Voter",
             ha="left", va="center", fontsize=7.6, style="italic")
    _sharp_box(ax2, 0.35, 2.68, 1.45, 0.86, fc=PALE, lw=1.0, z=2)
    ax2.text(1.075, 3.11, "Lanes 0..8\n(9 models;\nL3=Verifier)", ha="center", va="center", fontsize=6.9, family="DejaVu Sans Mono")
    _arrow(ax2, (1.80, 3.11), (2.22, 3.11))
    _sharp_box(ax2, 2.25, 2.68, 1.15, 0.86, fc="#FFFFFF", lw=1.0, z=2)
    ax2.text(2.825, 3.11, "8b/6b +\nCRC-8\nWire", ha="center", va="center", fontsize=6.9, family="DejaVu Sans Mono")
    _arrow(ax2, (3.40, 3.11), (3.82, 3.11))
    _sharp_box(ax2, 3.85, 2.68, 1.20, 0.86, fc=LIGHT, lw=1.05, z=2)
    ax2.text(4.45, 3.11, "Q9 Voter\nk=5 + L3\nHard Veto", ha="center", va="center", fontsize=6.9, family="DejaVu Sans Mono")

    # Downward abstraction arrow
    _arrow(ax2, (2.70, 2.45), (2.70, 2.04), lw=1.0)
    ax2.text(2.82, 2.25, "abstracts to (SMT2 k-induction)", ha="left", va="center", fontsize=7.2, style="italic")

    # Bottom half: Verified abstract system assert C || B
    _sharp_box(ax2, 0.20, 0.56, 5.00, 1.45, fc="#FFFFFF", lw=0.95, ls="--", z=1)
    ax2.text(0.32, 1.84, "Verified RTL proof (Q1..Q5, P8: t -> infinity)",
             ha="left", va="center", fontsize=7.6, style="italic")
    _sharp_box(ax2, 0.35, 0.76, 2.15, 0.88, fc=PALE, lw=1.0, z=2)
    ax2.text(1.425, 1.20, "assert C:\nArbitrary 72-bit\nlanes_b0, lanes_b1\n(unconstrained env)",
             ha="center", va="center", fontsize=6.8, family="DejaVu Sans Mono")
    _arrow(ax2, (2.50, 1.20), (2.92, 1.20))
    _sharp_box(ax2, 2.95, 0.76, 2.10, 0.88, fc="#FFFFFF", lw=1.15, z=2)
    ax2.text(4.00, 1.20, "Observer B (Z3):\n(cap & 0xFC) == 0\nmono_veto => cap=0\nwire_err => cap=0",
             ha="center", va="center", fontsize=6.8, family="DejaVu Sans Mono")

    ax2.text(2.70, 0.25, "Zero LLM assumptions required for safety invariants Q1..Q5 and P1..P8.",
             ha="center", va="center", fontsize=7.3, style="italic")

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig2_automaton_and_assert_c")


def make_fig3_silicon_matrix_and_fpga() -> None:
    """Fig. 3: Monochrome quantitative comparison of (a) freestanding C99 / standalone code
    footprint across 5 CPU/VM targets (all bit-exact 0x780111AF) and (b) Lattice ECP5 FPGA
    LUT4 utilization versus achieved Fmax across all four synthesized RTL modules."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85))

    # Panel (a): Core module / standalone size across execution targets (all 0 undef / 0 heap)
    targets = ["x86_64\nC99 .o", "ARM64\nPixel 7 .o", "RV64GC\nQEMU .o", "WASM32\n0-imp .wasm", "eBPF-LSM\nCO-RE .o"]
    sizes_b = [4936, 3324, 3304, 3205, 7504]
    y_pos = np.arange(len(targets))
    hatches = ["", "///", "...", "xxx", "\\\\\\"]

    bars = ax1.barh(y_pos, [s / 1024.0 for s in sizes_b], height=0.56,
                    color="#FFFFFF", edgecolor=INK, linewidth=1.05)
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(targets, fontsize=8.0, family="DejaVu Sans Mono")
    ax1.invert_yaxis()
    ax1.set_xlabel("Compiled footprint (KiB; 0 heap, 0 libc imports)", fontsize=8.5)
    ax1.set_title("(a) Cross-architecture footprint (digest 0x780111AF)", fontsize=9.2, fontweight="bold", pad=8)
    ax1.set_xlim(0, 10.3)
    ax1.grid(axis="x", linestyle=":", linewidth=0.65, color="#AAAAAA")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    annotations = ["4,936 B", "3,324 B", "3,304 B", "3,205 B", "7,504 B (BTF)"]
    for i, (s, ann) in enumerate(zip(sizes_b, annotations)):
        ax1.text(s / 1024.0 + 0.16, i, ann, va="center", ha="left", fontsize=7.6, family="DejaVu Sans Mono")

    # Panel (b): Lattice ECP5 FPGA LUT4 count vs Fmax (MHz)
    mods = ["lcb_gate\n(25K)", "lcb_cons\n(25K)", "lcb_mac\n(25K)", "lcb_q9\n(85K)"]
    luts = [294, 417, 538, 1247]
    fmax = [188.08, 273.37, 161.97, 275.86]
    x = np.arange(len(mods))
    w = 0.36

    b1 = ax2.bar(x - w / 2, luts, width=w, color="#FFFFFF", edgecolor=INK, linewidth=1.05, label="LUT4 count")
    ax2.set_ylabel("ECP5 LUT4 utilization", fontsize=8.5)
    ax2.set_ylim(0, 1520)
    ax2.set_xticks(x)
    ax2.set_xticklabels(mods, fontsize=7.9, family="DejaVu Sans Mono")
    ax2.set_title("(b) Lattice ECP5 synthesis, PnR, and timing", fontsize=9.2, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", linewidth=0.65, color="#AAAAAA")
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    b2 = ax2_r.bar(x + w / 2, fmax, width=w, color="#D4D4D4", edgecolor=INK, linewidth=1.05, hatch="///", label="Fmax (MHz)")
    ax2_r.axhline(50.0, color=INK, linestyle="--", linewidth=0.85, label="50 MHz target")
    ax2_r.set_ylabel("Post-PnR Fmax (MHz)", fontsize=8.5)
    ax2_r.set_ylim(0, 340)
    ax2_r.spines["top"].set_visible(False)

    for i, (lv, fv) in enumerate(zip(luts, fmax)):
        ax2.text(x[i] - w / 2, lv + 28, f"{lv}", ha="center", va="bottom", fontsize=7.2, family="DejaVu Sans Mono")
        ax2_r.text(x[i] + w / 2, fv + 6, f"{fv:.0f}", ha="center", va="bottom", fontsize=7.2, family="DejaVu Sans Mono")

    # Combined legend inside upper-left open area
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True,
               facecolor="#FFFFFF", edgecolor=INK, fontsize=7.2, framealpha=1.0)

    fig.tight_layout(w_pad=2.2)
    _save(fig, "fig3_silicon_matrix_and_fpga")


def make_fig4_ber_and_open_air_acoustic() -> None:
    """Fig. 4: (a) BER chaos sweep comparing raw 8b/6b single-bit & multi-bit catch vs
    paired CRC-8 2-bit closure; (b) Real physical open-air Speaker->Mic bit-margin
    profiles across the 4 live captures (72/72 + 24/24 bits exact) vs un-equalized fault."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85))

    # Panel (a): BER sweep from entry042_verified_receipt.json
    bers = [0.001, 0.01, 0.05, 0.10]
    one_bit_catch = [100.0, 100.0, 100.0, 100.0]
    all_corrupt_raw = [100.0, 100.0, 92.96, 92.08]
    x = np.arange(len(bers))

    ax1.plot(x, one_bit_catch, marker="o", markersize=6.0, color=INK, linewidth=1.2,
             linestyle="-", markerfacecolor="#FFFFFF", markeredgewidth=1.1, label="1-bit flips (8b/6b alone)")
    ax1.plot(x, all_corrupt_raw, marker="s", markersize=5.8, color=INK, linewidth=1.2,
             linestyle="--", markerfacecolor=INK, label="All multi-bit flips (no MAC)")
    ax1.scatter([2.0], [100.0], marker="^", s=58, color=INK, zorder=5,
                label="All 1,088 wt-4 2-bit flips (+CRC-8)")

    for i, v in enumerate(all_corrupt_raw):
        offset = -5.5 if v < 99.0 else -5.2
        ax1.text(x[i], v + offset, f"{v:.1f}%", ha="center", va="top", fontsize=7.4, family="DejaVu Sans Mono")

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b:g}" for b in bers], fontsize=8.0, family="DejaVu Sans Mono")
    ax1.set_xlabel("Injected bit error rate (BER; 120 trials/level)", fontsize=8.5)
    ax1.set_ylabel("Frame corruption catch rate (%)", fontsize=8.5)
    ax1.set_ylim(82.0, 104.0)
    ax1.set_title("(a) Wire corruption catch vs. BER and MAC closure", fontsize=9.2, fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", linewidth=0.65, color="#AAAAAA")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=INK, fontsize=7.2, framealpha=1.0)

    # Panel (b): Physical open-air acoustic captures (Speaker 68 -> Digital Mic 70)
    labels = ["v1 raw\n1E A5*", "v2 replay\n1E A5", "v2 live 0\n63 71", "v2 live 1\n1E A5", "v2 live 2\n6A 65"]
    min_m = [87, 287, 439, 580, 297]
    mean_m = [632, 892, 890, 901, 868]
    x2 = np.arange(len(labels))
    w = 0.35

    ax2.bar(x2 - w / 2, min_m, width=w, color="#FFFFFF", edgecolor=INK, linewidth=1.05, label="Min bit margin (permille)")
    ax2.bar(x2 + w / 2, mean_m, width=w, color="#D4D4D4", edgecolor=INK, linewidth=1.05, hatch="///", label="Mean bit margin (permille)")

    for i, (mn, av) in enumerate(zip(min_m, mean_m)):
        ax2.text(x2[i] - w / 2, mn + 16, f"{mn}", ha="center", va="bottom", fontsize=7.0, family="DejaVu Sans Mono")
        ax2.text(x2[i] + w / 2, av + 16, f"{av}", ha="center", va="bottom", fontsize=7.0, family="DejaVu Sans Mono")

    ax2.text(0.0, 975, "1-bit err ->\nFAIL_CLOSED", ha="center", va="top", fontsize=6.7, style="italic")
    ax2.text(2.5, 1015, "v2 guard [40:138] + 0xA5 EQ: 4/4 (96/96 bits) EXACT", ha="center", va="top",
             fontsize=7.0, fontweight="bold")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=7.5, family="DejaVu Sans Mono")
    ax2.set_ylabel("Matched-filter bit margin (permille)", fontsize=8.5)
    ax2.set_ylim(0, 1185)
    ax2.set_title("(b) Live physical open-air BFSK captures (1200/2200 Hz)", fontsize=9.2, fontweight="bold", pad=8)
    ax2.grid(axis="y", linestyle=":", linewidth=0.65, color="#AAAAAA")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=INK, fontsize=6.9, framealpha=1.0)

    fig.tight_layout(w_pad=2.0)
    _save(fig, "fig4_ber_and_open_air_acoustic")


def main() -> int:
    make_fig1_verification_wrapper()
    make_fig2_automaton_and_assert_c()
    make_fig3_silicon_matrix_and_fpga()
    make_fig4_ber_and_open_air_acoustic()
    print("GENERATED 4 MONOCHROME HALBWACHS FIGURES ->", FIG_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
