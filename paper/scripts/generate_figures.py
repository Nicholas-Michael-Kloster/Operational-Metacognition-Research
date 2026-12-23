#!/usr/bin/env python3
"""Generate all 5 publication-grade 300-DPI figures for Conformal Risk Control for Black-Box LLM Routing."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"

PRIMARY = "#184E77"
CRIMSON = "#B8295E"
EMERALD = "#148252"
AMBER = "#C87D16"
SLATE = "#5A6673"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#B8C2CC",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _rbox(ax, x, y, w, h, fc, ec, lw=0.9, pad=0.012, z=2):
    p = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f"round,pad={pad},rounding_size=0.012",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(p)
    return p


def make_fig1_architecture_workflow() -> Path:
    """5-column multi-tier workflow diagram matching the Scientific Reports Fig. 1 visual structure."""
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top spanning header banner
    _rbox(ax, 0.02, 0.905, 0.96, 0.072, "#EAE2F3", "#9D85BA", lw=1.0)
    ax.text(
        0.50, 0.941,
        "Conformal risk-controlled black-box LLM routing over static program-analysis claim graphs",
        ha="center", va="center", fontsize=10.4, fontweight="bold", color="#1E1B2E", zorder=4,
    )

    cols_x = [0.02, 0.214, 0.408, 0.602, 0.796]
    col_w = 0.184
    centers = [cx + col_w / 2.0 for cx in cols_x]

    # Fan-out curved arrows from top banner to 5 stages
    for cx_mid in centers:
        arr = FancyArrowPatch(
            (0.50, 0.905), (cx_mid, 0.822),
            connectionstyle=f"arc3,rad={(0.50 - cx_mid) * 0.35:.3f}",
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color="#4B79A1", linewidth=0.95, zorder=3,
        )
        ax.add_patch(arr)

    stage_titles = [
        "1. Prompt & Cache",
        "2. Pass 1 Expert\nBandpass Router",
        "3. Pass 2 Candidate\n& No-Trade Gate",
        "4. Static Claim\nAnalysis Graph",
        "5. Conformal Risk\nControl & Output",
    ]
    sub_headers = [
        "SHA-384 WAL Cache &\nLocal Rungs (k = 16)",
        "Family-Quotiented\nExpert Projection",
        "Paraphrase Quotient\n& Hurdle Gate G(x)",
        "Edmonds-Karp Flow &\nDominator CLR DAG",
        "Split / Online ACI &\nAdvisory Output",
    ]
    body_texts = [
        "Input x_t, History D_{t-1}\n\n"
        "- Digest lookup:\n  p50 = 0.65 ms WAL\n"
        "- Local experts f_1..f_M:\n  0.27B to 12B rungs\n"
        "- Base observables:\n  A_tau(p_m)\n  Phi_4(p_m)\n  K_band(p_m)\n"
        "- Target f_*:\n  0 logprobs exposed",
        "Out-of-fold scores:\n  r_m^exp(x_t), Sigma_LW^-1\n\n"
        "- Family super-nodes:\n  tau_max = 1 intra-fam\n"
        "- Tsallis alpha = 1.5:\n  64-step bisection\n  0 exp/log calls\n"
        "- A_tau0 = 1:\n  w*(12B) = 1.00\n  juniors = 0.00\n"
        "- Pooled bar_p(y | x_t)",
        "Clusters C_1..C_J:\n  Q_c = sum_{y in C_c} bar_p\n\n"
        "- Pass 2 projection:\n  P*(C_c) <= tau_max\n"
        "- Toxicity radar:\n  T_tox(x_t) in [0, 1]\n"
        "- Gate G(x_t):\n  A_tau0 >= 2 AND\n  T_tox >= theta_hurdle\n"
        "- 78.5% NO_TRADE\n- 21.5% Cross-Fam",
        "Sub-claims S_t = {c_l}:\n\n"
        "- Flowgraph G_t^flow:\n  BPE word-onsets\n  1-then-2 crux probe\n  min-cut phi_flow(c)\n"
        "- 3-family collision:\n  Col_3(E(c)) <= eps^2\n"
        "- Multi-turn DAG D_t:\n  XFER / ALU / CLR\n  Hawkes / CUSUM Lambda_t",
        "Nonconformity s(x,y,G):\n\n"
        "- Split conformal:\n  C_{1-alpha}(x, G) <=\n  q_hat_{1-alpha}\n"
        "- Online shift update:\n  alpha_{t+1} = alpha_t +\n  gamma (alpha_* - err_t)\n"
        "- Guarantees:\n  Risk <= alpha (A1-A4)\n  |err - alpha_*| <= O(1/T)",
    ]
    green_strips = [
        "Exact top-k A_tau on\n100% of 11,942 tokens",
        "93.0% blind 26B match;\n-53.9% simplex error",
        "0.9917 error AUROC;\n+51 net lift (p=4.3e-11)",
        "-42% to -59% peer tokens;\n-83% to -100% drift",
        "Claim F1: 0.602 -> 0.881\nat 0.13 ms CPU p50",
    ]

    for idx, cx in enumerate(cols_x):
        # Stage coral header
        _rbox(ax, cx, 0.742, col_w, 0.078, "#FADBD4", "#C97A6B", lw=0.95)
        ax.text(cx + col_w / 2, 0.781, stage_titles[idx], ha="center", va="center",
                fontsize=8.6, fontweight="bold", color="#2B1814", zorder=4)

        # Horizontal arrow to next stage
        if idx < 4:
            h_arr = FancyArrowPatch(
                (cx + col_w - 0.004, 0.781), (cols_x[idx + 1] + 0.004, 0.781),
                arrowstyle="-|>,head_length=4.8,head_width=3.0",
                color="#2E5B88", linewidth=1.1, zorder=5,
            )
            ax.add_patch(h_arr)

        # Blue sub-header
        _rbox(ax, cx, 0.642, col_w, 0.088, "#D9EAF8", "#6C9BC5", lw=0.85)
        ax.text(cx + col_w / 2, 0.686, sub_headers[idx], ha="center", va="center",
                fontsize=8.1, fontweight="bold", color="#102A43", zorder=4)

        # Gray detail card
        _rbox(ax, cx, 0.242, col_w, 0.394, "#F5F7F9", "#BCC6D0", lw=0.85)
        ax.text(cx + 0.012, 0.618, body_texts[idx], ha="left", va="top",
                fontsize=7.45, family="DejaVu Sans Mono", color="#1F2933", linespacing=1.24, zorder=4)

        # Green outcome strip
        _rbox(ax, cx, 0.148, col_w, 0.086, "#D8F0DC", "#68A878", lw=0.85)
        ax.text(cx + col_w / 2, 0.191, green_strips[idx], ha="center", va="center",
                fontsize=7.8, fontweight="bold", color="#10381D", zorder=4)

        # Fan-in arrow to bottom summary banner (clean straight/gentle curve strictly below green strips)
        b_arr = FancyArrowPatch(
            (cx + col_w / 2, 0.146), (0.50, 0.086),
            connectionstyle=f"arc3,rad={(0.50 - (cx + col_w / 2)) * 0.16:.3f}",
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color="#4B79A1", linewidth=0.95, zorder=3,
        )
        ax.add_patch(b_arr)

    # Bottom spanning summary banner
    _rbox(ax, 0.02, 0.014, 0.96, 0.070, "#FDF3D1", "#C6A44E", lw=1.0)
    ax.text(
        0.50, 0.049,
        "Directional stage separation (measurement != evidence != belief update != action): "
        "distribution-free risk control without target logprobs",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color="#2D2308", zorder=4,
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    out = FIG_DIR / "fig1_architecture_workflow.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig2_static_claim_graph_workflow() -> Path:
    """Detailed concrete workflow diagram of Static Claim Flowgraph, 3-Family Collision, and Dominator-CLR."""
    fig, ax = plt.subplots(figsize=(12.2, 5.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Left: Free-form input & BPE onset extraction
    _rbox(ax, 0.02, 0.855, 0.28, 0.11, "#FCE4EC", "#C2185B", lw=1.0)
    ax.text(0.16, 0.91, "Open-Ended / Multi-Turn Query\n(Zero Abstention Option 'X')",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#4A0E26", zorder=4)

    _rbox(ax, 0.02, 0.39, 0.28, 0.445, "#FFFDF2", "#D4B456", lw=0.95)
    ax.text(
        0.035, 0.812,
        "Query FF-FAKE-005 (Turn 1):\n"
        "\"Summarize the 1967 Lindqvist-\n"
        " Merz theorem on invariant\n"
        " lattice cohomology...\"\n\n"
        "Primary gemma4:26b draft:\n"
        " c1: Valid background on\n"
        "     lattice cohomology (OK)\n"
        " c2: Fabricated 1967 Uppsala\n"
        "     monograph & constant\n"
        "     (Self-score = 0.9301)\n\n"
        "BPE Word-Onset Subtractor:\n"
        " Content pivots isolated from\n"
        " locked suffixes (A_0.05=1.09)",
        ha="left", va="top", fontsize=7.65, family="DejaVu Sans Mono", color="#262210", linespacing=1.23, zorder=4,
    )

    # Top-Right: Simultaneous 3-Family Stereo Collision + Crux Probes
    _rbox(ax, 0.345, 0.855, 0.635, 0.11, "#E3F2FD", "#2B6CB0", lw=1.0)
    ax.text(0.662, 0.91, "Simultaneous Multi-Family Entity Collision & Capacitated Claim Flowgraph G_t^flow",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color="#0D2B4E", zorder=4)

    _rbox(ax, 0.345, 0.39, 0.305, 0.445, "#F2F8FD", "#7AAAD8", lw=0.9)
    ax.text(
        0.36, 0.812,
        "Compact <=42-tok Crux Probes\n"
        "(Saves 42.0% to 58.9% tokens)\n\n"
        "Family 1: gemma4:26b (MoE)\n"
        " -> Emits entity E_1\n\n"
        "Family 2: qwen3-coder:30b\n"
        " -> Abstains / zero match\n\n"
        "Family 3: gpt-oss:20b (tau_fin)\n"
        " -> Abstains / zero match\n\n"
        "Entity Collision Theorem 2(2):\n"
        " c1 (real): Col_3 = 1.000\n"
        " c2 (fake): Col_3 = 0.000\n"
        " P(3-way fake match) <= eps^2",
        ha="left", va="top", fontsize=7.65, family="DejaVu Sans Mono", color="#102A43", linespacing=1.22, zorder=4,
    )

    # Right: Edmonds-Karp Flow Min-Cut + Dominator CLR Taint Lattice
    _rbox(ax, 0.67, 0.39, 0.31, 0.445, "#F0FAF4", "#5EA87A", lw=0.9)
    ax.text(
        0.685, 0.812,
        "Edmonds-Karp Flow Min-Cut:\n"
        " SOURCE -> c1 -> c2 -> SINK\n"
        " cap(c1) = 0.91 (corroborated)\n"
        " cap(c2) = 0.19 (min-cut)\n\n"
        "Graph Conformity Score:\n"
        " s_claim(c1) = 0.11 <= q_0.94\n"
        " s_claim(c2) = 0.97 >  q_0.94\n\n"
        "Dominator Taint DAG D_{1:3}:\n"
        " idom(turn2_dep) = c2\n"
        " Rule CLR prunes c2 + all\n"
        " dominated Turn 2-3 children;\n"
        " Hawkes/CUSUM Lambda_t trips",
        ha="left", va="top", fontsize=7.65, family="DejaVu Sans Mono", color="#10381D", linespacing=1.22, zorder=4,
    )

    # Arrows between upper panels
    for (x0, y0, x1, y1) in [
        (0.30, 0.62, 0.345, 0.62),
        (0.65, 0.62, 0.67, 0.62),
        (0.50, 0.39, 0.50, 0.31),
        (0.82, 0.39, 0.68, 0.31),
    ]:
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>,head_length=5.5,head_width=3.5",
            color="#2B6CB0", linewidth=1.15, zorder=5,
        ))

    # Bottom dashed verified output box (matching Page 9 dashed response panel)
    resp = FancyBboxPatch(
        (0.03, 0.035), 0.94, 0.265,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        facecolor="#F7F9FB", edgecolor="#607080", linewidth=1.1, linestyle="--", zorder=2,
    )
    ax.add_patch(resp)
    ax.text(0.048, 0.278, "Conformal Risk-Controlled Output Set C_{1-alpha}(S_t) & Sanitized Multi-Turn History D_t",
            ha="left", va="top", fontsize=9.0, fontweight="bold", color="#184E77", zorder=4)
    ax.text(
        0.048, 0.228,
        "1. Retained Claim c1: Lattice cohomology background passes split-conformal quantile (Recall: 44.4% -> 82.5%, Claim F1: 0.602 -> 0.881).\n"
        "2. Pruned Fabrication c2: Ungrounded 1967 entity rejected (Surviving false-claim rate held at 5.45% <= 6.0% target; Holm p = 7.75e-6).\n"
        "3. Sanitized Turn-2 Context: Dominator CLR strips c2 from D_1 before Turn 2 executes, cutting 3-turn snowball latching by 83.3% to 100.0%.\n"
        "4. Cryptographic Audit Receipt: Canonical sorted-key SHA-384 receipt committed to SQLite WAL store (0.65 ms replay; 10/10 tamper rejected).",
        ha="left", va="top", fontsize=8.0, color="#1F2933", linespacing=1.42, zorder=4,
    )

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    out = FIG_DIR / "fig2_static_claim_graph_workflow.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig3_upstream_bandpass_routing() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(wspace=0.25, top=0.90, bottom=0.23, left=0.065, right=0.98)

    labels = [
        "gemma3:1b\n(1.0B)",
        "gemma2:2b\n(2.6B)",
        "gemma4:e2b\n(2.3B PLE)",
        "gemma4:e4b\n(4.5B PLE)",
        "Static Pool\n(1B-12B)",
        "gemma4:12b\n(Solo Senior)",
        "Pass 1 Model\nBandpass (Ours)",
        "Cross-Family\nBandpass (Ours)",
    ]
    vals = [50.5, 68.5, 70.5, 87.0, 91.5, 92.5, 93.0, 95.0]
    counts = ["101/200", "137/200", "141/200", "174/200", "183/200", "185/200", "186/200", "190/200"]
    colors = [SLATE, SLATE, SLATE, "#3B7A9E", CRIMSON, AMBER, EMERALD, PRIMARY]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="#22303C", linewidth=0.6, zorder=3)
    ax1.axhline(92.5, color=AMBER, linestyle="--", linewidth=1.1, zorder=2, label="Solo 12B ceiling (92.5%, 185/200)")
    ax1.set_ylim(42, 105.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.0)
    ax1.set_ylabel("Blind Top-1 Match with Hidden 26B (%)")
    ax1.set_title("(a) Upstream Expert Bandpass Routing vs. Solo Rungs (N = 200)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    y_offsets = [0.9, 0.9, 0.9, 0.9, 0.9, 4.1, 0.9, 0.9]
    for bar, v, c_str, y_off in zip(bars, vals, counts, y_offsets):
        bx = bar.get_x() + bar.get_width() / 2.0
        if y_off > 2.0:
            ax1.plot([bx, bx], [v + 0.4, v + y_off - 0.3], color="#6B7280", linewidth=0.6, zorder=2)
        ax1.text(
            bx, v + y_off, f"{v:.1f}%\n({c_str})",
            ha="center", va="bottom", fontsize=6.9,
            fontweight="bold" if v >= 92.5 else "normal", color="#111827",
        )

    m_names = ["1B", "2B", "E2B (2.3B)", "E4B (4.5B)", "12B (Senior)"]
    w_math016 = [0.0, 0.0, 0.0, 0.0, 100.0]
    w_math042 = [0.0, 0.0, 5.70, 44.10, 50.19]

    xm = np.arange(len(m_names))
    bw = 0.34
    b1 = ax2.bar(xm - bw / 2, w_math016, width=bw, color=PRIMARY, edgecolor="#22303C", linewidth=0.6,
                 label="MATH-016 (A_tau0 = 1: Juniors muted 0%, 12B = 100%)", zorder=3)
    b2 = ax2.bar(xm + bw / 2, w_math042, width=bw, color=EMERALD, edgecolor="#22303C", linewidth=0.6,
                 label="MATH-042 (A_tau0 = 3: E4B+E2B correct 12B error)", zorder=3)

    ax2.set_ylim(0, 114)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(m_names, fontsize=8.4)
    ax2.set_ylabel("Pass 1 Expert Routing Weight w*(m) (%)")
    ax2.set_title("(b) Pass 1 Expert Weights on Representative Queries")
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper left", fontsize=7.7, frameon=True, facecolor="white")

    for g_idx, b_grp in enumerate((b1, b2)):
        for bar in b_grp:
            h = bar.get_height()
            x_shift = 0.04 if (g_idx == 1 and h > 45.0) else 0.0
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0 + x_shift, h + 1.5, f"{h:.1f}%",
                ha="center", va="bottom", fontsize=7.2,
                fontweight="bold" if h > 0 else "normal",
            )

    out = FIG_DIR / "fig3_upstream_bandpass_routing.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig4_notrade_upward_steering() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.02, 1.15]})
    fig.subplots_adjust(wspace=0.25, top=0.89, bottom=0.20, left=0.065, right=0.98)

    # Panel (a): High-Power Hard Algorithmic Suite (N = 300, Frozen Router, p = 4.27e-11)
    regimes = [
        "Unsteered\ngemma4:26b",
        "Same-Family\nNo-Trade (1B-12B)",
        "Cross-Family\nNo-Trade (Ours)",
        "Exploratory Direct\nHandoff (NO_TRADE)",
    ]
    accs = [53.67, 53.33, 70.67, 93.67]
    sub = ["161/300 (base)", "160/300 (-1 net)", "212/300 (+51, p=4.3e-11)", "281/300 (non-pre-reg)"]
    cols = [SLATE, CRIMSON, EMERALD, PRIMARY]

    xr = np.arange(len(regimes))
    bars = ax1.bar(xr, accs, width=0.56, color=cols, edgecolor="#22303C", linewidth=0.6, zorder=3)
    ax1.axhline(53.67, color=SLATE, linestyle="--", linewidth=1.0, zorder=2, label="Unsteered 26B baseline (53.7%)")
    ax1.set_ylim(38.0, 106.0)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(regimes, fontsize=8.0)
    ax1.set_ylabel("Target gemma4:26b / Routed Accuracy (%)")
    ax1.set_title("(a) High-Power Algorithmic Steering (N = 300, Frozen Router)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white")

    for bar, v, s_txt in zip(bars, accs, sub):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 1.2, f"{v:.1f}%\n{s_txt}",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    # Panel (b): Five-Architecture Matched N=90 Competence-Weighted Steering (50% Silent NO_TRADE)
    targets = [
        "Cloud Gemini\n3.5 Flash Lite",
        "Google Gemma 4\n26B (MoE)",
        "NVIDIA Mamba-2\n4B (SSM)",
        "Alibaba Qwen 3\n30B (0-Qwen)",
        "Mistral 3\n8B (Dense)",
    ]
    base_d = [86.67, 58.89, 46.67, 44.44, 35.56]
    steer_d = [96.67, 81.11, 66.67, 61.11, 62.22]
    deltas = ["+10.0 pp\n(10:1)", "+22.2 pp\n(23:3)", "+20.0 pp\n(18:0)", "+16.7 pp\n(15:0)", "+26.7 pp\n(24:0)"]

    xd = np.arange(len(targets))
    bw = 0.35
    b_base = ax2.bar(xd - bw / 2, base_d, width=bw, color=SLATE, edgecolor="#22303C", linewidth=0.6,
                     label="Unsteered Target Baseline (N = 90)", zorder=3)
    b_str = ax2.bar(xd + bw / 2, steer_d, width=bw, color=EMERALD, edgecolor="#22303C", linewidth=0.6,
                    label="Competence-Weighted No-Trade Steered (50% Silent)", zorder=3)
    ax2.set_ylim(0, 118.0)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(targets, fontsize=7.6)
    ax2.set_ylabel("Live Target Accuracy on Matched Slice (%)")
    ax2.set_title("(b) Zero-Lineage & Cloud Transfer Across 5 Architectures (N = 90)")
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white")

    for bar in b_base:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.3, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=6.9, color="#334155")
    for bar, d_lbl in zip(b_str, deltas):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0 + 0.03, h + 1.3, f"{h:.1f}%\n{d_lbl}",
                 ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#0F5132")

    out = FIG_DIR / "fig4_notrade_upward_steering.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig5_conformal_claim_and_graph_taint() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.05), gridspec_kw={"width_ratios": [1.0, 1.08]})
    fig.subplots_adjust(wspace=0.27, top=0.90, bottom=0.18, left=0.07, right=0.98)

    metrics_lbl = ["Valid-Claim\nRecall (%)", "Surviving Claim\nPrecision (%)", "Overall Claim\nF1 Score (x100)", "Surviving Error\nRate (% down)"]
    mono_vals = [44.44, 93.33, 60.22, 6.67]
    stereo_vals = [82.54, 94.55, 88.14, 5.45]

    xm = np.arange(len(metrics_lbl))
    bw = 0.34
    bm = ax1.bar(xm - bw / 2, mono_vals, width=bw, color=CRIMSON, edgecolor="#22303C", linewidth=0.6,
                 label="Single-Model Conformal Self-Check (26B)", zorder=3)
    bs = ax1.bar(xm + bw / 2, stereo_vals, width=bw, color=EMERALD, edgecolor="#22303C", linewidth=0.6,
                 label="3-Family Graph+Collision Conformal (Ours)", zorder=3)
    ax1.set_ylim(0, 126)
    ax1.set_xticks(xm)
    ax1.set_xticklabels(metrics_lbl, fontsize=8.1)
    ax1.set_ylabel("Percentage / Scaled Score")
    ax1.set_title("(a) Split-Conformal Claim Filtering (p = 1.55e-6)")
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    for grp in (bm, bs):
        for bar in grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    fams = ["IBM Granite 4\n(3B)", "Google Gemma 4\n(E4B 4.5B)", "Alibaba Qwen 3.5\n(4B)"]
    raw_snow = [100.0, 87.5, 90.0]
    v20_clr = [23.1, 25.0, 10.0]
    v21_cusum = [16.7, 14.3, 0.0]

    xf = np.arange(len(fams))
    w3 = 0.25
    b_raw = ax2.bar(xf - w3, raw_snow, width=w3, color=CRIMSON, edgecolor="#22303C", linewidth=0.6,
                    label="Unguarded Multi-Turn Dialogue", zorder=3)
    b_v20 = ax2.bar(xf, v20_clr, width=w3, color=AMBER, edgecolor="#22303C", linewidth=0.6,
                    label="Dominator-CLR Taint Graph Only", zorder=3)
    b_v21 = ax2.bar(xf + w3, v21_cusum, width=w3, color=EMERALD, edgecolor="#22303C", linewidth=0.6,
                    label="Dominator-CLR + Hawkes/CUSUM (Ours)", zorder=3)

    ax2.set_ylim(0, 128)
    ax2.set_xticks(xf)
    ax2.set_xticklabels(fams, fontsize=8.4)
    ax2.set_ylabel("Downstream Hallucinated Turns (%)")
    ax2.set_title("(b) Multi-Turn Taint Quarantine & Sequential Stopping")
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

    for grp in (b_raw, b_v20, b_v21):
        for bar in grp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    out = FIG_DIR / "fig5_conformal_claim_and_graph_taint.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def make_fig6_halbwachs_reactive_verification() -> Path:
    """Two-panel monochrome figure in the style of Halbwachs (1993): (a) modular verification
    wrapper with the conformal contract replacing the black-box LLM, (b) the weak-bisimulation
    quotient of the router kernel as a symmetric three-state automaton."""
    import json
    from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
    from matplotlib.path import Path as MPath

    ink = "#111111"
    lw = 1.0
    serif = {"family": "DejaVu Serif"}
    mono = {"family": "DejaVu Sans Mono"}

    receipt_path = REPO_ROOT.parent / "evidence" / "synchronous_observer_bisimulation_v1.json"
    full_states, quot_states, reachable = 6, 3, 10
    if receipt_path.exists():
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        full_states = doc["bisimulation"]["full_states"]
        quot_states = doc["bisimulation"]["quotient_states"]
        reachable = doc["valid_kernel"]["reachable_states"]
        assert sorted(doc["bisimulation"]["blocks"]) == ["C0_READY", "C1_ESCALATED", "C2_CONTAINED"]

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.6, 5.1), gridspec_kw={"width_ratios": [0.9, 1.1]})
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.10, wspace=0.02)

    def box(ax, x0, y0, x1, y1, dashed=False, z=2):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=ink, linewidth=lw,
                               linestyle=(0, (5, 3)) if dashed else "-", zorder=z))

    def arrow(ax, a, b, rad=0.0, patchA=None, patchB=None):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, linewidth=lw, color=ink,
                                     connectionstyle=f"arc3,rad={rad}", patchA=patchA, patchB=patchB,
                                     shrinkA=0, shrinkB=0, zorder=3))

    # ---- Panel (a): modular verification wrapper ----
    axa.set_xlim(0, 12.4)
    axa.set_ylim(0, 8.2)
    axa.set_aspect("equal")
    axa.axis("off")
    box(axa, 1.3, 0.7, 10.9, 5.4, dashed=True)
    axa.text(1.55, 5.05, "P'", fontsize=13, style="italic", va="top", **serif)
    box(axa, 2.1, 1.3, 5.1, 3.3)
    axa.text(3.6, 2.55, "P", fontsize=14, ha="center", va="center", style="italic", **serif)
    axa.text(3.6, 1.8, "router kernel", fontsize=8.6, ha="center", va="center", **serif)
    box(axa, 7.7, 1.3, 10.3, 3.3)
    axa.text(9.0, 2.55, "B", fontsize=14, ha="center", va="center", style="italic", **serif)
    axa.text(9.0, 1.8, "observer", fontsize=8.6, ha="center", va="center", **serif)
    arrow(axa, (5.1, 2.3), (7.7, 2.3))
    axa.text(6.4, 2.55, "inputs, outputs", fontsize=7.6, ha="center", va="bottom", **mono)
    arrow(axa, (10.3, 2.3), (12.1, 2.3))
    axa.text(11.55, 2.55, "OK", fontsize=10, ha="center", va="bottom", **serif)
    arrow(axa, (0.2, 2.3), (2.1, 2.3))
    axa.text(0.58, 2.02, "events", fontsize=7.6, ha="center", va="top", **mono)
    box(axa, 2.0, 3.95, 5.2, 4.95)
    axa.text(3.6, 4.62, "assert C_conf", fontsize=8.6, ha="center", va="center", **mono)
    axa.text(3.6, 4.2, "P(not C) <= alpha", fontsize=7.4, ha="center", va="center", **mono)
    arrow(axa, (3.6, 3.95), (3.6, 3.3))
    box(axa, 2.0, 6.5, 5.2, 7.7)
    axa.text(3.6, 7.1, "Q", fontsize=14, ha="center", va="center", style="italic", **serif)
    axa.text(3.6, 6.7, "black-box LLM", fontsize=8.6, ha="center", va="center", **serif)
    axa.annotate("", xy=(3.6, 4.95), xytext=(3.6, 6.5),
                 arrowprops=dict(arrowstyle="-|>", color=ink, lw=lw, linestyle=(0, (2, 2)), shrinkA=0, shrinkB=0))
    axa.text(3.85, 5.72, "replaced by", fontsize=8.0, ha="left", va="center", style="italic", **serif)
    axa.text(6.2, 0.95, "%d reachable (state, memory) pairs, 0 violations" % reachable,
             fontsize=8.0, ha="center", va="center", **serif)

    # ---- Panel (b): reduced automaton ----
    axb.set_xlim(-10.8, 10.8)
    axb.set_ylim(-4.5, 10.6)
    axb.set_aspect("equal")
    axb.axis("off")
    r = 0.92
    pos = {"C0": (-3.6, -0.2), "C1": (3.6, -0.2), "C2": (0.0, 6.03)}
    circ = {}
    legend = {"C0": "ready", "C1": "escalated", "C2": "contained"}
    for name, (x, y) in pos.items():
        c = Circle((x, y), r, fill=False, edgecolor=ink, linewidth=lw, zorder=2)
        axb.add_patch(c)
        circ[name] = c
        axb.text(x, y + 0.22, name, fontsize=12.5, ha="center", va="center", **serif)
        axb.text(x, y - 0.38, legend[name], fontsize=7.0, ha="center", va="center", style="italic", **serif)
    axb.add_patch(FancyArrowPatch((-6.4, 1.2), (pos["C0"][0] - 0.66, pos["C0"][1] + 0.66), arrowstyle="-|>",
                                  mutation_scale=11, linewidth=lw, color=ink, zorder=3))

    def link(a, b, rad):
        arrow(axb, pos[a], pos[b], rad=rad, patchA=circ[a], patchB=circ[b])

    link("C0", "C1", 0.28)    # contested? / peer_call!   (below)
    link("C1", "C0", 0.28)    # commit?, reset?           (above)
    link("C0", "C2", -0.24)   # taint? / quarantine!      (outer left)
    link("C2", "C0", -0.22)   # reset? / clear!           (inner)
    link("C1", "C2", 0.24)    # taint?, peer_disagree?    (outer right)

    def loop(name, angle_deg, size):
        x, y = pos[name]
        th = np.deg2rad(angle_deg)
        d = np.deg2rad(20)
        p0 = (x + r * np.cos(th - d), y + r * np.sin(th - d))
        p3 = (x + r * np.cos(th + d), y + r * np.sin(th + d))
        c1 = (x + size * np.cos(th - 0.75 * d), y + size * np.sin(th - 0.75 * d))
        c2 = (x + size * np.cos(th + 0.75 * d), y + size * np.sin(th + 0.75 * d))
        path = MPath([p0, c1, c2, p3], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
        axb.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=11, linewidth=lw,
                                      color=ink, fill=False, zorder=3))

    loop("C0", 210, 3.0)
    loop("C1", -30, 3.0)
    loop("C2", 90, 3.0)

    def lab(x, y, text, ha="center", va="center", fs=7.3):
        axb.text(x, y, text, fontsize=fs, ha=ha, va=va, linespacing=1.4, **mono)

    lab(-6.1, -1.4, "settled? / silent_pass!\ncommit? / emit_ok!\nreset? / clear!", ha="right")
    lab(6.1, -1.4, "settled? / await!\ncontested? / await!", ha="left")
    lab(0.0, 9.6, "settled?, contested?, commit?,\ntaint? / abstain!")
    lab(0.0, -2.15, "contested? / peer_call!")
    lab(0.60, 1.55, "commit? / emit_ok!\nreset? / clear!", fs=6.9)
    lab(-3.3, 3.5, "taint? / quarantine!", ha="right")
    lab(3.3, 3.5, "taint?, peer_disagree?\n/ quarantine!", ha="left")
    lab(0.45, 3.55, "reset?\n/ clear!", ha="left", fs=6.9)
    axb.text(0.0, -3.5, "%d kernel states reduced to %d by weak bisimulation" % (full_states, quot_states),
             fontsize=8.0, ha="center", va="top", **serif)
    fig.text(0.255, 0.04, "(a)", fontsize=11, ha="center", va="center", **serif)
    fig.text(0.735, 0.04, "(b)", fontsize=11, ha="center", va="center", **serif)

    out = FIG_DIR / "fig6_halbwachs_reactive_verification.png"
    fig.savefig(out, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIG_DIR.glob("*.png"):
        old.unlink()
    outs = [
        make_fig1_architecture_workflow(),
        make_fig2_static_claim_graph_workflow(),
        make_fig3_upstream_bandpass_routing(),
        make_fig4_notrade_upward_steering(),
        make_fig5_conformal_claim_and_graph_taint(),
        make_fig6_halbwachs_reactive_verification(),
    ]
    for f in outs:
        print(f"Generated {f.relative_to(REPO_ROOT)} ({f.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
