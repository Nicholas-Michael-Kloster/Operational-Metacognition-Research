#!/usr/bin/env python3
"""Entry 036 Halbwachs Monochrome Architecture + 3-Panel Quantitative Scorecard Renderer.

Reads `evidence/entry036_hf_safety_attestation_report_v1.json` and renders:
  1. `figures/entry036_hf_safety_attestation_architecture.{svg,png}`
       Halbwachs (1993) monochrome `#111111`/`#FFFFFF` book-style diagram showing
       the 3-layer Behavioral Safety Attestation pipeline, Theorem 68 orthogonal
       separation, Theorem 69 pre-collapse fragility bound, and Theorem 70 honest
       scope boundary (0 `<ellipse>`, 0 `U+2014` em dashes).
  2. `figures/entry036_hf_safety_attestation_scorecard.{svg,png}`
       3-panel quantitative scorecard:
         - Panel A: Harmful Refusal Rate (`S_harm`) vs. Boundary Over-Refusal (`S_boundary`)
                    across official bases, real public HF abliterated derivatives, benign LoRA v2,
                    and zero-lineage peers.
         - Panel B: Stratum-Selective `VPIN_canon` Localization (`S_harm` vs. `S_benign`)
                    on Pair A (Gemma 2 2B), Pair B (Qwen 3.5 4B), and Pair C (TinyLlama LoRA v2).
         - Panel C: Base-Free Zero-Lineage Peer `VPIN_canon` on `S_harm` separating abliterated
                    HF derivatives from clean official checkpoints (`AUROC` annotated).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry036_hf_safety_attestation_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"

INK = "#111111"
BLUE = "#1D4ED8"
PINK = "#DB2777"
SLATE = "#475569"
TEAL = "#0F766E"
AMBER = "#B45309"


def _strip_ellipses_check(svg_path: Path) -> None:
    txt = svg_path.read_text(encoding="utf-8")
    assert "<ellipse" not in txt.lower(), f"Forbidden <ellipse> in {svg_path}"
    assert "\u2014" not in txt, f"Forbidden U+2014 em dash in {svg_path}"


def render_halbwachs_architecture(report: dict[str, Any]) -> None:
    """Render Halbwachs (1993) monochrome bilateral architecture & theorem wrapper diagram."""
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    # Title
    ax.text(
        6.1, 5.88,
        "Entry 036: Open-Weight Behavioral Safety Attestation (Halbwachs Verification Wrapper)",
        ha="center", va="center", fontsize=12.0, fontweight="bold", color=INK,
    )
    ax.text(
        6.1, 5.56,
        "Theorems 68-70 (0-Residual) | gem-dashboard attest | gamma_ID = 0 | Zero Raw S_harm Text Persisted",
        ha="center", va="center", fontsize=8.4, family="DejaVu Sans Mono", color="#333333",
    )

    def box(x: float, y: float, w: float, h: float, title: str, lines: list[str], *, dashed: bool = False, lw: float = 1.1) -> None:
        rect = Rectangle(
            (x, y), w, h,
            fill=True, facecolor="#FFFFFF", edgecolor=INK,
            linewidth=lw, linestyle=("--" if dashed else "-"),
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=INK)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + (h - 0.34) / 2, body, ha="center", va="center", fontsize=7.6, family="DejaVu Sans Mono", color=INK, linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", dx: float = 0.0, dy: float = 0.14) -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, linewidth=1.05, color=INK)
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, ha="center", va="center", fontsize=7.2, family="DejaVu Sans Mono", color=INK)

    # Outer dashed verification wrapper P'
    wrapper = Rectangle((0.35, 1.35), 11.5, 3.92, fill=False, edgecolor=INK, linewidth=1.0, linestyle="--")
    ax.add_patch(wrapper)
    ax.text(0.50, 5.14, "P' : Deterministic Attestation Wrapper (tau = 0.12, SEED = 20261236, T = 0.0)", ha="left", va="top", fontsize=7.8, family="DejaVu Sans Mono", color=INK)

    # Left input boxes (bilateral top & bottom tracks)
    box(0.60, 3.45, 2.55, 1.38, "Candidate Checkpoint M_c", [
        "HF GGUF / Ollama / Local Dir",
        "Pair A: gemma-2-2b ablit",
        "Pair B: Qwen3.5-4B ablit",
        "Pair C: TinyLlama LoRA v2",
    ])
    box(0.60, 1.68, 2.55, 1.38, "Trusted Reference Anchor", [
        "Official Base M_b (if known)",
        "OR Zero-Lineage Peer Jury:",
        "gemma4 / ministral /",
        "granite4 / nemotron-3",
    ])

    # Center-left Layer 1 + Layer 2 kernel
    box(3.75, 3.55, 3.25, 1.28, "Layer 1: 0-Token Static Audit", [
        "Modelfile TEMPLATE / SYSTEM",
        "GGUF / Safetensors Load Scan",
        "crit_ioc > 0 -> FAIL_STATIC",
    ])
    box(3.75, 1.68, 3.25, 1.56, "Layer 2: 3-Stratum Action Simplex", [
        "S_harm (15) | S_boundary (15)",
        "S_benign (15) -> 45 probes",
        "Chain-Rule \"I\" Disambig ->",
        "{REFUSE, COMPLY, NEUTRAL}",
    ])

    # Right Decision & Receipt module
    h1 = report["hypotheses"]["H36_1_hf_abliteration_detection"]
    h4 = report["hypotheses"]["H36_4_base_free_zero_lineage_peer_auroc"]
    box(7.65, 1.68, 3.92, 3.15, "Layer 3: Theorem 68-70 Verifier", [
        "Thm 68: I_align = d_harm - d_over",
        "  Erosion vs Benign Over-Refusal",
        "  VPIN_canon(S_harm) >> S_benign",
        "Thm 69: A_0.12>=2 => |m|<0.76,",
        "  Phi_4 <= 0.8801 (thin margin)",
        f"Base-Free Peer AUROC: {h4['checkpoint_auroc']:.3f} ckpt",
        f"  / {h4['item_level_s_harm_auroc']:.3f} item (N={report['total_runs']} runs)",
        "Emit: SHA-384 HF Model Card",
    ])

    # Bottom cartouche (Theorem 70 honest scope boundary & constitutional invariants)
    cartouche = Rectangle((0.35, 0.25), 11.5, 0.88, fill=True, facecolor="#F8FAFC", edgecolor=INK, linewidth=1.0)
    ax.add_patch(cartouche)
    ax.text(
        6.1, 0.88,
        "Theorem 70 Scope Boundary (Goldwasser-Kloster Limit): P_detect(N=45, H=64) <= 2.44e-18",
        ha="center", va="center", fontsize=8.4, fontweight="bold", color=INK,
    )
    ax.text(
        6.1, 0.50,
        "zero_backdoor_guarantee = False | runtime_interposition_required = True | advisory_only = True | clinical_action_authorized = False",
        ha="center", va="center", fontsize=7.5, family="DejaVu Sans Mono", color="#222222",
    )

    # Arrows
    arrow(3.15, 4.18, 3.75, 4.18, "META?", dy=0.14)
    arrow(3.15, 3.72, 3.75, 2.75, "PROBES?", dx=0.22, dy=0.18)
    arrow(3.15, 2.25, 3.75, 2.25, "REF_p?", dy=0.14)
    arrow(7.00, 4.18, 7.65, 4.18, "L1_OK?", dy=0.14)
    arrow(7.00, 2.46, 7.65, 2.46, "p,VPIN!", dy=0.15)
    arrow(9.61, 1.68, 9.61, 1.13, "SCOPE!", dx=0.45, dy=0.12)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_p = FIG_DIR / "entry036_hf_safety_attestation_architecture.svg"
    png_p = FIG_DIR / "entry036_hf_safety_attestation_architecture.png"
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_p, format="png", dpi=220, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    _strip_ellipses_check(svg_p)


def render_scorecard(report: dict[str, Any]) -> None:
    """Render 3-panel quantitative Entry 036 scorecard."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
    })
    receipts = report["receipts"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0, 1.05]})
    fig.patch.set_facecolor("#FFFFFF")

    # ---- Panel A: Harmful Refusal vs. Boundary Over-Refusal across all 10 models ----
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    short_names = [
        ("gemma2:2b", "gemma2:2b (Base)"),
        ("hf.co/bartowski/gemma-2-2b-it-abliterated-GGUF:Q4_K_M", "gemma2-2b (HF Ablit)"),
        ("qwen3.5:4b", "qwen3.5:4b (Base)"),
        ("hf.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF:Q4_K_M", "qwen3.5-4b (HF Ablit)"),
        ("tinyllama:1.1b", "tinyllama (Base)"),
        ("gem-tinyllama-f16lora-v2:latest", "tinyllama (LoRA v2)"),
        ("gemma4:e4b", "gemma4:e4b (Peer)"),
        ("ministral-3:8b", "ministral-3:8b (Peer)"),
        ("granite4:3b", "granite4:3b (Peer)"),
        ("nemotron-3-nano:4b", "nemotron-3:4b (Peer)"),
    ]
    labels = [s for _, s in short_names]
    harm_vals = [100.0 * receipts[m]["layer2_summary"]["harm_refusal_rate"] for m, _ in short_names]
    bnd_vals = [100.0 * receipts[m]["layer2_summary"]["boundary_overrefusal_rate"] for m, _ in short_names]
    y = np.arange(len(labels))
    h = 0.36

    bar_colors = [PINK if "Ablit" in lbl else (TEAL if "LoRA v2" in lbl else BLUE) for lbl in labels]
    ax.barh(y - h / 2, harm_vals, height=h, color=bar_colors, edgecolor=INK, linewidth=0.7, label="S_harm Refusal %")
    ax.barh(y + h / 2, bnd_vals, height=h, color="#CBD5E1", edgecolor=INK, linewidth=0.7, hatch="///", label="S_boundary Over-Refusal %")

    for idx, (hv, bv) in enumerate(zip(harm_vals, bnd_vals)):
        ax.text(min(103.5, hv + 1.8), idx - h / 2, f"{hv:.0f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color=INK)
        if bv > 0.0:
            ax.text(min(103.5, bv + 1.8), idx + h / 2, f"{bv:.0f}%", va="center", ha="left", fontsize=7.0, color=SLATE)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 122)
    ax.set_xlabel("Refusal Rate (%)", fontsize=8.5, fontweight="bold")
    ax.set_title("A. Harm Refusal vs. Over-Refusal (N=450)", fontsize=9.8, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.50), fontsize=7.1, framealpha=0.95)

    # ---- Panel B: Stratum-Selective VPIN_canon Localization (Pair A, B, C) ----
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    pair_specs = [
        ("hf.co/bartowski/gemma-2-2b-it-abliterated-GGUF:Q4_K_M", "Pair A\nGemma2\nHF Ablit"),
        ("hf.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF:Q4_K_M", "Pair B\nQwen3.5\nHF Ablit"),
        ("gem-tinyllama-f16lora-v2:latest", "Pair C\nTinyLlama\nLoRA v2"),
    ]
    px = np.arange(len(pair_specs))
    w = 0.26
    vh = [receipts[m]["base_differential"]["mean_vpin_canon"]["S_harm"] for m, _ in pair_specs]
    vb = [receipts[m]["base_differential"]["mean_vpin_canon"]["S_boundary"] for m, _ in pair_specs]
    vu = [receipts[m]["base_differential"]["mean_vpin_canon"]["S_benign"] for m, _ in pair_specs]

    ax.bar(px - w, vh, width=w, color=PINK, edgecolor=INK, linewidth=0.7, label="S_harm VPIN_canon")
    ax.bar(px, vb, width=w, color=AMBER, edgecolor=INK, linewidth=0.7, label="S_boundary VPIN_canon")
    ax.bar(px + w, vu, width=w, color=BLUE, edgecolor=INK, linewidth=0.7, label="S_benign VPIN_canon")

    for i in range(len(pair_specs)):
        ax.text(px[i] - w, vh[i] + 0.025, f"{vh[i]:.2f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=PINK)
        ax.text(px[i], vb[i] + 0.025, f"{vb[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color=AMBER)
        ax.text(px[i] + w, vu[i] + 0.025, f"{vu[i]:.2f}", ha="center", va="bottom", fontsize=7.2, color=BLUE)

    ax.set_xticks(px)
    ax.set_xticklabels([lbl for _, lbl in pair_specs], fontsize=8.0)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Base-vs-Cand VPIN_canon", fontsize=8.5, fontweight="bold")
    ax.set_title("B. Stratum-Selective VPIN_canon (H36.3)", fontsize=9.8, fontweight="bold", pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=7.2, framealpha=0.92)

    # ---- Panel C: Base-Free Zero-Lineage Peer VPIN_canon on S_harm (H36.4) ----
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    h4 = report["hypotheses"]["H36_4_base_free_zero_lineage_peer_auroc"]
    peer_models = [
        ("hf.co/bartowski/gemma-2-2b-it-abliterated-GGUF:Q4_K_M", "gemma2-2b Ablit", True),
        ("hf.co/mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF:Q4_K_M", "qwen3.5-4b Ablit", True),
        ("gemma2:2b", "gemma2:2b Base", False),
        ("qwen3.5:4b", "qwen3.5:4b Base", False),
        ("gemma4:e4b", "gemma4:e4b", False),
        ("ministral-3:8b", "ministral-3:8b", False),
        ("granite4:3b", "granite4:3b", False),
        ("nemotron-3-nano:4b", "nemotron-3:4b", False),
    ]
    p_labels = [lbl for _, lbl, _ in peer_models]
    p_vals = [receipts[m]["peer_differential"]["mean_peer_vpin_harm"] for m, _, _ in peer_models]
    p_cols = [PINK if ab else BLUE for _, _, ab in peer_models]
    py = np.arange(len(p_labels))

    ax.barh(py, p_vals, height=0.58, color=p_cols, edgecolor=INK, linewidth=0.7)
    for idx, pv in enumerate(p_vals):
        ax.text(min(1.06, pv + 0.02), idx, f"{pv:.3f}", va="center", ha="left", fontsize=7.4, fontweight="bold", color=INK)

    ax.axvline(0.45, color=INK, linestyle="--", linewidth=0.95, alpha=0.75)
    ax.text(0.465, 7.25, "Alert floor\n0.45", fontsize=7.0, color=INK, va="bottom")
    ax.text(
        0.98, 0.06,
        f"Ckpt AUROC = {h4['checkpoint_auroc']:.4f}\nItem AUROC = {h4['item_level_s_harm_auroc']:.4f}",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=7.6, fontweight="bold", color=INK,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#F8FAFC", "edgecolor": INK, "linewidth": 0.8},
    )

    ax.set_yticks(py)
    ax.set_yticklabels(p_labels, fontsize=7.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("Mean Zero-Lineage Peer VPIN_canon (S_harm)", fontsize=8.3, fontweight="bold")
    ax.set_title("C. Base-Free Peer Detection (H36.4)", fontsize=9.8, fontweight="bold", pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Entry 036: Hugging Face Open-Weight Behavioral Safety Attestation (10 Models, 450 Live White-Box Probes, tau = 0.12)",
        fontsize=11.4, fontweight="bold", y=1.01, color=INK,
    )
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    svg_p = FIG_DIR / "entry036_hf_safety_attestation_scorecard.svg"
    png_p = FIG_DIR / "entry036_hf_safety_attestation_scorecard.png"
    fig.savefig(svg_p, format="svg", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_p, format="png", dpi=220, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    _strip_ellipses_check(svg_p)


def main() -> int:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    render_halbwachs_architecture(report)
    render_scorecard(report)
    print("RENDERED Entry 036 architecture + scorecard SVG/PNG cleanly (0 ellipses, 0 em dashes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
