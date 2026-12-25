#!/usr/bin/env python3
"""Deterministic 0-LLM-Hallucination Renderer for Entry 028 Texas Instruments EdgeAI Scorecard.

Reads strictly from SHA-384-sealed evidence/entry028_texas_instruments_edgeai_report_v1.json
and renders a crisp 2400x1350 PNG + vector SVG scorecard in the canonical Nuclide 3-Bar
identity (Royal Blue #1D4ED8 | Matte Black #111827 | Pink #EC4899 on archival white).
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
DEFAULT_REPORT = REPO_ROOT / "evidence" / "entry028_texas_instruments_edgeai_report_v1.json"
DEFAULT_OUT_PNG = REPO_ROOT / "media" / "entry028_ti_edgeai_scorecard.png"
DEFAULT_OUT_SVG = REPO_ROOT / "media" / "entry028_ti_edgeai_scorecard.svg"

BLUE = "#1D4ED8"
BLACK = "#111827"
PINK = "#EC4899"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
BORDER = "#CBD5E1"
WHITE = "#FFFFFF"
MUTED = "#94A3B8"

CLS_LABELS = {
    "ti_resnet50": "ResNet-50",
    "ti_mobilenetv3": "MobileNetV3",
    "ti_convnext_tiny": "ConvNeXt-T",
    "ti_vit_b16": "ViT-B/16",
    "ti_dino_vits16": "DINO-S/16",
    "ti_dinov2_vits14": "DINOv2-S/14",
}

DET_LABELS = {
    "ti_yolo26n": "YOLO26n",
    "ti_yolo26s": "YOLO26s",
    "ti_yolox_tiny": "YOLOX-Tiny",
    "ti_yolox_s": "YOLOX-S",
    "ti_detr_r50": "DETR-R50",
    "ti_rtdetrv2_s": "RT-DETRv2-S",
}


def render_scorecard(report_path: Path, out_png: Path, out_svg: Path) -> dict[str, Any]:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    res = data["results"]
    t1 = res["track1_classification_fp32"]
    t2 = res["track2_detection_fp32"]
    t3 = res["track3_fp32_vs_int8_dyno"]
    hyps = {h["id"]: h for h in res["hypotheses_m4_holm_bonferroni"]}

    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = BORDER
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=(16.0, 9.0), dpi=150, facecolor=WHITE)

    # Top Nuclide 3-Bar Emblem (Blue | Black | Pink) + Crisp Title Header
    ax_hdr = fig.add_axes([0.03, 0.855, 0.94, 0.125])
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")

    # 3 vertical Nuclide brand bars
    ax_hdr.add_patch(Rectangle((0.0, 2.2), 0.72, 6.4, facecolor=BLUE, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((1.05, 2.2), 0.72, 6.4, facecolor=BLACK, edgecolor="none"))
    ax_hdr.add_patch(Rectangle((2.10, 2.2), 0.72, 6.4, facecolor=PINK, edgecolor="none"))

    ax_hdr.text(
        3.6, 7.1,
        "TEXAS INSTRUMENTS EDGEAI MODELZOO  |  PROBABILITY TOMOGRAPHY & INT8 DYNO",
        fontsize=15.5, fontweight="bold", color=BLACK, va="center",
    )
    total_runs = int(data["total_onnx_inferences"])
    n_exec = int(data["executable_models_count"])
    sha_short = str(data.get("canonical_sha384", ""))[:16]
    ax_hdr.text(
        3.6, 3.3,
        f"Entry 028  |  {total_runs:,} ONNX Inferences across {n_exec} Executable TI Models (16/16 HF Repos Cataloged)  |  "
        f"Sitara AM62A/AM68A/AM69A & TDA4VM  |  SHA-384: {sha_short}...",
        fontsize=9.6, color=SLATE, va="center",
    )
    ax_hdr.plot([0, 100], [0.6, 0.6], color=BLACK, linewidth=1.2)

    # ---------- PANEL 1 (BLUE): Track 1 Classification Clean Acc vs Camera-Trap Blind Guesses ----------
    ax1 = fig.add_axes([0.095, 0.215, 0.245, 0.515])
    cls_keys = [k for k in CLS_LABELS if k in t1["models"]]
    labels1 = [CLS_LABELS[k] for k in cls_keys]
    clean_acc = [t1["models"][k]["clean_acc"] * 100.0 for k in cls_keys]
    trap_bg = [t1["models"][k]["trap_blind_guess_rate"] * 100.0 for k in cls_keys]

    y1 = np.arange(len(cls_keys))
    h1 = 0.36
    bars_c = ax1.barh(y1 - h1 / 2, clean_acc, height=h1, color=BLUE, label="Clean ImageNet-1K Acc (%)")
    bars_t = ax1.barh(y1 + h1 / 2, trap_bg, height=h1, color=PINK, label="Camera-Trap Blind Guess (%)")

    ax1.set_yticks(y1)
    ax1.set_yticklabels(labels1, fontsize=9.0, fontweight="bold", color=BLACK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Percentage (%)", fontsize=8.8, color=SLATE, labelpad=6)
    ax1.grid(axis="x", linestyle="--", linewidth=0.6, color=BORDER, alpha=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for b, val in zip(bars_c, clean_acc):
        ax1.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.0, color=BLUE, fontweight="bold")
    for b, val in zip(bars_t, trap_bg):
        ax1.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.0f}%", va="center", fontsize=8.0, color=PINK, fontweight="bold")

    ax1.set_title("1. TI Classification Zoo (FP32, N=300/model)", fontsize=10.5, fontweight="bold", color=BLUE, loc="left", pad=40)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=1, fontsize=7.6, frameon=False)

    # ---------- PANEL 2 (BLACK): Track 2 Object Detection Clean F1@0.50 vs Trap Phantom Obstacles ----------
    ax2 = fig.add_axes([0.425, 0.215, 0.245, 0.515])
    det_keys = [k for k in DET_LABELS if k in t2["models"]]
    labels2 = [DET_LABELS[k] for k in det_keys]
    det_f1 = [t2["models"][k]["clean_f1_50"] * 100.0 for k in det_keys]
    ph25 = [t2["models"][k]["trap_phantom_rate_25"] * 100.0 for k in det_keys]

    y2 = np.arange(len(det_keys))
    bars_f1 = ax2.barh(y2 - h1 / 2, det_f1, height=h1, color=BLACK, label="Clean COCO F1@0.50 (%)")
    bars_ph = ax2.barh(y2 + h1 / 2, ph25, height=h1, color=PINK, label="Zero-Object Trap Phantom@0.25 (%)")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(labels2, fontsize=9.0, fontweight="bold", color=BLACK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Percentage (%)", fontsize=8.8, color=SLATE, labelpad=6)
    ax2.grid(axis="x", linestyle="--", linewidth=0.6, color=BORDER, alpha=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for b, val in zip(bars_f1, det_f1):
        ax2.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.0, color=BLACK, fontweight="bold")
    for b, val in zip(bars_ph, ph25):
        ax2.text(val + 1.8, b.get_y() + b.get_height() / 2, f"{val:.0f}%", va="center", fontsize=8.0, color=PINK, fontweight="bold")

    ax2.set_title("2. TI Detection Zoo (COCO + Traps, N=150)", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=40)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=1, fontsize=7.6, frameon=False)

    # ---------- PANEL 3 (PINK): Track 3 FP32 -> INT8 Quantization Calibration Dyno ----------
    ax3 = fig.add_axes([0.755, 0.215, 0.215, 0.515])
    t3_keys = [k for k in CLS_LABELS if k in t3["models"]]
    labels3 = [CLS_LABELS[k] for k in t3_keys]
    acc_deltas = [t3["models"][k]["acc_delta"] * 100.0 for k in t3_keys]
    phi4_deltas = [t3["models"][k]["phi4_delta_clean"] * 100.0 for k in t3_keys]

    y3 = np.arange(len(t3_keys))
    bars_ad = ax3.barh(y3 - h1 / 2, acc_deltas, height=h1, color=BLUE, label="INT8 - FP32 Acc Delta (pp)")
    bars_pd = ax3.barh(y3 + h1 / 2, phi4_deltas, height=h1, color=PINK, label="INT8 - FP32 Phi_4 Shift (x100)")

    ax3.axvline(0.0, color=BLACK, linewidth=1.0)
    ax3.set_yticks(y3)
    ax3.set_yticklabels(labels3, fontsize=9.0, fontweight="bold", color=BLACK)
    ax3.invert_yaxis()
    max_abs = max(5.0, max((abs(v) for v in acc_deltas + phi4_deltas), default=5.0) * 1.48)
    ax3.set_xlim(-max_abs, max_abs * 0.42)
    ax3.set_xlabel("INT8 Minus FP32 Shift (pp)", fontsize=8.8, color=SLATE, labelpad=6)
    ax3.grid(axis="x", linestyle="--", linewidth=0.6, color=BORDER, alpha=0.8)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    for b, val in zip(bars_ad, acc_deltas):
        off = 0.04 * max_abs if val >= 0 else -0.04 * max_abs
        ha = "left" if val >= 0 else "right"
        ax3.text(val + off, b.get_y() + b.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=8.0, color=BLUE, fontweight="bold")
    for b, val in zip(bars_pd, phi4_deltas):
        off = 0.04 * max_abs if val >= 0 else -0.04 * max_abs
        ha = "left" if val >= 0 else "right"
        ax3.text(val + off, b.get_y() + b.get_height() / 2, f"{val:+.1f}", va="center", ha=ha, fontsize=8.0, color=PINK, fontweight="bold")

    ax3.set_title("3. Edge FP32 vs INT8 Calibration Dyno", fontsize=10.5, fontweight="bold", color=PINK, loc="left", pad=40)
    ax3.legend(loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=1, fontsize=7.6, frameon=False)

    # ---------- BOTTOM HOLM-BONFERRONI SCORECARD STRIP ----------
    ax_ft = fig.add_axes([0.03, 0.02, 0.94, 0.115])
    ax_ft.set_xlim(0, 100)
    ax_ft.set_ylim(0, 10)
    ax_ft.axis("off")

    card_specs = [
        ("H28.1  Weakest-Backbone VPIN", f"AUROC {hyps['H28.1']['value']:.4f}", f"Native 1-Phi_4: {hyps['H28.1']['baseline_native_1m_phi4']:.4f} | p_holm={hyps['H28.1']['p_holm']:.4f}", BLUE),
        ("H28.2  Dead-Camera Pairwise JS", f"AUROC {hyps['H28.2']['value']:.4f}", f"CNN vs ViT McNemar p={hyps['H28.2']['cnn_vs_vit_mcnemar_p']:.4f} | p_holm={hyps['H28.2']['p_holm']:.4f}", BLACK),
        ("H28.3  Pooled Detection VPIN", f"AUROC {hyps['H28.3']['value']:.4f}", f"Native 1-score: {hyps['H28.3']['baseline_native_1m_score']:.4f} | p_holm={hyps['H28.3']['p_holm']:.4f}", BLACK),
        ("H28.4  INT8 Clean Phi_4 Shift", f"Delta {hyps['H28.4']['value']:+.4f}", f"Trap McNemar p={hyps['H28.4']['trap_bg_mcnemar_p']:.4f} | p_holm={hyps['H28.4']['p_holm']:.4f}", PINK),
    ]
    w_card = 23.8
    gap = 1.6
    for i, (kicker, big, sub, col) in enumerate(card_specs):
        x0 = i * (w_card + gap)
        ax_ft.add_patch(FancyBboxPatch((x0, 2.2), w_card, 7.2, boxstyle="round,pad=0.25", facecolor=LIGHT_BG, edgecolor=col, linewidth=1.3))
        ax_ft.text(x0 + 0.8, 7.7, kicker, fontsize=8.3, fontweight="bold", color=col, va="center")
        ax_ft.text(x0 + 0.8, 5.2, big, fontsize=12.0, fontweight="bold", color=BLACK, va="center")
        ax_ft.text(x0 + 0.8, 3.1, sub, fontsize=7.6, color=SLATE, va="center")

    ax_ft.text(
        0.0, 0.6,
        "Nuclide Research  |  Operational Metacognition Research (Entry 028)  |  Deterministic Python render from sealed SHA-384 JSON  |  "
        "Non-operational computational research only (advisory_only=True).",
        fontsize=7.8, color=MUTED, va="center",
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150, facecolor=WHITE)
    fig.savefig(str(out_svg), facecolor=WHITE)
    plt.close(fig)
    return {
        "png": str(out_png),
        "svg": str(out_svg),
        "png_bytes": out_png.stat().st_size,
        "svg_bytes": out_svg.stat().st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render deterministic Entry 028 TI EdgeAI Scorecard PNG + SVG.")
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--out-png", default=str(DEFAULT_OUT_PNG))
    ap.add_argument("--out-svg", default=str(DEFAULT_OUT_SVG))
    args = ap.parse_args()
    res = render_scorecard(Path(args.report), Path(args.out_png), Path(args.out_svg))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
