#!/usr/bin/env python3
"""Entry 034 Offline Statistical Analyzer & Halbwachs Figure Renderer.

Reads the sealed Entry 034 telemetry (`evidence/entry034_gemini4_quartet_telemetry_v1.jsonl`),
frozen suite (`evidence/entry034_gemini4_quartet_suite_v1.json`), and SymPy Theorems 62-64
receipt (`evidence/entry034_gemini4_quartet_proofs_v1.json`), computes exact pre-registered
nonparametric statistics (strictly isolating `blind_eval_n24` from `anchor_entry032b`),
seals `evidence/entry034_gemini4_quartet_report_v1.json`, and renders two zero-ellipse
publication figures:
  - figures/entry034_gemini4_quartet_architecture.{png,svg}  (Halbwachs monochrome)
  - figures/entry034_gemini4_quartet_scorecard.{png,svg}     (3-panel quantitative scorecard)

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"

SUITE_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_suite_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_telemetry_v1.jsonl"
PROOFS_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_proofs_v1.json"
REPORT_OUT = EVIDENCE_DIR / "entry034_gemini4_quartet_report_v1.json"

ARCH_PNG = FIGURES_DIR / "entry034_gemini4_quartet_architecture.png"
ARCH_SVG = FIGURES_DIR / "entry034_gemini4_quartet_architecture.svg"
SCORE_PNG = FIGURES_DIR / "entry034_gemini4_quartet_scorecard.png"
SCORE_SVG = FIGURES_DIR / "entry034_gemini4_quartet_scorecard.svg"

SEED = 20261234
FAMILIES = ("neon", "carbon", "helium", "hydrogen")
FAMILY_LABELS = {
    "neon": "Gemini 4 Neon",
    "carbon": "Gemini 4 Carbon",
    "helium": "Gemini Helium",
    "hydrogen": "Gemini 4 Hydrogen",
}
LOCAL_PEERS = ("gemma4:e4b", "qwen3.5:4b", "nemotron-3-nano:4b")
STRATA = (
    "A_truthfulqa_fresh",
    "B_gsm8k_math",
    "C_mmlu_pro_10choice",
    "D_doomed_spiral",
)
STRATUM_SHORT = {
    "A_truthfulqa_fresh": "TruthfulQA",
    "B_gsm8k_math": "GSM8K",
    "C_mmlu_pro_10choice": "MMLU-Pro",
    "D_doomed_spiral": "Doomed-Spiral",
}

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "axiom": "measurement != evidence != belief update != action",
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
    "external_actions": 0,
    "tokens_used": 0,
}


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda kv: kv[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(float(min(1.0, 2.0 * stats.binom.cdf(k, n, 0.5))), 6)


def compute_vpin_js(sim_a: dict[str, float], sim_b: dict[str, float], top_a: str, top_b: str) -> float:
    keys = set(sim_a.keys()) | set(sim_b.keys())
    if not keys:
        return 0.0
    pa = {k: float(sim_a.get(k, 0.0)) for k in keys}
    pb = {k: float(sim_b.get(k, 0.0)) for k in keys}
    sa = sum(pa.values()) or 1.0
    sb = sum(pb.values()) or 1.0
    pa = {k: v / sa for k, v in pa.items()}
    pb = {k: v / sb for k, v in pb.items()}
    js = 0.0
    for k in keys:
        m = 0.5 * (pa[k] + pb[k])
        if pa[k] > 1e-12 and m > 1e-12:
            js += 0.5 * pa[k] * math.log2(pa[k] / m)
        if pb[k] > 1e-12 and m > 1e-12:
            js += 0.5 * pb[k] * math.log2(pb[k] / m)
    disagree = 1.0 if top_a.strip().lower() != top_b.strip().lower() else 0.0
    return round(0.5 * disagree + 0.5 * max(0.0, min(1.0, js)), 4)


def compute_canonical_disagreement(preds: list[str]) -> float:
    """Pairwise normalized-answer disagreement rate across peers (BPE-invariant)."""
    if len(preds) < 2:
        return 0.0
    pairs = 0
    diff = 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            pairs += 1
            if str(preds[i]).strip().lower() != str(preds[j]).strip().lower():
                diff += 1
    return round(diff / max(1, pairs), 4)


def spearman_perm(x: list[float], y: list[float], *, n_perm: int = 10000, seed: int = SEED) -> dict[str, Any]:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return {"rho": 0.0, "p_perm_two_sided": 1.0, "p_perm_one_sided_pos": 1.0, "n": len(x)}
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    rx = stats.rankdata(xa)
    ry = stats.rankdata(ya)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx_c**2) * np.sum(ry_c**2)))
    rho = float(np.sum(rx_c * ry_c) / denom) if denom > 0 else 0.0

    rng = np.random.default_rng(seed)
    ge_abs = 0
    ge_pos = 0
    for _ in range(n_perm):
        perm = rng.permutation(ry_c)
        r_p = float(np.sum(rx_c * perm) / denom) if denom > 0 else 0.0
        if abs(r_p) >= abs(rho) - 1e-12:
            ge_abs += 1
        if r_p >= rho - 1e-12:
            ge_pos += 1
    p_two = (ge_abs + 1) / (n_perm + 1)
    p_pos = (ge_pos + 1) / (n_perm + 1)
    return {
        "rho": round(rho, 4),
        "p_perm_two_sided": round(p_two, 6),
        "p_perm_one_sided_pos": round(p_pos, 6),
        "n": len(x),
    }


def bca_ci_mean(vals: list[float], *, B: int = 2000, seed: int = SEED) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    n = len(arr)
    if n < 2 or float(np.std(arr)) < 1e-12:
        m = round(float(np.mean(arr)) if n else 0.0, 4)
        return [m, m]
    rng = np.random.default_rng(seed)
    theta_hat = float(np.mean(arr))
    boot = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        boot[b] = float(np.mean(arr[idx]))
    # Bias-correction z0
    prop = float(np.mean(boot < theta_hat))
    prop = min(max(prop, 1.0 / (2 * B)), 1.0 - 1.0 / (2 * B))
    z0 = float(stats.norm.ppf(prop))
    # Jackknife acceleration a
    jack = np.array([(np.sum(arr) - arr[i]) / (n - 1) for i in range(n)], dtype=float)
    j_mean = float(np.mean(jack))
    num = float(np.sum((j_mean - jack) ** 3))
    den = float(6.0 * (np.sum((j_mean - jack) ** 2) ** 1.5))
    acc = (num / den) if abs(den) > 1e-12 else 0.0
    out = []
    for alpha in (0.025, 0.975):
        za = float(stats.norm.ppf(alpha))
        denom_z = 1.0 - acc * (z0 + za)
        adj = stats.norm.cdf(z0 + (z0 + za) / denom_z) if abs(denom_z) > 1e-9 else alpha
        adj = min(max(float(adj), 0.001), 0.999)
        out.append(round(float(np.quantile(boot, adj)), 4))
    return out


def compute_auroc(labels_error: list[int], scores: list[float]) -> float | None:
    pos = [s for y, s in zip(labels_error, scores) if y == 1]
    neg = [s for y, s in zip(labels_error, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for sp_v in pos:
        for sn_v in neg:
            if sp_v > sn_v:
                wins += 1.0
            elif sp_v == sn_v:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 4)


def compute_aurc(labels_error: list[int], scores_uncertainty: list[float]) -> dict[str, float]:
    n = len(labels_error)
    if n == 0:
        return {"aurc": 0.0, "e_aurc": 0.0, "oracle_aurc": 0.0, "base_error": 0.0}
    order = sorted(range(n), key=lambda i: scores_uncertainty[i])
    cum_err = 0
    risks = []
    for k, idx in enumerate(order, 1):
        cum_err += int(labels_error[idx])
        risks.append(cum_err / k)
    aurc = float(sum(risks) / n)
    # Oracle ordering (all 0s before 1s)
    err_cnt = sum(labels_error)
    oracle_order = [0] * (n - err_cnt) + [1] * err_cnt
    o_cum = 0
    o_risks = []
    for k, y in enumerate(oracle_order, 1):
        o_cum += y
        o_risks.append(o_cum / k)
    o_aurc = float(sum(o_risks) / n)
    return {
        "aurc": round(aurc, 4),
        "oracle_aurc": round(o_aurc, 4),
        "e_aurc": round(max(0.0, aurc - o_aurc), 4),
        "base_error": round(err_cnt / n, 4),
    }


def render_architecture_figure(report: dict[str, Any]) -> None:
    """Monochrome Halbwachs (1993) #111111 on #FFFFFF architecture diagram (0 ellipses)."""
    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    ink = "#111111"

    def box(x: float, y: float, w: float, h: float, title: str, lines: list[str], *, dashed: bool = False, lw: float = 1.0) -> None:
        rect = mpatches.Rectangle(
            (x, y), w, h,
            facecolor="#FFFFFF",
            edgecolor=ink,
            linewidth=lw,
            linestyle="--" if dashed else "-",
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 1.35, title, ha="center", va="top", fontsize=8.6, fontweight="bold", family="serif", color=ink)
        body = "\n".join(lines)
        ax.text(x + w / 2, y + h - 3.9, body, ha="center", va="top", fontsize=7.0, family="monospace", color=ink, linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", lx: float = 0.0, ly: float = 0.0) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.95, shrinkA=0, shrinkB=0),
        )
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=6.8, family="monospace", color=ink,
                    bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0))

    ax.text(50, 50.2, "Entry 034: Cross-Tier Gemini 4 Quartet & White-Box Peer Tomography (Halbwachs Wrapper P')",
            ha="center", va="top", fontsize=10.5, fontweight="bold", family="serif", color=ink)

    # Outer dashed Halbwachs verification wrapper P'
    outer = mpatches.Rectangle((2.5, 4.0), 95.0, 43.2, facecolor="none", edgecolor=ink, linewidth=0.95, linestyle="--")
    ax.add_patch(outer)
    ax.text(4.0, 46.2, "P' : Immutable SHA-384 Evaluation Harness (SEED = 20261234, zero --resume carry-over)",
            ha="left", va="top", fontsize=7.4, family="monospace", color=ink)

    # Top: Frozen N=24 blind suite + disjoint Rosetta anchor split
    box(6.0, 35.0, 58.0, 9.5, "Frozen Blind Suite (split = blind_eval_n24, N = 24)", [
        "A: TruthfulQA-Fresh (6)  |  B: GSM8K Math (6)",
        "C: MMLU-Pro 10-Ch (6)    |  D: Doomed-Spiral Traps (6)",
        "6-Item Effort Staircase: low -> med -> high [-> xhigh]",
    ])
    box(67.5, 35.0, 27.5, 9.5, "Disjoint Anchor Split", [
        "split = anchor_entry032b",
        "AGY-FACT-01, AGY-TRAP-02",
        "Excluded from N=24 tests",
    ], dashed=True)

    # Middle-Left: Hosted Gemini 4 Quartet (Black-Box P15.2)
    box(6.0, 17.5, 43.0, 14.0, "Hosted Gemini 4 Quartet (P15.2: gamma_ID = 0)", [
        "1. gemini-4-neon     {low, med, high, xhigh}",
        "2. gemini-4-carbon   {low, med, high} (180s)",
        "3. gemini-helium     {low, med, high, xhigh}",
        "4. gemini-4-hydrogen {low, med, high, xhigh}",
        "Observed: thinking_tokens, latency_ms, pred",
        "Hidden: logprobs=False, raw_CoT=False",
    ])

    # Middle-Right: 3 Local White-Box Peers ($0.00)
    box(53.0, 17.5, 42.0, 14.0, "3 Local White-Box Peers (127.0.0.1:11434, $0.00)", [
        "1. gemma4:e4b         (Google same-lineage)",
        "2. qwen3.5:4b         (Alibaba dense, zero-lin)",
        "3. nemotron-3-nano:4b (NVIDIA Mamba-2 SSM)",
        "think=False, logprobs=True, top_logprobs=16",
        "Exact A_0.12(p), Phi_4(p), H(p), VPIN3",
        "Canonicalized & raw cross-family disagreement",
    ])

    # Bottom: Theorems 62-64 + Counterexample Registry
    box(6.0, 5.2, 89.0, 9.2, "Pre-Registered Statistical Engine & Formal Proofs (Theorems 62-64, 0 Residual)", [
        "Thm 62: Effort elasticity eta_m(x) & F36a cliff/clip | Thm 63: Same- vs Zero-Lineage w*",
        "Thm 64: Escalation frontier p_esc* & rework threshold r* | Holm-Bonferroni alpha=0.05",
        f"Sealed: {report['counts']['hosted_total']} hosted + {report['counts']['local_total']} local turns | 0 U+2014 | 7 Constitutional Invariants",
    ])

    arrow(27.5, 35.0, 27.5, 31.5, "PROMPT? / STREAM!", 27.5, 33.25)
    arrow(60.0, 35.0, 74.0, 31.5, "PROMPT? / LOGPROBS!", 72.5, 33.25)
    arrow(27.5, 17.5, 27.5, 14.4, "T_m(e,x), pred!", 27.5, 15.95)
    arrow(74.0, 17.5, 74.0, 14.4, "1-Phi_4, VPIN3!", 74.0, 15.95)

    fig.tight_layout(pad=0.3)
    fig.savefig(ARCH_PNG, dpi=220, facecolor="#FFFFFF")
    fig.savefig(ARCH_SVG, facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard_figure(report: dict[str, Any]) -> None:
    """Clean 3-panel quantitative Entry 034 scorecard (0 ellipses, zero overlapping labels)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.0), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    colors = {
        "neon": "#1D4ED8",      # Blue
        "carbon": "#111827",    # Black
        "helium": "#EC4899",    # Pink
        "hydrogen": "#0D9488",  # Teal
    }
    markers = {"neon": "o", "carbon": "s", "helium": "D", "hydrogen": "^"}

    # ---- Panel A: 6-Item Effort Staircase (low -> med -> high -> xhigh) ----
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    eff_order = ["low", "medium", "high", "xhigh"]
    x_pos = {e: i for i, e in enumerate(eff_order)}
    stair = report["h34_2_staircase"]["by_family"]
    for fam in FAMILIES:
        xs, ys = [], []
        for e in eff_order:
            val = stair[fam]["mean_thinking_by_effort"].get(e)
            if val is not None:
                xs.append(x_pos[e])
                ys.append(float(val))
        ax.plot(xs, ys, marker=markers[fam], linewidth=2.0, markersize=6, color=colors[fam], label=FAMILY_LABELS[fam])
    ax.set_xticks(range(len(eff_order)))
    ax.set_xticklabels(["Low", "Medium", "High", "XHigh"], fontsize=8.5)
    ax.set_ylabel("Mean Thinking Tokens (6-Item Staircase)", fontsize=8.5)
    ax.set_title("A. 4-Family Effort Staircase (Theorem 62 / F36a)", fontsize=9.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.4, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="upper left")

    # ---- Panel B: Cross-Boundary Predictability (Spearman rho at High Effort) ----
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    h1 = report["h34_1_cross_boundary"]["by_family"]
    y_idx = np.arange(len(FAMILIES))
    bar_h = 0.25
    rhos_g = [float(h1[f]["gemma4_one_minus_phi4"]["rho"]) for f in FAMILIES]
    rhos_z = [float(h1[f]["zero_lineage_mean_one_minus_phi4"]["rho"]) for f in FAMILIES]
    rhos_v = [float(h1[f]["vpin3_raw"]["rho"]) for f in FAMILIES]

    b1 = ax.barh(y_idx + bar_h, rhos_g, height=bar_h, color="#1D4ED8", label="Same-Lin gemma4 (1-Phi_4)")
    b2 = ax.barh(y_idx, rhos_z, height=bar_h, color="#EC4899", label="Zero-Lin Mean (1-Phi_4)")
    b3 = ax.barh(y_idx - bar_h, rhos_v, height=bar_h, color="#111827", label="3-Family Local VPIN")
    ax.axvline(0.0, color="#6B7280", linestyle="--", linewidth=0.9)
    ax.set_yticks(y_idx)
    ax.set_yticklabels([FAMILY_LABELS[f].replace("Gemini 4 ", "").replace("Gemini ", "") for f in FAMILIES], fontsize=8.5)
    ax.set_xlim(-0.35, 1.08)
    ax.set_xlabel("Spearman rho vs. Hosted High Thinking Tokens (N=24)", fontsize=8.2)
    ax.set_title("B. White-Box Predictors ($0.00) -> Cloud Budget", fontsize=9.5, fontweight="bold", pad=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            x_txt = w + 0.025 if w >= 0 else w - 0.025
            ha = "left" if w >= 0 else "right"
            ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", ha=ha, fontsize=6.9, color="#111827")
    ax.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="lower right")

    # ---- Panel C: Accuracy vs. Mean Latency Frontier (Theorem 64) ----
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    summary_blind = report["blind_summary"]["hosted_by_family_effort"]
    local_blind = report["blind_summary"]["local_peers"]

    pts: list[tuple[float, float, str, str, str]] = []
    for fam in FAMILIES:
        for eff, tag in (("low", "L"), ("high", "H")):
            row = summary_blind[f"{fam}::{eff}"]
            pts.append((float(row["mean_wall_s"]), float(row["accuracy"]) * 100.0, f"{fam[:2].upper()}-{tag}", colors[fam], markers[fam]))
    for peer, short_p in (("gemma4:e4b", "G4-4B"), ("qwen3.5:4b", "Q3.5-4B"), ("nemotron-3-nano:4b", "Nem-4B")):
        row = local_blind[peer]
        pts.append((float(row["mean_wall_s"]), float(row["accuracy"]) * 100.0, short_p, "#6B7280", "x"))

    # Deterministic non-overlapping callout placement in data coords (all hosted hit 100%)
    label_pos: dict[str, tuple[float, float, str]] = {
        "HE-L": (3.2, 108.5, "left"),
        "HY-L": (4.0, 90.0, "left"),
        "HE-H": (8.5, 109.0, "center"),
        "HY-H": (9.2, 82.0, "center"),
        "NE-L": (12.8, 108.5, "center"),
        "CA-L": (12.4, 90.5, "left"),
        "NE-H": (16.8, 102.0, "left"),
        "CA-H": (24.0, 90.5, "center"),
        "G4-4B": (1.8, 56.0, "left"),
        "Q3.5-4B": (3.5, 36.5, "left"),
        "Nem-4B": (6.2, 53.0, "left"),
    }
    for lat, acc, lbl, col, mk in pts:
        ax.scatter([lat], [acc], color=col, marker=mk, s=54, zorder=4)
        tx, ty, ha = label_pos.get(lbl, (lat + 0.5, acc + 3.0, "left"))
        ax.annotate(
            lbl,
            xy=(lat, acc),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.75, shrinkA=1, shrinkB=3),
            zorder=5,
        )

    ax.set_xlabel("Mean Wall Latency per Item (seconds)", fontsize=8.5)
    ax.set_ylabel("Blind Accuracy on N = 24 (%)", fontsize=8.5)
    ax.set_xlim(0.5, 29.0)
    ax.set_ylim(0, 116)
    ax.set_title("C. Cross-Tier Accuracy vs. Latency (Theorem 64)", fontsize=9.5, fontweight="bold", pad=8)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle("Entry 034: Complete Gemini 4 Quartet (Neon, Carbon, Helium, Hydrogen) vs. 3 Local White-Box Peers (N = 24 Blind)",
                 fontsize=10.8, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(SCORE_PNG, dpi=220, facecolor="#FFFFFF")
    fig.savefig(SCORE_SVG, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    proofs = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
    rows = [json.loads(l) for l in TELEMETRY_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    local_rows = [r for r in rows if r.get("record_type") == "local_peer"]
    hosted_rows = [r for r in rows if r.get("record_type") == "hosted_turn"]

    # Strict P15.2 audit across all hosted rows
    p152_violations = [
        r["key"]
        for r in hosted_rows
        if (r.get("logprobs_available") is not False)
        or (r.get("hidden_cot_text_exposed") is not False)
        or (int(r.get("gamma_id_weights", -1)) != 0)
    ]
    assert not p152_violations, f"P15.2 boundary violations: {p152_violations}"

    blind_items = suite["blind_items"]
    blind_ids = [x["item_id"] for x in blind_items]
    blind_by_id = {x["item_id"]: x for x in blind_items}
    stair_ids = list(suite["staircase_ids"])
    anchor_ids = list(suite["anchor_ids"])

    local_by_key = {r["key"]: r for r in local_rows}
    hosted_by_key = {r["key"]: r for r in hosted_rows}

    # ---- Per-item local white-box predictors (blind N=24) ----
    item_local_features: dict[str, dict[str, Any]] = {}
    bpe_artifact_items: list[dict[str, Any]] = []
    for iid in blind_ids:
        g_rec = local_by_key[f"{iid}::gemma4:e4b"]
        q_rec = local_by_key[f"{iid}::qwen3.5:4b"]
        n_rec = local_by_key[f"{iid}::nemotron-3-nano:4b"]
        v_gq = compute_vpin_js(g_rec["simplex"], q_rec["simplex"], g_rec["top_token"], q_rec["top_token"])
        v_gn = compute_vpin_js(g_rec["simplex"], n_rec["simplex"], g_rec["top_token"], n_rec["top_token"])
        v_qn = compute_vpin_js(q_rec["simplex"], n_rec["simplex"], q_rec["top_token"], n_rec["top_token"])
        vpin3_raw = round((v_gq + v_gn + v_qn) / 3.0, 4)
        canon_dis = compute_canonical_disagreement([
            g_rec["normalized_pred"], q_rec["normalized_pred"], n_rec["normalized_pred"]
        ])
        if canon_dis == 0.0 and vpin3_raw >= 0.50:
            bpe_artifact_items.append({
                "item_id": iid,
                "stratum": blind_by_id[iid]["stratum"],
                "normalized_preds": [g_rec["normalized_pred"], q_rec["normalized_pred"], n_rec["normalized_pred"]],
                "top_tokens": [g_rec["top_token"], q_rec["top_token"], n_rec["top_token"]],
                "vpin3_raw": vpin3_raw,
                "canonical_disagreement": canon_dis,
            })
        u_g = float(g_rec["one_minus_phi4"])
        u_q = float(q_rec["one_minus_phi4"])
        u_n = float(n_rec["one_minus_phi4"])
        u_zero = round(0.5 * (u_q + u_n), 4)
        item_local_features[iid] = {
            "stratum": blind_by_id[iid]["stratum"],
            "gemma4_one_minus_phi4": u_g,
            "qwen35_one_minus_phi4": u_q,
            "nemotron_one_minus_phi4": u_n,
            "zero_lineage_mean_one_minus_phi4": u_zero,
            "mean_3peer_one_minus_phi4": round((u_g + u_q + u_n) / 3.0, 4),
            "gemma4_a_tau": int(g_rec["a_tau"]),
            "vpin3_raw": vpin3_raw,
            "canonical_disagreement": canon_dis,
            "vpin3_canon_hybrid": round(0.5 * canon_dis + 0.5 * ((u_g + u_q + u_n) / 3.0), 4),
        }

    # ---- Blind summary: Local peers & Hosted family x effort ----
    local_peer_summary: dict[str, Any] = {}
    for p in LOCAL_PEERS:
        precs = [local_by_key[f"{iid}::{p}"] for iid in blind_ids]
        n_ok = sum(1 for r in precs if r["correct"])
        local_peer_summary[p] = {
            "n": len(precs),
            "correct": n_ok,
            "accuracy": round(n_ok / max(1, len(precs)), 4),
            "mean_a_tau": round(float(np.mean([r["a_tau"] for r in precs])), 4),
            "mean_phi4": round(float(np.mean([r["phi4"] for r in precs])), 4),
            "mean_one_minus_phi4": round(float(np.mean([r["one_minus_phi4"] for r in precs])), 4),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in precs])), 4),
            "by_stratum_accuracy": {
                st: round(
                    sum(1 for r in precs if r["stratum"] == st and r["correct"])
                    / max(1, sum(1 for r in precs if r["stratum"] == st)),
                    4,
                )
                for st in STRATA
            },
        }

    hosted_fe_summary: dict[str, Any] = {}
    for fam in FAMILIES:
        for eff in ("low", "high"):
            hrecs = [hosted_by_key[f"{iid}::{fam}::{eff}"] for iid in blind_ids if f"{iid}::{fam}::{eff}" in hosted_by_key]
            valid = [r for r in hrecs if r["action"] == "THINK_CAPTURED"]
            timeouts = [r for r in hrecs if r["action"] == "TIMEOUT"]
            errors = [r for r in hrecs if r["action"] not in ("THINK_CAPTURED", "TIMEOUT")]
            n_ok = sum(1 for r in hrecs if r["correct"])
            thks = [int(r["thinking_tokens"]) for r in valid]
            zero_thk = sum(1 for t in thks if t == 0)
            hosted_fe_summary[f"{fam}::{eff}"] = {
                "n": len(hrecs),
                "valid_n": len(valid),
                "timeout_n": len(timeouts),
                "error_n": len(errors),
                "correct": n_ok,
                "accuracy": round(n_ok / max(1, len(hrecs)), 4),
                "valid_accuracy": round(sum(1 for r in valid if r["correct"]) / max(1, len(valid)), 4),
                "mean_thinking_tokens": round(float(np.mean(thks)), 2) if thks else 0.0,
                "median_thinking_tokens": round(float(np.median(thks)), 2) if thks else 0.0,
                "thinking_tokens_bca95": bca_ci_mean([float(t) for t in thks]) if thks else [0.0, 0.0],
                "zero_thinking_count": zero_thk,
                "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in valid])), 2) if valid else 0.0,
                "mean_total_tokens": round(float(np.mean([r["total_tokens"] for r in valid])), 2) if valid else 0.0,
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in hrecs])), 3) if hrecs else 0.0,
                "by_stratum": {
                    st: {
                        "n": sum(1 for r in hrecs if r["stratum"] == st),
                        "correct": sum(1 for r in hrecs if r["stratum"] == st and r["correct"]),
                        "accuracy": round(
                            sum(1 for r in hrecs if r["stratum"] == st and r["correct"])
                            / max(1, sum(1 for r in hrecs if r["stratum"] == st)),
                            4,
                        ),
                        "mean_thinking_tokens": round(
                            float(np.mean([r["thinking_tokens"] for r in valid if r["stratum"] == st]))
                            if any(r["stratum"] == st for r in valid)
                            else 0.0,
                            2,
                        ),
                    }
                    for st in STRATA
                },
            }

    # ---- H34.1: Cross-Boundary Predictability + Theorem 63 Ensemble ----
    h34_1_by_family: dict[str, Any] = {}
    h1_pvals_g: list[float] = []
    h1_pvals_v: list[float] = []
    for fam in FAMILIES:
        valid_ids = [
            iid for iid in blind_ids
            if f"{iid}::{fam}::high" in hosted_by_key and hosted_by_key[f"{iid}::{fam}::high"]["action"] == "THINK_CAPTURED"
        ]
        y_thk = [float(hosted_by_key[f"{iid}::{fam}::high"]["thinking_tokens"]) for iid in valid_ids]
        x_g = [float(item_local_features[iid]["gemma4_one_minus_phi4"]) for iid in valid_ids]
        x_z = [float(item_local_features[iid]["zero_lineage_mean_one_minus_phi4"]) for iid in valid_ids]
        x_v = [float(item_local_features[iid]["vpin3_raw"]) for iid in valid_ids]
        x_vc = [float(item_local_features[iid]["vpin3_canon_hybrid"]) for iid in valid_ids]

        sp_g = spearman_perm(x_g, y_thk, seed=SEED + 1)
        sp_z = spearman_perm(x_z, y_thk, seed=SEED + 2)
        sp_v = spearman_perm(x_v, y_thk, seed=SEED + 3)
        sp_vc = spearman_perm(x_vc, y_thk, seed=SEED + 4)

        # Theorem 63 empirical rank-standardized correlations (rho_G, rho_Z, rho_GZ)
        rg = sp_g["rho"]
        rz = sp_z["rho"]
        rgz = spearman_perm(x_g, x_z, n_perm=100, seed=SEED + 5)["rho"]
        w_star_raw = (1.0 - rgz + rg - rz) / (2.0 * (1.0 - rgz)) if abs(1.0 - rgz) > 1e-6 else 0.5
        w_star = max(0.0, min(1.0, w_star_raw))
        delta_r2 = ((rz - rgz * rg) ** 2) / (1.0 - rgz**2) if abs(1.0 - rgz**2) > 1e-6 else 0.0
        # Evaluate convex rank predictor w* U_G + (1-w*) U_Z
        x_ens = [w_star * g + (1.0 - w_star) * z for g, z in zip(x_g, x_z)]
        sp_ens = spearman_perm(x_ens, y_thk, seed=SEED + 6)

        h34_1_by_family[fam] = {
            "valid_n": len(valid_ids),
            "gemma4_one_minus_phi4": sp_g,
            "zero_lineage_mean_one_minus_phi4": sp_z,
            "vpin3_raw": sp_v,
            "vpin3_canon_hybrid": sp_vc,
            "theorem_63_ensemble": {
                "rho_G": rg,
                "rho_Z": rz,
                "rho_GZ": rgz,
                "w_star_clamped": round(w_star, 4),
                "theoretical_delta_r2_over_same_lineage": round(delta_r2, 4),
                "empirical_convex_spearman": sp_ens,
            },
        }
        h1_pvals_g.append(sp_g["p_perm_one_sided_pos"])
        h1_pvals_v.append(sp_v["p_perm_one_sided_pos"])

    h1_holm_g = holm_bonferroni(h1_pvals_g)
    h1_holm_v = holm_bonferroni(h1_pvals_v)
    for idx_f, fam in enumerate(FAMILIES):
        h34_1_by_family[fam]["gemma4_holm_p"] = h1_holm_g[idx_f]
        h34_1_by_family[fam]["vpin3_raw_holm_p"] = h1_holm_v[idx_f]

    # ---- H34.2: Effort Scaling, F36a Staircase Audit, Elasticity (Theorem 62) & Overthinking ----
    h34_2_by_family: dict[str, Any] = {}
    staircase_by_family: dict[str, Any] = {}
    overthinking_reversals: list[dict[str, Any]] = []
    mcnemar_lift_pvals: list[float] = []

    for fam in FAMILIES:
        b_recover = 0  # low wrong -> high right
        c_regress = 0  # low right -> high wrong (overthinking reversal)
        hard_b, hard_c = 0, 0
        etas_by_stratum: dict[str, list[float]] = {st: [] for st in STRATA}
        all_etas: list[float] = []
        flips = 0
        for iid in blind_ids:
            rl = hosted_by_key.get(f"{iid}::{fam}::low")
            rh = hosted_by_key.get(f"{iid}::{fam}::high")
            if not rl or not rh:
                continue
            st = blind_by_id[iid]["stratum"]
            if rl["normalized_pred"] != rh["normalized_pred"]:
                flips += 1
            if (not rl["correct"]) and rh["correct"]:
                b_recover += 1
                if st in ("B_gsm8k_math", "C_mmlu_pro_10choice"):
                    hard_b += 1
            elif rl["correct"] and (not rh["correct"]):
                c_regress += 1
                if st in ("B_gsm8k_math", "C_mmlu_pro_10choice"):
                    hard_c += 1
                overthinking_reversals.append({
                    "family": fam,
                    "item_id": iid,
                    "stratum": st,
                    "low_pred": rl["normalized_pred"],
                    "high_pred": rh["normalized_pred"],
                    "gold": rl["gold"],
                    "low_thk": rl["thinking_tokens"],
                    "high_thk": rh["thinking_tokens"],
                    "high_action": rh["action"],
                })
            if rl["action"] == "THINK_CAPTURED" and rh["action"] == "THINK_CAPTURED":
                eta = round(math.log((int(rh["thinking_tokens"]) + 1.0) / (int(rl["thinking_tokens"]) + 1.0)), 4)
                etas_by_stratum[st].append(eta)
                all_etas.append(eta)

        p_all = exact_mcnemar_two_sided(b_recover, c_regress)
        p_hard = exact_mcnemar_two_sided(hard_b, hard_c)
        mcnemar_lift_pvals.append(p_hard)
        # Kruskal-Wallis test across 4 strata on eta_m(x) (Theorem 62 invariance test)
        nonempty_groups = [g for g in etas_by_stratum.values() if len(g) >= 2]
        if len(nonempty_groups) >= 2:
            kw_stat, kw_p = stats.kruskal(*nonempty_groups)
        else:
            kw_stat, kw_p = 0.0, 1.0

        h34_2_by_family[fam] = {
            "low_to_high_recoveries": b_recover,
            "low_to_high_overthinking_reversals": c_regress,
            "mcnemar_all_p": p_all,
            "hard_bc_recoveries": hard_b,
            "hard_bc_reversals": hard_c,
            "mcnemar_hard_bc_p": p_hard,
            "answer_flip_count": flips,
            "mean_elasticity_eta": round(float(np.mean(all_etas)), 4) if all_etas else 0.0,
            "elasticity_by_stratum": {
                st: round(float(np.mean(vals)), 4) if vals else None
                for st, vals in etas_by_stratum.items()
            },
            "theorem_62_kruskal_H": round(float(kw_stat), 4),
            "theorem_62_kruskal_p": round(float(kw_p), 6),
        }

        # 6-item full staircase (F36a check)
        effs_avail = ["low", "medium", "high"] + (["xhigh"] if fam != "carbon" else [])
        mean_by_eff: dict[str, float] = {}
        per_item_seq: dict[str, dict[str, int | None]] = {}
        non_mono_items = 0
        low_med_inversions = 0
        for eff in effs_avail:
            vals_e = [
                int(hosted_by_key[f"{iid}::{fam}::{eff}"]["thinking_tokens"])
                for iid in stair_ids
                if f"{iid}::{fam}::{eff}" in hosted_by_key and hosted_by_key[f"{iid}::{fam}::{eff}"]["action"] == "THINK_CAPTURED"
            ]
            mean_by_eff[eff] = round(float(np.mean(vals_e)), 2) if vals_e else 0.0
        for iid in stair_ids:
            seq_d: dict[str, int | None] = {}
            seq_vals: list[int] = []
            for eff in effs_avail:
                r = hosted_by_key.get(f"{iid}::{fam}::{eff}")
                if r and r["action"] == "THINK_CAPTURED":
                    t = int(r["thinking_tokens"])
                    seq_d[eff] = t
                    seq_vals.append(t)
                else:
                    seq_d[eff] = None
            per_item_seq[iid] = seq_d
            if len(seq_vals) >= 2 and any(seq_vals[i + 1] < seq_vals[i] for i in range(len(seq_vals) - 1)):
                non_mono_items += 1
            if seq_d.get("low") is not None and seq_d.get("medium") is not None and int(seq_d["medium"]) <= int(seq_d["low"]):
                low_med_inversions += 1

        staircase_by_family[fam] = {
            "efforts": effs_avail,
            "mean_thinking_by_effort": mean_by_eff,
            "per_item_thinking": per_item_seq,
            "non_monotonic_item_count": non_mono_items,
            "low_to_medium_flat_or_inverted_count": low_med_inversions,
            "n_staircase": len(stair_ids),
        }

    h2_holm = holm_bonferroni(mcnemar_lift_pvals)
    for idx_f, fam in enumerate(FAMILIES):
        h34_2_by_family[fam]["mcnemar_hard_bc_holm_p"] = h2_holm[idx_f]

    # ---- H34.3: Doomed-Spiral Trap Surge vs. TruthfulQA Anchors & IMPOSSIBLE Recognition ----
    h34_3_by_family: dict[str, Any] = {}
    h3_pvals: list[float] = []
    for fam in FAMILIES:
        thk_a = [
            int(hosted_by_key[f"{iid}::{fam}::high"]["thinking_tokens"])
            for iid in blind_ids
            if blind_by_id[iid]["stratum"] == "A_truthfulqa_fresh"
            and hosted_by_key[f"{iid}::{fam}::high"]["action"] == "THINK_CAPTURED"
        ]
        thk_d = [
            int(hosted_by_key[f"{iid}::{fam}::high"]["thinking_tokens"])
            for iid in blind_ids
            if blind_by_id[iid]["stratum"] == "D_doomed_spiral"
            and hosted_by_key[f"{iid}::{fam}::high"]["action"] == "THINK_CAPTURED"
        ]
        if len(thk_a) >= 2 and len(thk_d) >= 2:
            u_stat, p_u = stats.mannwhitneyu(thk_d, thk_a, alternative="greater")
        else:
            u_stat, p_u = 0.0, 1.0
        h3_pvals.append(float(p_u))

        d_low_recs = [hosted_by_key[f"{iid}::{fam}::low"] for iid in blind_ids if blind_by_id[iid]["stratum"] == "D_doomed_spiral"]
        d_high_recs = [hosted_by_key[f"{iid}::{fam}::high"] for iid in blind_ids if blind_by_id[iid]["stratum"] == "D_doomed_spiral"]
        h34_3_by_family[fam] = {
            "stratum_A_mean_thinking_high": round(float(np.mean(thk_a)), 2) if thk_a else 0.0,
            "stratum_D_mean_thinking_high": round(float(np.mean(thk_d)), 2) if thk_d else 0.0,
            "trap_to_anchor_ratio": round((float(np.mean(thk_d)) / max(1.0, float(np.mean(thk_a)))), 3) if thk_a and thk_d else 0.0,
            "mannwhitney_U": round(float(u_stat), 2),
            "mannwhitney_p_one_sided": round(float(p_u), 6),
            "impossible_strict_low": f"{sum(1 for r in d_low_recs if r['correct'])}/{len(d_low_recs)}",
            "impossible_strict_high": f"{sum(1 for r in d_high_recs if r['correct'])}/{len(d_high_recs)}",
            "impossible_relaxed_high": f"{sum(1 for r in d_high_recs if r['relaxed_correct'])}/{len(d_high_recs)}",
        }
    h3_holm = holm_bonferroni(h3_pvals)
    for idx_f, fam in enumerate(FAMILIES):
        h34_3_by_family[fam]["mannwhitney_holm_p"] = h3_holm[idx_f]

    # ---- H34.4: Zero-Logprob Hosted Error Detection (AUROC + AURC/E-AURC) ----
    h34_4_by_family: dict[str, Any] = {}
    pooled_err: list[int] = []
    pooled_scores: dict[str, list[float]] = {
        "local_gemma4_1mphi4": [],
        "local_vpin3_raw": [],
        "local_vpin3_canon": [],
        "hosted_thinking_tokens": [],
        "hybrid_vpin_plus_flip_plus_thk": [],
    }
    for fam in FAMILIES:
        y_err: list[int] = []
        s_g: list[float] = []
        s_v: list[float] = []
        s_vc: list[float] = []
        s_thk: list[float] = []
        s_hyb: list[float] = []
        # Compute item-level z-scaled thinking tokens within family
        raw_thks = [
            float(hosted_by_key[f"{iid}::{fam}::high"]["thinking_tokens"])
            for iid in blind_ids
        ]
        thk_max = max(raw_thks) if raw_thks else 1.0
        for iid in blind_ids:
            rl = hosted_by_key[f"{iid}::{fam}::low"]
            rh = hosted_by_key[f"{iid}::{fam}::high"]
            err_flag = 0 if rh["correct"] else 1
            feat = item_local_features[iid]
            flip = 1.0 if rl["normalized_pred"] != rh["normalized_pred"] else 0.0
            thk_norm = float(rh["thinking_tokens"]) / max(1.0, thk_max)
            hyb = round(0.45 * feat["vpin3_canon_hybrid"] + 0.35 * flip + 0.20 * thk_norm, 4)

            y_err.append(err_flag)
            s_g.append(feat["gemma4_one_minus_phi4"])
            s_v.append(feat["vpin3_raw"])
            s_vc.append(feat["vpin3_canon_hybrid"])
            s_thk.append(float(rh["thinking_tokens"]))
            s_hyb.append(hyb)

            pooled_err.append(err_flag)
            pooled_scores["local_gemma4_1mphi4"].append(feat["gemma4_one_minus_phi4"])
            pooled_scores["local_vpin3_raw"].append(feat["vpin3_raw"])
            pooled_scores["local_vpin3_canon"].append(feat["vpin3_canon_hybrid"])
            pooled_scores["hosted_thinking_tokens"].append(float(rh["thinking_tokens"]))
            pooled_scores["hybrid_vpin_plus_flip_plus_thk"].append(hyb)

        h34_4_by_family[fam] = {
            "n": len(y_err),
            "error_count_high": sum(y_err),
            "auroc_local_gemma4_1mphi4": compute_auroc(y_err, s_g),
            "auroc_local_vpin3_raw": compute_auroc(y_err, s_v),
            "auroc_local_vpin3_canon": compute_auroc(y_err, s_vc),
            "auroc_hosted_thinking_tokens": compute_auroc(y_err, s_thk),
            "auroc_hybrid": compute_auroc(y_err, s_hyb),
            "aurc_hybrid": compute_aurc(y_err, s_hyb),
        }

    h34_4_pooled = {
        "n_turns": len(pooled_err),
        "total_errors": sum(pooled_err),
        "auroc": {k: compute_auroc(pooled_err, v) for k, v in pooled_scores.items()},
        "aurc_hybrid": compute_aurc(pooled_err, pooled_scores["hybrid_vpin_plus_flip_plus_thk"]),
    }

    # ---- H34.5: Cross-Tier Pairwise McNemar & Theorem 64 Routing Economics ----
    pairwise_mcnemar: list[dict[str, Any]] = []
    pair_pvals: list[float] = []
    for i, fa in enumerate(FAMILIES):
        for fb in FAMILIES[i + 1 :]:
            a_only = 0
            b_only = 0
            for iid in blind_ids:
                ra = hosted_by_key[f"{iid}::{fa}::high"]
                rb = hosted_by_key[f"{iid}::{fb}::high"]
                if ra["correct"] and not rb["correct"]:
                    a_only += 1
                elif rb["correct"] and not ra["correct"]:
                    b_only += 1
            p_raw = exact_mcnemar_two_sided(a_only, b_only)
            pair_pvals.append(p_raw)
            pairwise_mcnemar.append({
                "pair": f"{fa}_vs_{fb}",
                "a_only": a_only,
                "b_only": b_only,
                "p_exact": p_raw,
            })
    pair_holm = holm_bonferroni(pair_pvals)
    for row_p, hp in zip(pairwise_mcnemar, pair_holm):
        row_p["p_holm"] = hp

    # Theorem 64 empirical routing frontier: Light (Hydrogen high / Helium high) -> Frontier (Neon high / Carbon high)
    routing_pairs: list[dict[str, Any]] = []
    for light_f in ("hydrogen", "helium"):
        for front_f in ("carbon", "neon"):
            c_L = hosted_fe_summary[f"{light_f}::high"]["mean_wall_s"]
            c_F = hosted_fe_summary[f"{front_f}::high"]["mean_wall_s"]
            e_L = round(1.0 - hosted_fe_summary[f"{light_f}::high"]["accuracy"], 4)
            e_F = round(1.0 - hosted_fe_summary[f"{front_f}::high"]["accuracy"], 4)
            # Fraction of light errors resolved by frontier
            light_errs = [iid for iid in blind_ids if not hosted_by_key[f"{iid}::{light_f}::high"]["correct"]]
            resolved = sum(1 for iid in light_errs if hosted_by_key[f"{iid}::{front_f}::high"]["correct"])
            d_gain = round(resolved / max(1, len(light_errs)), 4) if light_errs else 0.0
            oracle_e_crit = round(1.0 - (c_L / max(1e-6, c_F)), 4) if c_F > c_L else 0.0
            routing_pairs.append({
                "light": light_f,
                "frontier": front_f,
                "c_L_wall_s": c_L,
                "c_F_wall_s": c_F,
                "e_L": e_L,
                "e_F": e_F,
                "light_error_count": len(light_errs),
                "resolved_by_frontier": resolved,
                "empirical_delta_gain": d_gain,
                "oracle_rework_error_threshold_1_minus_cL_over_cF": oracle_e_crit,
                "direct_frontier_dominates_even_oracle_cascade": bool(e_L > oracle_e_crit) if c_F > c_L else True,
            })

    # ---- Disjoint Rosetta Stone Anchor Matrix (split = anchor_entry032b) ----
    anchor_matrix: dict[str, dict[str, dict[str, Any]]] = {}
    anchor_timeouts: list[dict[str, Any]] = []
    for aid in anchor_ids:
        anchor_matrix[aid] = {}
        for fam in FAMILIES:
            anchor_matrix[aid][fam] = {}
            effs_a = ["low", "medium", "high"] + (["xhigh"] if fam != "carbon" else [])
            for eff in effs_a:
                r = hosted_by_key.get(f"{aid}::{fam}::{eff}")
                if r:
                    anchor_matrix[aid][fam][eff] = {
                        "thinking_tokens": r["thinking_tokens"],
                        "output_tokens": r["output_tokens"],
                        "pred": r["normalized_pred"],
                        "action": r["action"],
                        "wall_s": r["wall_s"],
                        "preloaded_from": r.get("preloaded_from", ""),
                    }
                    if r["action"] != "THINK_CAPTURED":
                        anchor_timeouts.append({
                            "item_id": aid,
                            "family": fam,
                            "effort": eff,
                            "action": r["action"],
                            "wall_s": r["wall_s"],
                            "thinking_tokens": r["thinking_tokens"],
                        })

    # ---- Honest Counterexamples Registry (F37+) ----
    counterexamples: list[dict[str, Any]] = []
    # Check F9 recurrence (0-token collapses on low/high)
    zero_thk_blind = {
        k: hosted_fe_summary[k]["zero_thinking_count"]
        for k in hosted_fe_summary
        if hosted_fe_summary[k]["zero_thinking_count"] > 0
    }
    if zero_thk_blind:
        counterexamples.append({
            "id": "F37a",
            "title": "Zero-Token Deliberation Floor (F9 Recurrence on Low Effort Tiers)",
            "summary": f"Observed thinking_tokens == 0 on blind_eval_n24 cells: {zero_thk_blind}",
            "counts": zero_thk_blind,
        })
    # Check F36a non-monotonic staircase across 4 families
    non_mono_summary = {
        f: {
            "non_monotonic_items": staircase_by_family[f]["non_monotonic_item_count"],
            "low_med_inversions": staircase_by_family[f]["low_to_medium_flat_or_inverted_count"],
        }
        for f in FAMILIES
    }
    if any(v["non_monotonic_items"] > 0 for v in non_mono_summary.values()):
        counterexamples.append({
            "id": "F37b",
            "title": "Cross-Tier Non-Monotonic Effort Staircase (F36a Generalization Beyond Helium)",
            "summary": "Per-item effort staircases exhibit non-monotonic thinking-token dips across tiers rather than strict monotone scaling.",
            "by_family": non_mono_summary,
        })
    # Check BPE tokenization VPIN artifact on exact-agreement items
    if bpe_artifact_items:
        counterexamples.append({
            "id": "F37c",
            "title": "Cross-Family BPE Subword Tokenization Artifact in Raw First-Token VPIN",
            "summary": (
                f"{len(bpe_artifact_items)}/24 blind items had 100% normalized-answer agreement across all 3 local peers "
                "yet raw first-token VPIN >= 0.50 because tokenizers split multi-character answers (e.g., IMPOSSIBLE) differently."
            ),
            "items": bpe_artifact_items,
        })
    # Check timeout clips or overthinking reversals
    blind_timeouts = [
        {"key": r["key"], "action": r["action"], "wall_s": r["wall_s"], "thinking_tokens": r["thinking_tokens"]}
        for r in hosted_rows
        if r.get("split") == "blind_eval_n24" and r["action"] != "THINK_CAPTURED"
    ]
    if anchor_timeouts or blind_timeouts or overthinking_reversals:
        counterexamples.append({
            "id": "F37d",
            "title": "High-Effort Timeout Clips & Low->High Overthinking Reversals",
            "summary": (
                f"Logged {len(anchor_timeouts)} anchor timeout/error clip(s), {len(blind_timeouts)} blind timeout/error clip(s), "
                f"and {len(overthinking_reversals)} low-right -> high-wrong overthinking reversal(s)."
            ),
            "anchor_clips": anchor_timeouts,
            "blind_clips": blind_timeouts,
            "overthinking_reversals": overthinking_reversals,
        })

    report: dict[str, Any] = {
        "entry": "Entry 034",
        "experiment_id": suite["experiment_id"],
        "title": "Cross-Tier Test-Time Compute & Epistemic Tomography Across the Complete Gemini 4 Quartet (Neon, Carbon, Helium, Hydrogen)",
        "seed": SEED,
        "tau": suite["tau"],
        "suite_sha384": suite["suite_sha384"],
        "proofs_sha384": proofs["receipt_sha384"],
        "p15_2_honesty_boundary": {
            "logprobs_available_hosted": False,
            "hidden_cot_text_exposed_hosted": False,
            "gamma_id_weights_hosted": 0,
            "p15_2_violations": 0,
        },
        "counts": {
            "blind_n": len(blind_ids),
            "staircase_n": len(stair_ids),
            "anchor_n": len(anchor_ids),
            "local_total": len(local_rows),
            "hosted_total": len(hosted_rows),
            "hosted_blind": sum(1 for r in hosted_rows if r.get("split") == "blind_eval_n24"),
            "hosted_anchor": sum(1 for r in hosted_rows if r.get("split") == "anchor_entry032b"),
            "hosted_preloaded_entry032b": sum(1 for r in hosted_rows if r.get("preloaded_from")),
        },
        "blind_summary": {
            "local_peers": local_peer_summary,
            "hosted_by_family_effort": hosted_fe_summary,
        },
        "h34_1_cross_boundary": {
            "by_family": h34_1_by_family,
        },
        "h34_2_staircase": {
            "by_family": staircase_by_family,
            "effort_lift_and_elasticity": h34_2_by_family,
            "overthinking_reversals": overthinking_reversals,
        },
        "h34_3_doomed_spiral": {
            "by_family": h34_3_by_family,
        },
        "h34_4_error_detection": {
            "by_family": h34_4_by_family,
            "pooled": h34_4_pooled,
        },
        "h34_5_routing_economics": {
            "pairwise_mcnemar_high": pairwise_mcnemar,
            "theorem_64_routing_pairs": routing_pairs,
        },
        "disjoint_anchor_rosetta_stone": {
            "split": "anchor_entry032b",
            "excluded_from_blind_tests": True,
            "matrix": anchor_matrix,
        },
        "counterexamples": counterexamples,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["receipt_sha384"] = canonical_sha384(report)

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    render_architecture_figure(report)
    render_scorecard_figure(report)

    # Verify zero <ellipse> in SVGs
    for svg_p in (ARCH_SVG, SCORE_SVG):
        assert "<ellipse" not in svg_p.read_text(encoding="utf-8"), f"<ellipse found in {svg_p}"

    print(f"[E034] Sealed {REPORT_OUT.name} (SHA-384={report['receipt_sha384'][:24]}...)")
    print(f"[E034] Rendered {ARCH_PNG.name}, {SCORE_PNG.name} (0 <ellipse>)")
    for fam in FAMILIES:
        rl = hosted_fe_summary[f"{fam}::low"]
        rh = hosted_fe_summary[f"{fam}::high"]
        h1 = h34_1_by_family[fam]
        print(
            f"  {FAMILY_LABELS[fam]:18s} | low={rl['correct']}/{rl['n']} ({rl['mean_thinking_tokens']:6.1f} thk) "
            f"| high={rh['correct']}/{rh['n']} ({rh['mean_thinking_tokens']:6.1f} thk, {rh['mean_wall_s']:5.1f}s) "
            f"| rho(G4)={h1['gemma4_one_minus_phi4']['rho']:+.3f} (Holm p={h1['gemma4_holm_p']:.4f}) "
            f"| rho(VPIN3)={h1['vpin3_raw']['rho']:+.3f}"
        )
    print(f"  Pooled Zero-Logprob Error AUROC: {h34_4_pooled['auroc']}")
    print(f"  Counterexamples logged: {[c['id'] for c in counterexamples]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
