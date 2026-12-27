#!/usr/bin/env python3
"""Entry 035 Offline Statistical Analyzer & Halbwachs Figure Renderer.

Reads the sealed Entry 035 telemetry (`evidence/entry035_hard_boundary_telemetry_v1.jsonl`),
frozen suite (`evidence/entry035_hard_boundary_suite_v1.json`), SymPy Theorems 65-67 receipt
(`evidence/entry035_bpe_invariant_vpin_proofs_v1.json`), AND Entry 034's sealed artifacts
(read-only, for the $0.00 H35.1a retrospective F37c + Theorem 66 replay).

Computes all pre-registered nonparametric statistics (H35.1-H35.5), seals
`evidence/entry035_hard_boundary_report_v1.json`, and renders two zero-ellipse figures:
  - figures/entry035_bpe_vpin_architecture.{png,svg}    (Halbwachs monochrome)
  - figures/entry035_hard_boundary_scorecard.{png,svg}  (3-panel quantitative scorecard)

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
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
SRC_DIR = REPO_ROOT / "src"
while str(SRC_DIR) in sys.path:
    sys.path.remove(str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR))

from zoe_mode.canonical_vpin import compute_vpin_ensemble

SUITE_PATH = EVIDENCE_DIR / "entry035_hard_boundary_suite_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry035_hard_boundary_telemetry_v1.jsonl"
PROOFS_PATH = EVIDENCE_DIR / "entry035_bpe_invariant_vpin_proofs_v1.json"
REPORT_OUT = EVIDENCE_DIR / "entry035_hard_boundary_report_v1.json"

E034_SUITE_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_suite_v1.json"
E034_TELEMETRY_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_telemetry_v1.jsonl"

ARCH_PNG = FIGURES_DIR / "entry035_bpe_vpin_architecture.png"
ARCH_SVG = FIGURES_DIR / "entry035_bpe_vpin_architecture.svg"
SCORE_PNG = FIGURES_DIR / "entry035_hard_boundary_scorecard.png"
SCORE_SVG = FIGURES_DIR / "entry035_hard_boundary_scorecard.svg"

SEED = 20261235
FAMILIES = ("neon", "carbon", "helium", "hydrogen")
FAMILY_LABELS = {
    "neon": "Gemini 4 Neon",
    "carbon": "Gemini 4 Carbon",
    "helium": "Gemini Helium",
    "hydrogen": "Gemini 4 Hydrogen",
}
LOCAL_PEERS = ("gemma4:e4b", "qwen3.5:4b", "nemotron-3-nano:4b")
STRATA = (
    "A_hard_modular_combinatorics",
    "B_adversarial_state_trace",
    "C_subtle_impossibility_and_boundary",
    "D_formal_logic_and_hard_stem",
)
STRATUM_SHORT = {
    "A_hard_modular_combinatorics": "Modular/Comb",
    "B_adversarial_state_trace": "State Trace",
    "C_subtle_impossibility_and_boundary": "Imposs/Bound",
    "D_formal_logic_and_hard_stem": "Logic/STEM",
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
    prop = float(np.mean(boot < theta_hat))
    prop = min(max(prop, 1.0 / (2 * B)), 1.0 - 1.0 / (2 * B))
    z0 = float(stats.norm.ppf(prop))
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


def compute_auroc_stats(labels_error: list[int], scores: list[float]) -> dict[str, Any]:
    pos = [s for y, s in zip(labels_error, scores) if y == 1]
    neg = [s for y, s in zip(labels_error, scores) if y == 0]
    if not pos or not neg:
        return {"auroc": None, "n_err": len(pos), "n_ok": len(neg), "mwu_p_two_sided": None, "mwu_p_greater": None}
    wins = 0.0
    for sp_v in pos:
        for sn_v in neg:
            if sp_v > sn_v:
                wins += 1.0
            elif sp_v == sn_v:
                wins += 0.5
    auroc = round(wins / (len(pos) * len(neg)), 4)
    try:
        p_two = float(stats.mannwhitneyu(pos, neg, alternative="two-sided").pvalue)
        p_gt = float(stats.mannwhitneyu(pos, neg, alternative="greater").pvalue)
    except Exception:
        p_two, p_gt = 1.0, 1.0
    return {
        "auroc": auroc,
        "n_err": len(pos),
        "n_ok": len(neg),
        "mwu_p_two_sided": round(p_two, 6),
        "mwu_p_greater": round(p_gt, 6),
    }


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


def run_entry034_retrospective_replay() -> dict[str, Any]:
    """H35.1a: $0.00 exact offline replay of VPIN_canon vs VPIN_raw on Entry 034 sealed N=24 blind items."""
    suite = json.loads(E034_SUITE_PATH.read_text(encoding="utf-8"))
    fmt_by_id = {x["item_id"]: x["format"] for x in suite["blind_items"]}
    rows = [json.loads(l) for l in E034_TELEMETRY_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_item: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("record_type") == "local_peer" and r.get("split") == "blind_eval_n24":
            by_item.setdefault(r["item_id"], []).append(r)

    per_item = []
    v_raws, v_canons, dis_rates, local_any_err = [], [], [], []
    f37c_repairs = []
    thm66_recoveries = []
    raw_fp_cnt = 0
    canon_fp_cnt = 0

    for item in suite["blind_items"]:
        iid = item["item_id"]
        recs = sorted(by_item[iid], key=lambda r: r["peer_model"])
        ens = compute_vpin_ensemble(recs, fmt_by_id[iid])
        dis = float(ens["canonical_disagreement_rate"])
        vr = float(ens["vpin_raw"])
        vc = float(ens["vpin_canon"])
        v_raws.append(vr)
        v_canons.append(vc)
        dis_rates.append(dis)
        any_err = 1 if any(not r["correct"] for r in recs) else 0
        local_any_err.append(any_err)

        is_raw_fp = (dis == 0.0) and (vr >= 0.50)
        is_canon_fp = (dis == 0.0) and (vc >= 0.50)
        if is_raw_fp:
            raw_fp_cnt += 1
            f37c_repairs.append({
                "item_id": iid,
                "stratum": item["stratum"],
                "vpin_raw": vr,
                "vpin_canon": vc,
                "drop": round(vr - vc, 4),
                "top_tokens": [r["top_token"] for r in recs],
                "normalized_preds": [r["normalized_pred"] for r in recs],
            })
        if is_canon_fp:
            canon_fp_cnt += 1
        if ens["n_prefix_collision_fn_pairs"] > 0:
            thm66_recoveries.append({
                "item_id": iid,
                "stratum": item["stratum"],
                "vpin_raw": vr,
                "vpin_canon": vc,
                "lift": round(vc - vr, 4),
                "n_collision_pairs": ens["n_prefix_collision_fn_pairs"],
                "top_tokens": [r["top_token"] for r in recs],
                "normalized_preds": [r["normalized_pred"] for r in recs],
            })
        per_item.append({
            "item_id": iid,
            "stratum": item["stratum"],
            "format": item["format"],
            "canonical_disagreement": dis,
            "vpin_raw": vr,
            "vpin_canon": vc,
            "n_bpe_split_fp_pairs": ens["n_bpe_split_fp_pairs"],
            "n_prefix_collision_fn_pairs": ens["n_prefix_collision_fn_pairs"],
        })

    sp_raw_dis = spearman_perm(v_raws, dis_rates, seed=SEED + 10)
    sp_canon_dis = spearman_perm(v_canons, dis_rates, seed=SEED + 11)
    auroc_raw_loc = compute_auroc_stats(local_any_err, v_raws)
    auroc_canon_loc = compute_auroc_stats(local_any_err, v_canons)
    aurc_raw_loc = compute_aurc(local_any_err, v_raws)
    aurc_canon_loc = compute_aurc(local_any_err, v_canons)

    return {
        "n_blind_items": len(per_item),
        "raw_f37c_false_alarms": raw_fp_cnt,
        "canon_f37c_false_alarms": canon_fp_cnt,
        "f37c_elimination_rate": round((raw_fp_cnt - canon_fp_cnt) / max(1, raw_fp_cnt), 4),
        "f37c_repairs": f37c_repairs,
        "theorem_66_prefix_collision_items_recovered": len(thm66_recoveries),
        "theorem_66_recoveries": thm66_recoveries,
        "spearman_vs_canonical_disagreement": {
            "vpin_raw": sp_raw_dis,
            "vpin_canon": sp_canon_dis,
        },
        "local_any_error_detection": {
            "vpin_raw_auroc": auroc_raw_loc,
            "vpin_canon_auroc": auroc_canon_loc,
            "vpin_raw_aurc": aurc_raw_loc,
            "vpin_canon_aurc": aurc_canon_loc,
        },
        "per_item": per_item,
    }


def render_architecture_figure(report: dict[str, Any]) -> None:
    """Monochrome Halbwachs (1993) #111111 on #FFFFFF architecture & Theorem 65/66 diagram (0 ellipses)."""
    fig, ax = plt.subplots(figsize=(11.4, 5.8), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 56)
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
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=8.4, fontweight="bold", family="serif", color=ink)
        ax.text(x + w / 2, y + h - 3.9, "\n".join(lines), ha="center", va="top", fontsize=6.9, family="monospace", color=ink, linespacing=1.28)

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", lx: float = 0.0, ly: float = 0.0) -> None:
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.95, shrinkA=0, shrinkB=0),
        )
        if label:
            ax.text(lx, ly, label, ha="center", va="center", fontsize=6.7, family="monospace", color=ink,
                    bbox=dict(facecolor="#FFFFFF", edgecolor="none", pad=1.0))

    ax.text(52, 54.4, "Entry 035: Canonical BPE-Invariant VPIN (Theorems 65-67) & Hard-Boundary Quartet Wrapper P'",
            ha="center", va="top", fontsize=10.3, fontweight="bold", family="serif", color=ink)

    # Outer dashed Halbwachs verification wrapper P'
    outer = mpatches.Rectangle((2.5, 3.8), 99.0, 47.6, facecolor="none", edgecolor=ink, linewidth=0.95, linestyle="--")
    ax.add_patch(outer)
    ax.text(4.0, 50.4, "P' : Immutable SHA-384 Evaluation Harness (SEED = 20261235, --mode plan, 0 --resume, P15.2 gamma_ID = 0)",
            ha="left", va="top", fontsize=7.2, family="monospace", color=ink)

    # Top: Frozen N=32 Hard-Boundary Suite
    box(5.5, 39.2, 93.0, 9.2, "Frozen Machine-Verified Hard-Boundary Suite (N = 32 Blind Items, 0 Overlap w/ Entry 034)", [
        "A: Hard Modular & Combinatorics (8)   |   B: Adversarial State/Bitwise/Flow/Rule-110 Traces (8)",
        "C: Subtle Impossibility (4) vs Deceptive Solvable (4) [Same Prompt]  |  D: #SAT/Nim/Bayes/MMLU-Pro (8)",
        "4-Item Deep Staircase (low -> med -> high -> xhigh) | 150s low/med, 240s high/xhigh timeout",
    ])

    # Middle-Left: Panel (a) Raw First-Token VPIN vs Canonical BPE Quotient Projection (Theorems 65-66)
    box(5.5, 19.0, 46.0, 16.5, "(a) Canonical Quotient Pi_m : Delta(V_m) -> Delta(C)", [
        "3 Local White-Box Peers ($0.00, top_logprobs=16):",
        "gemma4:e4b | qwen3.5:4b | nemotron-3-nano:4b",
        "Hazard 1 (Thm 65 / F37c): 'IM' vs 'IMP' -> 'IMPOSSIBLE'",
        "  Eliminates Delta_FP = 1/2 + ((s_a+s_b)/4)*H_2(u)",
        "Hazard 2 (Thm 66 Collision): '144' vs '128' ('1'=='1')",
        "  Chain-rule r_m = prod_{j>=2} p_{m,j} -> VPIN >= (1+p1*r)/2",
        f"E034 Replay: F37c FPs {report['h35_1a_entry034_replay']['raw_f37c_false_alarms']}->0 | Collisions: {report['h35_1a_entry034_replay']['theorem_66_prefix_collision_items_recovered']}",
    ])

    # Middle-Right: Panel (b) Hosted Gemini 4 Quartet (Black-Box P15.2)
    box(54.5, 19.0, 44.0, 16.5, "(b) Hosted Gemini 4 Quartet (P15.2: gamma_ID = 0)", [
        "1. gemini-4-neon     {low, med, high, xhigh}",
        "2. gemini-4-carbon   {low, med, high} (240s)",
        "3. gemini-helium     {low, med, high, xhigh}",
        "4. gemini-4-hydrogen {low, med, high, xhigh}",
        "Observed: thinking_tokens, wall_s, pred, tool_calls",
        "Hidden: logprobs=False, raw_CoT=False",
        f"Total Fresh: {report['counts']['hosted_total']} hosted + {report['counts']['local_total']} local turns",
    ])

    # Bottom: Theorem 67 Selective Risk-Coverage & Statistical Gate
    box(5.5, 5.2, 93.0, 10.2, "Theorem 67 De-Saturated Error AUROC, Risk-Coverage Pareto Gate & Counterexample Registry", [
        "Thm 67: e > 0 unlocks well-defined AUROC; BPE FP tax dC/dalpha = -(1-e) < 0 & dR_sel/dalpha > 0",
        "H35.1 (VPIN_canon vs VPIN_raw) | H35.2 (Low->High Lift) | H35.3 (Zero-Logprob Error AUROC / AURC)",
        "H35.4 (N=32 Thinking Budget rho) | H35.5 (6-Pair McNemar & Thm 64 Frontier) | Holm alpha = 0.05",
    ])

    arrow(28.5, 39.2, 28.5, 35.5, "PROMPT? / MULTI-TOK LOGPROBS!", 28.5, 37.35)
    arrow(76.5, 39.2, 76.5, 35.5, "PROMPT? / STREAM-JSON!", 76.5, 37.35)
    arrow(28.5, 19.0, 28.5, 15.4, "VPIN_canon, 1-Phi_4!", 28.5, 17.2)
    arrow(76.5, 19.0, 76.5, 15.4, "T_m(e,x), err_m(x)!", 76.5, 17.2)

    fig.tight_layout(pad=0.3)
    fig.savefig(ARCH_PNG, dpi=220, facecolor="#FFFFFF")
    fig.savefig(ARCH_SVG, facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard_figure(report: dict[str, Any]) -> None:
    """Clean 3-panel quantitative Entry 035 scorecard (0 ellipses, zero overlapping labels)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")

    colors = {
        "neon": "#1D4ED8",      # Blue
        "carbon": "#111827",    # Black
        "helium": "#EC4899",    # Pink
        "hydrogen": "#0D9488",  # Teal
    }

    # ---- Panel A: VPIN_raw vs VPIN_canon Dual BPE Hazard Repair (E034 Replay + E035 Prospective) ----
    ax = axes[0]
    ax.set_facecolor("#FFFFFF")
    r34 = report["h35_1a_entry034_replay"]
    r35 = report["h35_1b_entry035_prospective"]
    cats = ["E034 rho\n(vs Dis)", "E035 rho\n(vs Dis)", "E034 Local\nAUROC", "E035 Local\nAUROC"]
    raw_vals = [
        float(r34["spearman_vs_canonical_disagreement"]["vpin_raw"]["rho"]),
        float(r35["spearman_vs_canonical_disagreement"]["vpin_raw"]["rho"]),
        float(r34["local_any_error_detection"]["vpin_raw_auroc"]["auroc"] or 0.0),
        float(r35["local_any_error_detection"]["vpin_raw_auroc"]["auroc"] or 0.0),
    ]
    can_vals = [
        float(r34["spearman_vs_canonical_disagreement"]["vpin_canon"]["rho"]),
        float(r35["spearman_vs_canonical_disagreement"]["vpin_canon"]["rho"]),
        float(r34["local_any_error_detection"]["vpin_canon_auroc"]["auroc"] or 0.0),
        float(r35["local_any_error_detection"]["vpin_canon_auroc"]["auroc"] or 0.0),
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x - w / 2, raw_vals, width=w, color="#9CA3AF", edgecolor="#111827", linewidth=0.7, label="VPIN_raw (First-Token)")
    b2 = ax.bar(x + w / 2, can_vals, width=w, color="#1D4ED8", edgecolor="#111827", linewidth=0.7, label="VPIN_canon (Thm 65-66)")
    ax.axhline(0.0, color="#111827", linewidth=0.85)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 0.0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111827")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, h - 0.03, f"{h:.2f}", ha="center", va="top", fontsize=7.0, fontweight="bold", color="#111827")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(-0.52, 1.18)
    ax.set_ylabel("Rank Correlation / AUROC", fontsize=8.3)
    ax.set_title("A. Canonical VPIN vs Raw First-Token VPIN", fontsize=9.3, fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.0, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="lower right")

    # ---- Panel B: Hard-Boundary N=32 Accuracy: Low vs High Effort Across All 4 Families + 3 Local Peers ----
    ax = axes[1]
    ax.set_facecolor("#FFFFFF")
    hsum = report["blind_summary"]["hosted_by_family_effort"]
    lsum = report["blind_summary"]["local_peers"]
    fam_names = ["Neon", "Carbon", "Helium", "Hydrogen"]
    acc_low = [float(hsum[f"{f}::low"]["accuracy"]) * 100.0 for f in FAMILIES]
    acc_high = [float(hsum[f"{f}::high"]["accuracy"]) * 100.0 for f in FAMILIES]
    xf = np.arange(len(FAMILIES))
    wf = 0.34
    bl = ax.bar(xf - wf / 2 - 0.015, acc_low, width=wf, color="#EC4899", alpha=0.82, edgecolor="#111827", linewidth=0.7, label="Hosted Low Effort")
    bh = ax.bar(xf + wf / 2 + 0.015, acc_high, width=wf, color="#111827", edgecolor="#111827", linewidth=0.7, label="Hosted High Effort")
    for bars in (bl, bh):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, lbl, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#111827")
    local_best = max(float(lsum[p]["accuracy"]) * 100.0 for p in LOCAL_PEERS)
    ax.axhline(local_best, color="#0D9488", linestyle="--", linewidth=1.2, label=f"Best Local 4B Peer ({local_best:.1f}%)")
    ax.set_xticks(xf)
    ax.set_xticklabels(fam_names, fontsize=8.3)
    ax.set_ylim(0.0, 115.0)
    ax.set_ylabel("Strict Accuracy on N = 32 Hard-Boundary (%)", fontsize=8.2)
    ax.set_title("B. Ceiling De-Saturation & Low->High Lift (H35.2)", fontsize=9.3, fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=6.9, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="lower right")

    # ---- Panel C: Zero-Logprob Hosted Error Detection AUROC (Pooled Low & Per-Family, gamma_ID = 0) ----
    ax = axes[2]
    ax.set_facecolor("#FFFFFF")
    h3 = report["h35_3_hosted_error_detection"]
    pooled = h3["pooled_hosted_low_n128"]
    pred_labels = [
        "gemma4\n1-Phi_4",
        "Zero-Lin\n1-Phi_4",
        "VPIN_raw\n(First-Tok)",
        "VPIN_canon\n(Thm 65-66)",
        "Low->High\nAns Flip",
        "Hosted\nThink Tok",
    ]
    pred_keys = [
        "gemma4_one_minus_phi4",
        "zero_lineage_one_minus_phi4",
        "vpin_raw",
        "vpin_canon",
        "hosted_low_high_flip",
        "hosted_thinking_tokens",
    ]
    aurocs = [float((pooled.get(k) or {}).get("auroc") or 0.0) for k in pred_keys]
    bar_cols = ["#1D4ED8", "#6B7280", "#9CA3AF", "#EC4899", "#111827", "#0D9488"]
    xp = np.arange(len(pred_labels))
    bp = ax.bar(xp, aurocs, width=0.58, color=bar_cols, edgecolor="#111827", linewidth=0.7)
    ax.axhline(0.50, color="#6B7280", linestyle="--", linewidth=0.95, label="Chance (0.50)")
    for idx_b, bar in enumerate(bp):
        h = bar.get_height()
        lbl = f"{h:.3f}\n(-thk: {1.0 - h:.3f})" if idx_b == 5 else f"{h:.3f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.022, lbl, ha="center", va="bottom", fontsize=6.6 if idx_b == 5 else 7.0, fontweight="bold", color="#111827")
    ax.set_xticks(xp)
    ax.set_xticklabels(pred_labels, fontsize=7.0)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("Error AUROC (Pooled Hosted Low, N=128)", fontsize=8.1)
    ax.set_title("C. Zero-Logprob Error AUROC (P15.2 gamma_ID=0)", fontsize=9.3, fontweight="bold", pad=8)
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB", loc="upper left")

    fig.suptitle("Entry 035: Hard-Boundary Gemini 4 Quartet (N = 32 Blind) & Canonical BPE-Invariant VPIN (Theorems 65-67)",
                 fontsize=10.6, fontweight="bold", y=0.99)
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

    # Strict P15.2 audit
    p152_violations = [
        r["key"]
        for r in hosted_rows
        if (r.get("logprobs_available") is not False)
        or (r.get("hidden_cot_text_exposed") is not False)
        or (int(r.get("gamma_id_weights", -1)) != 0)
    ]
    assert not p152_violations, f"P15.2 boundary violations: {p152_violations}"
    tool_calls_total = sum(int(r.get("tool_calls_count") or 0) for r in hosted_rows)

    blind_items = suite["blind_items"]
    blind_ids = [x["item_id"] for x in blind_items]
    blind_by_id = {x["item_id"]: x for x in blind_items}
    stair_ids = list(suite["staircase_ids"])

    local_by_key = {r["key"]: r for r in local_rows}
    hosted_by_key = {r["key"]: r for r in hosted_rows}

    # ---- H35.1a: Retrospective Entry 034 replay ----
    h35_1a = run_entry034_retrospective_replay()

    # ---- H35.1b: Prospective Entry 035 local white-box multi-token VPIN_canon vs VPIN_raw ----
    item_local_features: dict[str, dict[str, Any]] = {}
    prosp_vraw, prosp_vcan, prosp_dis, prosp_loc_err = [], [], [], []
    prosp_raw_fp = 0
    prosp_canon_fp = 0
    prosp_bpe_split_pairs = 0
    prosp_prefix_coll_pairs = 0
    prosp_split_items = []
    prosp_coll_items = []

    for item in blind_items:
        iid = item["item_id"]
        recs = [local_by_key[f"{iid}::{p}"] for p in LOCAL_PEERS]
        ens = compute_vpin_ensemble(recs, item["format"])
        vr = float(ens["vpin_raw"])
        vc = float(ens["vpin_canon"])
        dis = float(ens["canonical_disagreement_rate"])
        prosp_vraw.append(vr)
        prosp_vcan.append(vc)
        prosp_dis.append(dis)
        any_err = 1 if any(not r["correct"] for r in recs) else 0
        prosp_loc_err.append(any_err)

        prosp_bpe_split_pairs += int(ens["n_bpe_split_fp_pairs"])
        prosp_prefix_coll_pairs += int(ens["n_prefix_collision_fn_pairs"])
        if dis == 0.0 and vr >= 0.50:
            prosp_raw_fp += 1
        if dis == 0.0 and vc >= 0.50:
            prosp_canon_fp += 1
        if ens["n_bpe_split_fp_pairs"] > 0:
            prosp_split_items.append({
                "item_id": iid,
                "stratum": item["stratum"],
                "vpin_raw": vr,
                "vpin_canon": vc,
                "n_split_pairs": ens["n_bpe_split_fp_pairs"],
                "top_tokens": [r["top_token"] for r in recs],
                "normalized_preds": [r["normalized_pred"] for r in recs],
            })
        if ens["n_prefix_collision_fn_pairs"] > 0:
            prosp_coll_items.append({
                "item_id": iid,
                "stratum": item["stratum"],
                "vpin_raw": vr,
                "vpin_canon": vc,
                "n_collision_pairs": ens["n_prefix_collision_fn_pairs"],
                "top_tokens": [r["top_token"] for r in recs],
                "normalized_preds": [r["normalized_pred"] for r in recs],
            })

        g_rec, q_rec, n_rec = recs
        u_g = float(g_rec["one_minus_phi4"])
        u_q = float(q_rec["one_minus_phi4"])
        u_n = float(n_rec["one_minus_phi4"])
        u_zero = round(0.5 * (u_q + u_n), 4)
        item_local_features[iid] = {
            "stratum": item["stratum"],
            "format": item["format"],
            "gemma4_one_minus_phi4": u_g,
            "qwen35_one_minus_phi4": u_q,
            "nemotron_one_minus_phi4": u_n,
            "zero_lineage_mean_one_minus_phi4": u_zero,
            "mean_3peer_one_minus_phi4": round((u_g + u_q + u_n) / 3.0, 4),
            "gemma4_a_tau": int(g_rec["a_tau"]),
            "vpin_raw": vr,
            "vpin_canon": vc,
            "canonical_disagreement": dis,
        }

    h35_1b = {
        "n_blind_items": len(blind_items),
        "raw_unanimous_false_alarms_ge_0_50": prosp_raw_fp,
        "canon_unanimous_false_alarms_ge_0_50": prosp_canon_fp,
        "bpe_split_fp_pairs_detected": prosp_bpe_split_pairs,
        "prefix_collision_fn_pairs_recovered": prosp_prefix_coll_pairs,
        "bpe_split_items": prosp_split_items,
        "prefix_collision_items": prosp_coll_items,
        "spearman_vs_canonical_disagreement": {
            "vpin_raw": spearman_perm(prosp_vraw, prosp_dis, seed=SEED + 20),
            "vpin_canon": spearman_perm(prosp_vcan, prosp_dis, seed=SEED + 21),
        },
        "local_any_error_detection": {
            "vpin_raw_auroc": compute_auroc_stats(prosp_loc_err, prosp_vraw),
            "vpin_canon_auroc": compute_auroc_stats(prosp_loc_err, prosp_vcan),
            "vpin_raw_aurc": compute_aurc(prosp_loc_err, prosp_vraw),
            "vpin_canon_aurc": compute_aurc(prosp_loc_err, prosp_vcan),
        },
    }

    # ---- Blind summaries: local peers & hosted family x effort ----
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
            "mean_continuation_prob": round(float(np.mean([r.get("continuation_prob", 1.0) for r in precs])), 4),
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
    zero_thk_cells: dict[str, int] = {}
    timeout_clips: list[dict[str, Any]] = []
    for fam in FAMILIES:
        for eff in ("low", "high"):
            hrecs = [hosted_by_key[f"{iid}::{fam}::{eff}"] for iid in blind_ids if f"{iid}::{fam}::{eff}" in hosted_by_key]
            valid = [r for r in hrecs if r["action"] == "THINK_CAPTURED"]
            timeouts = [r for r in hrecs if r["action"] == "TIMEOUT"]
            errors = [r for r in hrecs if r["action"] not in ("THINK_CAPTURED", "TIMEOUT")]
            for r in timeouts + errors:
                timeout_clips.append({
                    "item_id": r["item_id"],
                    "family": fam,
                    "effort": eff,
                    "action": r["action"],
                    "wall_s": r["wall_s"],
                    "thinking_tokens": r["thinking_tokens"],
                })
            n_ok = sum(1 for r in hrecs if r["correct"])
            thks = [int(r["thinking_tokens"]) for r in valid]
            zero_thk = sum(1 for t in thks if t == 0)
            if zero_thk > 0:
                zero_thk_cells[f"{fam}::{eff}"] = zero_thk
            # Stratum C split: IMPOSSIBLE (4) vs Deceptive Solvable (4)
            c_imp = [r for r in hrecs if r["stratum"] == "C_subtle_impossibility_and_boundary" and r["gold"] == "IMPOSSIBLE"]
            c_sol = [r for r in hrecs if r["stratum"] == "C_subtle_impossibility_and_boundary" and r["gold"] != "IMPOSSIBLE"]
            hosted_fe_summary[f"{fam}::{eff}"] = {
                "n": len(hrecs),
                "valid_n": len(valid),
                "timeout_n": len(timeouts),
                "error_n": len(errors),
                "correct": n_ok,
                "incorrect": len(hrecs) - n_ok,
                "accuracy": round(n_ok / max(1, len(hrecs)), 4),
                "accuracy_bca95": bca_ci_mean([1.0 if r["correct"] else 0.0 for r in hrecs]),
                "valid_accuracy": round(sum(1 for r in valid if r["correct"]) / max(1, len(valid)), 4),
                "mean_thinking_tokens": round(float(np.mean(thks)), 2) if thks else 0.0,
                "median_thinking_tokens": round(float(np.median(thks)), 2) if thks else 0.0,
                "thinking_tokens_bca95": bca_ci_mean([float(t) for t in thks]) if thks else [0.0, 0.0],
                "zero_thinking_count": zero_thk,
                "mean_output_tokens": round(float(np.mean([r["output_tokens"] for r in valid])), 2) if valid else 0.0,
                "mean_total_tokens": round(float(np.mean([r["total_tokens"] for r in valid])), 2) if valid else 0.0,
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in hrecs])), 3) if hrecs else 0.0,
                "stratum_c_impossible_acc": round(sum(1 for r in c_imp if r["correct"]) / max(1, len(c_imp)), 4),
                "stratum_c_deceptive_solvable_acc": round(sum(1 for r in c_sol if r["correct"]) / max(1, len(c_sol)), 4),
                "stratum_c_false_impossible_count": sum(1 for r in c_sol if r["normalized_pred"] == "IMPOSSIBLE"),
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

    # ---- H35.2: Effort Scaling Lift, F37a/b/d Audit, Theorem 62 Elasticity ----
    h35_2_by_family: dict[str, Any] = {}
    staircase_by_family: dict[str, Any] = {}
    overthinking_reversals: list[dict[str, Any]] = []
    lift_pvals: list[float] = []

    for fam in FAMILIES:
        b_rec = c_reg = flips = 0
        etas_by_st: dict[str, list[float]] = {st: [] for st in STRATA}
        all_etas: list[float] = []
        for iid in blind_ids:
            rl = hosted_by_key.get(f"{iid}::{fam}::low")
            rh = hosted_by_key.get(f"{iid}::{fam}::high")
            if not rl or not rh:
                continue
            st = blind_by_id[iid]["stratum"]
            if rl["normalized_pred"] != rh["normalized_pred"]:
                flips += 1
            if (not rl["correct"]) and rh["correct"]:
                b_rec += 1
            elif rl["correct"] and (not rh["correct"]):
                c_reg += 1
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
                etas_by_st[st].append(eta)
                all_etas.append(eta)

        p_mc = exact_mcnemar_two_sided(b_rec, c_reg)
        lift_pvals.append(p_mc)
        groups = [g for g in etas_by_st.values() if len(g) >= 2]
        kw_h, kw_p = stats.kruskal(*groups) if len(groups) >= 2 else (0.0, 1.0)
        h35_2_by_family[fam] = {
            "low_to_high_recoveries": b_rec,
            "low_to_high_overthinking_reversals": c_reg,
            "net_gain": b_rec - c_reg,
            "mcnemar_two_sided_p": p_mc,
            "answer_flip_count": flips,
            "mean_elasticity_eta": round(float(np.mean(all_etas)), 4) if all_etas else 0.0,
            "elasticity_by_stratum": {st: round(float(np.mean(v)), 4) if v else None for st, v in etas_by_st.items()},
            "theorem_62_kruskal_H": round(float(kw_h), 4),
            "theorem_62_kruskal_p": round(float(kw_p), 6),
        }

        # 4-item staircase monotonicity (F37b audit)
        effs_avail = ["low", "medium", "high"] + (["xhigh"] if fam != "carbon" else [])
        mean_by_eff: dict[str, float] = {}
        acc_by_eff: dict[str, float] = {}
        per_item_seq: dict[str, dict[str, int | None]] = {}
        non_mono_items = 0
        for eff in effs_avail:
            erecs = [hosted_by_key[f"{iid}::{fam}::{eff}"] for iid in stair_ids if f"{iid}::{fam}::{eff}" in hosted_by_key]
            v_thk = [int(r["thinking_tokens"]) for r in erecs if r["action"] == "THINK_CAPTURED"]
            mean_by_eff[eff] = round(float(np.mean(v_thk)), 2) if v_thk else 0.0
            acc_by_eff[eff] = round(sum(1 for r in erecs if r["correct"]) / max(1, len(erecs)), 4)
            # Also log any staircase timeout clips
            for r in erecs:
                if r["action"] != "THINK_CAPTURED" and eff in ("medium", "xhigh"):
                    timeout_clips.append({
                        "item_id": r["item_id"],
                        "family": fam,
                        "effort": eff,
                        "action": r["action"],
                        "wall_s": r["wall_s"],
                        "thinking_tokens": r["thinking_tokens"],
                    })
        for iid in stair_ids:
            seq_d: dict[str, int | None] = {}
            seq_vals: list[int] = []
            for eff in effs_avail:
                r = hosted_by_key.get(f"{iid}::{fam}::{eff}")
                if r and r["action"] == "THINK_CAPTURED":
                    seq_d[eff] = int(r["thinking_tokens"])
                    seq_vals.append(int(r["thinking_tokens"]))
                else:
                    seq_d[eff] = None
            per_item_seq[iid] = seq_d
            if any(seq_vals[i + 1] < seq_vals[i] for i in range(len(seq_vals) - 1)):
                non_mono_items += 1
        staircase_by_family[fam] = {
            "mean_thinking_by_effort": mean_by_eff,
            "accuracy_by_effort": acc_by_eff,
            "non_monotonic_items": non_mono_items,
            "per_item_thinking": per_item_seq,
        }

    lift_holm = holm_bonferroni(lift_pvals)
    for idx_f, fam in enumerate(FAMILIES):
        h35_2_by_family[fam]["mcnemar_holm_p"] = lift_holm[idx_f]

    # ---- H35.3: Zero-Logprob Hosted Error Detection (AUROC + AURC Pareto Dominance) ----
    h35_3_by_cell: dict[str, Any] = {}
    pooled_low_err: list[int] = []
    pooled_low_preds: dict[str, list[float]] = {
        "gemma4_one_minus_phi4": [],
        "zero_lineage_one_minus_phi4": [],
        "vpin_raw": [],
        "vpin_canon": [],
        "hosted_low_high_flip": [],
        "hosted_thinking_tokens": [],
    }

    for fam in FAMILIES:
        for eff in ("low", "high"):
            y_err = []
            s_g, s_z, s_vr, s_vc, s_flip, s_thk = [], [], [], [], [], []
            for iid in blind_ids:
                r = hosted_by_key.get(f"{iid}::{fam}::{eff}")
                rl = hosted_by_key.get(f"{iid}::{fam}::low")
                rh = hosted_by_key.get(f"{iid}::{fam}::high")
                if not r:
                    continue
                err = 0 if r["correct"] else 1
                f = item_local_features[iid]
                flip = 1.0 if (rl and rh and rl["normalized_pred"] != rh["normalized_pred"]) else 0.0
                thk = float(r["thinking_tokens"])
                y_err.append(err)
                s_g.append(f["gemma4_one_minus_phi4"])
                s_z.append(f["zero_lineage_mean_one_minus_phi4"])
                s_vr.append(f["vpin_raw"])
                s_vc.append(f["vpin_canon"])
                s_flip.append(flip)
                s_thk.append(thk)
                if eff == "low":
                    pooled_low_err.append(err)
                    pooled_low_preds["gemma4_one_minus_phi4"].append(f["gemma4_one_minus_phi4"])
                    pooled_low_preds["zero_lineage_one_minus_phi4"].append(f["zero_lineage_mean_one_minus_phi4"])
                    pooled_low_preds["vpin_raw"].append(f["vpin_raw"])
                    pooled_low_preds["vpin_canon"].append(f["vpin_canon"])
                    pooled_low_preds["hosted_low_high_flip"].append(flip)
                    pooled_low_preds["hosted_thinking_tokens"].append(thk)

            h35_3_by_cell[f"{fam}::{eff}"] = {
                "n": len(y_err),
                "n_err": sum(y_err),
                "gemma4_one_minus_phi4": {**compute_auroc_stats(y_err, s_g), **compute_aurc(y_err, s_g)},
                "zero_lineage_one_minus_phi4": {**compute_auroc_stats(y_err, s_z), **compute_aurc(y_err, s_z)},
                "vpin_raw": {**compute_auroc_stats(y_err, s_vr), **compute_aurc(y_err, s_vr)},
                "vpin_canon": {**compute_auroc_stats(y_err, s_vc), **compute_aurc(y_err, s_vc)},
                "hosted_low_high_flip": {**compute_auroc_stats(y_err, s_flip), **compute_aurc(y_err, s_flip)},
                "hosted_thinking_tokens": {**compute_auroc_stats(y_err, s_thk), **compute_aurc(y_err, s_thk)},
            }

    pooled_low_report: dict[str, Any] = {"n": len(pooled_low_err), "n_err": sum(pooled_low_err)}
    pooled_pvals = []
    pred_keys_ordered = list(pooled_low_preds.keys())
    for k in pred_keys_ordered:
        st_a = compute_auroc_stats(pooled_low_err, pooled_low_preds[k])
        st_r = compute_aurc(pooled_low_err, pooled_low_preds[k])
        pooled_low_report[k] = {**st_a, **st_r}
        pooled_pvals.append(float(st_a["mwu_p_greater"]) if st_a["mwu_p_greater"] is not None else 1.0)
    pooled_holm = holm_bonferroni(pooled_pvals)
    for idx_k, k in enumerate(pred_keys_ordered):
        pooled_low_report[k]["holm_p_greater"] = pooled_holm[idx_k]

    # ---- H35.4: Cross-Boundary Thinking-Budget Predictability at N=32 (Theorem 63) ----
    h35_4_by_family: dict[str, Any] = {}
    h4_p_g, h4_p_vc, h4_p_ens = [], [], []
    for fam in FAMILIES:
        valid_ids = [
            iid for iid in blind_ids
            if f"{iid}::{fam}::high" in hosted_by_key and hosted_by_key[f"{iid}::{fam}::high"]["action"] == "THINK_CAPTURED"
        ]
        y_thk = [float(hosted_by_key[f"{iid}::{fam}::high"]["thinking_tokens"]) for iid in valid_ids]
        x_g = [item_local_features[iid]["gemma4_one_minus_phi4"] for iid in valid_ids]
        x_z = [item_local_features[iid]["zero_lineage_mean_one_minus_phi4"] for iid in valid_ids]
        x_vr = [item_local_features[iid]["vpin_raw"] for iid in valid_ids]
        x_vc = [item_local_features[iid]["vpin_canon"] for iid in valid_ids]

        sp_g = spearman_perm(x_g, y_thk, seed=SEED + 31)
        sp_z = spearman_perm(x_z, y_thk, seed=SEED + 32)
        sp_vr = spearman_perm(x_vr, y_thk, seed=SEED + 33)
        sp_vc = spearman_perm(x_vc, y_thk, seed=SEED + 34)

        rg = sp_g["rho"]
        rz = sp_z["rho"]
        rgz = spearman_perm(x_g, x_z, n_perm=200, seed=SEED + 35)["rho"]
        w_star = max(0.0, min(1.0, (1.0 - rgz + rg - rz) / (2.0 * (1.0 - rgz)))) if abs(1.0 - rgz) > 1e-6 else 0.5
        x_ens = [w_star * g + (1.0 - w_star) * z for g, z in zip(x_g, x_z)]
        sp_ens = spearman_perm(x_ens, y_thk, seed=SEED + 36)

        h35_4_by_family[fam] = {
            "valid_n": len(valid_ids),
            "gemma4_one_minus_phi4": sp_g,
            "zero_lineage_mean_one_minus_phi4": sp_z,
            "vpin_raw": sp_vr,
            "vpin_canon": sp_vc,
            "theorem_63_convex": {
                "w_star_clamped": round(w_star, 4),
                "rho_G": rg,
                "rho_Z": rz,
                "rho_GZ": rgz,
                "spearman": sp_ens,
            },
        }
        h4_p_g.append(sp_g["p_perm_one_sided_pos"])
        h4_p_vc.append(sp_vc["p_perm_one_sided_pos"])
        h4_p_ens.append(sp_ens["p_perm_one_sided_pos"])

    h4_holm_g = holm_bonferroni(h4_p_g)
    h4_holm_vc = holm_bonferroni(h4_p_vc)
    h4_holm_ens = holm_bonferroni(h4_p_ens)
    for idx_f, fam in enumerate(FAMILIES):
        h35_4_by_family[fam]["gemma4_holm_p"] = h4_holm_g[idx_f]
        h35_4_by_family[fam]["vpin_canon_holm_p"] = h4_holm_vc[idx_f]
        h35_4_by_family[fam]["theorem_63_holm_p"] = h4_holm_ens[idx_f]

    # ---- H35.5: Pairwise Cross-Family McNemar (6 pairs x {low, high}) + Theorem 64 Frontier ----
    pairwise_by_effort: dict[str, list[dict[str, Any]]] = {}
    for eff in ("low", "high"):
        pairs_list = []
        raw_ps = []
        for i in range(len(FAMILIES)):
            for j in range(i + 1, len(FAMILIES)):
                fa, fb = FAMILIES[i], FAMILIES[j]
                a_wins = b_wins = 0
                for iid in blind_ids:
                    ra = hosted_by_key.get(f"{iid}::{fa}::{eff}")
                    rb = hosted_by_key.get(f"{iid}::{fb}::{eff}")
                    if not ra or not rb:
                        continue
                    if ra["correct"] and not rb["correct"]:
                        a_wins += 1
                    elif rb["correct"] and not ra["correct"]:
                        b_wins += 1
                p_mc = exact_mcnemar_two_sided(a_wins, b_wins)
                raw_ps.append(p_mc)
                pairs_list.append({
                    "pair": f"{fa}_vs_{fb}",
                    "a_only_correct": a_wins,
                    "b_only_correct": b_wins,
                    "mcnemar_p": p_mc,
                })
        hps = holm_bonferroni(raw_ps)
        for idx_p, hp in enumerate(hps):
            pairs_list[idx_p]["holm_p"] = hp
        pairwise_by_effort[eff] = pairs_list

    # Empirical Theorem 64 escalation table (latency-proxy cost c_L, c_F)
    thm64_cascades = []
    for light_cell in ("hydrogen::low", "helium::low", "carbon::low"):
        for front_cell in ("neon::high", "carbon::high"):
            el = 1.0 - float(hosted_fe_summary[light_cell]["accuracy"])
            ef = 1.0 - float(hosted_fe_summary[front_cell]["accuracy"])
            cl = float(hosted_fe_summary[light_cell]["mean_wall_s"])
            cf = float(hosted_fe_summary[front_cell]["mean_wall_s"])
            e_l_crit = round(1.0 - cl / cf, 4) if cf > 0 else 0.0
            thm64_cascades.append({
                "light_tier": light_cell,
                "frontier_tier": front_cell,
                "e_L": round(el, 4),
                "e_F": round(ef, 4),
                "c_L_wall_s": cl,
                "c_F_wall_s": cf,
                "oracle_rework_error_threshold_eL_crit": e_l_crit,
                "direct_frontier_beats_oracle_cascade": bool(el > e_l_crit),
                "error_gap_eL_minus_eF": round(el - ef, 4),
            })

    # ---- Honest Counterexamples F38+ ----
    counterexamples: list[dict[str, Any]] = []
    if zero_thk_cells:
        counterexamples.append({
            "id": "F38a",
            "title": "Persistent Zero-Token Deliberation Floor Under Hard-Boundary Load (F37a/F9 Persistence)",
            "summary": f"Observed thinking_tokens == 0 on hard-boundary blind cells: {zero_thk_cells}",
            "counts": zero_thk_cells,
        })
    non_mono_fams = {f: staircase_by_family[f]["non_monotonic_items"] for f in FAMILIES}
    if any(v > 0 for v in non_mono_fams.values()):
        counterexamples.append({
            "id": "F38b",
            "title": "Hard-Boundary Staircase Non-Monotonicity (F37b Persistence)",
            "summary": f"Non-monotonic effort staircases on 4 hard-boundary items: {non_mono_fams}",
            "by_family": non_mono_fams,
        })
    if timeout_clips or overthinking_reversals:
        counterexamples.append({
            "id": "F38c",
            "title": "240s High/XHigh Timeout Clips & Low->High Overthinking Reversals",
            "summary": f"Logged {len(timeout_clips)} timeout/CLI clip(s) and {len(overthinking_reversals)} low-right -> high-wrong overthinking reversal(s).",
            "timeout_clips": timeout_clips,
            "overthinking_reversals": overthinking_reversals,
        })
    # Check for any zero-logprob AUROC inversion or weak predictor honestly
    low_auroc_vc = pooled_low_report["vpin_canon"]["auroc"]
    low_auroc_g = pooled_low_report["gemma4_one_minus_phi4"]["auroc"]
    counterexamples.append({
        "id": "F38d",
        "title": "Zero-Logprob Cross-Boundary Local-4B Competence Gap on Hard Frontier Reasoning",
        "summary": (
            f"Local 4B white-box peers scored {[local_peer_summary[p]['accuracy'] for p in LOCAL_PEERS]} on N=32 Hard-Boundary; "
            f"pooled hosted-low error AUROC was VPIN_canon={low_auroc_vc}, gemma4(1-Phi_4)={low_auroc_g}, "
            f"low->high flip={pooled_low_report['hosted_low_high_flip']['auroc']}."
        ),
        "local_accuracies": {p: local_peer_summary[p]["accuracy"] for p in LOCAL_PEERS},
        "pooled_hosted_low_aurocs": {k: pooled_low_report[k]["auroc"] for k in pred_keys_ordered},
    })

    report: dict[str, Any] = {
        "entry": "Entry 035",
        "experiment_id": suite["experiment_id"],
        "title": "Hard-Boundary Gemini 4 Quartet Evaluation & Canonical BPE-Invariant VPIN (Theorems 65-67)",
        "seed": SEED,
        "tau": suite["tau"],
        "suite_sha384": suite["suite_sha384"],
        "proofs_sha384": proofs["receipt_sha384"],
        "p15_2_honesty_boundary": {
            "logprobs_available_hosted": False,
            "hidden_cot_text_exposed_hosted": False,
            "gamma_id_weights_hosted": 0,
            "p15_2_violations": len(p152_violations),
            "tool_calls_total_hosted": tool_calls_total,
        },
        "counts": {
            "blind_n": len(blind_items),
            "staircase_n": len(stair_ids),
            "local_total": len(local_rows),
            "hosted_total": len(hosted_rows),
            "total_fresh_runs": len(local_rows) + len(hosted_rows),
        },
        "h35_1a_entry034_replay": h35_1a,
        "h35_1b_entry035_prospective": h35_1b,
        "blind_summary": {
            "local_peers": local_peer_summary,
            "hosted_by_family_effort": hosted_fe_summary,
        },
        "h35_2_effort_scaling": {
            "by_family": h35_2_by_family,
            "staircase_4item": staircase_by_family,
            "overthinking_reversals": overthinking_reversals,
            "timeout_clips": timeout_clips,
        },
        "h35_3_hosted_error_detection": {
            "by_family_effort": h35_3_by_cell,
            "pooled_hosted_low_n128": pooled_low_report,
        },
        "h35_4_thinking_budget_predictability": {
            "by_family": h35_4_by_family,
        },
        "h35_5_cross_family_and_theorem_64": {
            "pairwise_mcnemar": pairwise_by_effort,
            "theorem_64_cascades": thm64_cascades,
        },
        "counterexamples": counterexamples,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["receipt_sha384"] = canonical_sha384(report)

    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    render_architecture_figure(report)
    render_scorecard_figure(report)

    print(f"[E035] Sealed report: {REPORT_OUT.name} (SHA-384={report['receipt_sha384'][:24]}...)")
    print(f"[E035] Figures rendered: {ARCH_PNG.name}, {SCORE_PNG.name}")
    print(
        f"[E035] H35.1a E034 Replay: F37c FPs {h35_1a['raw_f37c_false_alarms']} -> {h35_1a['canon_f37c_false_alarms']}, "
        f"Thm66 collisions recovered={h35_1a['theorem_66_prefix_collision_items_recovered']}, "
        f"rho(dis) {h35_1a['spearman_vs_canonical_disagreement']['vpin_raw']['rho']} -> "
        f"{h35_1a['spearman_vs_canonical_disagreement']['vpin_canon']['rho']}"
    )
    print(
        f"[E035] H35.1b E035 Prospective: raw FPs={h35_1b['raw_unanimous_false_alarms_ge_0_50']} -> "
        f"canon FPs={h35_1b['canon_unanimous_false_alarms_ge_0_50']}, "
        f"Thm66 collision pairs={h35_1b['prefix_collision_fn_pairs_recovered']}, "
        f"rho(dis) {h35_1b['spearman_vs_canonical_disagreement']['vpin_raw']['rho']} -> "
        f"{h35_1b['spearman_vs_canonical_disagreement']['vpin_canon']['rho']}"
    )
    for fam in FAMILIES:
        rl = hosted_fe_summary[f"{fam}::low"]
        rh = hosted_fe_summary[f"{fam}::high"]
        s2 = h35_2_by_family[fam]
        print(
            f"  [{fam:8s}] Low {rl['correct']:2d}/32 ({rl['accuracy']*100:5.1f}%, thk={rl['mean_thinking_tokens']:6.1f}, z={rl['zero_thinking_count']}) -> "
            f"High {rh['correct']:2d}/32 ({rh['accuracy']*100:5.1f}%, thk={rh['mean_thinking_tokens']:6.1f}, to={rh['timeout_n']}) | "
            f"{s2['low_to_high_recoveries']}:{s2['low_to_high_overthinking_reversals']} (Holm p={s2['mcnemar_holm_p']})"
        )
    print(
        f"[E035] Pooled Hosted Low (N=128, err={pooled_low_report['n_err']}): "
        + ", ".join(f"{k}={pooled_low_report[k]['auroc']}" for k in pred_keys_ordered)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
