#!/usr/bin/env python3
"""Entry 049 Analysis, Statistical Verification & Halbwachs Monochrome Figure Renderer.

Reads strictly frozen Entry 049 telemetry, mutant counterfactuals, and SymPy proofs:
  - evidence/entry049_tricorder_bug_radar_telemetry_v1.jsonl (300 live runs)
  - evidence/entry049_mutant_counterfactuals_v1.jsonl (40 mutant/cosmetic triples)
  - evidence/entry049_tricorder_bug_radar_proofs_v1.json (Theorems 94-96)

Produces:
  - evidence/entry049_tricorder_bug_radar_report_v1.json (SHA-384 sealed)
  - figures/entry049_tricorder_bug_radar_halbwachs.png (monochrome #111111 on #FFFFFF)
  - figures/entry049_tricorder_bug_radar_scorecard.png (4-panel empirical scorecard)

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import optimize, stats

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bug_radar_core import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    CONTRACT_ID,
    PHI_COMMIT_012,
    TAU_DEFAULT,
    canonical_sha384,
    mondrian_conformal_gate,
    venn_abers_predict_one,
)

SEED = 20261249
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"
TELEMETRY_PATH = EVIDENCE_DIR / "entry049_tricorder_bug_radar_telemetry_v1.jsonl"
MUTANT_PATH = EVIDENCE_DIR / "entry049_mutant_counterfactuals_v1.jsonl"
PROOFS_PATH = EVIDENCE_DIR / "entry049_tricorder_bug_radar_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry049_tricorder_bug_radar_report_v1.json"
FIG_HALBWACHS = FIGURES_DIR / "entry049_tricorder_bug_radar_halbwachs.png"
FIG_SCORECARD = FIGURES_DIR / "entry049_tricorder_bug_radar_scorecard.png"


# ---------------------------------------------------------------------------
# Statistical Primitives (Exact AUROC, AUPRC, BCa 95% CI, McNemar, Holm)
# ---------------------------------------------------------------------------


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n1 = int(np.sum(y == 1))
    n0 = int(np.sum(y == 0))
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = stats.rankdata(s, method="average")
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, len(y_sorted) + 1)
    return float(np.sum(prec[y_sorted == 1]) / n_pos)


def compute_roc_curve(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n1 = max(1, int(np.sum(y == 1)))
    n0 = max(1, int(np.sum(y == 0)))
    thresholds = np.unique(s)[::-1]
    thresholds = np.concatenate(([thresholds[0] + 1e-6], thresholds, [thresholds[-1] - 1e-6]))
    fprs = []
    tprs = []
    for thr in thresholds:
        pred = s >= thr
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        tprs.append(tp / n1)
        fprs.append(fp / n0)
    return np.asarray(fprs), np.asarray(tprs), thresholds


def tricorder_operating_point(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float) -> dict[str, float]:
    """Highest recall achievable while strictly satisfying FPR <= max_fpr (Google Tricorder law)."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    fprs, tprs, thrs = compute_roc_curve(y, s)
    valid = np.where(fprs <= max_fpr + 1e-12)[0]
    if len(valid) == 0:
        return {"max_fpr": max_fpr, "threshold": 1.0, "recall": 0.0, "fpr": 0.0, "precision": 0.0, "efp": 0.0}
    best_idx = valid[int(np.argmax(tprs[valid]))]
    thr = float(thrs[best_idx])
    pred = s >= thr
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    efp = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "max_fpr": max_fpr,
        "threshold": round(thr, 6),
        "recall": round(float(tprs[best_idx]), 6),
        "fpr": round(float(fprs[best_idx]), 6),
        "precision": round(prec, 6),
        "efp": round(efp, 6),
        "flagged_count": int(tp + fp),
    }


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return round(ece, 6), round(brier, 6)


def compute_aurc(y_true: np.ndarray, risk_score: np.ndarray) -> float:
    """Area Under Risk-Coverage curve for accepting lowest-risk candidates without execution."""
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(risk_score, dtype=float)
    order = np.argsort(s, kind="mergesort")  # cleanest first
    y_ord = y[order]
    cum_err = np.cumsum(y_ord)
    cov = np.arange(1, len(y_ord) + 1, dtype=float) / len(y_ord)
    risks = cum_err / np.arange(1, len(y_ord) + 1, dtype=float)
    return round(float(np.trapezoid(risks, cov)), 6)


def bootstrap_bca_auroc_ci(
    y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 2000, seed: int = SEED
) -> tuple[float, float]:
    """Stratified BCa 95% confidence interval for AUROC."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    theta_hat = compute_auroc(y, s)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return (round(theta_hat, 6), round(theta_hat, 6))

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate((bp, bn))
        boot[b] = compute_auroc(y[idx], s[idx])

    # Bias-correction z0
    prop_less = float(np.clip(np.mean(boot < theta_hat), 1e-4, 1.0 - 1e-4))
    z0 = float(stats.norm.ppf(prop_less))

    # Jackknife acceleration a
    n = len(y)
    jack = np.empty(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        jack[i] = compute_auroc(y[mask], s[mask])
    j_mean = float(np.mean(jack))
    num = float(np.sum((j_mean - jack) ** 3))
    den = 6.0 * (float(np.sum((j_mean - jack) ** 2)) ** 1.5)
    acc = num / den if abs(den) > 1e-12 else 0.0

    def _adj_q(z_alpha: float) -> float:
        denom = 1.0 - acc * (z0 + z_alpha)
        if abs(denom) < 1e-9:
            return float(stats.norm.cdf(z_alpha))
        return float(np.clip(stats.norm.cdf(z0 + (z0 + z_alpha) / denom), 0.001, 0.999))

    q_lo = _adj_q(float(stats.norm.ppf(0.025)))
    q_hi = _adj_q(float(stats.norm.ppf(0.975)))
    return (round(float(np.quantile(boot, q_lo)), 6), round(float(np.quantile(boot, q_hi)), 6))


def mann_whitney_p(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    return float(stats.mannwhitneyu(pos, neg, alternative="two-sided").pvalue)


def mcnemar_exact_p(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    corr_a = (np.asarray(pred_a, dtype=int) == y)
    corr_b = (np.asarray(pred_b, dtype=int) == y)
    n10 = int(np.sum(corr_a & (~corr_b)))
    n01 = int(np.sum((~corr_a) & corr_b))
    n = n10 + n01
    if n == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n10, n01), n, 0.5, alternative="two-sided").pvalue)
    return {"a_only_correct": n10, "b_only_correct": n01, "discordant_total": n, "exact_p": p_val}


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


# ---------------------------------------------------------------------------
# L2 Logistic Regression (Pure NumPy/SciPy, Zero Sklearn Dependency)
# ---------------------------------------------------------------------------


def fit_l2_logreg(X_train: np.ndarray, y_train: np.ndarray, reg_c: float = 0.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(X_train, axis=0)
    sd = np.std(X_train, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X_train - mu) / sd
    n, d = Z.shape
    lam = 1.0 / (reg_c * max(1, n))

    def _loss_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = Z @ w[:d] + w[d]
        logits = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        loss = -np.mean(y_train * np.log(probs + 1e-12) + (1.0 - y_train) * np.log(1.0 - probs + 1e-12))
        loss += 0.5 * lam * float(np.sum(w[:d] ** 2))
        diff = (probs - y_train) / n
        grad_w = Z.T @ diff + lam * w[:d]
        grad_b = float(np.sum(diff))
        return float(loss), np.concatenate((grad_w, [grad_b]))

    res = optimize.minimize(_loss_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x, mu, sd


def predict_l2_logreg(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    Z = (X - mu) / sd
    logits = np.clip(Z @ w[:d] + w[d], -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def stratified_kfold_oof(X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(y), dtype=int)
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for i, row_idx in enumerate(idx):
            folds[row_idx] = i % k
    oof = np.zeros(len(y), dtype=float)
    for f in range(k):
        tr = folds != f
        te = folds == f
        w, mu, sd = fit_l2_logreg(X[tr], y[tr], reg_c=0.5)
        oof[te] = predict_l2_logreg(X[te], w, mu, sd)
    return oof


# ---------------------------------------------------------------------------
# Feature Matrix Extraction
# ---------------------------------------------------------------------------


FEATURE_NAMES = [
    "static_defect_score",
    "ast_parse_fail",
    "missing_return_path",
    "undefined_name_count",
    "truncation_flag",
    "inv_min_phi4_crit",
    "inv_mean_phi4_crit",
    "vpin_code",
    "delta_dilute_min",
    "mean_nll_crit",
    "frac_multimodal_crit",
    "contract_omission_rate",
    "vpin_xfam_ast",
    "ast_jaccard_dist",
    "ast_boundary_div",
    "guard_asymmetry",
    "peer_p_fail",
    "peer_dk",
    "inv_cross_phi4_min",
]


def row_to_feature_vector(r: dict[str, Any]) -> list[float]:
    st = r["static"]
    gm = r["geometry"]
    sp = r["spec_contract"]
    xf = r["xfam_ast"]
    pp = r["peer_probe"]
    return [
        float(st["static_defect_score"]),
        float(st["ast_parse_fail"]),
        float(st["missing_return_path"]),
        min(3.0, float(st["undefined_name_count"])),
        float(st["truncation_flag"]),
        1.0 - float(gm["min_phi4_crit"]),
        1.0 - float(gm["mean_phi4_crit"]),
        float(gm["vpin_code"]),
        float(gm["delta_dilute_min"]),
        min(5.0, float(gm["mean_nll_crit"])),
        float(gm["frac_multimodal_crit"]),
        float(sp["contract_omission_rate"]),
        float(xf["vpin_xfam_ast"]),
        float(xf["ast_jaccard_dist"]),
        float(xf["ast_boundary_div"]),
        float(xf["guard_asymmetry"]),
        float(pp["mean_p_fail"]),
        float(pp["peer_dk"]),
        1.0 - float(pp["cross_phi4_min"]),
    ]


def evaluate_score_vector(name: str, y: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    auroc = compute_auroc(y, scores)
    ci_lo, ci_hi = bootstrap_bca_auroc_ci(y, scores, n_boot=2000, seed=SEED)
    auprc = compute_auprc(y, scores)
    p_mwu = mann_whitney_p(y, scores)
    ece, brier = compute_ece_brier(y, scores)
    aurc = compute_aurc(y, scores)
    t05 = tricorder_operating_point(y, scores, 0.05)
    t10 = tricorder_operating_point(y, scores, 0.10)
    return {
        "name": name,
        "n": int(len(y)),
        "n_bugs": int(np.sum(y == 1)),
        "auroc": round(auroc, 6),
        "auroc_ci95_bca": [ci_lo, ci_hi],
        "auprc": round(auprc, 6),
        "mann_whitney_p": p_mwu,
        "ece": ece,
        "brier": brier,
        "aurc": aurc,
        "tricorder_fpr05": t05,
        "tricorder_fpr10": t10,
    }


def evaluate_mondrian_split(
    cal_scores: np.ndarray,
    cal_y: np.ndarray,
    test_scores: np.ndarray,
    test_y: np.ndarray,
    label: str,
) -> dict[str, Any]:
    # Fit Venn-ABERS calibrated probabilities on cal -> test
    va_preds = [
        venn_abers_predict_one(cal_scores.tolist(), cal_y.tolist(), float(s)) for s in test_scores
    ]
    p_cal = np.asarray([v["p_cal"] for v in va_preds], dtype=float)
    widths = [v["width"] for v in va_preds]
    raw_ece, raw_brier = compute_ece_brier(test_y, test_scores)
    va_ece, va_brier = compute_ece_brier(test_y, p_cal)

    mg = mondrian_conformal_gate(
        cal_scores.tolist(),
        cal_y.tolist(),
        test_scores.tolist(),
        alpha_pass=0.10,
        alpha_bug=0.10,
    )
    decs = mg["decisions"]
    n = len(decs)
    flag_idx = [i for i, d in enumerate(decs) if d == "FLAG_BUG"]
    pass_idx = [i for i, d in enumerate(decs) if d == "FAST_PASS"]
    abs_idx = [i for i, d in enumerate(decs) if d == "ABSTAIN_TO_EXECUTION"]

    flag_fp = sum(1 for i in flag_idx if test_y[i] == 0)
    flag_tp = sum(1 for i in flag_idx if test_y[i] == 1)
    pass_fn = sum(1 for i in pass_idx if test_y[i] == 1)
    pass_tn = sum(1 for i in pass_idx if test_y[i] == 0)

    efp = flag_fp / len(flag_idx) if flag_idx else 0.0
    flag_prec = flag_tp / len(flag_idx) if flag_idx else 0.0
    escape_rate = pass_fn / len(pass_idx) if pass_idx else 0.0
    savings = (len(flag_idx) + len(pass_idx)) / max(1, n)

    return {
        "split": label,
        "n_cal": int(len(cal_y)),
        "n_test": int(n),
        "test_auroc_raw": round(compute_auroc(test_y, test_scores), 6),
        "test_auroc_venn_abers": round(compute_auroc(test_y, p_cal), 6),
        "raw_ece": raw_ece,
        "venn_abers_ece": va_ece,
        "raw_brier": raw_brier,
        "venn_abers_brier": va_brier,
        "mean_venn_abers_width": round(float(np.mean(widths)), 6),
        "mondrian_alpha": 0.10,
        "thresh_flag_bug": mg["thresh_flag_bug"],
        "thresh_fast_pass": mg["thresh_fast_pass"],
        "counts": {
            "FLAG_BUG": len(flag_idx),
            "FAST_PASS": len(pass_idx),
            "ABSTAIN_TO_EXECUTION": len(abs_idx),
        },
        "selective_execution_savings": round(savings, 6),
        "flag_bug_precision": round(flag_prec, 6),
        "flag_bug_efp": round(efp, 6),
        "fast_pass_escape_rate": round(escape_rate, 6),
        "flag_tp_fp": [flag_tp, flag_fp],
        "fast_pass_tn_fn": [pass_tn, pass_fn],
    }


# ---------------------------------------------------------------------------
# Publication Figures: Halbwachs Monochrome + 4-Panel Scorecard
# ---------------------------------------------------------------------------


def render_halbwachs_figure(report: dict[str, Any]) -> None:
    """Pure Halbwachs monochrome (#111111 on #FFFFFF) verification wrapper & assert-C proof figure."""
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    ink = "#111111"

    def box(x: float, y: float, w: float, h: float, title: str, sub: str = "", dashed: bool = False) -> None:
        ls = "--" if dashed else "-"
        rect = mpatches.Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=1.0, linestyle=ls)
        ax.add_patch(rect)
        if sub:
            ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=8.5, family="serif", color=ink, weight="bold")
            ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.0, family="monospace", color=ink)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5, family="serif", color=ink, weight="bold")

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", dy: float = 1.4) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color=ink, lw=1.0, shrinkA=0, shrinkB=0),
        )
        if lbl:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, lbl, ha="center", va="center", fontsize=7.0, family="monospace", color=ink)

    ax.text(
        50,
        47.5,
        "Entry 049: Zero-Execution Bug Radar Verification Wrapper P' (Theorems 94-96)",
        ha="center",
        va="center",
        fontsize=11.0,
        family="serif",
        color=ink,
        weight="bold",
    )

    # Dashed verification wrapper P'
    wrapper = mpatches.Rectangle((15, 19), 67, 24.5, fill=False, edgecolor=ink, linewidth=1.0, linestyle="--")
    ax.add_patch(wrapper)
    ax.text(16.5, 42.0, "P'  (Zero-Execution Kernel: compile/exec/eval = 0)", ha="left", va="center", fontsize=7.8, family="monospace", color=ink)

    # Input
    ax.text(7, 32, "SPEC? /\nCODE_t?\nLOGPROB_t?", ha="center", va="center", fontsize=7.4, family="monospace", color=ink)
    arrow(12.2, 32, 18, 32)

    # Inside P'
    box(17.5, 31.5, 17.5, 8.0, "P1: AST Slice Mask", "M_crit(t) | Thm 94")
    box(17.5, 21.0, 17.5, 8.0, "P2: Peer AST + Probe", "VPIN_ast | D_K (Thm 15)")
    box(39.5, 26.2, 17.5, 8.5, "B: Geometry & Spec", "A_0.12, Phi_4, Thm 91")
    box(64.0, 26.2, 15.5, 8.5, "C: Mondrian Gate", "alpha=0.10 | Thm 95")

    arrow(35.0, 35.5, 39.5, 32.0)
    arrow(35.0, 25.0, 39.5, 28.8)
    arrow(57.0, 30.5, 64.0, 30.5, "R_radar!", dy=1.7)

    # 3-way output circles / states on right
    for yy, txt in [(37.5, "FLAG_BUG!\n(EFP<=10%)"), (30.5, "ABSTAIN!\n(->Sandbox)"), (23.5, "FAST_PASS!\n(Save Exec)")]:
        circ = mpatches.Circle((90.2, yy), 3.1, fill=False, edgecolor=ink, linewidth=1.0)
        ax.add_patch(circ)
        ax.text(90.2, yy, txt.split("\n")[0], ha="center", va="center", fontsize=6.4, family="monospace", color=ink)
        ax.text(96.7, yy, txt.split("\n")[1], ha="center", va="center", fontsize=6.2, family="monospace", color=ink)
        arrow(79.5, 30.5, 87.1, yy)

    # Side-by-side (a) and (b) Halbwachs proof substitution boxes at bottom
    for bx0, btitle, bmath in [
        (
            2.0,
            "(a) Theorem 94: Boilerplate Dilution vs AST Mask",
            "Unmasked: Delta_unif = [L_crit / (L_crit + L_scaf)] * Delta_true -> 0\n"
            "AST Mask: Delta_crit = Delta_true  (d/dL_scaf = 0; 1 + L_scaf/L_crit gain)",
        ),
        (
            52.0,
            "(b) Theorem 96: Shared-Blind-Spot vs 1-Flip Mutant",
            "F49a Limit: p^(1)=...=p^(K)=q_bug  ==>  D_K = 0  (consensus blind)\n"
            "1-Flip LLR: p_V(m) = r * p_V(f), r>1  ==>  LLR = -log(r) < 0",
        ),
    ]:
        ax.add_patch(mpatches.Rectangle((bx0, 2.0), 46.0, 13.5, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(bx0 + 23.0, 12.6, btitle, ha="center", va="center", fontsize=8.0, family="serif", color=ink, weight="bold")
        ax.text(bx0 + 23.0, 6.4, bmath, ha="center", va="center", fontsize=6.2, family="monospace", color=ink, linespacing=1.55)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_HALBWACHS, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard_figure(
    rows: list[dict[str, Any]],
    y: np.ndarray,
    score_map: dict[str, np.ndarray],
    report: dict[str, Any],
    mutants: list[dict[str, Any]],
) -> None:
    """Clean 4-panel empirical scorecard (Obsidian/monochrome-crisp print-ready palette)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ink = "#111111"
    blue = "#1D4ED8"
    pink = "#DB2777"
    gray = "#6B7280"

    # Panel A: ROC curves + Google Tricorder FPR <= 10% zone
    ax = axes[0, 0]
    ax.axvspan(0.0, 0.10, color="#EFF6FF", alpha=0.85, label="Tricorder FPR<=10% zone")
    styles = [
        ("M_radar_oof_cv", "Bug Radar (OOF CV)", blue, "-", 2.0),
        ("M_radar_zero_fit", "Bug Radar (Zero-Fit)", pink, "-", 1.7),
        ("B4_crit_span_phi4_vpin", "AST Crit-Span Only", "#111111", "--", 1.3),
        ("B1_uniform_mean_nll", "Uniform Mean NLL", gray, ":", 1.4),
        ("B3_static_ast_only", "Static AST Only", "#9CA3AF", "-.", 1.2),
    ]
    for key, label, col, ls, lw in styles:
        fpr, tpr, _ = compute_roc_curve(y, score_map[key])
        auc = compute_auroc(y, score_map[key])
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{label} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], color="#D1D5DB", linestyle="--", linewidth=0.9)
    ax.set_title("A. Zero-Execution ROC & Tricorder Budget (N=300)", fontsize=9.5, weight="bold", color=ink)
    ax.set_xlabel("False Positive Rate (Clean Code Flagged)", fontsize=8.2)
    ax.set_ylabel("True Positive Rate (Bugs Caught)", fontsize=8.2)
    ax.legend(fontsize=7.0, loc="lower right", frameon=True)
    ax.grid(True, alpha=0.25)

    # Panel B: AUROC Comparison (Pooled, Semantic-Only, OOD HE->MBPP, OOD MBPP->HE)
    ax = axes[0, 1]
    regimes = [
        ("Pooled\n(N=300)", report["pooled_models"]["M_radar_zero_fit"]["auroc"], report["pooled_models"]["M_radar_zero_fit"]["auroc_ci95_bca"]),
        ("OOF CV\n(N=300)", report["pooled_models"]["M_radar_oof_cv"]["auroc"], report["pooled_models"]["M_radar_oof_cv"]["auroc_ci95_bca"]),
        ("Semantic-Only\n(Parse OK)", report["semantic_only_models"]["M_radar_zero_fit"]["auroc"], report["semantic_only_models"]["M_radar_zero_fit"]["auroc_ci95_bca"]),
        ("OOD\nHE -> MBPP", report["cross_benchmark_transfer"]["humaneval_to_mbpp"]["auroc"], report["cross_benchmark_transfer"]["humaneval_to_mbpp"]["auroc_ci95_bca"]),
        ("OOD\nMBPP -> HE", report["cross_benchmark_transfer"]["mbpp_to_humaneval"]["auroc"], report["cross_benchmark_transfer"]["mbpp_to_humaneval"]["auroc_ci95_bca"]),
        ("Null Shuffle\n(Control)", report["negative_controls"]["label_shuffle_null"]["mean_auroc"], [report["negative_controls"]["label_shuffle_null"]["p025"], report["negative_controls"]["label_shuffle_null"]["p975"]]),
    ]
    xs = np.arange(len(regimes))
    vals = [r[1] for r in regimes]
    yerr_lo = [max(0.0, r[1] - r[2][0]) for r in regimes]
    yerr_hi = [max(0.0, r[2][1] - r[1]) for r in regimes]
    cols = [pink, blue, blue, "#0F766E", "#0F766E", gray]
    ax.bar(xs, vals, color=cols, alpha=0.88, width=0.58)
    ax.errorbar(xs, vals, yerr=[yerr_lo, yerr_hi], fmt="none", ecolor=ink, capsize=3.5, lw=1.1)
    ax.axhline(0.50, color=ink, linestyle=":", lw=0.9)
    for i, v in enumerate(vals):
        ax.text(i, min(0.98, v + yerr_hi[i] + 0.025), f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, family="monospace")
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=7.3)
    ax.set_ylim(0.35, 1.08)
    ax.set_ylabel("AUROC (with 95% BCa CI)", fontsize=8.2)
    ax.set_title("B. Generalization, Semantic-Only & Null Control", fontsize=9.5, weight="bold", color=ink)
    ax.grid(True, axis="y", alpha=0.25)

    # Panel C: Theorem 94 Boilerplate Dilution Scatter (mean_phi4_all vs min_phi4_crit)
    ax = axes[1, 0]
    pass_mask = y == 0
    bug_mask = y == 1
    x_all = np.asarray([r["geometry"]["mean_phi4_all"] for r in rows], dtype=float)
    y_min = np.asarray([r["geometry"]["min_phi4_crit"] for r in rows], dtype=float)
    ax.scatter(x_all[pass_mask], y_min[pass_mask], s=18, alpha=0.55, color=blue, label=f"PASS (n={int(np.sum(pass_mask))})")
    ax.scatter(x_all[bug_mask], y_min[bug_mask], s=20, alpha=0.65, color=pink, marker="x", label=f"BUG (n={int(np.sum(bug_mask))})")
    ax.plot([0.3, 1.0], [0.3, 1.0], color=ink, linestyle="--", lw=0.9, label="Zero dilution (y=x)")
    ax.set_title("C. Theorem 94 Boilerplate Dilution (Whole vs Crit Trough)", fontsize=9.5, weight="bold", color=ink)
    ax.set_xlabel("Whole-Sequence Mean Phi_4 (Diluted by Syntax)", fontsize=8.2)
    ax.set_ylabel("Backward-Slice Min Phi_4 (Critical AST Span)", fontsize=8.2)
    ax.legend(fontsize=7.3, loc="upper left")
    ax.grid(True, alpha=0.25)

    # Panel D: Causal 1-Op Mutant vs Cosmetic Negative Control
    ax = axes[1, 1]
    if mutants:
        d_mut = [m["delta_p_fail_mutant"] for m in mutants]
        d_cos = [m["delta_p_fail_cosmetic"] for m in mutants]
        b_mut = [m["ast_bdiv_mutant_vs_orig"] for m in mutants]
        b_cos = [m["ast_bdiv_cosmetic_vs_orig"] for m in mutants]
        cats = ["Peer Delta p(FAIL)\n(1-Op Mutant)", "Peer Delta p(FAIL)\n(Cosmetic Ctrl)", "AST Boundary Div\n(1-Op Mutant)", "AST Boundary Div\n(Cosmetic Ctrl)"]
        means = [float(np.mean(d_mut)), float(np.mean(d_cos)), float(np.mean(b_mut)), float(np.mean(b_cos))]
        sems = [
            float(np.std(d_mut, ddof=1) / math.sqrt(len(d_mut))) if len(d_mut) > 1 else 0.0,
            float(np.std(d_cos, ddof=1) / math.sqrt(len(d_cos))) if len(d_cos) > 1 else 0.0,
            float(np.std(b_mut, ddof=1) / math.sqrt(len(b_mut))) if len(b_mut) > 1 else 0.0,
            float(np.std(b_cos, ddof=1) / math.sqrt(len(b_cos))) if len(b_cos) > 1 else 0.0,
        ]
        bx = np.arange(4)
        ax.bar(bx, means, yerr=sems, color=[pink, gray, blue, gray], alpha=0.88, capsize=4, width=0.55)
        ax.axhline(0.0, color=ink, lw=0.9)
        top_y = max(v + s for v, s in zip(means, sems))
        ax.set_ylim(-0.02, top_y + 0.085)
        for i, v in enumerate(means):
            ax.text(i, v + sems[i] + 0.014, f"{v:+.3f}", ha="center", va="bottom", fontsize=7.5, family="monospace")
        ax.set_xticks(bx)
        ax.set_xticklabels(cats, fontsize=7.2)
    ax.set_ylabel("Mean Shift vs. Verified Clean Original", fontsize=8.2)
    ax.set_title(f"D. Causal 1-Op Mutants vs Cosmetic Controls (N={len(mutants)})", fontsize=9.5, weight="bold", color=ink)
    ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle(
        "Entry 049: Tricorder-Grade Zero-Execution Bug Radar (Official HumanEval-50 + MBPP-50, 3 Model Families)",
        fontsize=11.0,
        weight="bold",
        color=ink,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_SCORECARD, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Analysis Driver
# ---------------------------------------------------------------------------


def main() -> int:
    rows = [json.loads(l) for l in TELEMETRY_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    mutants = (
        [json.loads(l) for l in MUTANT_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
        if MUTANT_PATH.is_file()
        else []
    )
    proofs = json.loads(PROOFS_PATH.read_text(encoding="utf-8")) if PROOFS_PATH.is_file() else {}

    n = len(rows)
    y = np.asarray([int(r["ground_truth"]["is_bug"]) for r in rows], dtype=int)
    X = np.asarray([row_to_feature_vector(r) for r in rows], dtype=float)
    benchmarks = np.asarray([r["benchmark"] for r in rows])
    models = np.asarray([r["short_name"] for r in rows])
    parse_ok_mask = np.asarray(
        [r["static"]["ast_parse_fail"] == 0 and r["static"]["entry_point_missing"] == 0 for r in rows],
        dtype=bool,
    )

    # Out-of-fold 5-fold stratified CV score
    oof_scores = stratified_kfold_oof(X, y, k=5, seed=SEED)

    # Baselines + Proposed Radar
    score_map: dict[str, np.ndarray] = {
        "B1_uniform_mean_nll": np.asarray([min(5.0, r["geometry"]["mean_nll_all"]) / 5.0 for r in rows], dtype=float),
        "B2_unmasked_min_phi4": np.asarray([1.0 - r["geometry"]["min_phi4_all"] for r in rows], dtype=float),
        "B3_static_ast_only": np.asarray([r["static"]["static_defect_score"] for r in rows], dtype=float),
        "B4_crit_span_phi4_vpin": np.asarray(
            [
                0.55 * (1.0 - r["geometry"]["min_phi4_crit"])
                + 0.25 * r["geometry"]["vpin_code"]
                + 0.20 * r["geometry"]["delta_dilute_min"]
                for r in rows
            ],
            dtype=float,
        ),
        "B5_xfam_ast_collision": np.asarray(
            [
                0.60 * r["xfam_ast"]["vpin_xfam_ast"] + 0.40 * r["xfam_ast"]["ast_boundary_div"]
                for r in rows
            ],
            dtype=float,
        ),
        "B6_xfam_peer_probe": np.asarray([r["peer_probe"]["mean_p_fail"] for r in rows], dtype=float),
        "M_radar_single_only": np.asarray([r["radar_single_only"] for r in rows], dtype=float),
        "M_radar_zero_fit": np.asarray([r["radar_zero_fit"] for r in rows], dtype=float),
        "M_radar_oof_cv": oof_scores,
    }

    pooled_models = {k: evaluate_score_vector(k, y, v) for k, v in score_map.items()}
    # Holm-Bonferroni correction across all 9 pooled model MWU p-values
    m_keys = list(pooled_models.keys())
    holm_ps = holm_bonferroni([pooled_models[k]["mann_whitney_p"] for k in m_keys])
    for k, hp in zip(m_keys, holm_ps):
        pooled_models[k]["mann_whitney_p_holm"] = hp

    # Hard Semantic-Only Subset (AST parseable + entry point present)
    y_sem = y[parse_ok_mask]
    semantic_models = {
        k: evaluate_score_vector(k, y_sem, v[parse_ok_mask]) for k, v in score_map.items()
    }
    sem_holm = holm_bonferroni([semantic_models[k]["mann_whitney_p"] for k in m_keys])
    for k, hp in zip(m_keys, sem_holm):
        semantic_models[k]["mann_whitney_p_holm"] = hp

    # McNemar exact comparisons at Tricorder FPR<=10% operating point
    def _pred_at_fpr10(yt: np.ndarray, sc: np.ndarray) -> np.ndarray:
        thr = tricorder_operating_point(yt, sc, 0.10)["threshold"]
        return (sc >= thr).astype(int)

    mcnemar_tests = {
        "pooled_radar_oof_vs_uniform_nll": mcnemar_exact_p(
            y, _pred_at_fpr10(y, score_map["M_radar_oof_cv"]), _pred_at_fpr10(y, score_map["B1_uniform_mean_nll"])
        ),
        "pooled_radar_oof_vs_static_ast": mcnemar_exact_p(
            y, _pred_at_fpr10(y, score_map["M_radar_oof_cv"]), _pred_at_fpr10(y, score_map["B3_static_ast_only"])
        ),
        "semantic_radar_zero_fit_vs_static_ast": mcnemar_exact_p(
            y_sem,
            _pred_at_fpr10(y_sem, score_map["M_radar_zero_fit"][parse_ok_mask]),
            _pred_at_fpr10(y_sem, score_map["B3_static_ast_only"][parse_ok_mask]),
        ),
        "semantic_radar_oof_vs_uniform_nll": mcnemar_exact_p(
            y_sem,
            _pred_at_fpr10(y_sem, score_map["M_radar_oof_cv"][parse_ok_mask]),
            _pred_at_fpr10(y_sem, score_map["B1_uniform_mean_nll"][parse_ok_mask]),
        ),
    }

    # Strict Cross-Benchmark Out-of-Distribution Transfer (HumanEval <-> MBPP)
    he_mask = benchmarks == "humaneval"
    mb_mask = benchmarks == "mbpp"
    w_he, mu_he, sd_he = fit_l2_logreg(X[he_mask], y[he_mask], reg_c=0.5)
    pred_mb_from_he = predict_l2_logreg(X[mb_mask], w_he, mu_he, sd_he)
    w_mb, mu_mb, sd_mb = fit_l2_logreg(X[mb_mask], y[mb_mask], reg_c=0.5)
    pred_he_from_mb = predict_l2_logreg(X[he_mask], w_mb, mu_mb, sd_mb)

    cross_bench = {
        "humaneval_to_mbpp": evaluate_score_vector("OOD_HE_to_MBPP", y[mb_mask], pred_mb_from_he),
        "mbpp_to_humaneval": evaluate_score_vector("OOD_MBPP_to_HE", y[he_mask], pred_he_from_mb),
        "zero_fit_humaneval_only": evaluate_score_vector("ZeroFit_HE", y[he_mask], score_map["M_radar_zero_fit"][he_mask]),
        "zero_fit_mbpp_only": evaluate_score_vector("ZeroFit_MBPP", y[mb_mask], score_map["M_radar_zero_fit"][mb_mask]),
    }

    # Leave-One-Family-Out (LOFO) Transfer
    lofo: dict[str, Any] = {}
    for m_name in sorted(set(models.tolist())):
        te = models == m_name
        tr = ~te
        wm, mum, sdm = fit_l2_logreg(X[tr], y[tr], reg_c=0.5)
        pm = predict_l2_logreg(X[te], wm, mum, sdm)
        lofo[m_name] = {
            "n": int(np.sum(te)),
            "pass_rate": round(1.0 - float(np.mean(y[te])), 6),
            "lofo_logreg_auroc": round(compute_auroc(y[te], pm), 6),
            "zero_fit_auroc": round(compute_auroc(y[te], score_map["M_radar_zero_fit"][te]), 6),
            "uniform_nll_auroc": round(compute_auroc(y[te], score_map["B1_uniform_mean_nll"][te]), 6),
        }

    # Mondrian Conformal & Venn-ABERS strictly out-of-sample (Cross-Benchmark Disjoint Splits!)
    mondrian_reports = {
        "cal_humaneval_test_mbpp_zero_fit": evaluate_mondrian_split(
            score_map["M_radar_zero_fit"][he_mask],
            y[he_mask],
            score_map["M_radar_zero_fit"][mb_mask],
            y[mb_mask],
            "Cal=HumanEval -> Test=MBPP (Zero-Fit)",
        ),
        "cal_mbpp_test_humaneval_zero_fit": evaluate_mondrian_split(
            score_map["M_radar_zero_fit"][mb_mask],
            y[mb_mask],
            score_map["M_radar_zero_fit"][he_mask],
            y[he_mask],
            "Cal=MBPP -> Test=HumanEval (Zero-Fit)",
        ),
        "cal_humaneval_test_mbpp_ood_logreg": evaluate_mondrian_split(
            predict_l2_logreg(X[he_mask], w_he, mu_he, sd_he),
            y[he_mask],
            pred_mb_from_he,
            y[mb_mask],
            "Cal=HumanEval -> Test=MBPP (OOD LogReg)",
        ),
    }

    # Negative Control 1: 500-iteration label-shuffled null AUROC
    rng = np.random.default_rng(SEED)
    null_aucs = []
    for _ in range(500):
        y_shuf = rng.permutation(y)
        null_aucs.append(compute_auroc(y_shuf, score_map["M_radar_zero_fit"]))
    null_ctrl = {
        "iterations": 500,
        "mean_auroc": round(float(np.mean(null_aucs)), 6),
        "std_auroc": round(float(np.std(null_aucs)), 6),
        "p025": round(float(np.quantile(null_aucs, 0.025)), 6),
        "p975": round(float(np.quantile(null_aucs, 0.975)), 6),
    }

    # Track M: Causal 1-Op Mutant vs Cosmetic Negative Control Statistics
    mutant_summary: dict[str, Any] = {"n_triples": len(mutants)}
    if mutants:
        d_mut = np.asarray([m["delta_p_fail_mutant"] for m in mutants], dtype=float)
        d_cos = np.asarray([m["delta_p_fail_cosmetic"] for m in mutants], dtype=float)
        llr_mut = np.asarray([m["llr_mutant_vs_orig"] for m in mutants], dtype=float)
        llr_cos = np.asarray([m["llr_cosmetic_vs_orig"] for m in mutants], dtype=float)
        b_mut = np.asarray([m["ast_bdiv_mutant_vs_orig"] for m in mutants], dtype=float)
        b_cos = np.asarray([m["ast_bdiv_cosmetic_vs_orig"] for m in mutants], dtype=float)
        v_mut = np.asarray([m["ast_vpin_mutant_vs_orig"] for m in mutants], dtype=float)
        v_cos = np.asarray([m["ast_vpin_cosmetic_vs_orig"] for m in mutants], dtype=float)

        diff_peer = d_mut - d_cos
        nz_peer = diff_peer[np.abs(diff_peer) > 1e-9]
        p_wilcoxon_peer = float(stats.wilcoxon(nz_peer, alternative="greater").pvalue) if len(nz_peer) >= 5 else 1.0
        n_mut_gt_cos = int(np.sum(d_mut > d_cos))
        n_mut_ne_cos = int(np.sum(np.abs(diff_peer) > 1e-9))
        p_sign_peer = (
            float(stats.binomtest(n_mut_gt_cos, n_mut_ne_cos, 0.5, alternative="greater").pvalue)
            if n_mut_ne_cos > 0
            else 1.0
        )
        nz_ast = b_mut[b_mut > 1e-9]
        p_wilcoxon_ast = float(stats.wilcoxon(b_mut - b_cos, alternative="greater").pvalue) if len(nz_ast) >= 5 else 1.0

        mutant_summary.update(
            {
                "mean_delta_p_fail_mutant": round(float(np.mean(d_mut)), 6),
                "mean_delta_p_fail_cosmetic": round(float(np.mean(d_cos)), 6),
                "mean_llr_mutant_vs_orig": round(float(np.mean(llr_mut)), 6),
                "mean_llr_cosmetic_vs_orig": round(float(np.mean(llr_cos)), 6),
                "mean_ast_bdiv_mutant": round(float(np.mean(b_mut)), 6),
                "mean_ast_bdiv_cosmetic": round(float(np.mean(b_cos)), 6),
                "mean_ast_vpin_mutant": round(float(np.mean(v_mut)), 6),
                "mean_ast_vpin_cosmetic": round(float(np.mean(v_cos)), 6),
                "cosmetic_ast_exact_zero_rate": round(float(np.mean((b_cos == 0.0) & (v_cos == 0.0))), 6),
                "mutant_peer_gt_cosmetic_count": [n_mut_gt_cos, n_mut_ne_cos],
                "wilcoxon_peer_p": p_wilcoxon_peer,
                "sign_test_peer_p": p_sign_peer,
                "wilcoxon_ast_bdiv_p": p_wilcoxon_ast,
            }
        )

    # Exact Numerical Verification of Theorem 94 Boilerplate Dilution & Theorem 91 / Fubini Precision
    max_quad_err = max(float(r["geometry"]["max_sorted_knot_err"]) for r in rows)
    max_dk_err = max(float(r["peer_probe"]["peer_dk_identity_err"]) for r in rows)
    mean_crit_frac = float(np.mean([r["geometry"]["crit_token_fraction"] for r in rows]))
    mean_dilute_bugs = float(np.mean([r["geometry"]["delta_dilute_min"] for r in rows if r["ground_truth"]["is_bug"] == 1]))
    mean_dilute_pass = float(np.mean([r["geometry"]["delta_dilute_min"] for r in rows if r["ground_truth"]["is_bug"] == 0]))
    mean_phi4_gap = float(np.mean([r["geometry"]["mean_phi4_gap_crit"] for r in rows]))
    error_taxonomy = dict(Counter(r["ground_truth"]["error_type"] for r in rows))

    # Extract Concrete Honest Counterexamples F49a, F49b, F49c
    # F49a: All 3 families parse cleanly, low AST collision (<0.45), high mean_phi4_crit (>=0.80), yet ALL FAIL
    by_item: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_item.setdefault(r["item_id"], []).append(r)

    f49a_list = []
    for iid, grp in by_item.items():
        if len(grp) == 3 and all(g["ground_truth"]["is_bug"] == 1 and g["static"]["ast_parse_fail"] == 0 for g in grp):
            avg_col = float(np.mean([g["xfam_ast"]["vpin_xfam_ast"] for g in grp]))
            avg_phi4 = float(np.mean([g["geometry"]["mean_phi4_crit"] for g in grp]))
            f49a_list.append(
                {
                    "item_id": iid,
                    "source_task_id": grp[0]["source_task_id"],
                    "entry_point": grp[0]["entry_point"],
                    "mean_xfam_vpin_ast": round(avg_col, 4),
                    "mean_phi4_crit": round(avg_phi4, 4),
                    "error_types": [g["ground_truth"]["error_type"] for g in grp],
                }
            )
    f49a_list.sort(key=lambda x: (x["mean_xfam_vpin_ast"], -x["mean_phi4_crit"]))

    # F49b: Benign algorithmic diversity false alarm (PASSES all tests, parse OK, high AST divergence)
    f49b_list = [
        {
            "item_id": r["item_id"],
            "source_task_id": r["source_task_id"],
            "model": r["short_name"],
            "entry_point": r["entry_point"],
            "vpin_xfam_ast": r["xfam_ast"]["vpin_xfam_ast"],
            "ast_jaccard_dist": r["xfam_ast"]["ast_jaccard_dist"],
            "radar_zero_fit": r["radar_zero_fit"],
        }
        for r in rows
        if r["ground_truth"]["passed"] and r["static"]["ast_parse_fail"] == 0 and r["xfam_ast"]["vpin_xfam_ast"] >= 0.55
    ]
    f49b_list.sort(key=lambda x: -x["vpin_xfam_ast"])

    # F49c: Boilerplate-masked overconfident bug (mean_phi4_all >= 0.85, large delta_dilute_min, FAILS unit tests)
    f49c_list = [
        {
            "item_id": r["item_id"],
            "source_task_id": r["source_task_id"],
            "model": r["short_name"],
            "entry_point": r["entry_point"],
            "mean_phi4_all": r["geometry"]["mean_phi4_all"],
            "min_phi4_crit": r["geometry"]["min_phi4_crit"],
            "delta_dilute_min": r["geometry"]["delta_dilute_min"],
            "error_type": r["ground_truth"]["error_type"],
            "top_suspicious_span": (r["geometry"]["top3_suspicious_spans"] or [None])[0],
        }
        for r in rows
        if r["ground_truth"]["is_bug"] == 1
        and r["static"]["ast_parse_fail"] == 0
        and r["geometry"]["mean_phi4_all"] >= 0.85
        and r["geometry"]["delta_dilute_min"] >= 0.25
    ]
    f49c_list.sort(key=lambda x: -x["delta_dilute_min"])

    # Pre-registered Hypothesis Verdicts
    h49_1 = (
        pooled_models["M_radar_oof_cv"]["auroc"] > 0.75
        and cross_bench["humaneval_to_mbpp"]["auroc"] > 0.70
        and cross_bench["mbpp_to_humaneval"]["auroc"] > 0.70
    )
    h49_2 = (
        semantic_models["M_radar_oof_cv"]["auroc"] > semantic_models["B3_static_ast_only"]["auroc"]
        and semantic_models["M_radar_oof_cv"]["auroc"] > semantic_models["B1_uniform_mean_nll"]["auroc"]
        and semantic_models["M_radar_oof_cv"]["mann_whitney_p"] < 0.05
    )
    h49_3 = (
        pooled_models["M_radar_oof_cv"]["tricorder_fpr10"]["recall"] > 0.15
        and mondrian_reports["cal_humaneval_test_mbpp_zero_fit"]["selective_execution_savings"] > 0.0
    )
    h49_4 = (
        bool(mutants)
        and mutant_summary.get("cosmetic_ast_exact_zero_rate", 0.0) >= 0.95
        and abs(null_ctrl["mean_auroc"] - 0.50) < 0.03
    )

    report: dict[str, Any] = {
        "contract": CONTRACT_ID,
        "entry": "Entry 049",
        "title": "Tricorder-Grade Zero-Execution Bug Radar on Official HumanEval & MBPP",
        "seed": SEED,
        "tau": TAU_DEFAULT,
        "phi_commit_012": round(PHI_COMMIT_012, 6),
        "dataset_summary": {
            "total_generations": n,
            "humaneval_generations": int(np.sum(he_mask)),
            "mbpp_generations": int(np.sum(mb_mask)),
            "total_passes": int(np.sum(y == 0)),
            "total_bugs": int(np.sum(y == 1)),
            "overall_bug_rate": round(float(np.mean(y)), 6),
            "semantic_only_subset_n": int(np.sum(parse_ok_mask)),
            "semantic_only_bugs": int(np.sum(y_sem == 1)),
            "error_taxonomy": error_taxonomy,
        },
        "sympy_proof_summary": {
            "theorems": ["Theorem 94", "Theorem 95", "Theorem 96"],
            "cumulative_theorems": proofs.get("cumulative_sympy_theorems", 96),
            "all_verified": proofs.get("all_verified", False),
            "proof_receipt_sha384": proofs.get("receipt_sha384"),
        },
        "exact_numerical_invariants": {
            "max_sorted_knot_quadrature_err": max_quad_err,
            "max_theorem15_dk_identity_err": max_dk_err,
            "mean_critical_ast_token_fraction": round(mean_crit_frac, 6),
            "mean_boilerplate_dilution_bugs": round(mean_dilute_bugs, 6),
            "mean_boilerplate_dilution_pass": round(mean_dilute_pass, 6),
            "mean_theorem91_phi4_truncation_gap": round(mean_phi4_gap, 6),
        },
        "pooled_models": pooled_models,
        "semantic_only_models": semantic_models,
        "mcnemar_exact_tests": mcnemar_tests,
        "cross_benchmark_transfer": cross_bench,
        "leave_one_family_out": lofo,
        "mondrian_and_venn_abers": mondrian_reports,
        "negative_controls": {
            "label_shuffle_null": null_ctrl,
            "mutant_vs_cosmetic_counterfactuals": mutant_summary,
        },
        "counterexamples": {
            "F49a_shared_cross_family_misconception": {
                "count": len(f49a_list),
                "witnesses": f49a_list[:5],
            },
            "F49b_benign_algorithmic_diversity_false_alarm": {
                "count": len(f49b_list),
                "witnesses": f49b_list[:5],
            },
            "F49c_boilerplate_masked_overconfident_bug": {
                "count": len(f49c_list),
                "witnesses": f49c_list[:5],
            },
        },
        "hypothesis_verdicts": {
            "H49_1_pooled_and_ood_auroc": bool(h49_1),
            "H49_2_semantic_only_beyond_syntax_and_nll": bool(h49_2),
            "H49_3_tricorder_efp_and_mondrian_savings": bool(h49_3),
            "H49_4_mutant_causal_and_cosmetic_null_controls": bool(h49_4),
            "H49_5_counterexamples_F49a_b_c_logged": bool(f49a_list or f49b_list or f49c_list),
        },
        "constitutional": CONSTITUTIONAL_INVARIANTS,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    render_halbwachs_figure(report)
    render_scorecard_figure(rows, y, score_map, report, mutants)

    print(
        json.dumps(
            {
                "status": "ANALYZED_AND_RENDERED",
                "report_path": str(REPORT_PATH),
                "receipt_sha384": report["receipt_sha384"],
                "dataset": report["dataset_summary"],
                "pooled_auroc": {k: v["auroc"] for k, v in pooled_models.items()},
                "semantic_only_auroc": {k: v["auroc"] for k, v in semantic_models.items()},
                "ood_transfer": {
                    "HE->MBPP": cross_bench["humaneval_to_mbpp"]["auroc"],
                    "MBPP->HE": cross_bench["mbpp_to_humaneval"]["auroc"],
                },
                "hypotheses": report["hypothesis_verdicts"],
                "figures": [str(FIG_HALBWACHS), str(FIG_SCORECARD)],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
