"""Scientific Evaluation, Held-Out Calibration (Venn-Abers & Platt/Temp), and Statistical Significance.

Pure Python 3 standard-library implementation with zero required third-party dependencies.
Implements:
  - Strictly proper scoring rules: Brier Score, Negative Log-Likelihood (NLL)
  - Calibration diagnostics: ECE, MCE, and full reliability diagram bin tables
  - Selective prediction ranking: AURC, Oracle AURC, and Excess AURC (E-AURC)
  - Exact Pool-Adjacent-Violators Algorithm (PAVA) isotonic regression
  - Vovk & Petej Inductive Venn-Abers Predictor (IVAP): calibrated [p0, p1], p_VA, epistemic width
  - Held-out Platt / Temperature logistic calibration over gauge-quotiented log-odds
  - Leak-free K-fold out-of-fold blind calibration evaluator
  - Exact two-sided binomial McNemar's paired test and continuity-corrected chi-squared
  - Deterministic percentile bootstrap 95% confidence intervals and paired difference tests

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import math
import random
from typing import Any, Callable, Sequence

from .engine import _validate_finite


def _clamp_prob(p: float, eps: float = 1e-12) -> float:
    return min(1.0 - eps, max(eps, _validate_finite(p, "prob")))


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Strictly proper quadratic Brier score (1/n) sum (p_i - y_i)^2."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        raise ValueError("probs and labels must be non-empty and equal length")
    return math.fsum((_validate_finite(p, "p") - float(y)) ** 2 for p, y in zip(probs, labels)) / n


def negative_log_likelihood(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-12) -> float:
    """Strictly proper binary Negative Log-Likelihood (cross-entropy loss)."""
    n = len(probs)
    if n == 0 or len(labels) != n:
        raise ValueError("probs and labels must be non-empty and equal length")
    total = 0.0
    for p, y in zip(probs, labels):
        pc = _clamp_prob(p, eps=eps)
        total += -(math.log(pc) if y else math.log(1.0 - pc))
    return total / n


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, MCE, and per-bin reliability diagram table."""
    n = len(probs)
    if n == 0 or len(labels) != n or n_bins < 1:
        raise ValueError("Require non-empty equal-length probs/labels and n_bins >= 1")
    ps = [_validate_finite(p, "p") for p in probs]
    ys = [int(y) for y in labels]
    ece = 0.0
    mce = 0.0
    bins_out: list[dict[str, Any]] = []
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [
            i for i, p in enumerate(ps)
            if (p >= lo and (p <= hi if b == n_bins - 1 else p < hi))
        ]
        if not idxs:
            bins_out.append({
                "bin_lo": round(lo, 4),
                "bin_hi": round(hi, 4),
                "count": 0,
                "mean_conf": None,
                "empirical_acc": None,
                "abs_gap": None,
            })
            continue
        mc = math.fsum(ps[i] for i in idxs) / len(idxs)
        ea = math.fsum(ys[i] for i in idxs) / len(idxs)
        gap = abs(ea - mc)
        ece += (len(idxs) / n) * gap
        if gap > mce:
            mce = gap
        bins_out.append({
            "bin_lo": round(lo, 4),
            "bin_hi": round(hi, 4),
            "count": len(idxs),
            "mean_conf": round(mc, 6),
            "empirical_acc": round(ea, 6),
            "abs_gap": round(gap, 6),
        })
    return {
        "ece": round(ece, 6),
        "mce": round(mce, 6),
        "n_bins": n_bins,
        "reliability_bins": bins_out,
    }


def aurc_and_excess_aurc(confidences: Sequence[float], errors: Sequence[int]) -> dict[str, float]:
    """Compute AURC, Oracle AURC, and Excess AURC (E-AURC = AURC - Oracle AURC).

    Separates base model capability (oracle_aurc) from uncertainty ranking quality (e_aurc).
    """
    n = len(confidences)
    if n == 0 or len(errors) != n:
        raise ValueError("confidences and errors must be non-empty and equal length")
    paired = sorted(
        zip((_validate_finite(c, "conf") for c in confidences), (int(e) for e in errors)),
        key=lambda t: (-t[0], t[1]),
    )
    cum_err = 0
    risks = []
    for idx, (_, err) in enumerate(paired, 1):
        cum_err += err
        risks.append(cum_err / idx)
    aurc = math.fsum(risks) / n

    # Exact oracle ordering puts all 0-error items first, all 1-error items last
    n_err = sum(int(e) for e in errors)
    n_ok = n - n_err
    oracle_risks = [0.0] * n_ok + [(k - n_ok) / k for k in range(n_ok + 1, n + 1)]
    oracle_aurc = math.fsum(oracle_risks) / n
    e_aurc = max(0.0, aurc - oracle_aurc)
    return {
        "aurc": round(aurc, 6),
        "oracle_aurc": round(oracle_aurc, 6),
        "e_aurc": round(e_aurc, 6),
        "overall_error_rate": round(n_err / n, 6),
    }


def isotonic_pava_fit(scores: Sequence[float], labels: Sequence[float]) -> list[tuple[float, float, float]]:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) for non-decreasing isotonic regression.

    Returns a sorted list of blocks: (x_min, x_max, y_hat).
    """
    n = len(scores)
    if n == 0 or len(labels) != n:
        raise ValueError("scores and labels must be non-empty and equal length")
    pts = sorted(zip((_validate_finite(s, "s") for s in scores), (_validate_finite(y, "y") for y in labels)), key=lambda t: t[0])

    # Group identical x values first so ties receive identical isotonic level
    grouped: list[list[float]] = []  # [x_min, x_max, sum_y, weight]
    for x, y in pts:
        if grouped and grouped[-1][1] == x:
            grouped[-1][2] += y
            grouped[-1][3] += 1.0
        else:
            grouped.append([x, x, y, 1.0])

    # Pool adjacent violators until block means are monotonically non-decreasing
    blocks: list[list[float]] = []
    for blk in grouped:
        blocks.append(blk)
        while len(blocks) >= 2:
            prev = blocks[-2]
            curr = blocks[-1]
            if (prev[2] / prev[3]) > (curr[2] / curr[3]):
                prev[1] = curr[1]
                prev[2] += curr[2]
                prev[3] += curr[3]
                blocks.pop()
            else:
                break

    return [(b[0], b[1], b[2] / b[3]) for b in blocks]


def _pava_eval(blocks: Sequence[tuple[float, float, float]], x: float) -> float:
    """Evaluate fitted PAVA step function at score x (linear interpolation between blocks)."""
    if x <= blocks[0][1]:
        return blocks[0][2]
    if x >= blocks[-1][0]:
        return blocks[-1][2]
    for i in range(len(blocks)):
        lo, hi, val = blocks[i]
        if lo <= x <= hi:
            return val
        if i + 1 < len(blocks) and hi < x < blocks[i + 1][0]:
            # Midpoint/linear interpolation between adjacent blocks
            x0, x1 = hi, blocks[i + 1][0]
            y0, y1 = val, blocks[i + 1][2]
            return y0 + (y1 - y0) * ((x - x0) / (x1 - x0))
    return blocks[-1][2]


def venn_abers_predict(
    cal_scores: Sequence[float],
    cal_labels: Sequence[int],
    test_score: float,
) -> dict[str, float]:
    """Vovk & Petej Inductive Venn-Abers Predictor (IVAP) with finite-sample calibration guarantee.

    Fits two exact PAVA isotonic curves appending (test_score, 0) -> p0 and (test_score, 1) -> p1.
    Returns [p0, p1], minimax point probability p_va = p1 / (1 - p0 + p1), and width p1 - p0.
    """
    s_test = _validate_finite(test_score, "test_score")
    cs = [_validate_finite(s, "s") for s in cal_scores]
    cy = [float(int(y)) for y in cal_labels]
    if len(cs) == 0 or len(cs) != len(cy):
        raise ValueError("cal_scores and cal_labels must be non-empty and equal length")

    b0 = isotonic_pava_fit(cs + [s_test], cy + [0.0])
    b1 = isotonic_pava_fit(cs + [s_test], cy + [1.0])
    p0 = _pava_eval(b0, s_test)
    p1 = _pava_eval(b1, s_test)
    if p0 > p1:
        p0, p1 = p1, p0
    denom = 1.0 - p0 + p1
    p_va = (p1 / denom) if denom > 0.0 else 0.5
    return {
        "p0": round(p0, 6),
        "p1": round(p1, 6),
        "p_va": round(p_va, 6),
        "epistemic_width": round(max(0.0, p1 - p0), 6),
    }


def _logit(p: float, eps: float = 1e-6) -> float:
    pc = _clamp_prob(p, eps=eps)
    return math.log(pc / (1.0 - pc))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def platt_temperature_fit(
    cal_probs: Sequence[float],
    cal_labels: Sequence[int],
    *,
    l2_reg: float = 1e-3,
    max_iter: int = 80,
) -> dict[str, float]:
    """Fit held-out Platt / Temperature logistic calibration sigma(a * logit(p) + b) via Newton-Raphson."""
    n = len(cal_probs)
    if n < 2 or len(cal_labels) != n:
        raise ValueError("Require >= 2 equal-length calibration probs and labels")
    xs = [_logit(p) for p in cal_probs]
    ys = [float(int(y)) for y in cal_labels]

    a, b = 1.0, 0.0
    for _ in range(max_iter):
        g_a = l2_reg * (a - 1.0)
        g_b = l2_reg * b
        h_aa = l2_reg
        h_ab = 0.0
        h_bb = l2_reg
        for x, y in zip(xs, ys):
            q = _sigmoid(a * x + b)
            diff = q - y
            w = max(1e-9, q * (1.0 - q))
            g_a += diff * x / n
            g_b += diff / n
            h_aa += w * x * x / n
            h_ab += w * x / n
            h_bb += w / n
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-15:
            break
        da = -(h_bb * g_a - h_ab * g_b) / det
        db = -(-h_ab * g_a + h_aa * g_b) / det
        # Backtracking line search on regularized NLL
        cur_loss = (
            math.fsum(
                -(math.log(_clamp_prob(_sigmoid(a * x + b))) if y else math.log(_clamp_prob(1.0 - _sigmoid(a * x + b))))
                for x, y in zip(xs, ys)
            )
            / n
            + 0.5 * l2_reg * ((a - 1.0) ** 2 + b * b)
        )
        step = 1.0
        while step > 1e-6:
            na, nb = a + step * da, b + step * db
            new_loss = (
                math.fsum(
                    -(math.log(_clamp_prob(_sigmoid(na * x + nb))) if y else math.log(_clamp_prob(1.0 - _sigmoid(na * x + nb))))
                    for x, y in zip(xs, ys)
                )
                / n
                + 0.5 * l2_reg * ((na - 1.0) ** 2 + nb * nb)
            )
            if new_loss <= cur_loss + 1e-12:
                a, b = na, nb
                break
            step *= 0.5
        if max(abs(step * da), abs(step * db)) < 1e-9:
            break

    inv_temp = max(1e-6, a)
    return {
        "slope_a": round(a, 6),
        "intercept_b": round(b, 6),
        "effective_temperature": round(1.0 / inv_temp, 6) if a > 0 else float("inf"),
    }


def platt_temperature_apply(probs: Sequence[float], slope_a: float, intercept_b: float) -> list[float]:
    """Apply fitted Platt / Temperature scaling sigma(a * logit(p) + b) to blind test probabilities."""
    return [_sigmoid(slope_a * _logit(p) + intercept_b) for p in probs]


def kfold_out_of_fold_calibrate(
    raw_probs: Sequence[float],
    labels: Sequence[int],
    *,
    method: str = "venn_abers",
    n_folds: int = 5,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Strict leak-free K-fold out-of-fold blind probability calibration.

    Every prediction p_cal[i] is generated strictly from a calibrator trained on the
    other K - 1 folds without ever accessing label[i].
    """
    n = len(raw_probs)
    if n < n_folds or len(labels) != n or n_folds < 2:
        raise ValueError("Require len(raw_probs) == len(labels) >= n_folds >= 2")
    idxs = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idxs)
    folds = [idxs[f::n_folds] for f in range(n_folds)]

    cal_out = [0.0] * n
    widths: list[float] = []
    for f in range(n_folds):
        test_set = set(folds[f])
        train_idx = [i for i in range(n) if i not in test_set]
        tr_p = [raw_probs[i] for i in train_idx]
        tr_y = [labels[i] for i in train_idx]

        if method == "venn_abers":
            for ti in folds[f]:
                va = venn_abers_predict(tr_p, tr_y, raw_probs[ti])
                cal_out[ti] = va["p_va"]
                widths.append(va["epistemic_width"])
        elif method == "platt":
            fit = platt_temperature_fit(tr_p, tr_y)
            preds = platt_temperature_apply([raw_probs[ti] for ti in folds[f]], fit["slope_a"], fit["intercept_b"])
            for ti, pv in zip(folds[f], preds):
                cal_out[ti] = pv
        else:
            raise ValueError(f"Unsupported calibration method: {method!r}")

    raw_ece = expected_calibration_error(raw_probs, labels)
    cal_ece = expected_calibration_error(cal_out, labels)
    return {
        "method": method,
        "n_folds": n_folds,
        "leak_free_out_of_fold": True,
        "raw_ece": raw_ece["ece"],
        "calibrated_ece": cal_ece["ece"],
        "ece_reduction_pct": round(100.0 * (raw_ece["ece"] - cal_ece["ece"]) / max(raw_ece["ece"], 1e-12), 2),
        "raw_brier": round(brier_score(raw_probs, labels), 6),
        "calibrated_brier": round(brier_score(cal_out, labels), 6),
        "raw_nll": round(negative_log_likelihood(raw_probs, labels), 6),
        "calibrated_nll": round(negative_log_likelihood(cal_out, labels), 6),
        "mean_va_epistemic_width": round(math.fsum(widths) / len(widths), 6) if widths else None,
        "calibrated_probs": [round(x, 6) for x in cal_out],
        "reliability_bins": cal_ece["reliability_bins"],
    }


def mcnemar_exact_test(correct_a: Sequence[int], correct_b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar's paired test + continuity-corrected chi-squared."""
    n = len(correct_a)
    if n == 0 or len(correct_b) != n:
        raise ValueError("correct_a and correct_b must be non-empty and equal length")
    n11 = n10 = n01 = n00 = 0
    for a, b in zip(correct_a, correct_b):
        ia, ib = int(bool(a)), int(bool(b))
        if ia == 1 and ib == 1:
            n11 += 1
        elif ia == 1 and ib == 0:
            n10 += 1
        elif ia == 0 and ib == 1:
            n01 += 1
        else:
            n00 += 1
    m = n10 + n01
    if m == 0:
        p_exact = 1.0
        chi2 = 0.0
    else:
        k = min(n10, n01)
        # Exact two-sided binomial sum 2 * sum_{j=0}^k C(m, j) * 0.5^m
        tail = math.fsum(math.comb(m, j) for j in range(k + 1)) * (0.5**m)
        p_exact = min(1.0, 2.0 * tail)
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / m if abs(n10 - n01) >= 1 else 0.0
    return {
        "n_total": n,
        "n11_both_right": n11,
        "n00_both_wrong": n00,
        "n10_only_a_right": n10,
        "n01_only_b_right": n01,
        "discordant_pairs": m,
        "p_value_exact_two_sided": round(p_exact, 8),
        "chi2_continuity_corrected": round(chi2, 6),
        "significant_at_005": bool(p_exact < 0.05),
        "b_better_than_a": bool(n01 > n10),
    }


def bootstrap_ci(
    items: Sequence[Any],
    metric_fn: Callable[[list[Any]], float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261222,
) -> dict[str, float]:
    """Deterministic percentile bootstrap confidence interval for any scalar statistic."""
    n = len(items)
    if n < 2 or n_boot < 50 or not (0.0 < alpha < 1.0):
        raise ValueError("Require len(items) >= 2, n_boot >= 50, and 0 < alpha < 1")
    point = float(metric_fn(list(items)))
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [items[rng.randrange(n)] for _ in range(n)]
        boots.append(float(metric_fn(sample)))
    boots.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    se = math.sqrt(math.fsum((x - point) ** 2 for x in boots) / max(1, n_boot - 1))
    return {
        "point": round(point, 6),
        "ci_low": round(boots[lo_idx], 6),
        "ci_high": round(boots[hi_idx], 6),
        "std_err": round(se, 6),
        "alpha": alpha,
        "n_boot": n_boot,
    }


def paired_bootstrap_diff_test(
    paired_items: Sequence[tuple[Any, Any]],
    metric_fn: Callable[[list[Any]], float],
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Paired bootstrap CI and two-sided p-value on delta = metric(B) - metric(A)."""
    n = len(paired_items)
    if n < 2 or n_boot < 50:
        raise ValueError("Require len(paired_items) >= 2 and n_boot >= 50")
    a_all = [p[0] for p in paired_items]
    b_all = [p[1] for p in paired_items]
    delta_obs = float(metric_fn(b_all)) - float(metric_fn(a_all))
    rng = random.Random(seed)
    deltas = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        da = [a_all[i] for i in idxs]
        db = [b_all[i] for i in idxs]
        d = float(metric_fn(db)) - float(metric_fn(da))
        deltas.append(d)
        if d >= 0.0:
            ge_zero += 1
        if d <= 0.0:
            le_zero += 1
    deltas.sort()
    lo_idx = max(0, int(math.floor((alpha / 2.0) * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1)
    # Two-sided bootstrap p-value from zero-crossing mass
    p_two = min(1.0, 2.0 * min(ge_zero, le_zero) / n_boot)
    return {
        "delta_b_minus_a": round(delta_obs, 6),
        "ci_low": round(deltas[lo_idx], 6),
        "ci_high": round(deltas[hi_idx], 6),
        "p_value_two_sided": round(p_two, 6),
        "significant_at_005": bool(deltas[lo_idx] > 0.0 or deltas[hi_idx] < 0.0),
        "n_boot": n_boot,
    }
