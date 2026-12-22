"""Suite 10: Scientific Evaluation, Venn-Abers & Platt Calibration, E-AURC, McNemar & Bootstrap CIs."""
from __future__ import annotations

import math
import random
import unittest

from zoe_mode import (
    aurc_and_excess_aurc,
    bootstrap_ci,
    brier_score,
    expected_calibration_error,
    isotonic_pava_fit,
    kfold_out_of_fold_calibrate,
    mcnemar_exact_test,
    negative_log_likelihood,
    paired_bootstrap_diff_test,
    platt_temperature_apply,
    platt_temperature_fit,
    venn_abers_predict,
)


class Test10EvaluationCalibrationSignificance(unittest.TestCase):
    def test_isotonic_pava_monotonicity_and_weighted_pooling(self) -> None:
        scores = [0.1, 0.2, 0.3, 0.4, 0.5]
        labels = [0.0, 1.0, 0.0, 1.0, 1.0]
        blocks = isotonic_pava_fit(scores, labels)
        vals = [b[2] for b in blocks]
        for a, b in zip(vals, vals[1:]):
            self.assertLessEqual(a, b + 1e-12)
        # Middle violation (1.0, 0.0) must pool to 0.5
        self.assertIn(0.5, [round(v, 6) for v in vals])

    def test_venn_abers_bounds_and_calibration_improvement_on_overconfident_model(self) -> None:
        rng = random.Random(20261222)
        raw_probs = []
        labels = []
        # Simulate severely overconfident small LLM: says 0.90 when true prob is ~0.68
        for _ in range(300):
            true_p = rng.uniform(0.25, 0.85)
            # Overconfident logit scaling (T = 0.35 sharpens logits 2.85x)
            logit_t = math.log(true_p / (1.0 - true_p))
            over_p = 1.0 / (1.0 + math.exp(-2.85 * logit_t))
            y = 1 if rng.random() < true_p else 0
            raw_probs.append(over_p)
            labels.append(y)

        # Single-point Venn-Abers interval check
        va = venn_abers_predict(raw_probs[:150], labels[:150], raw_probs[150])
        self.assertLessEqual(va["p0"], va["p_va"] + 1e-12)
        self.assertLessEqual(va["p_va"], va["p1"] + 1e-12)
        self.assertGreaterEqual(va["epistemic_width"], 0.0)

        # Leak-free 5-fold out-of-fold Venn-Abers calibration must slash ECE & Brier!
        oof_va = kfold_out_of_fold_calibrate(raw_probs, labels, method="venn_abers", n_folds=5)
        self.assertTrue(oof_va["leak_free_out_of_fold"])
        self.assertGreater(oof_va["raw_ece"], 0.12)
        self.assertLess(oof_va["calibrated_ece"], 0.07)
        self.assertLess(oof_va["calibrated_brier"], oof_va["raw_brier"])

    def test_platt_temperature_scaling_reduces_heldout_ece_and_nll(self) -> None:
        rng = random.Random(77)
        cal_p, cal_y, tst_p, tst_y = [], [], [], []
        for i in range(400):
            tp = rng.uniform(0.15, 0.90)
            lt = math.log(tp / (1.0 - tp))
            op = 1.0 / (1.0 + math.exp(-3.0 * lt - 0.4))
            y = 1 if rng.random() < tp else 0
            if i < 200:
                cal_p.append(op)
                cal_y.append(y)
            else:
                tst_p.append(op)
                tst_y.append(y)
        fit = platt_temperature_fit(cal_p, cal_y)
        self.assertGreater(fit["effective_temperature"], 1.5)  # detects overconfidence T > 1
        cal_test = platt_temperature_apply(tst_p, fit["slope_a"], fit["intercept_b"])
        self.assertLess(negative_log_likelihood(cal_test, tst_y), negative_log_likelihood(tst_p, tst_y))
        self.assertLess(expected_calibration_error(cal_test, tst_y)["ece"], expected_calibration_error(tst_p, tst_y)["ece"])

    def test_aurc_and_excess_aurc_oracle_zero_vs_inverted(self) -> None:
        # Perfect ranking: all correct items have higher confidence than all errors -> E-AURC == 0.0
        perf = aurc_and_excess_aurc([0.95, 0.90, 0.85, 0.20, 0.10], [0, 0, 0, 1, 1])
        self.assertEqual(perf["e_aurc"], 0.0)
        self.assertEqual(perf["aurc"], perf["oracle_aurc"])

        # Inverted ranking: errors have highest confidence -> E-AURC > 0
        inv = aurc_and_excess_aurc([0.95, 0.90, 0.20, 0.15, 0.10], [1, 1, 0, 0, 0])
        self.assertGreater(inv["e_aurc"], 0.30)

    def test_mcnemar_exact_two_sided_binomial_p_value(self) -> None:
        # 10 discordant pairs all favoring B (n01=10, n10=0) -> exact two-sided p = 2 * (0.5^10) = 1/512
        a = [1] * 20 + [0] * 10
        b = [1] * 20 + [1] * 10
        res = mcnemar_exact_test(a, b)
        self.assertEqual(res["n01_only_b_right"], 10)
        self.assertEqual(res["n10_only_a_right"], 0)
        self.assertAlmostEqual(res["p_value_exact_two_sided"], 1.0 / 512.0, places=7)
        self.assertTrue(res["significant_at_005"])
        self.assertTrue(res["b_better_than_a"])

        # Equal discordant pairs -> p = 1.0, not significant
        res_tie = mcnemar_exact_test([1, 0, 1, 0], [0, 1, 0, 1])
        self.assertEqual(res_tie["p_value_exact_two_sided"], 1.0)
        self.assertFalse(res_tie["significant_at_005"])

    def test_bootstrap_ci_and_paired_bootstrap_significance(self) -> None:
        # 80% accuracy binary vector of length 200 -> 95% CI should bracket 0.80 cleanly
        data = [1] * 160 + [0] * 40
        ci = bootstrap_ci(data, lambda xs: sum(xs) / len(xs), n_boot=1000, seed=42)
        self.assertAlmostEqual(ci["point"], 0.80, places=6)
        self.assertLess(ci["ci_low"], 0.80)
        self.assertGreater(ci["ci_high"], 0.80)
        self.assertLess(ci["ci_high"] - ci["ci_low"], 0.15)

        # Paired difference where B strictly beats A on 25 items and ties on 75
        paired = [(1, 1)] * 60 + [(0, 0)] * 15 + [(0, 1)] * 25
        diff = paired_bootstrap_diff_test(paired, lambda xs: sum(xs) / len(xs), n_boot=1000, seed=42)
        self.assertAlmostEqual(diff["delta_b_minus_a"], 0.25, places=6)
        self.assertTrue(diff["significant_at_005"])
        self.assertGreater(diff["ci_low"], 0.10)

    def test_proper_scoring_rules_bounds(self) -> None:
        self.assertEqual(brier_score([1.0, 0.0], [1, 0]), 0.0)
        self.assertEqual(brier_score([0.0, 1.0], [1, 0]), 1.0)
        self.assertLess(negative_log_likelihood([0.99, 0.01], [1, 0]), 0.02)
        self.assertGreater(negative_log_likelihood([0.01, 0.99], [1, 0]), 4.0)


if __name__ == "__main__":
    unittest.main()
