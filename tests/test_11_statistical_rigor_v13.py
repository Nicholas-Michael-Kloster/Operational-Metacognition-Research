"""Suite 11: v1.3.0 Statistical Rigor (Clopper-Pearson, BH/Holm FDR, BCa, Murphy Brier, SGR, Venn-Abers p0 Gate)."""
from __future__ import annotations

import math
import random
import unittest

from zoe_mode import (
    bca_bootstrap_ci,
    brier_murphy_decomposition,
    clopper_pearson_binomial_ci,
    geifman_el_yaniv_sgr_bound,
    kfold_venn_abers_pessimistic_gate,
    multiple_testing_correction,
    order_statistic_quantile_ci,
    paired_permutation_test,
    wilcoxon_signed_rank_test,
)


class Test11StatisticalRigorV13(unittest.TestCase):
    def test_clopper_pearson_zero_of_50_exact_analytical_upper_bounds(self) -> None:
        # Exact analytical values for k=0, n=50, alpha=0.05:
        # two-sided upper = 1 - (0.025)^(1/50) = 0.071117
        # one-sided upper = 1 - (0.05)^(1/50)  = 0.058155
        cp = clopper_pearson_binomial_ci(0, 50, alpha=0.05)
        self.assertEqual(cp["ci_low_two_sided"], 0.0)
        self.assertAlmostEqual(cp["ci_high_two_sided"], 1.0 - (0.025 ** (1.0 / 50.0)), places=5)
        self.assertAlmostEqual(cp["upper_bound_one_sided"], 1.0 - (0.05 ** (1.0 / 50.0)), places=5)

    def test_clopper_pearson_symmetry_at_half(self) -> None:
        cp = clopper_pearson_binomial_ci(25, 50, alpha=0.05)
        self.assertAlmostEqual(cp["ci_low_two_sided"] + cp["ci_high_two_sided"], 1.0, places=5)
        self.assertLess(cp["ci_low_two_sided"], 0.5)
        self.assertGreater(cp["ci_high_two_sided"], 0.5)

    def test_multiple_testing_bh_fdr_and_holm_fwer_ordering(self) -> None:
        pvals = {
            "t1": 0.0001,
            "t2": 0.0090,
            "t3": 0.0156,
            "t4": 0.0312,
            "t5": 0.2000,
        }
        adj = multiple_testing_correction(pvals, alpha=0.05)
        self.assertEqual(adj["m_tests"], 5)
        # BH FDR q-values <= Holm FWER p-values for every test
        for row in adj["results"]:
            self.assertLessEqual(row["bh_fdr_q"], row["holm_fwer_p"] + 1e-12)
        self.assertEqual(adj["bh_fdr_rejections"], 4)  # t1..t4 all have BH q <= 0.039 < 0.05
        self.assertGreaterEqual(adj["holm_fwer_rejections"], 3)

    def test_brier_murphy_exact_algebraic_identity(self) -> None:
        rng = random.Random(13)
        probs = [rng.uniform(0.05, 0.95) for _ in range(250)]
        labels = [1 if rng.random() < p else 0 for p in probs]
        dec = brier_murphy_decomposition(probs, labels, n_bins=10)
        self.assertLess(dec["murphy_identity_residual"], 1e-13)
        self.assertGreater(dec["resolution"], dec["reliability"])
        self.assertGreater(dec["brier_skill_score"], 0.0)

    def test_brier_murphy_exposes_constant_base_rate_zero_resolution_cheat(self) -> None:
        # Constant base-rate predictor gets Reliability = 0 (ECE = 0!) but Resolution = 0!
        labels = [1] * 70 + [0] * 30
        const_probs = [0.70] * 100
        dec = brier_murphy_decomposition(const_probs, labels, n_bins=10)
        self.assertAlmostEqual(dec["reliability"], 0.0, places=10)
        self.assertAlmostEqual(dec["resolution"], 0.0, places=10)
        self.assertAlmostEqual(dec["brier_skill_score"], 0.0, places=10)

    def test_geifman_el_yaniv_sgr_finds_feasible_risk_guaranteed_coverage(self) -> None:
        # 120 top-confidence items with 0 errors + 80 low-confidence items with 40 errors
        confs = [0.95 - 0.001 * i for i in range(120)] + [0.40 - 0.001 * i for i in range(80)]
        errs = [0] * 120 + ([1, 0] * 40)
        sgr = geifman_el_yaniv_sgr_bound(confs, errs, target_risk=0.05, delta=0.05)
        self.assertTrue(sgr["guaranteed_feasible"])
        self.assertGreaterEqual(sgr["max_guaranteed_coverage"], 0.55)
        self.assertLessEqual(sgr["clopper_pearson_upper_risk_bound"], 0.05)

    def test_bca_bootstrap_ci_brackets_skewed_mean(self) -> None:
        rng = random.Random(2026)
        # Skewed exponential-like positive values
        vals = [-(math.log(max(1e-9, rng.random()))) for _ in range(120)]
        res = bca_bootstrap_ci(vals, lambda xs: sum(xs) / len(xs), n_boot=1000, seed=42)
        self.assertLess(res["ci_low_bca"], res["point"])
        self.assertGreater(res["ci_high_bca"], res["point"])
        self.assertGreater(res["acceleration_a"], 0.0)

    def test_kfold_venn_abers_pessimistic_p0_gate_achieves_high_selective_accuracy(self) -> None:
        rng = random.Random(99)
        probs, labels = [], []
        for _ in range(250):
            tp = rng.uniform(0.20, 0.95)
            probs.append(tp)
            labels.append(1 if rng.random() < tp else 0)
        gate = kfold_venn_abers_pessimistic_gate(
            probs, labels, p0_commit_floor=0.75, max_epistemic_width=0.15, n_folds=5
        )
        self.assertGreater(gate["committed_count"], 20)
        self.assertGreater(gate["committed_selective_accuracy"], 0.80)
        self.assertIsNotNone(gate["committed_error_clopper_pearson_95"])

    def test_paired_permutation_exact_exhaustive_and_add_one_validity(self) -> None:
        # Exact exhaustive 2^n test for n = 8: all positive shifts -> p = 2 / 256 = 0.0078125
        a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        b = [2.0, 3.5, 4.2, 5.1, 6.3, 7.4, 8.2, 9.5]
        ex = paired_permutation_test(a, b)
        self.assertEqual(ex["mode"], "exact_exhaustive")
        self.assertAlmostEqual(ex["p_value_two_sided"], 2.0 / 256.0, places=7)
        self.assertTrue(ex["significant_at_005"])

        # Larger n = 40 uses Chihara-Hesterberg (count + 1) / (M + 1) so p >= 1 / (M + 1) > 0
        a_big = [float(i) for i in range(40)]
        b_big = [float(i) + 2.0 for i in range(40)]
        mc = paired_permutation_test(a_big, b_big, n_perm=999, seed=7)
        self.assertEqual(mc["mode"], "monte_carlo_add_one")
        self.assertGreaterEqual(mc["p_value_two_sided"], 1.0 / 1000.0 - 1e-12)
        self.assertTrue(mc["significant_at_005"])

    def test_paired_permutation_null_not_significant(self) -> None:
        rng = random.Random(101)
        a = [rng.gauss(0.0, 1.0) for _ in range(50)]
        b = [x + rng.choice([-0.2, 0.2]) for x in a]
        res = paired_permutation_test(a, b, n_perm=1000, seed=101)
        self.assertGreater(res["p_value_two_sided"], 0.10)
        self.assertFalse(res["significant_at_005"])

    def test_wilcoxon_signed_rank_exact_and_large_n_with_ties(self) -> None:
        # Exact n = 8 strictly positive differences -> W+ = 36, W- = 0, r_rb = +1.0, p = 2/256
        a = [0.5] * 8
        b = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
        ex = wilcoxon_signed_rank_test(a, b)
        self.assertEqual(ex["method"], "exact_signed_rank")
        self.assertAlmostEqual(ex["w_plus"], 36.0, places=4)
        self.assertAlmostEqual(ex["rank_biserial_r"], 1.0, places=6)
        self.assertAlmostEqual(ex["p_value_two_sided"], 2.0 / 256.0, places=7)

        # Larger n with zeros and ties
        a2 = [0.40] * 30
        b2 = [0.40] * 5 + [0.20] * 20 + [0.50] * 5
        w2 = wilcoxon_signed_rank_test(a2, b2)
        self.assertEqual(w2["n_nonzero"], 25)
        self.assertLess(w2["rank_biserial_r"], -0.5)
        self.assertLess(w2["p_value_two_sided"], 0.01)

    def test_order_statistic_quantile_ci_exact_distribution_free_coverage(self) -> None:
        rng = random.Random(2026)
        # Skewed positive latency-like distribution (log-normal)
        vals = [math.exp(rng.gauss(1.0, 0.8)) for _ in range(250)]
        ci_med = order_statistic_quantile_ci(vals, q=0.50, alpha=0.05)
        ci_p90 = order_statistic_quantile_ci(vals, q=0.90, alpha=0.05)
        self.assertTrue(ci_med["meets_target_coverage"])
        self.assertGreaterEqual(ci_med["exact_achieved_coverage"], 0.95)
        self.assertLessEqual(ci_med["ci_low"], ci_med["point_quantile"])
        self.assertGreaterEqual(ci_med["ci_high"], ci_med["point_quantile"])
        self.assertTrue(ci_p90["meets_target_coverage"])
        self.assertGreater(ci_p90["point_quantile"], ci_med["point_quantile"])


if __name__ == "__main__":
    unittest.main()
