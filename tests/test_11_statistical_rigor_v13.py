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


if __name__ == "__main__":
    unittest.main()
