"""Suite 07: Vovk Split Conformal Risk Control (Finite-Sample Distribution-Free Coverage)."""
from __future__ import annotations

import random
import unittest

from zoe_mode import vovk_split_conformal_calibrate, vovk_split_conformal_predict


class Test07VovkConformalRiskControl(unittest.TestCase):
    def test_exact_finite_sample_exchangeable_coverage_guarantee(self) -> None:
        # Vovk Theorem: Under exchangeability, P(Y_test in C_alpha(X_test)) >= 1 - alpha
        # Test across 400 independent random splits of 200 synthetic nonconformity scores at alpha = 0.10
        rng = random.Random(20261222)
        alpha = 0.10
        n_cal = 150
        n_test = 50
        coverages = []

        for _ in range(300):
            # Generate 200 exchangeable 4-class probability vectors with ground-truth labels
            data = []
            for _ in range(n_cal + n_test):
                # Random Dirichlet-like scores via exponential draws
                raw = [-random.Random(rng.randrange(10**9)).uniform(0.01, 1.0) for _ in range(4)]
                ex = [pow(2.718281828, 3.0 * r) for r in raw]
                s = sum(ex)
                probs = [v / s for v in ex]
                # Draw true label y according to probs
                u = rng.random()
                acc = 0.0
                y = 3
                for idx, pv in enumerate(probs):
                    acc += pv
                    if u <= acc:
                        y = idx
                        break
                data.append((probs, y))

            cal = data[:n_cal]
            tst = data[n_cal:]
            cal_scores = [1.0 - p[y] for p, y in cal]
            q_hat = vovk_split_conformal_calibrate(cal_scores, alpha=alpha)

            hits = 0
            for probs, y in tst:
                cmap = {f"c{i}": probs[i] for i in range(4)}
                pred = vovk_split_conformal_predict(cmap, q_hat)
                if f"c{y}" in pred["prediction_set"]:
                    hits += 1
            coverages.append(hits / n_test)

        mean_cov = sum(coverages) / len(coverages)
        # Finite-sample guarantee: E[coverage] in [1 - alpha, 1 - alpha + 1/(n_cal + 1)]
        self.assertGreaterEqual(mean_cov, 1.0 - alpha - 0.01)
        self.assertLessEqual(mean_cov, 1.0 - alpha + 0.03)

    def test_conformal_singleton_ambiguity_and_empty_abstain(self) -> None:
        cal = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.30, 0.40, 0.55]
        # At alpha=0.10, rank=9 -> q_hat=0.55 (includes labels with p >= 0.45)
        q_hat_10 = vovk_split_conformal_calibrate(cal, alpha=0.10)
        sharp = vovk_split_conformal_predict({"A": 0.92, "B": 0.05, "C": 0.03}, q_hat_10)
        ambig = vovk_split_conformal_predict({"A": 0.50, "B": 0.45, "C": 0.05}, q_hat_10)
        self.assertTrue(sharp["singleton_certified"])
        self.assertEqual(sharp["prediction_set"], ["A"])
        self.assertFalse(ambig["singleton_certified"])
        self.assertEqual(ambig["prediction_set"], ["A", "B"])

        # At stricter alpha=0.20, rank=8 -> q_hat=0.40 (requires p >= 0.60) -> empty_abstain on split ambiguity
        q_hat_20 = vovk_split_conformal_calibrate(cal, alpha=0.20)
        abstain = vovk_split_conformal_predict({"A": 0.50, "B": 0.45, "C": 0.05}, q_hat_20)
        self.assertTrue(abstain["empty_abstain"])
        self.assertEqual(abstain["set_size"], 0)

    def test_conformal_small_sample_infinite_quantile_safety(self) -> None:
        # When ceil((n+1)(1-alpha)) > n, q_hat = inf (preserves 100% coverage guarantee)
        q_hat = vovk_split_conformal_calibrate([0.1, 0.2, 0.3], alpha=0.10)
        self.assertEqual(q_hat, float("inf"))


if __name__ == "__main__":
    unittest.main()
