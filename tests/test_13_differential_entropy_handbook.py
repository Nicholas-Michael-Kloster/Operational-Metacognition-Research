"""Suite 13: Handbook of Differential Entropy (9781466583177) Integration in Zoe Mode."""
from __future__ import annotations

import math
import random
import unittest

from zoe_mode import (
    continuous_layer_cake_entropy,
    differential_entropy_vasicek,
    gaussian_mutual_information,
    gaussian_tdte_eq653,
    mixed_gaussian_bimodality_L,
    surrogate_transfer_entropy_test,
)


class Test13DifferentialEntropyHandbook(unittest.TestCase):
    def test_continuous_layer_cake_recovers_exponential_and_normal_entropies(self) -> None:
        # Exponential(lambda = 2.0): exact h = 1 - ln(2) = 0.306853 nats
        lam = 2.0
        lc_exp = continuous_layer_cake_entropy(
            lambda tau: math.log(lam / tau) / lam if 0.0 < tau < lam else 0.0,
            p_max=lam,
            n_grid=3000,
        )
        self.assertAlmostEqual(lc_exp["h_nats"], 1.0 - math.log(lam), places=3)

        # Normal(0, sigma=1.5): exact h = 0.5*ln(2*pi*e*sigma^2)
        sig = 1.5
        p_max = 1.0 / (sig * math.sqrt(2.0 * math.pi))
        lc_norm = continuous_layer_cake_entropy(
            lambda tau: 2.0 * sig * math.sqrt(max(0.0, -2.0 * math.log(tau / p_max))) if 0.0 < tau < p_max else 0.0,
            p_max=p_max,
            n_grid=3000,
        )
        self.assertAlmostEqual(lc_norm["h_nats"], 0.5 * math.log(2.0 * math.pi * math.e * sig * sig), places=3)

    def test_vasicek_scale_invariance_and_counterexample_f4_negative_entropy(self) -> None:
        rng = random.Random(2026)
        # Narrow Gaussian sigma = 0.01 -> negative differential entropy (Counterexample F4),
        # yet eta_Gauss stays close to 1.0 and invariant under 1000x coordinate rescaling!
        xs_narrow = [rng.gauss(0.0, 0.01) for _ in range(400)]
        xs_wide = [x * 1000.0 for x in xs_narrow]
        r_narrow = differential_entropy_vasicek(xs_narrow)
        r_wide = differential_entropy_vasicek(xs_wide)

        self.assertLess(r_narrow["h_nats"], -3.0)
        self.assertGreater(r_wide["h_nats"], 3.0)
        self.assertAlmostEqual(r_wide["h_nats"] - r_narrow["h_nats"], math.log(1000.0), places=5)
        self.assertAlmostEqual(r_narrow["eta_gauss_efficiency"], r_wide["eta_gauss_efficiency"], places=5)
        self.assertGreater(r_narrow["eta_gauss_efficiency"], 0.90)

        # Bimodal mixture has strictly lower eta_Gauss than Gaussian (Ch. 5)
        xs_bimodal = [rng.gauss(-5.0, 0.5) if (i % 2 == 0) else rng.gauss(5.0, 0.5) for i in range(400)]
        r_bi = differential_entropy_vasicek(xs_bimodal)
        self.assertLess(r_bi["eta_gauss_efficiency"], 0.45)

    def test_mixed_gaussian_bimodality_L_monotonicity_and_bounds(self) -> None:
        l0 = mixed_gaussian_bimodality_L(0.0)
        l1 = mixed_gaussian_bimodality_L(1.5)
        l5 = mixed_gaussian_bimodality_L(5.0)
        self.assertEqual(l0["L_bits"], 0.0)
        self.assertEqual(l0["eta_gauss_efficiency"], 1.0)
        self.assertLess(l0["L_bits"], l1["L_bits"])
        self.assertLess(l1["L_bits"], l5["L_bits"])
        self.assertAlmostEqual(l5["L_bits"], 1.0, places=3)
        self.assertLess(l5["eta_gauss_efficiency"], 0.45)

    def test_eq653_tdte_and_surrogate_test_separates_coupled_vs_independent_streams(self) -> None:
        rng = random.Random(42)
        n = 250
        # 1) Independent AR(1) processes -> zero true coupling, surrogate test non-significant
        x = [0.0] * n
        y = [0.0] * n
        for t in range(1, n):
            x[t] = 0.5 * x[t - 1] + rng.gauss(0.0, 1.0)
            y[t] = 0.5 * y[t - 1] + rng.gauss(0.0, 1.0)
        res_indep = surrogate_transfer_entropy_test(x, y, lag=1, n_surrogates=300, seed=7)
        self.assertGreaterEqual(res_indep["te_bits"], 0.0)
        self.assertFalse(res_indep["directed_coupling_detected"])

        # 2) Directed causal stream x(t) -> y(t+1) -> strong TE_{x->y} detected, reverse TE_{y->x} null!
        xc = [0.0] * n
        yc = [0.0] * n
        for t in range(1, n):
            xc[t] = 0.4 * xc[t - 1] + rng.gauss(0.0, 1.0)
            yc[t] = 0.3 * yc[t - 1] + 0.75 * xc[t - 1] + rng.gauss(0.0, 0.5)
        res_fwd = surrogate_transfer_entropy_test(xc, yc, lag=1, n_surrogates=300, seed=7)
        res_rev = surrogate_transfer_entropy_test(yc, xc, lag=1, n_surrogates=300, seed=7)
        self.assertTrue(res_fwd["directed_coupling_detected"])
        self.assertGreater(res_fwd["te_bits"], 0.25)
        self.assertFalse(res_rev["directed_coupling_detected"])

    def test_gaussian_mutual_information_zero_vs_correlated(self) -> None:
        rng = random.Random(99)
        u = [rng.gauss(0.0, 1.0) for _ in range(300)]
        v = [0.8 * x + 0.6 * rng.gauss(0.0, 1.0) for x in u]
        mi = gaussian_mutual_information(u, v)
        self.assertGreater(mi["pearson_rho"], 0.70)
        self.assertGreater(mi["mi_bits"], 0.50)


if __name__ == "__main__":
    unittest.main()
