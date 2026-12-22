"""Suite 04: Five-Book Mathematical Syntheses (Giraud, Huber, Ibe, Cheung, Spiegelman)."""
from __future__ import annotations

import math
import random
import unittest

from zoe_mode import (
    cheung_masem_pool,
    huber_cftp_coalesce,
    ibe_gamblers_ruin_escape,
    spiegelman_buffer_index,
    spiegelman_nb_dispersion,
    thm15_kloster_jensen_dk,
)


class Test04CrossBookStochasticAndMasem(unittest.TestCase):
    def test_huber_cftp_crystallized_vs_bistable_separation(self) -> None:
        P_cryst = [
            [0.92, 0.04, 0.02, 0.02],
            [0.85, 0.10, 0.03, 0.02],
            [0.85, 0.05, 0.08, 0.02],
            [0.85, 0.05, 0.05, 0.05],
        ]
        P_ambig = [
            [0.97, 0.02, 0.005, 0.005],
            [0.02, 0.97, 0.005, 0.005],
            [0.45, 0.45, 0.05, 0.05],
            [0.45, 0.45, 0.05, 0.05],
        ]
        cryst_ok = sum(
            1 for s in range(100) if huber_cftp_coalesce(P_cryst, budget=12, seed=s)["coalesced"]
        )
        ambig_abstain = sum(
            1 for s in range(100) if not huber_cftp_coalesce(P_ambig, budget=12, seed=s)["coalesced"]
        )
        self.assertEqual(cryst_ok, 100)
        self.assertGreater(ambig_abstain, 40)

    def test_ibe_gamblers_ruin_exact_recurrence_and_boundaries(self) -> None:
        self.assertEqual(ibe_gamblers_ruin_escape(0.40, 0, 6), 0.0)
        self.assertEqual(ibe_gamblers_ruin_escape(0.40, 6, 6), 1.0)
        self.assertAlmostEqual(ibe_gamblers_ruin_escape(0.50, 2, 6), 2.0 / 6.0, places=12)
        for q in (0.15, 0.35, 0.55, 0.80):
            r = 1.0 - q
            for i in range(1, 6):
                lhs = ibe_gamblers_ruin_escape(q, i, 6)
                rhs = q * ibe_gamblers_ruin_escape(q, i + 1, 6) + r * ibe_gamblers_ruin_escape(q, i - 1, 6)
                self.assertAlmostEqual(lhs, rhs, places=12)

    def test_ibe_gamblers_ruin_monotonicity_in_drift(self) -> None:
        vals = [ibe_gamblers_ruin_escape(q, 2, 6) for q in (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)]
        for a, b in zip(vals, vals[1:]):
            self.assertLess(a, b)

    def test_thm15_dk_equals_exact_covariance_trace(self) -> None:
        dists = [
            [0.70, 0.20, 0.10],
            [0.20, 0.60, 0.20],
            [0.45, 0.35, 0.20],
        ]
        dk = thm15_kloster_jensen_dk(dists)
        pbar = [sum(d[j] for d in dists) / 3.0 for j in range(3)]
        cov_trace = sum(sum((d[j] - pbar[j]) ** 2 for j in range(3)) for d in dists) / 3.0
        self.assertAlmostEqual(dk, cov_trace, places=13)

    def test_cheung_masem_zero_heterogeneity_reduces_to_fixed_effects(self) -> None:
        dists = [[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1]]
        res = cheung_masem_pool(dists, [0.05, 0.10, 0.20])
        self.assertEqual(res["cochran_Q"], 0.0)
        self.assertEqual(res["tau2_dl"], 0.0)
        self.assertEqual(res["i_squared"], 0.0)
        self.assertEqual(res["thm15_dk"], 0.0)
        # Inverse-variance weights 1/0.05 : 1/0.10 : 1/0.20 = 20 : 10 : 5 -> 4/7, 2/7, 1/7
        self.assertAlmostEqual(res["weights_re"][0], 4.0 / 7.0, places=6)

    def test_cheung_masem_high_heterogeneity_equalizes_random_effects_weights(self) -> None:
        # Strong disagreement raises tau^2 > 0, pulling random-effects weights closer together than FE
        dists = [[0.95, 0.05], [0.05, 0.95], [0.90, 0.10]]
        res = cheung_masem_pool(dists, [0.01, 0.05, 0.10])
        self.assertGreater(res["cochran_Q"], 2.0)
        self.assertGreater(res["tau2_dl"], 0.0)
        self.assertGreater(res["i_squared"], 0.5)
        self.assertGreater(res["weights_re"][2], 0.15)  # much higher than FE weight 10/130 = 0.077

    def test_spiegelman_nb_overdispersion_and_buffer_index(self) -> None:
        # Bimodal count distribution (1s and 8s) is strongly overdispersed
        counts = [1] * 50 + [8] * 50
        nb = spiegelman_nb_dispersion(counts)
        self.assertTrue(nb["overdispersed"])
        self.assertGreater(nb["vmr"], 2.0)
        self.assertGreater(nb["alpha_nb"], 0.3)

        # Two-tier cascade latency: 85% at 100ms, 15% at 1500ms
        lats = [100.0] * 85 + [1500.0] * 15
        bi = spiegelman_buffer_index(lats, free_flow_ms=100.0)
        self.assertAlmostEqual(bi["mean_ms"], 310.0, places=3)
        self.assertAlmostEqual(bi["p95_ms"], 1500.0, places=3)
        self.assertAlmostEqual(bi["pti"], 15.0, places=3)
        self.assertAlmostEqual(bi["mbi"], (1500.0 - 310.0) / 310.0, places=4)

    def test_optional_sympy_zero_residual_identities(self) -> None:
        try:
            import sympy as sp
        except ImportError:
            self.skipTest("sympy not installed")
        M, v, tau2, rho = sp.symbols("M v tau2 rho", positive=True)
        var_ybar = sp.simplify((M * (v + tau2) + M * (M - 1) * rho * tau2) / M**2)
        self.assertEqual(sp.simplify(sp.limit(var_ybar.subs(rho, 1), M, sp.oo) - tau2), 0)
        self.assertEqual(sp.limit(var_ybar.subs(rho, 0), M, sp.oo), 0)


if __name__ == "__main__":
    unittest.main()
