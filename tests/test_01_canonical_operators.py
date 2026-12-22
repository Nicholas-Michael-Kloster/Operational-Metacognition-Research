"""Suite 01: Canonical Operational Metacognition Operators & Exact Parity."""
from __future__ import annotations

import math
import unittest

from zoe_mode import (
    accessible_volume,
    compute_spectral_metrics,
    kloster_knot_quadrature,
    pigeonhole_exact_a_tau,
    solve_capped_tsallis,
)


class Test01CanonicalOperators(unittest.TestCase):
    def test_pigeonhole_exact_parity_at_151936_vocab(self) -> None:
        # Zipfian peaked distribution over |V| = 151,936
        V = 151_936
        tau = 0.05
        top16 = [0.46, 0.29, 0.12, 0.06, 0.025, 0.015, 0.008, 0.005,
                 0.003, 0.002, 0.0015, 0.0012, 0.001, 0.0008, 0.0006, 0.0004]
        res = pigeonhole_exact_a_tau(top16, tau)
        self.assertTrue(res["exact_certified"])
        self.assertEqual(res["a_tau_lower"], 4)
        self.assertEqual(res["a_tau_upper"], 4)
        self.assertLessEqual(res["p_k"], tau)
        self.assertLessEqual(res["residual_mass"], tau)

    def test_pigeonhole_uncertified_upper_bound(self) -> None:
        # Top-2 leaves 0.40 residual mass > tau=0.10, so upper bound must exceed lower bound
        res = pigeonhole_exact_a_tau([0.35, 0.25], tau=0.10)
        self.assertFalse(res["exact_certified"])
        self.assertEqual(res["a_tau_lower"], 2)
        self.assertEqual(res["a_tau_upper"], 6)

    def test_sorted_knot_quadrature_matches_direct_sums_machine_precision(self) -> None:
        probs = [0.41, 0.24, 0.17, 0.09, 0.05, 0.03, 0.01]
        m = compute_spectral_metrics(probs, tau=0.08)
        self.assertLess(m["knot_m2_abs_error"], 1e-14)
        self.assertLess(m["knot_m4_abs_error"], 1e-14)
        self.assertLess(m["knot_shannon_abs_error"], 1e-14)

    def test_phi4_tail_dust_immunity_vs_shannon_inflation(self) -> None:
        V = 151_936
        eps = 0.15
        p_main = 1.0 - eps
        h_binary = -(p_main * math.log(p_main) + eps * math.log(eps))
        h_dust = -(p_main * math.log(p_main) + eps * math.log(eps / (V - 1)))
        phi4_dust = (p_main**4 + (eps**4) / ((V - 1) ** 3)) ** 0.25
        self.assertGreater(h_dust / h_binary, 5.0)
        self.assertLess(abs(phi4_dust - p_main), 1e-12)

    def test_markov_envelope_universal_bound(self) -> None:
        for tau in (0.01, 0.05, 0.10, 0.25, 0.33, 0.50):
            # Adversarial distribution packing maximum mass just above tau
            k = int(math.ceil(1.0 / tau)) - 1
            if k <= 0:
                continue
            eps = 1e-6
            if k * (tau + eps) < 1.0:
                p = [tau + eps] * k + [1.0 - k * (tau + eps)]
                a_val = accessible_volume(p, tau)
                self.assertLessEqual(a_val, int(math.ceil(1.0 / tau)) - 1)

    def test_capped_tsallis_shift_invariance_and_zero_kkt_residual(self) -> None:
        Q = [5.2, 4.9, 4.1, 3.3, 1.0, -0.5, -2.0, -4.0]
        Q_shifted = [v + 1000.0 for v in Q]
        s1 = solve_capped_tsallis(Q, alpha=1.75, lam=0.35, tau_max=0.35)
        s2 = solve_capped_tsallis(Q_shifted, alpha=1.75, lam=0.35, tau_max=0.35)
        self.assertLess(s1.kkt_max_residual, 1e-11)
        self.assertLess(s1.sum_error, 1e-11)
        self.assertEqual(s1.tail_leak_mass, 0.0)
        self.assertLessEqual(max(s1.probs), 0.35 + 1e-12)
        for p1, p2 in zip(s1.probs, s2.probs):
            self.assertAlmostEqual(p1, p2, places=10)
        self.assertAlmostEqual(s2.mu - s1.mu, 1000.0, places=8)

    def test_capped_tsallis_exact_uniform_cap_limit(self) -> None:
        Q = [10.0, 5.0, 1.0, 0.0]
        sol = solve_capped_tsallis(Q, alpha=1.75, lam=0.35, tau_max=0.25)
        self.assertEqual(sol.support_size, 4)
        for p in sol.probs:
            self.assertAlmostEqual(p, 0.25, places=12)

    def test_layer_cake_identity_for_polynomial_phi(self) -> None:
        probs = [0.5, 0.3, 0.15, 0.05]
        for power in (2, 3, 4, 5):
            direct = sum(p**power for p in probs)
            quad = kloster_knot_quadrature(probs, lambda u, pw=power: u**pw)
            self.assertAlmostEqual(direct, quad, places=13)


if __name__ == "__main__":
    unittest.main()
