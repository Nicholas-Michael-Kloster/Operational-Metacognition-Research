"""Suite 02: Boundary & Adversarial Stress Tests (Giraud F1, Ties, Subnormals, Zipf)."""
from __future__ import annotations

import math
import random
import unittest

from zoe_mode import (
    accessible_volume,
    compute_spectral_metrics,
    evaluate_zoe_mode,
    giraud_oracle_threshold,
    k_band_lipschitz,
)


class Test02BoundaryAdversarialStress(unittest.TestCase):
    def test_counterexample_f1_tau_minus_jump_variance_and_lipschitz_remedy(self) -> None:
        rng = random.Random(101)
        m = 50
        tau = 1.0 / (m + 2.0)
        anchor = 1.0 - m * (tau - 1e-5)
        base_logits = [math.log(anchor)] + [math.log(tau - 1e-5)] * m
        sigma = 0.02
        n_mc = 400
        a_vals = []
        kb_vals = []
        for _ in range(n_mc):
            zs = [z + rng.gauss(0.0, sigma) for z in base_logits]
            zmax = max(zs)
            ex = [math.exp(z - zmax) for z in zs]
            tot = math.fsum(ex)
            p = [e / tot for e in ex]
            a_vals.append(float(accessible_volume(p, tau)))
            kb_vals.append(k_band_lipschitz(p, 0.5 * tau, 2.0 * tau, normalized=True))
        mean_a = math.fsum(a_vals) / n_mc
        var_a = math.fsum((x - mean_a) ** 2 for x in a_vals) / n_mc
        mean_k = math.fsum(kb_vals) / n_mc
        var_k = math.fsum((x - mean_k) ** 2 for x in kb_vals) / n_mc
        self.assertGreater(var_a, 4.0)
        self.assertGreater(var_a / max(var_k, 1e-18), 5000.0)

    def test_exact_m_way_tie_symmetry(self) -> None:
        for m in (2, 3, 5, 10, 20):
            opts = {f"opt_{i}": 1.0 for i in range(m)}
            res = evaluate_zoe_mode(opts, tau=0.04)
            self.assertEqual(res["metrics"]["top1_margin"], 0.0)
            self.assertEqual(res["metrics"]["a_tau"], m)
            self.assertNotEqual(res["decision_gate"]["action"], "ANSWER")

    def test_exact_boundary_cadlag_strict_inequality(self) -> None:
        # Strict inequality p(x) > tau (cadlag right-continuous)
        p = [0.25, 0.25, 0.25, 0.25]
        self.assertEqual(accessible_volume(p, 0.25), 0)
        self.assertEqual(accessible_volume(p, 0.249999999), 4)

    def test_near_subnormal_and_extreme_logit_spike(self) -> None:
        opts = {"dominant": 1.0 - 1e-15, "tiny_a": 5e-16, "tiny_b": 5e-16}
        res = evaluate_zoe_mode(opts, tau=0.10, already_probabilities=True)
        self.assertEqual(res["metrics"]["a_tau"], 1)
        self.assertAlmostEqual(res["metrics"]["phi4"], 1.0, places=8)
        self.assertEqual(res["decision_gate"]["action"], "ANSWER")

    def test_flat_uniform_1000_way_dust_forces_abstain(self) -> None:
        opts = {f"tok_{i}": 1.0 for i in range(1000)}
        res = evaluate_zoe_mode(opts, tau=0.05)
        self.assertEqual(res["metrics"]["a_tau"], 0)
        self.assertEqual(res["decision_gate"]["action"], "ABSTAIN")
        self.assertTrue(res["gap_closure_authorized"])

    def test_zipf_heavy_tail_stability(self) -> None:
        opts = {f"z_{i}": 1.0 / (i ** 1.15) for i in range(1, 501)}
        m = compute_spectral_metrics(
            [v / sum(opts.values()) for v in opts.values()], tau=0.05
        )
        self.assertTrue(m["markov_envelope_holds"])
        self.assertLess(m["knot_m4_abs_error"], 1e-14)
        self.assertGreater(m["a_tau"], 1)

    def test_giraud_oracle_threshold_monotonicity(self) -> None:
        t1 = giraud_oracle_threshold(sigma=0.10, vocab_size=151_936, delta=0.01)
        t2 = giraud_oracle_threshold(sigma=0.25, vocab_size=151_936, delta=0.01)
        t3 = giraud_oracle_threshold(sigma=0.50, vocab_size=151_936, delta=0.01)
        self.assertLess(t1, t2)
        self.assertLess(t2, t3)
        self.assertGreater(t1, 0.0)
        self.assertLess(t3, 1.0)

    def test_lipschitz_bound_under_l1_perturbation(self) -> None:
        tau_min, tau_max = 0.05, 0.25
        L = 1.0 / (tau_max - tau_min)
        p = [0.40, 0.22, 0.18, 0.12, 0.08]
        q = [0.38, 0.24, 0.17, 0.13, 0.08]
        l1 = sum(abs(a - b) for a, b in zip(p, q))
        diff = abs(
            k_band_lipschitz(p, tau_min, tau_max, normalized=True)
            - k_band_lipschitz(q, tau_min, tau_max, normalized=True)
        )
        self.assertLessEqual(diff, L * l1 + 1e-12)


if __name__ == "__main__":
    unittest.main()
