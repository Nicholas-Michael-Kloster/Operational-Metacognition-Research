"""Suite 08: Four-Book v1.1.0 Upgrades (Gustafson, Hastie-Tibshirani-Wainwright, Rubinstein SMC, Giraud EWA)."""
from __future__ import annotations

import math
import unittest

from zoe_mode import (
    evaluate_zoe_mode,
    giraud_birge_massart_select_k,
    giraud_exponential_aggregation,
    gustafson_partial_id_audit,
    hastie_sparse_group_prox,
    rubinstein_optimal_splitting_plan,
    rubinstein_smc_splitting_escape,
)


class Test08FourBookV11Upgrades(unittest.TestCase):
    def test_gustafson_fully_identified_vs_partial_id_floor(self) -> None:
        full_id = gustafson_partial_id_audit(var_identifiable=0.25, var_nonidentifiable=0.0)
        self.assertEqual(full_id["regime"], "FULLY_IDENTIFIED")
        self.assertTrue(full_id["sampling_effective"])
        self.assertEqual(full_id["recommendation"], "GATHER_MORE_SAMPLES")

        # Counterexample F3: n=10,000 leaves V_id = 0.000025 << V_nonid = 0.16
        floor_dom = gustafson_partial_id_audit(var_identifiable=0.000025, var_nonidentifiable=0.16)
        self.assertEqual(floor_dom["regime"], "PARTIALLY_IDENTIFIED_FLOOR_DOMINATED")
        self.assertFalse(floor_dom["sampling_effective"])
        self.assertLess(floor_dom["gamma_id"], 0.001)
        self.assertEqual(floor_dom["recommendation"], "ESCALATE_NEW_MODALITY_OR_ABSTAIN")

    def test_zoe_mode_escalates_directive_when_partial_id_floor_dominates(self) -> None:
        res = evaluate_zoe_mode(
            {"opt_a": 0.45, "opt_b": 0.35, "opt_c": 0.20},
            tau=0.12,
            var_identifiable=0.01,
            var_nonidentifiable=0.25,
        )
        self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")
        self.assertEqual(res["directive"], "ESCALATE_NEW_MODALITY_OR_ABSTAIN")
        self.assertIsNotNone(res["partial_identification"])
        self.assertFalse(res["partial_identification"]["sampling_effective"])

    def test_zoe_mode_keeps_gather_more_when_uncertainty_is_sampleable(self) -> None:
        res = evaluate_zoe_mode(
            {"opt_a": 0.45, "opt_b": 0.35, "opt_c": 0.20},
            tau=0.12,
            var_identifiable=0.30,
            var_nonidentifiable=0.05,
        )
        self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")
        self.assertEqual(res["directive"], "AUTONOMOUS_GAP_CLOSURE_AUTHORIZED")
        self.assertTrue(res["partial_identification"]["sampling_effective"])

    def test_hastie_sparse_group_prox_prunes_noise_cluster_to_exact_zero(self) -> None:
        res = hastie_sparse_group_prox([0.12, 0.09, -0.08, 0.05], lam=0.30, alpha=0.5)
        self.assertTrue(res["group_pruned_exact_zero"])
        self.assertEqual(res["active_degrees_of_freedom"], 0)
        self.assertEqual(res["theta"], [0.0, 0.0, 0.0, 0.0])

    def test_hastie_sparse_group_prox_exact_kkt_stationarity(self) -> None:
        z = [1.80, 1.40, 0.05, 0.02]
        lam, alpha = 0.30, 0.5
        res = hastie_sparse_group_prox(z, lam=lam, alpha=alpha)
        self.assertFalse(res["group_pruned_exact_zero"])
        self.assertEqual(res["active_degrees_of_freedom"], 2)
        th = res["theta"]
        self.assertEqual(th[2], 0.0)
        self.assertEqual(th[3], 0.0)
        # Verify exact KKT condition on active coordinates: theta_j - z_j + lam*(1-a)*theta_j/||theta||_2 + lam*a*sign(theta_j) == 0
        norm_th = math.sqrt(sum(v * v for v in th))
        for j in (0, 1):
            kkt_res = th[j] - z[j] + lam * (1.0 - alpha) * (th[j] / norm_th) + lam * alpha
            self.assertLess(abs(kkt_res), 1e-12)

    def test_rubinstein_optimal_splitting_plan_beats_cmc_by_orders_of_magnitude(self) -> None:
        plan = rubinstein_optimal_splitting_plan(target_ell=1e-6, budget_samples=10_000)
        self.assertAlmostEqual(plan["optimal_c_star"], 0.203188, places=5)
        self.assertEqual(plan["levels_T"], 9)
        self.assertGreater(plan["variance_reduction_factor"], 3000.0)
        self.assertLess(plan["splitting_rel_error"], 0.25)

    def test_rubinstein_smc_splitting_live_10_level_rare_event_estimation(self) -> None:
        sim = rubinstein_smc_splitting_escape([0.25] * 10, particles_per_level=500, seed=404)
        self.assertAlmostEqual(sim["exact_ell"], 0.25**10, places=15)
        self.assertEqual(sim["total_draws"], 5000)
        self.assertLess(sim["relative_error"], 0.35)

    def test_giraud_ewa_exact_gibbs_variational_identity(self) -> None:
        res = giraud_exponential_aggregation([0.12, 0.45, 0.80, 1.25], beta=0.25)
        self.assertAlmostEqual(sum(res["weights"]), 1.0, places=12)
        self.assertLess(res["variational_gap_abs_error"], 1e-13)
        # Strictly decreasing weights as risk increases
        for a, b in zip(res["weights"], res["weights"][1:]):
            self.assertGreater(a, b)

    def test_giraud_ewa_respects_nonuniform_prior_and_low_temperature_argmax(self) -> None:
        res = giraud_exponential_aggregation([0.10, 0.50], beta=0.01, prior_weights=[0.2, 0.8])
        self.assertGreater(res["weights"][0], 0.9999)
        self.assertLess(res["variational_gap_abs_error"], 1e-13)

    def test_giraud_birge_massart_selects_true_sparse_support(self) -> None:
        # 2 strong signals (15.0, 12.0) + 18 small Gaussian noise magnitudes (<= 0.8) over V = 151,936
        mags = [15.0, 12.0] + [0.6] * 18
        sel = giraud_birge_massart_select_k(mags, sigma=0.5, vocab_size=151_936, c_pen=1.0)
        self.assertEqual(sel["selected_k"], 2)

    def test_giraud_birge_massart_selects_zero_on_pure_noise(self) -> None:
        mags = [0.7] * 16
        sel = giraud_birge_massart_select_k(mags, sigma=0.5, vocab_size=151_936, c_pen=1.0)
        self.assertEqual(sel["selected_k"], 0)

    def test_invalid_inputs_raise_clean_value_errors(self) -> None:
        with self.assertRaises(ValueError):
            gustafson_partial_id_audit(-0.1, 0.2)
        with self.assertRaises(ValueError):
            hastie_sparse_group_prox([1.0], lam=-0.1)
        with self.assertRaises(ValueError):
            rubinstein_optimal_splitting_plan(1.5, 1000)
        with self.assertRaises(ValueError):
            giraud_exponential_aggregation([0.1, 0.2], beta=0.0)


if __name__ == "__main__":
    unittest.main()
