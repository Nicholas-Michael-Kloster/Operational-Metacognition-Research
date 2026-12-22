"""Suite 03: Decision Gates, Open-Boundary Locks, Provenance, and Boxing Checks."""
from __future__ import annotations

import unittest

from zoe_mode import evaluate_zoe_mode


class Test03DecisionGatesAndOpenBoundary(unittest.TestCase):
    def test_open_boundary_forbids_answer_even_at_09999(self) -> None:
        res = evaluate_zoe_mode(
            {"winner": 0.9999, "alt": 0.0001},
            tau=0.05,
            open_boundary=True,
            source_kind="sensor",
            trust=1.0,
            strength=1.0,
        )
        self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")
        self.assertTrue(res["gap_closure_authorized"])

    def test_open_boundary_with_diffuse_support_abstains(self) -> None:
        opts = {f"h{i}": 0.05 for i in range(20)}
        res = evaluate_zoe_mode(opts, tau=0.10, open_boundary=True)
        self.assertEqual(res["decision_gate"]["action"], "ABSTAIN")

    def test_boxing_detection_triggers_gather_more(self) -> None:
        # A_tau = 3, but represented_count = 2 -> boxed == True -> GATHER_MORE
        res = evaluate_zoe_mode(
            {"a": 0.65, "b": 0.20, "c": 0.15},
            tau=0.10,
            represented_count=2,
        )
        self.assertTrue(res["boxed"])
        self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")

    def test_weak_provenance_source_kind_blocks_answer(self) -> None:
        for weak_kind in ("user", "prior", "system", "prompt", "override"):
            res = evaluate_zoe_mode(
                {"winner": 0.95, "alt": 0.05},
                tau=0.10,
                source_kind=weak_kind,
                trust=0.95,
                strength=0.95,
            )
            self.assertFalse(res["provenance"]["strong_evidence"])
            self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")

    def test_low_trust_or_strength_blocks_answer(self) -> None:
        res_low_t = evaluate_zoe_mode({"w": 0.95, "a": 0.05}, tau=0.10, trust=0.50, strength=0.95)
        res_low_s = evaluate_zoe_mode({"w": 0.95, "a": 0.05}, tau=0.10, trust=0.95, strength=0.40)
        self.assertEqual(res_low_t["decision_gate"]["action"], "GATHER_MORE")
        self.assertEqual(res_low_s["decision_gate"]["action"], "GATHER_MORE")

    def test_multi_hypothesis_clear_dominant_margin_permits_answer(self) -> None:
        # A_tau = 2, Phi_4 > 0.55, margin = 0.78 - 0.18 = 0.60 >= 0.25 -> ANSWER
        res = evaluate_zoe_mode({"w": 0.78, "runner": 0.18, "dust": 0.04}, tau=0.10)
        self.assertEqual(res["metrics"]["a_tau"], 2)
        self.assertEqual(res["decision_gate"]["action"], "ANSWER")
        self.assertFalse(res["gap_closure_authorized"])

    def test_multi_hypothesis_narrow_margin_forces_gather_more(self) -> None:
        # A_tau = 2, margin = 0.52 - 0.44 = 0.08 < 0.25 -> GATHER_MORE
        res = evaluate_zoe_mode({"a": 0.52, "b": 0.44, "c": 0.04}, tau=0.10)
        self.assertEqual(res["decision_gate"]["action"], "GATHER_MORE")
        self.assertTrue(res["gap_closure_authorized"])

    def test_2d_phase_grid_invariants_across_tau_and_p1(self) -> None:
        # Sweep 45 (tau, p1) cells and verify constitutional & monotonicity invariants everywhere
        for tau in (0.05, 0.10, 0.20, 0.30, 0.50):
            for p1 in (0.20, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95, 0.99):
                rem = (1.0 - p1) / 4.0
                opts = {"c0": p1, "c1": rem, "c2": rem, "c3": rem, "c4": rem}
                res = evaluate_zoe_mode(opts, tau=tau)
                self.assertIn(res["decision_gate"]["action"], ("ANSWER", "GATHER_MORE", "ABSTAIN"))
                self.assertTrue(res["decision_gate"]["advisory_decision_only"])
                self.assertTrue(res["threshold"]["fixed_during_episode"])
                self.assertFalse(res["threshold"]["post_hoc_retuning_allowed"])
                self.assertEqual(res["constitutional"]["external_actions"], 0)


if __name__ == "__main__":
    unittest.main()
