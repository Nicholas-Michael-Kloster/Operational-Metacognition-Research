"""Unit Tests for Entry 012 (v2.0.0): Google Constellation Prediction, Active Steering, & Shadow Tomography."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    binary_auroc_with_permutation,
    build_zero_label_contrastive_crux_prompt,
    fit_constellation_rung_weights,
    multinomial_shadow_bias_corrected_l2,
    predict_constellation_choice_geometry,
    steer_whitebox_preselection_bandpass,
)


class TestEntry012GoogleConstellationSteering(unittest.TestCase):
    def test_theorem_g1_barycenter_identity_and_hidden_superlevel_set(self) -> None:
        rungs = [
            {"A": 0.55, "B": 0.35, "C": 0.05, "D": 0.03, "X": 0.02},
            {"A": 0.30, "B": 0.60, "C": 0.04, "D": 0.03, "X": 0.03},
            {"A": 0.20, "B": 0.72, "C": 0.03, "D": 0.03, "X": 0.02},
        ]
        ws = fit_constellation_rung_weights([0.22, 0.14, 0.09], [1.0, 4.5, 11.95])
        target_26b = {"A": 0.10, "B": 0.85, "C": 0.02, "D": 0.02, "X": 0.01}
        geom = predict_constellation_choice_geometry(
            rungs, ws, tau=0.12, target_prob_map_for_g1_audit=target_26b
        )
        self.assertEqual(geom["pred_top1"], "B")
        self.assertEqual(geom["hidden_superlevel_set_s_tau"], ["B", "A"])
        self.assertTrue(geom["disputed_or_fragile"])
        g1 = geom["theorem_g1_audit"]
        self.assertLess(g1["algebraic_residual"], 1e-10)
        self.assertLess(g1["constellation_l2_sq_err"], g1["weighted_individual_l2_sq_err"])

    def test_whitebox_bandpass_and_zero_label_contrastive_crux_steering(self) -> None:
        target_e4b = {"A": 0.52, "B": 0.42, "C": 0.02, "D": 0.02, "X": 0.02}
        const_probs = {"A": 0.18, "B": 0.76, "C": 0.02, "D": 0.02, "X": 0.02}
        steered = steer_whitebox_preselection_bandpass(
            target_e4b, const_probs, dk_weighted=0.05, beta_tilt=0.70
        )
        self.assertEqual(steered["steered_pred"], "B")
        self.assertEqual(steered["tail_leak_mass"], 0.0)
        self.assertGreater(steered["l1_distribution_shift"], 0.20)

        geom = predict_constellation_choice_geometry([target_e4b, const_probs], [0.3, 0.7], tau=0.12)
        crux_prompt = build_zero_label_contrastive_crux_prompt("Pick one letter.", geom)
        self.assertIn("Option B", crux_prompt)
        self.assertIn("Option A", crux_prompt)

    def test_zero_logprob_auroc_and_multinomial_bias_correction(self) -> None:
        auc = binary_auroc_with_permutation(
            [0.02, 0.03, 0.05, 0.04, 0.45, 0.62, 0.78, 0.91],
            [0, 0, 0, 0, 1, 1, 1, 1],
            n_perm=2000,
        )
        self.assertEqual(auc["auroc"], 1.0)
        self.assertLess(auc["p_value_two_sided"], 0.05)

        shadow = multinomial_shadow_bias_corrected_l2(
            {"A": 8, "B": 8, "C": 0, "D": 0, "X": 0},
            {"A": 0.50, "B": 0.50, "C": 0.0, "D": 0.0, "X": 0.0},
        )
        self.assertEqual(shadow["raw_empirical_l2_sq"], 0.0)
        self.assertEqual(shadow["bias_corrected_l2_sq"], 0.0)

    def test_sealed_entry012_receipts_integrity(self) -> None:
        import json

        proof_p = REPO_ROOT / "evidence" / "entry012_google_steering_proof_receipts_v1.json"
        arena_p = REPO_ROOT / "evidence" / "entry012_google_predict_and_steer_v1.json"
        self.assertTrue(proof_p.is_file())
        self.assertTrue(arena_p.is_file())

        pdoc = json.loads(proof_p.read_text(encoding="utf-8"))
        self.assertTrue(pdoc["all_zero_symbolic_residual"])
        self.assertEqual(len(pdoc["receipt_sha384"]), 96)

        adoc = json.loads(arena_p.read_text(encoding="utf-8"))
        self.assertFalse(adoc["gustafson_boundary"]["decompilation_of_W_QKV_claimed"])
        h1 = adoc["h12_1_blind_26b_prediction_and_choice_sets"]
        self.assertGreaterEqual(h1["blind_top1_agreement_with_26b"], 0.91)
        self.assertGreaterEqual(h1["conformal_95_choice_set_empirical_coverage_on_26b"], 0.95)
        self.assertLess(h1["conformal_95_mean_choice_set_size"], 1.35)
        self.assertLess(h1["theorem_g1_max_algebraic_residual"], 1e-6)

        h3 = adoc["h12_3_zero_logprob_closed_model_shadow_wall"]
        self.assertEqual(h3["verdict"], "SUPPORTED")
        self.assertGreaterEqual(h3["target_26b_hesitation_and_error_prediction_auroc"]["auroc"], 0.98)
        self.assertGreaterEqual(h3["blackbox_guardrail_clamp_detection_auroc"]["auroc"], 0.96)
        self.assertEqual(len(adoc["receipt_sha384"]), 96)


if __name__ == "__main__":
    unittest.main()
