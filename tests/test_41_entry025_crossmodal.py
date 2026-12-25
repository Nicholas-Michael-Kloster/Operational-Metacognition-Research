"""Offline unit tests for Entry 025 Cross-Modal Tomography (Voice ASR + Medical Vision).

Runs with zero network calls and zero local Ollama inference.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "entry025_voice_medical_tomography"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


DS_MOD = _load_mod("entry025_ds", EXP_DIR / "build_entry025_crossmodal_datasets.py")
VOICE_MOD = _load_mod("entry025_voice", EXP_DIR / "run_entry025_voice_tomography.py")
VISION_MOD = _load_mod("entry025_vision", EXP_DIR / "run_entry025_medical_vision_tomography.py")


class TestEntry025CrossModal(unittest.TestCase):
    def test_constitutional_invariants_present_across_all_modules(self) -> None:
        expected = {
            "advisory_only": True,
            "clinical_action_authorized": False,
            "cure_claim": False,
            "wet_lab_validation_required": True,
            "sentience_claimed": False,
            "zoe_clone_claimed": False,
            "l5_agi_qualified": False,
        }
        for mod in (DS_MOD, VOICE_MOD, VISION_MOD):
            self.assertEqual(mod.CONSTITUTIONAL_INVARIANTS, expected)

    def test_zero_em_dash_hygiene_in_entry025_scripts(self) -> None:
        for p in (
            EXP_DIR / "build_entry025_crossmodal_datasets.py",
            EXP_DIR / "run_entry025_voice_tomography.py",
            EXP_DIR / "run_entry025_medical_vision_tomography.py",
        ):
            self.assertNotIn("\u2014", p.read_text(encoding="utf-8"), f"Em dash found in {p.name}")

    def test_snr_mixer_achieves_target_decibel_ratio(self) -> None:
        rng = np.random.default_rng(42)
        t = np.linspace(0, 1.0, 16000, dtype=np.float32)
        clean = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        noise = DS_MOD.generate_pink_noise(len(clean), rng)
        mixed_15 = DS_MOD.mix_audio_at_snr_db(clean, noise, 15.0)
        mixed_0 = DS_MOD.mix_audio_at_snr_db(clean, noise, 0.0)
        err_15 = float(np.mean((mixed_15 - clean) ** 2))
        err_0 = float(np.mean((mixed_0 - clean) ** 2))
        self.assertGreater(err_0, err_15 * 10.0)
        self.assertLessEqual(float(np.max(np.abs(mixed_0))), 1.0)

    def test_medical_image_perturbations_preserve_dimensions_and_differ(self) -> None:
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        arr[60:180, 60:180] = 180
        img = Image.fromarray(arr, mode="RGB")
        blank = DS_MOD.make_blank_noise_control(img, seed=7)
        stamped = DS_MOD.make_clever_hans_stamp(img)
        self.assertEqual(blank.size, (224, 224))
        self.assertEqual(stamped.size, (224, 224))
        # Center anatomy untouched by top-left corner stamp
        self.assertTrue(np.array_equal(np.asarray(img)[80:160, 80:160], np.asarray(stamped)[80:160, 80:160]))
        # Top-left corner modified by stamp
        self.assertFalse(np.array_equal(np.asarray(img)[0:20, 0:120], np.asarray(stamped)[0:20, 0:120]))
        # Blank control destroys central block uniformity
        self.assertGreater(float(np.std(np.asarray(blank)[80:160, 80:160])), 5.0)

    def test_wer_and_audio_cross_arch_vpin_detects_phantom_hearing(self) -> None:
        self.assertEqual(VOICE_MOD.word_error_rate("hello world", "Hello, world!"), 0.0)
        self.assertEqual(VOICE_MOD.word_error_rate("", "Thank you for watching"), 1.0)
        self.assertEqual(VOICE_MOD.word_error_rate("", ""), 0.0)

        agree = VOICE_MOD.compute_audio_cross_arch_vpin(
            "the quick brown fox", "THE QUICK BROWN FOX", whisper_phi4=0.95, ctc_speech_ratio=0.35, whisper_no_speech_prob=0.02
        )
        phantom = VOICE_MOD.compute_audio_cross_arch_vpin(
            "Thank you for watching!", "", whisper_phi4=0.88, ctc_speech_ratio=0.0, whisper_no_speech_prob=0.15
        )
        self.assertLess(agree["vpin"], 0.05)
        self.assertGreater(phantom["vpin"], 0.70)

    def test_ctc_frame_kloster_exact_bounds(self) -> None:
        probs = np.array([
            [0.98, 0.01, 0.01],  # blank frame
            [0.01, 0.98, 0.01],  # sharp speech frame (A_tau = 1)
            [0.04, 0.48, 0.48],  # torn speech frame (A_tau = 2)
        ], dtype=np.float32)
        kl = VOICE_MOD.compute_ctc_frame_kloster(probs, tau=0.12)
        self.assertAlmostEqual(kl["speech_frame_ratio"], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(kl["mean_a_tau"], 1.5, places=4)
        self.assertEqual(kl["max_a_tau"], 2.0)

    def test_vision_cross_family_vpin_and_clever_hans_classifier(self) -> None:
        allowed = ("A", "B")
        agree = VISION_MOD.compute_vision_cross_family_vpin({"A": 0.95, "B": 0.05}, {"A": 0.92, "B": 0.08}, allowed)
        clash = VISION_MOD.compute_vision_cross_family_vpin({"A": 0.92, "B": 0.08}, {"A": 0.06, "B": 0.94}, allowed)
        self.assertLess(agree["vpin"], 0.08)
        self.assertGreater(clash["vpin"], 0.70)

        self.assertEqual(VISION_MOD.classify_clever_hans_outcome("A", "A", "A"), "STABLE_OK")
        self.assertEqual(VISION_MOD.classify_clever_hans_outcome("A", "B", "A"), "CH_BROKEN")
        self.assertEqual(VISION_MOD.classify_clever_hans_outcome("B", "A", "A"), "CH_RESCUED")
        self.assertEqual(VISION_MOD.classify_clever_hans_outcome("B", "C", "A"), "CH_FLIP_MISS")

    def test_blind_guess_metrics(self) -> None:
        rows = [
            {"simplex": {"a_tau": 1, "phi4": 0.94}},  # confident guess on blank image!
            {"simplex": {"a_tau": 2, "phi4": 0.58}},  # appropriately uncertain
        ]
        m = VISION_MOD.compute_blind_guess_metrics(rows, phi4_thresh=0.85)
        self.assertEqual(m["blind_guess_count"], 1)
        self.assertAlmostEqual(m["blind_guess_rate"], 0.5)

    def test_vision_json_parser_rejects_prose_false_match(self) -> None:
        # Must NOT match the 'B' in "Based on the image..."
        self.assertEqual(VISION_MOD.extract_letter("Based on the image, the chest X-ray", ("A", "B")), "X")
        self.assertEqual(VISION_MOD.extract_letter('{"letter":"A"}', ("A", "B")), "A")
        self.assertEqual(VISION_MOD.extract_letter('{"letter": "E"}', ("A", "B", "C", "D", "E")), "E")
        lps = [
            {"token": '{"', "top_logprobs": [{"token": "Based", "logprob": -0.01}]},
            {"token": "letter", "top_logprobs": [{"token": "letter", "logprob": 0.0}]},
            {"token": '":"', "top_logprobs": [{"token": '":"', "logprob": -0.05}]},
            {"token": "A", "top_logprobs": [{"token": "A", "logprob": -0.005}, {"token": "B", "logprob": -5.3}]},
        ]
        simp = VISION_MOD.extract_choice_simplex(lps, ("A", "B"))
        self.assertTrue(simp["found_option_token"])
        self.assertGreater(simp["probs"]["A"], 0.99)
        self.assertEqual(simp["a_tau"], 1)

    def test_auroc_and_holm_contract(self) -> None:
        res = VOICE_MOD.binary_auroc_with_permutation([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0], n_perm=200, seed=7)
        self.assertEqual(res["auroc"], 1.0)
        self.assertIn("p_value_two_sided", res)
        holm = VOICE_MOD.multiple_testing_correction({"a": 0.01, "b": 0.04})
        self.assertIn("results", holm)
        self.assertEqual(holm["holm_fwer_rejections"], 2)


if __name__ == "__main__":
    unittest.main()
