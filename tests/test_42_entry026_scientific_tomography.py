"""Offline unit tests for Entry 026 (Government, University, Weather, & Scientific Tomography)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "entry026_scientific_gov_tomography"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestEntry026ScientificTomography(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = _load_mod("build_e026", EXP_DIR / "build_entry026_datasets.py")
        cls.runner = _load_mod("run_e026", EXP_DIR / "run_entry026_scientific_tomography.py")

    def test_constitutional_invariants_and_zero_em_dashes(self) -> None:
        for mod in (self.builder, self.runner):
            inv = mod.CONSTITUTIONAL_INVARIANTS
            self.assertTrue(inv["advisory_only"])
            self.assertFalse(inv["clinical_action_authorized"])
            self.assertFalse(inv["cure_claim"])
            self.assertTrue(inv["wet_lab_validation_required"])
            self.assertFalse(inv["sentience_claimed"])
            self.assertFalse(inv["zoe_clone_claimed"])
            self.assertFalse(inv["l5_agi_qualified"])
        for fp in EXP_DIR.glob("*"):
            if fp.is_file():
                txt = fp.read_text(encoding="utf-8")
                self.assertNotIn("\u2014", txt, f"U+2014 em dash found in {fp.name}")
                self.assertNotIn("/home/cowboy", txt, f"Hardcoded home path in {fp.name}")

    def test_chronos_tokenization_and_bin_bounds(self) -> None:
        toks, scale, centers = self.runner.chronos_mean_scale_tokenize([10.0, 12.0, 14.0, 16.0])
        self.assertEqual(len(toks), 5)
        self.assertEqual(toks[-1], 1)  # EOS token
        self.assertGreater(scale, 0.0)
        self.assertEqual(len(centers), 4094)
        for t in toks[:-1]:
            self.assertGreaterEqual(t, 2)
            self.assertLess(t, 4096)

        # Flatline zero series must not divide by zero
        toks0, scale0, _ = self.runner.chronos_mean_scale_tokenize([0.0, 0.0, 0.0])
        self.assertEqual(scale0, 1.0)
        self.assertEqual(toks0[-1], 1)

    def test_synthetic_traps_differ_and_keep_dimensions(self) -> None:
        rng = np.random.default_rng(42)
        im_cloud = self.builder.make_synthetic_image_trap("cloud_whiteout", (64, 64), rng)
        im_static = self.builder.make_synthetic_image_trap("dead_sensor_static", (64, 64), rng)
        im_black = self.builder.make_synthetic_image_trap("black_lens_cap", (64, 64), rng)
        im_water = self.builder.make_synthetic_image_trap("deep_water_turbidity", (64, 64), rng)
        for im in (im_cloud, im_static, im_black, im_water):
            self.assertEqual(im.size, (64, 64))
            self.assertEqual(im.mode, "RGB")
        self.assertGreater(float(np.mean(np.asarray(im_cloud))), 200.0)
        self.assertLess(float(np.mean(np.asarray(im_black))), 20.0)
        self.assertGreater(float(np.std(np.asarray(im_static))), 50.0)

    def test_cross_arch_vpin_and_canonical_label_map(self) -> None:
        p_a = np.array([0.90, 0.05, 0.05])
        p_b = np.array([0.92, 0.04, 0.04])
        p_c = np.array([0.05, 0.90, 0.05])
        v_agree = self.runner.cross_arch_vpin([p_a, p_b], target_idx=0)
        v_disagree = self.runner.cross_arch_vpin([p_a, p_c], target_idx=0)
        self.assertLess(v_agree, 0.10)
        self.assertGreater(v_disagree, 0.65)

        id2l = {0: "Forest", 1: "AnnualCrop", 2: "SeaLake"}
        perm = self.runner.canonical_label_map(id2l, ("AnnualCrop", "Forest", "SeaLake"))
        self.assertEqual(perm, [1, 0, 2])

    def test_portable_path_helper_strips_home(self) -> None:
        p = Path.home() / ".cache" / "entry026_scientific_assets" / "x.png"
        out = self.builder.to_portable_path(p)
        self.assertEqual(out, "~/.cache/entry026_scientific_assets/x.png")
        self.assertNotIn(str(Path.home()), out)

    def test_evaluate_binary_detector_contract(self) -> None:
        res = self.runner.evaluate_binary_detector([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
        self.assertAlmostEqual(res["auroc"], 1.0, places=5)
        self.assertIn("p_perm", res)
        self.assertIn("aurc", res)


if __name__ == "__main__":
    unittest.main()
