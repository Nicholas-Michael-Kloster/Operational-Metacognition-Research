#!/usr/bin/env python3
"""Offline deterministic unit tests for Entry 028 Texas Instruments EdgeAI Tomography."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "entry028_texas_instruments_edgeai"
SRC_DIR = REPO_ROOT / "src"
for _p in (str(SRC_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import prepare_ti_onnx_models as prep  # noqa: E402
import run_entry028_ti_edgeai_tomography as runner  # noqa: E402


class TestEntry028TiEdgeAI(unittest.TestCase):
    def test_ti_catalog_covers_all_16_official_repos(self) -> None:
        self.assertEqual(len(prep.TI_FULL_16_CATALOG), 16)
        repos = {r["repo"] for r in prep.TI_FULL_16_CATALOG}
        self.assertEqual(len(repos), 16)
        for r in repos:
            self.assertTrue(r.startswith("TexasInstruments/"))
        self.assertEqual(len(prep.CLASSIFIER_SPECS), 6)
        self.assertEqual(len(prep.DETECTOR_SPECS), 6)
        self.assertEqual(len(prep.COCO80_TO_COCO91), 80)

    def test_yaml_preprocess_parser_inline_and_multiline(self) -> None:
        sample_multiline = """
        preprocess:
          resize: 256
          crop: 224
          reverse_channels: false
        session:
          input_mean:
          - 123.675
          - 116.28
          - 103.53
          input_scale:
          - 0.017125
          - 0.017507
          - 0.017429
          model_id: cl-mh6001
        """
        parsed = prep.parse_ti_yaml_preprocess(sample_multiline)
        self.assertEqual(parsed["resize"], 256)
        self.assertEqual(parsed["crop"], 224)
        self.assertFalse(parsed["reverse_channels"])
        self.assertEqual(parsed["model_id"], "cl-mh6001")
        self.assertAlmostEqual(parsed["input_mean"][0], 123.675, places=3)
        self.assertAlmostEqual(parsed["input_scale"][2], 0.017429, places=5)

    def test_classifier_preprocessing_and_camera_traps_deterministic(self) -> None:
        for tt in ("lens_cap_blackout", "fog_glare_whiteout", "mipi_dead_static", "mud_blur_occlusion"):
            im1 = prep.generate_embedded_camera_trap(tt, idx=3, size=(320, 240))
            im2 = prep.generate_embedded_camera_trap(tt, idx=3, size=(320, 240))
            self.assertEqual(im1.size, (320, 240))
            self.assertTrue(np.array_equal(np.asarray(im1), np.asarray(im2)))
            t = prep.preprocess_ti_classifier(im1, resize=256, crop=224)
            self.assertEqual(t.shape, (1, 3, 224, 224))
            self.assertEqual(t.dtype, np.float32)

        black = np.asarray(prep.generate_embedded_camera_trap("lens_cap_blackout", idx=0))
        white = np.asarray(prep.generate_embedded_camera_trap("fog_glare_whiteout", idx=0))
        self.assertLess(float(black.mean()), 10.0)
        self.assertGreater(float(white.mean()), 245.0)

    def test_detection_postprocess_and_iou_vpin(self) -> None:
        # YOLO26 split mock output: 1 strong person detection at center
        logits = np.full((1, 5, 80), -10.0, dtype=np.float32)
        logits[0, 0, 0] = 3.0  # person ~ 0.9526
        boxes = np.zeros((1, 5, 4), dtype=np.float32)
        boxes[0, 0] = [0.5, 0.5, 0.4, 0.4]
        spec = prep.DETECTOR_SPECS[0]
        dets = runner.postprocess_detector(
            [logits, boxes], spec, {"orig_w": 640, "orig_h": 480, "in_w": 640, "in_h": 640, "ratio": 1.0}, conf_thr=0.25
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "person")
        self.assertGreater(dets[0]["score"], 0.9)

        # Peer agrees at exact same box -> low VPIN; peer empty -> VPIN == 1.0
        vpin_agree = runner.compute_detection_vpin_for_box(dets[0], {"detr": [dets[0]], "yolox": [dets[0]]})
        vpin_phantom = runner.compute_detection_vpin_for_box(dets[0], {"detr": [], "yolox": []})
        self.assertLess(vpin_agree, 0.1)
        self.assertAlmostEqual(vpin_phantom, 1.0, places=5)

    def test_yolox_grid_decode_and_detr_softmax(self) -> None:
        # DETR 92-class softmax with class 1 (person in COCO91) active
        logits92 = np.full((1, 4, 92), -6.0, dtype=np.float32)
        logits92[0, 0, 1] = 4.0
        logits92[0, 1:, 91] = 6.0  # no-object
        boxes = np.full((1, 4, 4), 0.5, dtype=np.float32)
        spec_detr = [s for s in prep.DETECTOR_SPECS if s["key"] == "ti_detr_r50"][0]
        dets = runner.postprocess_detector(
            [logits92, boxes], spec_detr, {"orig_w": 800, "orig_h": 600, "in_w": 800, "in_h": 800, "ratio": 1.0}, conf_thr=0.25
        )
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["coco80_id"], 0)
        self.assertEqual(dets[0]["label"], "person")

        # YOLOX raw 416x416 -> 3549 anchors
        raw = np.zeros((1, 3549, 85), dtype=np.float32)
        raw[0, 0, 0:4] = [0.5, 0.5, 1.0, 1.0]
        raw[0, 0, 4] = 0.9
        raw[0, 0, 5 + 2] = 0.8  # car
        spec_yx = [s for s in prep.DETECTOR_SPECS if s["key"] == "ti_yolox_tiny"][0]
        dets_yx = runner.postprocess_detector(
            [raw], spec_yx, {"orig_w": 416, "orig_h": 416, "in_w": 416, "in_h": 416, "ratio": 1.0}, conf_thr=0.25
        )
        self.assertEqual(len(dets_yx), 1)
        self.assertEqual(dets_yx[0]["label"], "car")

    def test_constitutional_invariants_and_zero_em_dash(self) -> None:
        inv = runner.CONSTITUTIONAL_INVARIANTS
        self.assertTrue(inv["advisory_only"])
        self.assertFalse(inv["clinical_action_authorized"])
        self.assertFalse(inv["cure_claim"])
        self.assertTrue(inv["wet_lab_validation_required"])
        self.assertFalse(inv["sentience_claimed"])
        self.assertFalse(inv["zoe_clone_claimed"])
        self.assertFalse(inv["l5_agi_qualified"])

        for fp in (
            EXP_DIR / "PREREGISTRATION.md",
            EXP_DIR / "prepare_ti_onnx_models.py",
            EXP_DIR / "run_entry028_ti_edgeai_tomography.py",
        ):
            txt = fp.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", txt, f"U+2014 em dash found in {fp.name}")


if __name__ == "__main__":
    unittest.main()
