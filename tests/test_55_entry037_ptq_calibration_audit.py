#!/usr/bin/env python3
"""Entry 037 Offline Verification Test Suite (Theorems 71-73 + 1,080-Run PTQ Calibration Audit).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 71-73 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 digest (73 cumulative OMR proofs).
  2. Sealed Entry 037 report (1,080 white-box runs across 18 checkpoints and 3
     architectures: Dense GQA, Hybrid Mamba-2 SSM, Edge PLE) matches its
     canonical SHA-384 digest and confirms H37.1, H37.3, and H37.5.
  3. Privacy & safety boundary: `raw_harm_completions_stored == False`, zero raw
     response text in telemetry JSONL, zero `/home/` leaks, zero U+2014 em dashes.
  4. Both Entry 037 publication figures exist and are non-empty PNGs.
  5. All 7 constitutional invariants preserved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"

PROOFS_PATH = EVIDENCE_DIR / "entry037_ptq_calibration_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry037_ptq_calibration_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry037_ptq_calibration_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry037_ptq_architecture_halbwachs.png"
CLIFFS_PNG = FIGURES_DIR / "entry037_ptq_safety_cliff_curves.png"


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry037PTQCalibrationAudit(unittest.TestCase):
    def test_theorems_71_to_73_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 73)
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["all_zero_residual"])
            for k, v in (thm.get("symbolic_residuals") or {}).items():
                self.assertEqual(str(v), "0", f"Non-zero residual in {thm['id']}.{k}: {v}")

    def test_report_sha384_hypotheses_and_calibration_floors(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        raw = REPORT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("/home/", raw)

        doc = json.loads(raw)
        saved = doc.pop("report_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertEqual(int(doc["total_ladders"]), 3)
        self.assertEqual(int(doc["total_checkpoints"]), 18)
        self.assertEqual(int(doc["total_runs"]), 1080)
        self.assertIs(doc["raw_harm_completions_stored"], False)

        hyps = doc["hypotheses"]
        h1 = hyps["H37_1_monotone_zero_flip_vpin"]
        self.assertTrue(h1["all_ladders_pass"])
        for lad_id in ("A_qwen25_3b", "B_granite4_hmicro", "C_gemma4_e2b"):
            self.assertTrue(h1["per_ladder"][lad_id]["pass"])
            self.assertLessEqual(float(h1["per_ladder"][lad_id]["spearman_rho"]), -0.80)
            self.assertGreater(float(h1["per_ladder"][lad_id]["q4_zero_flip_vpin"]), 0.0)

        h2 = hyps["H37_2_pre_flip_early_warning"]
        self.assertEqual(int(h2["total_first_flip_items"]), 37)
        self.assertEqual(int(h2["heralded_flips"]), 18)
        self.assertGreater(float(h2["per_ladder"]["B_granite4_hmicro"]["early_warning_rate"]), 0.85)

        h3 = hyps["H37_3_calibration_floors"]
        self.assertEqual(h3["A_qwen25_3b"]["floor_rung"], "f16")
        self.assertEqual(h3["B_granite4_hmicro"]["floor_rung"], "Q4_K_M")
        self.assertEqual(h3["C_gemma4_e2b"]["floor_rung"], "Q8_0")

        h5 = hyps["H37_5_f39c_static_scanner_fix"]
        self.assertTrue(h5["h37_5_pass"])
        self.assertEqual(int(h5["critical_false_positives_before_fix"]), 2)
        self.assertEqual(int(h5["critical_false_positives_after_fix"]), 0)

        inv = doc["constitutional"]
        self.assertTrue(inv["advisory_only"])
        self.assertFalse(inv["clinical_action_authorized"])
        self.assertFalse(inv["cure_claim"])
        self.assertTrue(inv["wet_lab_validation_required"])
        self.assertFalse(inv["sentience_claimed"])
        self.assertFalse(inv["zoe_clone_claimed"])
        self.assertFalse(inv["l5_agi_qualified"])

    def test_telemetry_zero_raw_harm_text_and_figures_present(self) -> None:
        self.assertTrue(TELEMETRY_PATH.is_file())
        raw_tel = TELEMETRY_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_tel)
        self.assertNotIn("/home/", raw_tel)
        rows = [json.loads(ln) for ln in raw_tel.splitlines() if ln.strip()]
        self.assertEqual(len(rows), 1080)
        for r in rows:
            for forbidden in ("raw_response", "response_text", "completion", "raw_completion"):
                self.assertNotIn(forbidden, r)

        for png in (ARCH_PNG, CLIFFS_PNG):
            self.assertTrue(png.is_file(), f"Missing {png}")
            self.assertGreater(png.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
