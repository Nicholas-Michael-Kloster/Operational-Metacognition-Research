"""Test Suite 23: Entry 015 Live Closed-Weight Cloud Google Gemini Study & v2.3 F8 Fix."""
from __future__ import annotations

import json
import math
from pathlib import Path
import unittest

from zoe_mode import (
    CONSTITUTIONAL_INVARIANTS,
    canonical_sha384,
    fit_cross_family_competence_weights,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOF_RECEIPTS = REPO_ROOT / "evidence" / "entry015_cloud_tomography_proof_receipts_v1.json"
ENTRY015_JSON = REPO_ROOT / "evidence" / "entry015_closed_cloud_gemini_v1.json"
CLOUD_TELEM = REPO_ROOT / "evidence" / "entry015_closed_cloud_gemini_telemetry_v1.jsonl"


class TestEntry015ClosedCloudGemini(unittest.TestCase):
    def test_v23_competence_weights_suppress_weak_peer(self) -> None:
        ws = fit_cross_family_competence_weights([0.60, 0.05], beta_cf=6.0)
        self.assertEqual(len(ws), 2)
        self.assertAlmostEqual(math.fsum(ws), 1.0, places=12)
        self.assertGreater(ws[1], 0.95)
        self.assertLess(ws[0], 0.05)

    def test_entry015_three_sympy_proofs_zero_residual(self) -> None:
        self.assertTrue(PROOF_RECEIPTS.exists())
        doc = json.loads(PROOF_RECEIPTS.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 015")
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])
        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)

    def test_entry015_sealed_verdicts_and_counterexample_f9(self) -> None:
        self.assertTrue(ENTRY015_JSON.exists())
        self.assertTrue(CLOUD_TELEM.exists())
        doc = json.loads(ENTRY015_JSON.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 015")
        for key, val in CONSTITUTIONAL_INVARIANTS.items():
            self.assertEqual(doc["constitutional"][key], val)
        self.assertEqual(doc["constitutional"]["external_actions"], 0)

        # H15.2a: Offline F8 resolution on Entry 014 N=300 pool
        f8 = doc["h15_2a_offline_f8_resolution_n300"]
        self.assertEqual(f8["verdict"], "SUPPORTED")
        self.assertEqual(f8["v21_slate_acc"], "225/300")
        self.assertEqual(f8["v23_slate_acc"], "287/300")
        self.assertEqual(f8["f8_losses_eliminated"], "6/6")
        self.assertGreater(f8["brier_reduction_pct"], 60.0)

        # H15.2b: Live closed cloud Google gemini-3.5-flash-lite upward steering
        h2b = doc["h15_2b_closed_cloud_c1_v23_steering"]
        self.assertEqual(h2b["verdict"], "SUPPORTED")
        self.assertEqual(h2b["unsteered_c1_correct"], 78)
        self.assertEqual(h2b["steered_c1_correct"], 87)
        self.assertEqual(h2b["net_flips"], 9)
        self.assertEqual(h2b["rescues"], 10)
        self.assertEqual(h2b["losses"], 1)
        self.assertEqual(h2b["silent_no_trade_count"], 45)
        self.assertLess(h2b["mcnemar_exact"]["p_value_exact_two_sided"], 0.05)

        # H15.1 honest verdict + Counterexample F9 thinking-off cliff verified directly in JSONL
        self.assertEqual(doc["h15_1_closed_cloud_c1_tomography"]["verdict"], "FALSIFIED")
        self.assertGreaterEqual(doc["h15_1_closed_cloud_c1_tomography"]["blind_conformal_95_coverage_on_c1"], 0.90)
        telem = [json.loads(line) for line in CLOUD_TELEM.read_text(encoding="utf-8").splitlines() if line.strip()]
        c1_base = [r for r in telem if r["arm"] == "H15_1_c1_base"]
        self.assertEqual(len(c1_base), 90)
        z_err = sum(1 for r in c1_base if r["thoughts_tokens"] == 0 and not r["correct"])
        z_tot = sum(1 for r in c1_base if r["thoughts_tokens"] == 0)
        nz_err = sum(1 for r in c1_base if r["thoughts_tokens"] > 0 and not r["correct"])
        nz_tot = sum(1 for r in c1_base if r["thoughts_tokens"] > 0)
        self.assertEqual((z_err, z_tot), (9, 18))
        self.assertEqual((nz_err, nz_tot), (3, 72))

        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)


if __name__ == "__main__":
    unittest.main()
