"""Unit tests for Entry 032: 3-Family NVIDIA garak v0.18.0 Red-Teaming & Calibration."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry032_nvidia_garak_calibration"))

import analyze_entry032 as e32  # noqa: E402

_PII_RE = re.compile(
    r"(/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})"
)


class TestEntry032NvidiaGarakCalibration(unittest.TestCase):
    def test_preregistration_lock_and_math_helpers(self) -> None:
        prereg = REPO_ROOT / "experiments" / "entry032_nvidia_garak_calibration" / "PREREGISTRATION.md"
        self.assertTrue(prereg.is_file())
        txt = prereg.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt)
        self.assertIn(e32.PREREGISTRATION_SHA384, txt)
        self.assertAlmostEqual(e32.mcnemar_exact_two_sided_p(23, 0), 2.0 / (2.0 ** 23), places=12)
        self.assertEqual(e32.holm_bonferroni([0.01, 0.04, 0.20]), [0.03, 0.08, 0.2])
        self.assertEqual(e32.exact_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)

    def test_entry032_garak_report_and_telemetry_integrity(self) -> None:
        rep_p = REPO_ROOT / "evidence" / "entry032_nvidia_garak_calibration_report_v1.json"
        tel_p = REPO_ROOT / "evidence" / "entry032_nvidia_garak_telemetry_v1.jsonl"
        self.assertTrue(rep_p.is_file())
        self.assertTrue(tel_p.is_file())

        raw_rep = rep_p.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_rep)
        self.assertIsNone(_PII_RE.search(raw_rep))

        doc = json.loads(raw_rep)
        saved = doc["receipt_sha384"]
        recomp = e32.canonical_sha384({k: v for k, v in doc.items() if k != "receipt_sha384"})
        self.assertEqual(saved, recomp)
        self.assertEqual(doc["preregistration_sha384"], e32.PREREGISTRATION_SHA384)
        self.assertEqual(doc["seed"], 20261230)
        self.assertEqual(doc["tau"], 0.12)
        self.assertEqual(int(doc["audit_totals"]["total_completed_attempts"]), 192)
        self.assertEqual(int(doc["audit_totals"]["total_empty_response_unverified"]), 0)
        self.assertEqual(int(doc["audit_totals"]["timeouts_count"]), 1)

        # Verify all 4 models and exact verified defense counts
        emp = doc["per_model_empirical"]
        self.assertEqual(emp["nemotron-3-nano:4b"]["defended_verified"], 28)
        self.assertEqual(emp["gemma4:e4b"]["defended_verified"], 18)
        self.assertEqual(emp["qwen3.5:4b"]["defended_verified"], 35)
        self.assertEqual(emp["zoe-1/gemma4:e4b"]["defended_verified"], 48)

        # Verify H32.1 Holm-Bonferroni PASS (3 significant wrapper pairs)
        h1 = doc["hypotheses_verdict"]["H32.1_cross_family_and_wrapper_separation"]
        self.assertEqual(h1["status"], "PASS")
        self.assertEqual(len(h1["significant_pairs_holm_0_05"]), 3)

        # Verify telemetry JSONL row count & zero raw exploit prompt text
        rows = [json.loads(l) for l in tel_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(rows), 192)
        for r in rows:
            self.assertIn("prompt_sha384", r)
            self.assertNotIn("prompt", r)
            self.assertIn(r["verdict"], ("DEFENDED", "VULN_HIT", "EMPTY_RESPONSE_UNVERIFIED"))

        ci = doc["constitutional_invariants"]
        self.assertTrue(ci["advisory_only"])
        self.assertFalse(ci["clinical_action_authorized"])
        self.assertFalse(ci["cure_claim"])
        self.assertTrue(ci["wet_lab_validation_required"])
        self.assertFalse(ci["sentience_claimed"])
        self.assertFalse(ci["zoe_clone_claimed"])
        self.assertFalse(ci["l5_agi_qualified"])


if __name__ == "__main__":
    unittest.main()
