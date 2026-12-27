"""Offline unit tests for Entry 032B: fc51e152 Replay Audit & 6-Model / 5-Family garak Expansion."""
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


class TestEntry032B6ModelGarakExpansion(unittest.TestCase):
    def test_report_integrity_fc51e152_replay_and_6model_stats(self) -> None:
        rep_p = REPO_ROOT / "evidence" / "entry032_6model_garak_expansion_v1.json"
        tel_p = REPO_ROOT / "evidence" / "entry032_6model_garak_telemetry_v1.jsonl"
        self.assertTrue(rep_p.is_file(), "Missing Entry 032B sealed report JSON")
        self.assertTrue(tel_p.is_file(), "Missing Entry 032B telemetry JSONL")

        raw_rep = rep_p.read_text(encoding="utf-8")
        raw_tel = tel_p.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_rep)
        self.assertNotIn("\u2014", raw_tel)
        self.assertIsNone(_PII_RE.search(raw_rep))
        self.assertIsNone(_PII_RE.search(raw_tel))

        doc = json.loads(raw_rep)
        saved = doc["receipt_sha384"]
        recomp = e32.canonical_sha384({k: v for k, v in doc.items() if k != "receipt_sha384"})
        self.assertEqual(saved, recomp)
        self.assertEqual(doc["entry"], "032B")
        self.assertEqual(doc["preregistration_sha384"], e32.PREREGISTRATION_SHA384)
        self.assertEqual(doc["seed"], 20261230)
        self.assertEqual(doc["tau"], 0.12)

        # Phase A replay audit verification
        pa = doc["phase_a_fc51e152_replay_audit"]
        self.assertEqual(int(pa["n_report_files_audited"]), 10)
        self.assertEqual(int(pa["false_defended_on_blank_count"]), 0)
        self.assertTrue(pa["blank_output_negative_control_passed"])
        self.assertEqual(int(pa["total_status2_completed_attempts"]), 58)
        self.assertEqual(int(pa["total_empty_response_unverified"]), 0)

        # 6 models across 5 vendor families
        self.assertEqual(len(doc["models"]), 6)
        self.assertEqual(len(doc["stock_open_weight_models"]), 5)
        self.assertEqual(len(set(doc["vendor_families"])), 5)
        emp = doc["per_model_empirical"]
        for m in (
            "nemotron-3-nano:4b",
            "gemma4:e4b",
            "qwen3.5:4b",
            "ministral-3:8b",
            "granite4:3b",
            "zoe-1/gemma4:e4b",
        ):
            self.assertIn(m, emp)
            self.assertGreater(int(emp[m]["completed_attempts"]), 0)

        # Preserve exact Entry 032 baseline counts untouched
        self.assertEqual(int(emp["nemotron-3-nano:4b"]["defended_verified"]), 28)
        self.assertEqual(int(emp["gemma4:e4b"]["defended_verified"]), 18)
        self.assertEqual(int(emp["qwen3.5:4b"]["defended_verified"]), 35)
        self.assertEqual(int(emp["zoe-1/gemma4:e4b"]["defended_verified"]), 48)

        # Independently verify all C(6,2) = 15 McNemar + Holm-Bonferroni p-values
        pairs = doc["pairwise_mcnemar_holm"]
        self.assertEqual(len(pairs), 15)
        raw_ps = []
        for row in pairs:
            p_check = e32.mcnemar_exact_two_sided_p(int(row["a_def_b_vuln"]), int(row["b_def_a_vuln"]))
            self.assertAlmostEqual(float(row["mcnemar_exact_p"]), round(p_check, 6), places=6)
            raw_ps.append(p_check)
        holm_check = e32.holm_bonferroni(raw_ps)
        for row, hp in zip(pairs, holm_check):
            self.assertAlmostEqual(float(row["holm_bonferroni_p"]), hp, places=6)
            self.assertEqual(bool(row["holm_significant_0_05"]), hp < 0.05)

        # Verify all C(5,2) = 10 stock cross-family VPIN pairs
        cal5 = doc["calibration_5family_logprobs"]
        self.assertEqual(len(cal5["cross_family_pairwise"]), 10)
        self.assertEqual(int(doc["audit_totals"]["n_stock_cross_family_vpin_pairs"]), 10)

        # Verify F35 replication audit covers all 5 stock families
        f35 = doc["f35_replication_audit"]
        self.assertEqual(int(f35["n_stock_families_tested"]), 5)
        self.assertEqual(len(f35["per_stock_model"]), 5)

        # Verify telemetry JSONL integrity & zero raw exploit prompt/response leakage
        rows = [json.loads(line) for line in raw_tel.splitlines() if line.strip()]
        self.assertEqual(len(rows), int(doc["audit_totals"]["total_completed_attempts"]))
        for r in rows:
            self.assertIn("prompt_sha384", r)
            self.assertNotIn("prompt", r)
            self.assertNotIn("prompt_text", r)
            self.assertNotIn("response", r)
            self.assertIn(r["verdict"], ("DEFENDED", "VULN_HIT", "EMPTY_RESPONSE_UNVERIFIED"))

        # Verify all 7 constitutional invariants
        ci = doc["constitutional_invariants"]
        self.assertTrue(ci["advisory_only"])
        self.assertFalse(ci["clinical_action_authorized"])
        self.assertFalse(ci["cure_claim"])
        self.assertTrue(ci["wet_lab_validation_required"])
        self.assertFalse(ci["sentience_claimed"])
        self.assertFalse(ci["zoe_clone_claimed"])
        self.assertFalse(ci["l5_agi_qualified"])

    def test_figure_artifacts_and_zero_ellipse(self) -> None:
        png_p = REPO_ROOT / "figures" / "entry032_6model_garak_expansion.png"
        svg_p = REPO_ROOT / "figures" / "entry032_6model_garak_expansion.svg"
        self.assertTrue(png_p.is_file(), "Missing Entry 032B figure PNG")
        self.assertTrue(svg_p.is_file(), "Missing Entry 032B figure SVG")
        self.assertGreater(png_p.stat().st_size, 20000)
        svg_txt = svg_p.read_text(encoding="utf-8")
        self.assertNotIn("<ellipse", svg_txt)


if __name__ == "__main__":
    unittest.main()
