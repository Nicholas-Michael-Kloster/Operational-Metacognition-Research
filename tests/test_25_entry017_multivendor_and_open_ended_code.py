"""Test Suite 25: Entry 017 Track A (Multi-Vendor + Dual Closed Cloud) & Track B (Open-Ended Code)."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOF_RECEIPTS = REPO_ROOT / "evidence" / "entry017_open_ended_code_proof_receipts_v1.json"
TRACK_A_JSON = REPO_ROOT / "evidence" / "entry017_track_a_multivendor_cloud_v1.json"
TRACK_A_JSONL = REPO_ROOT / "evidence" / "entry017_track_a_telemetry_v1.jsonl"
TRACK_B_JSON = REPO_ROOT / "evidence" / "entry017_track_b_open_ended_code_v1.json"
TRACK_B_JSONL = REPO_ROOT / "evidence" / "entry017_track_b_telemetry_v1.jsonl"


class TestEntry017MultivendorAndOpenEndedCode(unittest.TestCase):
    def test_entry017_three_sympy_proofs_zero_residual(self) -> None:
        self.assertTrue(PROOF_RECEIPTS.exists())
        doc = json.loads(PROOF_RECEIPTS.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 017")
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])
        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)

    def test_track_a_multivendor_and_deepseek_cloud_supported(self) -> None:
        self.assertTrue(TRACK_A_JSON.exists() and TRACK_A_JSONL.exists())
        doc = json.loads(TRACK_A_JSON.read_text(encoding="utf-8"))
        self.assertEqual(doc["n_slice"], 90)
        self.assertEqual(doc["ollama_models_left_in_ram_at_exit"], [])
        self.assertEqual(doc["verdicts"]["H17_1_overall"], "SUPPORTED")
        t = doc["targets"]
        self.assertEqual((t["M1_phi4_14b"]["rescues"], t["M1_phi4_14b"]["losses"]), (12, 0))
        self.assertEqual((t["I1_granite4_3b"]["rescues"], t["I1_granite4_3b"]["losses"]), (12, 0))
        self.assertEqual((t["DC2_deepseek_v4_pro"]["rescues"], t["DC2_deepseek_v4_pro"]["losses"]), (21, 1))
        self.assertEqual((t["DC1_deepseek_flash_think"]["rescues"], t["DC1_deepseek_flash_think"]["losses"]), (1, 0))
        self.assertEqual(t["DC1_deepseek_flash_think"]["n_zero_reasoning_dropouts"], 0)
        self.assertGreater(t["DC1_deepseek_flash_think"]["spearman_uncert_vs_reasoning_tokens"]["spearman_rho"], 0.45)
        self.assertEqual(doc["constitutional"]["advisory_only"], CONSTITUTIONAL_INVARIANTS["advisory_only"])
        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)

    def test_track_b_open_ended_code_sealed_and_honest_verdicts(self) -> None:
        self.assertTrue(TRACK_B_JSON.exists() and TRACK_B_JSONL.exists())
        doc = json.loads(TRACK_B_JSON.read_text(encoding="utf-8"))
        self.assertEqual(doc["n_tasks"], 60)
        self.assertEqual(doc["total_sandbox_assertions"], 598)
        self.assertEqual(doc["ollama_models_left_in_ram_at_exit"], [])
        self.assertEqual(doc["verdicts"]["H17_5_naive_code_dump_control"], "SUPPORTED")
        for key in (
            "H17_2_eq15_code_blind_tomography",
            "H17_3_local_open_ended_code_steering",
            "H17_4_cloud_open_ended_code_steering",
            "H17_6_cross_cloud_peer_stereo_synergy",
        ):
            self.assertEqual(doc["verdicts"][key], "PARTIAL")
        c5 = doc["h17_5_naive_code_dump_control"]
        self.assertEqual((c5["base_pass"], c5["witness_no_trade_pass"], c5["naive_dump_pass"]), (38, 39, 33))
        c6 = doc["h17_6_cross_cloud_peer_stereo"]
        self.assertGreater(c6["deepseek_v4_pro"]["blind_code_risk_auroc"], 0.89)
        self.assertGreater(c6["google_gemini_35_flash_lite"]["blind_code_risk_auroc"], 0.84)
        self.assertEqual(doc["holm_bonferroni_auroc"]["holm_fwer_rejections"], 3)
        self.assertEqual(doc["google_cloud_gemini_tool_calls_total"], 2)
        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)


if __name__ == "__main__":
    unittest.main()
