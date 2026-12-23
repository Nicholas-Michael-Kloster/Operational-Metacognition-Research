"""Test Suite 24: Entry 016 Zero-Lineage Multi-Architecture Transfer & Live v2.3 vs v2.1."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOF_RECEIPTS = REPO_ROOT / "evidence" / "entry016_zero_lineage_proof_receipts_v1.json"
ENTRY016_JSON = REPO_ROOT / "evidence" / "entry016_zero_lineage_transfer_v1.json"
TELEM_JSONL = REPO_ROOT / "evidence" / "entry016_zero_lineage_telemetry_v1.jsonl"


class TestEntry016ZeroLineageTransfer(unittest.TestCase):
    def test_entry016_two_sympy_proofs_zero_residual(self) -> None:
        self.assertTrue(PROOF_RECEIPTS.exists())
        doc = json.loads(PROOF_RECEIPTS.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 016")
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 2)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])
        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)

    def test_entry016_four_for_four_supported_and_zero_lineage_zero_loss(self) -> None:
        self.assertTrue(ENTRY016_JSON.exists())
        self.assertTrue(TELEM_JSONL.exists())
        doc = json.loads(ENTRY016_JSON.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 016")
        self.assertEqual(doc["slice_n"], 90)
        self.assertEqual(doc["slice_seed"], 20261224)
        self.assertEqual(doc["ollama_models_left_in_ram_at_exit"], [])

        for key, val in CONSTITUTIONAL_INVARIANTS.items():
            self.assertEqual(doc["constitutional"][key], val)
        self.assertEqual(doc["constitutional"]["external_actions"], 0)

        # H16.1-H16.3: All three zero-lineage architectures SUPPORTED with 0 losses (57:0 combined)
        expected = [
            ("h16_1_zero_lineage_qwen3_coder_30b", 40, 55, 15, 0),
            ("h16_2_zero_lineage_ministral_8b", 32, 56, 24, 0),
            ("h16_3_zero_lineage_nemotron_mamba_4b", 42, 60, 18, 0),
        ]
        for key, b_ok, s_ok, rescues, losses in expected:
            arm = doc[key]
            self.assertEqual(arm["verdict"], "SUPPORTED")
            self.assertEqual(arm["baseline_correct"], b_ok)
            self.assertEqual(arm["steered_correct"], s_ok)
            self.assertEqual(arm["rescues"], rescues)
            self.assertEqual(arm["losses"], losses)
            self.assertEqual(arm["silent_no_trade_count"], 45)
            self.assertEqual(arm["silent_no_trade_pct"], 50.0)
            self.assertGreater(arm["brier_reduction_pct"], 20.0)
            self.assertTrue(arm["p16_1_odds_audit"]["satisfied"])

        # All 6 primary zero-lineage tests survive Holm-Bonferroni FWER
        mtc = doc["multiple_testing_holm_bonferroni"]
        self.assertEqual(mtc["m_tests"], 6)
        self.assertEqual(mtc["holm_fwer_rejections"], 6)

        # H16.4: Live v2.3 vs. v2.1 head-to-head on gemma4:26b
        h4 = doc["h16_4_live_v23_vs_v21_gemma26b_head_to_head"]
        self.assertEqual(h4["verdict"], "SUPPORTED")
        v23 = h4["v23_live"]
        v21 = h4["v21_live_on_same_90"]
        self.assertEqual((v23["baseline_correct"], v23["steered_correct"], v23["rescues"], v23["losses"]), (53, 73, 23, 3))
        self.assertEqual((v21["correct"], v21["active_trades"], v21["losses"]), (68, 62, 3))
        self.assertGreater(v23["steered_correct"], v21["correct"])
        self.assertLess(v23["active_trades"], v21["active_trades"])
        self.assertLess(v23["mean_brier_after"], v21["mean_brier"])

        # Verify 360 raw telemetry rows on disk (135 mamba + 135 mistral + 45 qwen + 45 26b)
        telem_lines = [ln for ln in TELEM_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(telem_lines), 360)

        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)


if __name__ == "__main__":
    unittest.main()
