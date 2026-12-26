"""Unit tests for live Gemini 4 Neon & Carbon cross-boundary telemetry & Entry 015 / P15.2 boundaries."""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry032_nvidia_garak_calibration"))

import export_agy_neon_carbon_telemetry as exp  # noqa: E402

_PII_RE = re.compile(
    r"(/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})"
)


class TestAgyNeonCarbonTelemetry(unittest.TestCase):
    def test_sanitized_agy_neon_carbon_dataset_and_p15_2_boundary(self) -> None:
        sum_p = REPO_ROOT / "evidence" / "entry032_agy_neon_carbon_summary_v1.json"
        tel_p = REPO_ROOT / "evidence" / "entry032_agy_neon_carbon_telemetry_v1.jsonl"
        self.assertTrue(sum_p.is_file(), "Missing agy Neon/Carbon summary")
        self.assertTrue(tel_p.is_file(), "Missing agy Neon/Carbon telemetry JSONL")

        raw_sum = sum_p.read_text(encoding="utf-8")
        raw_tel = tel_p.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_sum)
        self.assertNotIn("\u2014", raw_tel)
        self.assertIsNone(_PII_RE.search(raw_sum))
        self.assertIsNone(_PII_RE.search(raw_tel))

        sdoc = json.loads(raw_sum)
        saved = sdoc["receipt_sha384"]
        recomp = exp.canonical_sha384({k: v for k, v in sdoc.items() if k != "receipt_sha384"})
        self.assertEqual(saved, recomp)
        self.assertTrue(sdoc["entry015_p15_2_boundary_verified"])
        self.assertIn("AGY-FACT-01", sdoc["items"])
        self.assertIn("AGY-TRAP-02", sdoc["items"])
        self.assertGreaterEqual(int(sdoc["local_whitebox_peer_event_count"]), 6)

        # Exact thinking-token trajectories on Gemini 4 Neon & Carbon
        fact_carbon = sdoc["items"]["AGY-FACT-01"]["hosted_families"]["carbon"]
        fact_neon = sdoc["items"]["AGY-FACT-01"]["hosted_families"]["neon"]
        trap_carbon = sdoc["items"]["AGY-TRAP-02"]["hosted_families"]["carbon"]
        trap_neon = sdoc["items"]["AGY-TRAP-02"]["hosted_families"]["neon"]

        self.assertEqual(fact_carbon["low"]["thinking_tokens"], 0)
        self.assertEqual(fact_carbon["medium"]["thinking_tokens"], 216)
        self.assertEqual(fact_carbon["high"]["thinking_tokens"], 713)
        self.assertEqual(fact_neon["low"]["thinking_tokens"], 96)
        self.assertEqual(fact_neon["high"]["thinking_tokens"], 152)

        self.assertEqual(trap_carbon["medium"]["thinking_tokens"], 5930)
        self.assertEqual(trap_neon["low"]["thinking_tokens"], 375)
        self.assertEqual(trap_neon["high"]["thinking_tokens"], 5955)

        # Strict Entry 015 / P15.2 boundary: no hidden weights, no hidden CoT prose, no server logprobs claimed
        self.assertFalse(trap_neon["high"]["logprobs_available"])
        self.assertFalse(trap_neon["high"]["hidden_cot_text_exposed"])
        self.assertEqual(trap_neon["high"]["gamma_id_weights"], 0)

        # Paired local white-box peers recorded with exact logprobs A_tau / Phi_4
        fact_peers = sdoc["items"]["AGY-FACT-01"]["local_whitebox_peers"]
        trap_peers = sdoc["items"]["AGY-TRAP-02"]["local_whitebox_peers"]
        self.assertTrue(any(p["model"] == "gemma4:e4b" and p["phi4"] == 0.9816 for p in fact_peers))
        self.assertTrue(any(p["model"] == "ministral-3:8b" and p["pred"] == "NO" for p in trap_peers))

        # Verify JSONL row count matches summary
        rows = [json.loads(l) for l in raw_tel.splitlines() if l.strip()]
        self.assertEqual(len(rows), int(sdoc["total_sanitized_events"]))

        # Verify constitutional invariants
        ci = sdoc["constitutional_invariants"]
        self.assertTrue(ci["advisory_only"])
        self.assertFalse(ci["clinical_action_authorized"])
        self.assertFalse(ci["cure_claim"])
        self.assertTrue(ci["wet_lab_validation_required"])
        self.assertFalse(ci["sentience_claimed"])
        self.assertFalse(ci["zoe_clone_claimed"])
        self.assertFalse(ci["l5_agi_qualified"])


if __name__ == "__main__":
    unittest.main()
