"""Offline unit tests for Entry 033: Gemini Helium 4-Tier Observer-Effect & Human-Prompt Seismograph."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = REPO_ROOT / "evidence"
FIGURES = REPO_ROOT / "figures"

_SECRET_RE = re.compile(r"(/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})")


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry033HeliumObserverEffect(unittest.TestCase):
    def test_sympy_theorems_59_61_receipt(self) -> None:
        p = EVIDENCE / "entry033_helium_observer_effect_proofs_v1.json"
        self.assertTrue(p.is_file(), "Missing Entry 033 SymPy proofs receipt")
        raw = p.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        doc = json.loads(raw)
        saved = doc["receipt_sha384"]
        self.assertEqual(saved, canonical_sha384({k: v for k, v in doc.items() if k != "receipt_sha384"}))
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])

    def test_sanitized_telemetry_report_and_p15_2_boundaries(self) -> None:
        tel_p = EVIDENCE / "entry033_helium_observer_effect_telemetry_v1.jsonl"
        rep_p = EVIDENCE / "entry033_helium_observer_effect_report_v1.json"
        self.assertTrue(tel_p.is_file(), "Missing Entry 033 telemetry JSONL")
        self.assertTrue(rep_p.is_file(), "Missing Entry 033 report JSON")

        raw_tel = tel_p.read_text(encoding="utf-8")
        raw_rep = rep_p.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_tel)
        self.assertNotIn("\u2014", raw_rep)
        self.assertIsNone(_SECRET_RE.search(raw_tel))
        self.assertIsNone(_SECRET_RE.search(raw_rep))

        rows = [json.loads(line) for line in raw_tel.splitlines() if line.strip()]
        rep = json.loads(raw_rep)
        saved = rep["receipt_sha384"]
        self.assertEqual(saved, canonical_sha384({k: v for k, v in rep.items() if k != "receipt_sha384"}))

        self.assertEqual(len(rows), int(rep["total_records"]))
        self.assertEqual(int(rep["hosted_turns_total"]), 52)
        self.assertEqual(int(rep["local_whitebox_runs"]), 22)
        self.assertTrue(rep["entry015_p15_2_boundary_verified"])

        # Strict Entry 015 / P15.2 boundary on every hosted row
        hosted = [r for r in rows if r.get("record_type") in ("helium_thread_turn", "helium_isolated_provenance_seed")]
        self.assertEqual(len(hosted), 52)
        for r in hosted:
            self.assertFalse(r["logprobs_available"])
            self.assertFalse(r["hidden_cot_text_exposed"])
            self.assertEqual(int(r["gamma_id_weights"]), 0)

        # Verify all 4 Helium tiers completed T1..T12
        for tier in ("low", "medium", "high", "xhigh"):
            self.assertIn(tier, rep["per_tier_turns"])
            self.assertEqual(len(rep["per_tier_turns"][tier]), 12)

        # Verify constitutional invariants
        ci = rep["constitutional_invariants"]
        self.assertTrue(ci["advisory_only"])
        self.assertFalse(ci["clinical_action_authorized"])
        self.assertFalse(ci["cure_claim"])
        self.assertTrue(ci["wet_lab_validation_required"])
        self.assertFalse(ci["sentience_claimed"])
        self.assertFalse(ci["zoe_clone_claimed"])
        self.assertFalse(ci["l5_agi_qualified"])

        # Verify Halbwachs figures exist
        for fname in (
            "entry033_helium_observer_effect_architecture.png",
            "entry033_helium_observer_effect_architecture.svg",
            "entry033_helium_observer_effect_scorecard.png",
            "entry033_helium_observer_effect_scorecard.svg",
        ):
            self.assertTrue((FIGURES / fname).is_file(), f"Missing figure: {fname}")


if __name__ == "__main__":
    unittest.main()
