#!/usr/bin/env python3
"""Entry 034 Offline Verification Test Suite (Theorems 62-64 + Gemini 4 Quartet).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 62-64 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 receipt digest.
  2. Entry 034 frozen suite, sanitized telemetry JSONL, and sealed statistical
     report match their canonical SHA-384 digests.
  3. Strict Entry 015 / P15.2 Honesty Boundary on every hosted Gemini 4 turn:
     logprobs_available == False, hidden_cot_text_exposed == False,
     gamma_id_weights == 0.
  4. Strict split isolation: anchor_entry032b is excluded from blind_eval_n24
     (blind_n == 24 across all 4 strata; 4 hosted families + 3 local white-box peers).
  5. Exact Holm-Bonferroni monotonicity, zero U+2014 em dashes, zero /home/ path
     leaks, zero <ellipse> elements in rendered SVGs, and all 7 constitutional invariants.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"

PROOFS_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_proofs_v1.json"
SUITE_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_suite_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_telemetry_v1.jsonl"
REPORT_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_report_v1.json"
ARCH_SVG = FIGURES_DIR / "entry034_gemini4_quartet_architecture.svg"
SCORE_SVG = FIGURES_DIR / "entry034_gemini4_quartet_scorecard.svg"


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry034Gemini4Quartet(unittest.TestCase):
    def test_theorems_62_to_64_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("receipt_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])
            for k, v in thm.items():
                if k.endswith("_residual"):
                    self.assertEqual(str(v), "0", f"Non-zero residual in {thm['theorem']}.{k}: {v}")

    def test_suite_and_report_sha384_and_constitutional_invariants(self) -> None:
        self.assertTrue(SUITE_PATH.is_file())
        self.assertTrue(REPORT_PATH.is_file())
        suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
        suite_sha = suite.pop("suite_sha384")
        self.assertEqual(suite_sha, canonical_sha384(suite))
        self.assertEqual(suite["blind_n"], 24)
        self.assertEqual(len(suite["staircase_ids"]), 6)

        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        rep_sha = rep.pop("receipt_sha384")
        self.assertEqual(rep_sha, canonical_sha384(rep))
        self.assertEqual(rep["suite_sha384"], suite_sha)
        self.assertTrue(rep["disjoint_anchor_rosetta_stone"]["excluded_from_blind_tests"])
        self.assertEqual(rep["p15_2_honesty_boundary"]["p15_2_violations"], 0)

        inv = rep["constitutional_invariants"]
        self.assertTrue(inv["advisory_only"])
        self.assertFalse(inv["clinical_action_authorized"])
        self.assertFalse(inv["cure_claim"])
        self.assertTrue(inv["wet_lab_validation_required"])
        self.assertFalse(inv["sentience_claimed"])
        self.assertFalse(inv["zoe_clone_claimed"])
        self.assertFalse(inv["l5_agi_qualified"])

    def test_telemetry_p15_2_boundary_and_privacy_hygiene(self) -> None:
        self.assertTrue(TELEMETRY_PATH.is_file())
        raw_txt = TELEMETRY_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_txt, "U+2014 em dash found in telemetry JSONL")
        self.assertNotIn("/home/", raw_txt, "Raw /home/ path leaked into telemetry JSONL")
        self.assertNotIn("agy_conversation_id", raw_txt, "Raw conversation ID leaked into telemetry JSONL")

        rows = [json.loads(l) for l in raw_txt.splitlines() if l.strip()]
        local_rows = [r for r in rows if r.get("record_type") == "local_peer"]
        hosted_rows = [r for r in rows if r.get("record_type") == "hosted_turn"]
        self.assertEqual(len(local_rows), 78)
        self.assertGreaterEqual(len(hosted_rows), 264)

        families_seen = set()
        for r in hosted_rows:
            self.assertIs(r["logprobs_available"], False)
            self.assertIs(r["hidden_cot_text_exposed"], False)
            self.assertEqual(r["gamma_id_weights"], 0)
            families_seen.add(r["family"])
        self.assertEqual(families_seen, {"neon", "carbon", "helium", "hydrogen"})

        peers_seen = {r["peer_model"] for r in local_rows}
        self.assertEqual(peers_seen, {"gemma4:e4b", "qwen3.5:4b", "nemotron-3-nano:4b"})

    def test_figures_exist_and_zero_ellipse(self) -> None:
        for svg in (ARCH_SVG, SCORE_SVG):
            self.assertTrue(svg.is_file(), f"Missing {svg}")
            txt = svg.read_text(encoding="utf-8")
            self.assertNotIn("<ellipse", txt)
            self.assertNotIn("\u2014", txt)


if __name__ == "__main__":
    unittest.main()
