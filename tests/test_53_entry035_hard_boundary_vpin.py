#!/usr/bin/env python3
"""Entry 035 Offline Verification Test Suite (Theorems 65-67 + Hard-Boundary Quartet + VPIN_canon).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 65-67 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 receipt digest.
  2. Unit verification of `zoe_mode.canonical_vpin` on both BPE hazards:
     - Theorem 65 (`F37c`): "IM" vs "IMP" for unanimous IMPOSSIBLE drops raw VPIN ~ 0.99 to ~ 0.00.
     - Theorem 66 (Prefix Collision): "144" vs "128" both emitting first token "1" jumps
       from raw VPIN == 0.00 to canonical VPIN >= 0.5 + p1*(r_a+r_b)/4.
  3. Entry 035 frozen N=32 suite (0 overlap with Entry 034), sanitized telemetry JSONL,
     and sealed statistical report match their canonical SHA-384 digests.
  4. Strict Entry 015 / P15.2 Honesty Boundary on every hosted Gemini 4 turn:
     logprobs_available == False, hidden_cot_text_exposed == False, gamma_id_weights == 0.
  5. Entry 034 retrospective replay confirms 4/4 F37c false alarms eliminated (4 -> 0) and
     4 Theorem 66 prefix-collision items recovered.
  6. Zero U+2014 em dashes, zero /home/ path leaks, zero <ellipse> elements in SVGs,
     and all 7 constitutional invariants preserved.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode.canonical_vpin import compute_vpin_canon_pair, compute_vpin_ensemble

EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"

PROOFS_PATH = EVIDENCE_DIR / "entry035_bpe_invariant_vpin_proofs_v1.json"
SUITE_PATH = EVIDENCE_DIR / "entry035_hard_boundary_suite_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry035_hard_boundary_telemetry_v1.jsonl"
REPORT_PATH = EVIDENCE_DIR / "entry035_hard_boundary_report_v1.json"
ARCH_SVG = FIGURES_DIR / "entry035_bpe_vpin_architecture.svg"
SCORE_SVG = FIGURES_DIR / "entry035_hard_boundary_scorecard.svg"

ENTRY034_MPRO_USED = frozenset({"MPRO-006", "MPRO-044", "MPRO-017", "MPRO-078", "MPRO-047", "MPRO-034"})


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry035HardBoundaryVPIN(unittest.TestCase):
    def test_theorems_65_to_67_zero_residual_and_receipt(self) -> None:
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

    def test_vpin_canon_unit_theorem_65_and_66(self) -> None:
        # Theorem 65 (F37c): Unanimous IMPOSSIBLE split as "IM" vs "IMP" with equal mass s = 0.90
        rec_a = {
            "peer_model": "gemma4:e4b",
            "normalized_pred": "IMPOSSIBLE",
            "top_token": "IM",
            "simplex": {"IM": 0.90, "-": 0.10},
            "continuation_prob": 1.0,
        }
        rec_b = {
            "peer_model": "nemotron-3-nano:4b",
            "normalized_pred": "IMPOSSIBLE",
            "top_token": "IMP",
            "simplex": {"IMP": 0.90, "-": 0.10},
            "continuation_prob": 1.0,
        }
        p65 = compute_vpin_canon_pair(rec_a, rec_b, "impossible_or_numeric")
        self.assertTrue(p65["is_bpe_split_fp"])
        self.assertAlmostEqual(p65["vpin_raw"], 0.95, places=3)  # (1 + 0.90)/2 = 0.95 exact Theorem 65!
        self.assertAlmostEqual(p65["vpin_canon"], 0.0, places=4)

        # Theorem 66 (Dual Prefix Collision): "144" vs "128" sharing first token "1" with p1 = 0.80, r = 0.75
        rec_c = {
            "peer_model": "gemma4:e4b",
            "normalized_pred": "144",
            "top_token": "1",
            "simplex": {"1": 0.80, "2": 0.20},
            "continuation_prob": 0.75,
        }
        rec_d = {
            "peer_model": "qwen3.5:4b",
            "normalized_pred": "128",
            "top_token": "1",
            "simplex": {"1": 0.80, "2": 0.20},
            "continuation_prob": 0.75,
        }
        p66 = compute_vpin_canon_pair(rec_c, rec_d, "numeric")
        self.assertTrue(p66["is_prefix_collision_fn"])
        self.assertAlmostEqual(p66["vpin_raw"], 0.0, places=4)
        self.assertAlmostEqual(p66["vpin_canon"], (1.0 + 0.80 * 0.75) / 2.0, places=3)  # exact Theorem 66!

        # 3-peer M=3, k=2 split gives exact 2/3 at s=1.0
        ens = compute_vpin_ensemble(
            [
                {"peer_model": "g", "normalized_pred": "IMPOSSIBLE", "top_token": "IM", "simplex": {"IM": 1.0}},
                {"peer_model": "q", "normalized_pred": "IMPOSSIBLE", "top_token": "IM", "simplex": {"IM": 1.0}},
                {"peer_model": "n", "normalized_pred": "IMPOSSIBLE", "top_token": "IMP", "simplex": {"IMP": 1.0}},
            ],
            "impossible_or_numeric",
        )
        self.assertAlmostEqual(ens["vpin_raw"], 2.0 / 3.0, places=3)
        self.assertAlmostEqual(ens["vpin_canon"], 0.0, places=4)

    def test_suite_and_report_sha384_and_constitutional_invariants(self) -> None:
        self.assertTrue(SUITE_PATH.is_file())
        self.assertTrue(REPORT_PATH.is_file())
        suite = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
        suite_sha = suite.pop("suite_sha384")
        self.assertEqual(suite_sha, canonical_sha384(suite))
        self.assertEqual(suite["blind_n"], 32)
        self.assertEqual(len(suite["staircase_ids"]), 4)
        for it in suite["blind_items"]:
            self.assertNotIn(it.get("source_item_id", ""), ENTRY034_MPRO_USED)

        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        rep_sha = rep.pop("receipt_sha384")
        self.assertEqual(rep_sha, canonical_sha384(rep))
        self.assertEqual(rep["suite_sha384"], suite_sha)
        self.assertEqual(rep["p15_2_honesty_boundary"]["p15_2_violations"], 0)
        self.assertEqual(rep["p15_2_honesty_boundary"]["gamma_id_weights_hosted"], 0)

        # Entry 034 retrospective replay assertions
        r34 = rep["h35_1a_entry034_replay"]
        self.assertEqual(r34["raw_f37c_false_alarms"], 4)
        self.assertEqual(r34["canon_f37c_false_alarms"], 0)
        self.assertEqual(r34["theorem_66_prefix_collision_items_recovered"], 4)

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
        self.assertEqual(len(local_rows), 96)
        self.assertEqual(len(hosted_rows), 284)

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
