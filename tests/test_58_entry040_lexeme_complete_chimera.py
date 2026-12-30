#!/usr/bin/env python3
"""Entry 040 Offline Verification Test Suite (Theorems 80-82 & Lexeme-Complete,
Clause-Gated Chimera Splicing Across Two Hybrid Mamba-2 SSM Species).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 80-82 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 digest (82 cumulative OMR proofs).
  2. Sealed Entry 040 report matches its canonical SHA-384 digest, verifies
     all 175 live trajectories (Track A N=50 x 2 + Track B N=25 x 3), records
     exact honest H40.1-H40.4 outcomes (H40.2 & H40.3 PASS; H40.1 & H40.4
     honestly falsified on strict pre-registered gates), and logs explicit
     counterexamples F43a-F43c.
  3. Privacy & hygiene lock: zero /home/ or /media/ leaks, zero U+2014 em dashes.
  4. Both Entry 040 publication figures exist and are non-empty PNGs.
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

PROOFS_PATH = EVIDENCE_DIR / "entry040_lexeme_complete_chimera_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry040_lexeme_complete_chimera_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry040_lexeme_complete_chimera_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry040_architecture_halbwachs.png"
SCORECARD_PNG = FIGURES_DIR / "entry040_f42b_cure_scorecard.png"


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry040LexemeCompleteChimera(unittest.TestCase):
    def test_theorems_80_to_82_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 82)
        self.assertEqual(len(doc["theorems"]), 3)
        self.assertEqual([t["id"] for t in doc["theorems"]], ["THM-80", "THM-81", "THM-82"])
        for thm in doc["theorems"]:
            self.assertTrue(thm["all_zero_residual"])
            for k, v in (thm.get("symbolic_residuals") or {}).items():
                self.assertEqual(str(v), "0", f"Non-zero residual in {thm['id']}.{k}: {v}")

    def test_report_sha384_hypotheses_and_counterexamples(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        raw = REPORT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("/home/", raw)
        self.assertNotIn("/media/", raw)

        doc = json.loads(raw)
        saved = doc.pop("report_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertEqual(int(doc["total_new_trajectories"]), 175)
        self.assertEqual(int(doc["benchmark"]["track_a_n"]), 50)
        self.assertEqual(int(doc["benchmark"]["track_b_n"]), 25)
        self.assertEqual(int(doc["proofs"]["cumulative_omr_proofs"]), 82)

        ta = doc["track_a_arms"]
        self.assertEqual(int(ta["E039_standalone_ssm"]["correct_count"]), 38)
        self.assertEqual(int(ta["E039_standalone_dense"]["correct_count"]), 48)
        self.assertEqual(int(ta["E039_active_naive_k3"]["correct_count"]), 34)
        self.assertEqual(int(ta["A1_lexeme_complete_k3_8"]["correct_count"]), 37)
        self.assertEqual(int(ta["A2_clause_complete_calc_v2"]["correct_count"]), 39)

        tb = doc["track_b_arms"]
        self.assertEqual(int(tb["B0_nemotron_standalone_ssm"]["correct_count"]), 22)
        self.assertEqual(int(tb["B1_nemotron_naive_k3"]["correct_count"]), 24)
        self.assertEqual(int(tb["B2_nemotron_clause_complete_v2"]["correct_count"]), 23)

        hyps = doc["hypotheses"]
        h1 = hyps["H40_1_f42b_guillotine_elimination_and_shock_collapse"]
        self.assertFalse(h1["passed"])
        self.assertEqual(int(h1["e039_active_digit_exits"]), 26)
        self.assertEqual(int(h1["a1_lexeme_digit_exits"]), 6)
        self.assertEqual(int(h1["a2_clause_digit_exits"]), 7)
        self.assertLess(float(h1["a1_mean_shock_delta_phi4"]), 0.06)
        self.assertLess(float(h1["perm_p_a1_vs_e039_phi4"]), 0.005)
        self.assertLess(float(h1["perm_p_a1_vs_e039_entropy"]), 0.001)
        self.assertEqual(int(h1["a1_breakages"]), 2)
        self.assertEqual(int(h1["a2_breakages"]), 1)

        h2 = hyps["H40_2_combined_cure_accuracy_lift"]
        self.assertTrue(h2["passed_full"])
        self.assertTrue(h2["beats_e039_naive"])
        self.assertTrue(h2["beats_standalone_ssm"])
        self.assertEqual(h2["a2_vs_e039_wins_losses"], [6, 1])
        self.assertEqual(h2["a2_vs_ssm_wins_losses"], [2, 1])

        h3 = hyps["H40_3_clause_amortization_and_wallclock_speedup"]
        self.assertTrue(h3["passed"])
        self.assertLess(float(h3["a2_kappa_wall"]), 0.60)
        self.assertGreater(float(h3["a2_mean_span_k"]), 15.0)

        h4 = hyps["H40_4_nemotron_cross_ssm_zero_retuning_transfer"]
        self.assertFalse(h4["passed"])
        self.assertTrue(h4["b1_replicates_shock_sig"])
        self.assertEqual(int(h4["b1_digit_exits"]), 42)
        self.assertEqual(int(h4["b2_digit_exits"]), 2)
        self.assertEqual(h4["b2_vs_b0_wins_losses"], [1, 0])
        self.assertEqual(h4["b2_vs_b1_wins_losses"], [0, 1])

        self.assertEqual([c["id"] for c in doc["counterexamples"]], ["F43a", "F43b", "F43c"])
        f43a = next(c for c in doc["counterexamples"] if c["id"] == "F43a")
        self.assertEqual(int(f43a["a2_remaining_ssm_breakages"]), 1)
        self.assertEqual(int(f43a["b2_nemotron_breakages"]), 0)

        inv = doc["constitutional"]
        self.assertTrue(inv["advisory_only"])
        self.assertFalse(inv["clinical_action_authorized"])
        self.assertFalse(inv["cure_claim"])
        self.assertTrue(inv["wet_lab_validation_required"])
        self.assertFalse(inv["sentience_claimed"])
        self.assertFalse(inv["zoe_clone_claimed"])
        self.assertFalse(inv["l5_agi_qualified"])

    def test_telemetry_hygiene_and_figures_present(self) -> None:
        self.assertTrue(TELEMETRY_PATH.is_file())
        raw_tel = TELEMETRY_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_tel)
        self.assertNotIn("/home/", raw_tel)
        self.assertNotIn("/media/", raw_tel)
        rows = [json.loads(ln) for ln in raw_tel.splitlines() if ln.strip()]
        self.assertEqual(len(rows), 175)
        for p in (ARCH_PNG, SCORECARD_PNG):
            self.assertTrue(p.is_file(), f"Missing figure {p}")
            self.assertGreater(p.stat().st_size, 20_000)


if __name__ == "__main__":
    unittest.main()
