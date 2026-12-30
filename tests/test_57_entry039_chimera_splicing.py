#!/usr/bin/env python3
"""Entry 039 Offline Verification Test Suite (Theorems 77-79 & Mid-Sentence
Chimera Splicing: Hybrid Mamba-2 SSM <-> Dense Transformer).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 77-79 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 digest (79 cumulative OMR proofs).
  2. Sealed Entry 039 report matches its canonical SHA-384 digest, verifies
     all 200 multi-sentence trajectories (50 items x 4 arms), records exact
     honest H39.1-H39.4 outcomes (including H39.1 falsification & H39.3/H39.4
     confirmations), explicit counterexamples F42a-F42d, and post-hoc Exit-Seam
     Mid-Integer Guillotine forensics.
  3. Privacy & hygiene lock: zero /home/ or /media/ leaks, zero U+2014 em dashes.
  4. Both Entry 039 publication figures exist and are non-empty PNGs.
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

PROOFS_PATH = EVIDENCE_DIR / "entry039_chimera_splicing_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry039_chimera_splicing_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry039_chimera_splicing_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry039_architecture_halbwachs.png"
SCORECARD_PNG = FIGURES_DIR / "entry039_chimera_scorecard.png"


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry039ChimeraSplicing(unittest.TestCase):
    def test_theorems_77_to_79_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 79)
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["all_zero_residual"])
            for k, v in (thm.get("symbolic_residuals") or {}).items():
                self.assertEqual(str(v), "0", f"Non-zero residual in {thm['id']}.{k}: {v}")

    def test_report_sha384_hypotheses_counterexamples_and_forensics(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        raw = REPORT_PATH.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw)
        self.assertNotIn("/home/", raw)
        self.assertNotIn("/media/", raw)

        doc = json.loads(raw)
        saved = doc.pop("report_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertEqual(int(doc["total_trajectories"]), 200)
        self.assertEqual(int(doc["benchmark"]["n_items"]), 50)

        arms = doc["arm_summaries"]
        self.assertEqual(int(arms["standalone_ssm"]["correct_count"]), 38)
        self.assertEqual(int(arms["standalone_dense"]["correct_count"]), 48)
        self.assertEqual(int(arms["chimera_active"]["correct_count"]), 34)
        self.assertEqual(int(arms["chimera_random_ctrl"]["correct_count"]), 34)
        self.assertLess(float(arms["chimera_active"]["global_donor_fraction_rho"]), 0.12)

        hyps = doc["hypotheses"]
        h1 = hyps["H39_1_active_chimera_lift_vs_ssm"]
        self.assertFalse(h1["passed_directional"])
        self.assertEqual(h1["wins_losses"], [1, 5])

        h2 = hyps["H39_2_active_dominates_matched_random_ctrl"]
        self.assertEqual(h2["wins_losses"], [6, 6])
        self.assertLess(int(h2["active_collateral_breakages"]), int(h2["random_collateral_breakages"]))

        h3 = hyps["H39_3_split_brain_continuation_shock"]
        self.assertTrue(h3["passed_shock_detected"])
        self.assertGreater(float(h3["pooled"]["mean_shock_delta_phi4"]), 0.10)
        self.assertLess(float(h3["pooled"]["shock_delta_phi4_perm_p"]), 0.001)
        self.assertGreater(float(h3["pooled"]["mean_shock_delta_entropy_bits"]), 0.50)

        h4 = hyps["H39_4_compute_pareto_vs_http_reprefill"]
        self.assertTrue(h4["passed_ideal_token_pareto"])
        self.assertTrue(h4["wall_clock_beats_dense"])
        self.assertLess(float(h4["kappa_tok_beta0"]), 0.65)
        self.assertLess(float(h4["kappa_wall_real"]), 0.65)

        self.assertEqual([c["id"] for c in doc["counterexamples"]], ["F42a", "F42b", "F42c", "F42d"])
        f42b = next(c for c in doc["counterexamples"] if c["id"] == "F42b")
        self.assertLess(float(f42b["perm_p_phi4"]), 0.01)
        f42d = next(c for c in doc["counterexamples"] if c["id"] == "F42d")
        self.assertGreater(float(f42d["lexical_prose_fraction"]), 0.80)

        ph = doc["post_hoc_forensics"]["mid_integer_guillotine_exit_seam"]
        self.assertEqual(int(ph["pooled_ssm_solved_with_digit_exit_broken"]), 10)
        self.assertEqual(int(ph["pooled_ssm_solved_without_digit_exit_broken"]), 1)
        self.assertLess(float(ph["pooled_fisher_exact_two_sided_p"]), 0.01)
        self.assertLess(float(ph["perm_p_digit_vs_clean_phi4"]), 0.005)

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
        self.assertEqual(len(rows), 200)
        for p in (ARCH_PNG, SCORECARD_PNG):
            self.assertTrue(p.is_file(), f"Missing figure {p}")
            self.assertGreater(p.stat().st_size, 20_000)


if __name__ == "__main__":
    unittest.main()
