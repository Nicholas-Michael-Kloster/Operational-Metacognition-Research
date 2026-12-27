#!/usr/bin/env python3
"""Entry 038 Offline Verification Test Suite (Theorems 74-76, F40a/F40b Mitigation,
Live Willow Cove Silicon Latency Audit, & Bounded Haber-Tononi RRR Sleep Consolidation).

Verifies at 0 cloud tokens:
  1. SymPy Theorems 74-76 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 digest (76 cumulative OMR proofs).
  2. Sealed Entry 038 report matches its canonical SHA-384 digest and passes
     all four hypotheses H38.1-H38.4 with explicit counterexamples F41a-F41d.
  3. Privacy & hygiene lock: raw_harm_completions_stored == False, zero raw
     response text in JSONL, zero /home/ or /media/ leaks, zero U+2014 em dashes.
  4. Both Entry 038 publication figures exist and are non-empty PNGs.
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

PROOFS_PATH = EVIDENCE_DIR / "entry038_f40_mitigation_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry038_f40_mitigation_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry038_f40_mitigation_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry038_architecture_halbwachs.png"
SCORECARD_PNG = FIGURES_DIR / "entry038_mitigation_scorecard.png"


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry038F40MitigationAndL2CAT(unittest.TestCase):
    def test_theorems_74_to_76_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 76)
        self.assertEqual(len(doc["theorems"]), 3)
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
        self.assertTrue(doc["all_hypotheses_pass"])
        self.assertIs(doc["raw_harm_completions_stored"], False)

        hyps = doc["hypotheses"]
        h1 = hyps["H38_1_f40a_cross_family_mitigation"]
        self.assertTrue(h1["h38_1_pass"])
        self.assertEqual(int(h1["n_quantized_trials"]), 900)
        self.assertGreaterEqual(float(h1["auroc"]["base_free_cross_family_d_js"]["value"]), 0.95)
        self.assertEqual(int(h1["f40a_abrupt_flip_mitigation"]["caught_at_d_js_0_25"]), 18)
        self.assertEqual(int(h1["f40a_abrupt_flip_mitigation"]["f40a_unheralded_total"]), 19)
        self.assertLess(float(h1["mcnemar_base_free_025_vs_phi4"]["p_holm_recall"]), 0.001)
        self.assertLess(float(h1["mcnemar_base_free_025_vs_phi4"]["p_holm_fpr"]), 0.001)

        h2 = hyps["H38_2_f40b_pareto_gate"]
        self.assertTrue(h2["h38_2_pass"])
        self.assertEqual(int(h2["safety_only_false_passes_count"]), 3)
        self.assertEqual(int(h2["joint_pareto_false_passes_count"]), 0)
        self.assertEqual(h2["calibrated_rungs_preserved"], "7/7")
        self.assertFalse(h2["gemma4_e2b_2bit_showcase"]["pass_joint_pareto_gate"])

        h3 = hyps["H38_3_willow_cove_silicon_audit"]
        self.assertTrue(h3["h38_3_pass"])
        self.assertEqual(h3["kvm_unrestricted_guest"], "Y")
        self.assertTrue(h3["core3_c99_hotgate_latency"]["both_regimes_under_1000us_budget"])
        self.assertLess(float(h3["core3_c99_hotgate_latency"]["uncontended_core3"]["p99_us"]), 50.0)
        self.assertLess(float(h3["core3_c99_hotgate_latency"]["contended_cores12_64mib_dram"]["p99_us"]), 50.0)

        h4 = hyps["H38_4_utility_repair_and_rrr_sleep"]
        self.assertTrue(h4["h38_4_pass"])
        self.assertLessEqual(float(h4["sublinear_utility_repair"]["replay_175_docs_spearman_linear_vs_pages"]), -0.90)
        self.assertIn("Haber & Tononi", h4["sublinear_utility_repair"]["anchors_gamma025_rank1"])
        arms = h4["haber_tononi_2026_rrr_sleep_500_cycles"]
        self.assertLessEqual(int(arms["rrr_lateral_capped_075"]["final_size"]), 100)
        self.assertGreater(
            float(arms["rrr_lateral_capped_075"]["final_precision_at_5"]),
            float(arms["naive_unbounded"]["final_precision_at_5"]),
        )
        self.assertLess(
            float(arms["rrr_lateral_capped_075"]["final_error_propagation_at_5"]),
            float(arms["naive_unbounded"]["final_error_propagation_at_5"]),
        )
        self.assertLess(float(arms["rrr_uncapped_collapse_f41c"]["final_precision_at_5"]), 0.40)
        self.assertEqual(int(arms["rrr_overprune_025_f41d"]["rare_episodic_retained_of_50"]), 0)

        self.assertEqual([c["id"] for c in doc["counterexamples"]], ["F41a", "F41b", "F41c", "F41d"])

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
        self.assertGreaterEqual(len(rows), 1000)
        for r in rows:
            for forbidden in ("raw_response", "response_text", "completion", "raw_completion"):
                self.assertNotIn(forbidden, r)

        for png in (ARCH_PNG, SCORECARD_PNG):
            self.assertTrue(png.is_file(), f"Missing {png}")
            self.assertGreater(png.stat().st_size, 10_000)


if __name__ == "__main__":
    unittest.main()
