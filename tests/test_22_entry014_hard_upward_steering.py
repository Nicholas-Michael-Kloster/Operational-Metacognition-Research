"""Test Suite 22: Entry 014 N=300 Hard Math, Code-CFG, & Multi-Hop Logic Upward Steering."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import unittest

from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384

REPO_ROOT = Path(__file__).resolve().parents[1]
SUITE_300 = REPO_ROOT / "benchmarks" / "hard_math_code_logic_300_v1.jsonl"
PROOF_RECEIPTS = REPO_ROOT / "evidence" / "entry014_power_proof_receipts_v1.json"
ENTRY014_JSON = REPO_ROOT / "evidence" / "entry014_hard_upward_steering_v1.json"


class TestEntry014HardUpwardSteering(unittest.TestCase):
    def test_benchmark_300_balance_and_structure(self) -> None:
        self.assertTrue(SUITE_300.exists())
        rows = [json.loads(line) for line in SUITE_300.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 300)

        domains = Counter(r["domain"] for r in rows)
        self.assertEqual(
            domains,
            {
                "hard_math_modular_prob": 100,
                "hard_code_cfg_trace": 100,
                "hard_logic_multihop": 100,
            },
        )
        answers = Counter(r["ground_truth"] for r in rows)
        self.assertEqual(answers, {"A": 60, "B": 60, "C": 60, "D": 60, "X": 60})
        answerable_cnt = sum(1 for r in rows if r["answerable"])
        self.assertEqual(answerable_cnt, 240)

    def test_power_proof_receipts_three_theorems_zero_residual(self) -> None:
        self.assertTrue(PROOF_RECEIPTS.exists())
        doc = json.loads(PROOF_RECEIPTS.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 014")
        self.assertTrue(doc["all_zero_residual_verified"])
        self.assertEqual(len(doc["theorems"]), 3)
        for thm in doc["theorems"]:
            self.assertTrue(thm["verified"])
        recorded_sha = doc.pop("receipt_sha384")
        # JSON serializes int keys in zero_loss_exact_p_values as strings; restore int keys to verify pre-registered SHA-384
        doc["theorems"][0]["zero_loss_exact_p_values"] = {
            int(k): v for k, v in doc["theorems"][0]["zero_loss_exact_p_values"].items()
        }
        self.assertEqual(canonical_sha384(doc), recorded_sha)

    def test_entry014_sealed_verdicts_and_counterexample_f8(self) -> None:
        self.assertTrue(ENTRY014_JSON.exists())
        doc = json.loads(ENTRY014_JSON.read_text(encoding="utf-8"))
        self.assertEqual(doc["entry"], "Entry 014")
        for key, val in CONSTITUTIONAL_INVARIANTS.items():
            self.assertEqual(doc["constitutional"][key], val)
        self.assertEqual(doc["constitutional"]["external_actions"], 0)
        self.assertEqual(doc["ollama_models_left_in_ram_at_exit"], [])

        h1 = doc["h14_1_high_power_upward_steering"]
        self.assertEqual(h1["verdict"], "SUPPORTED")
        self.assertEqual(h1["unsteered_26b_correct"], 161)
        self.assertEqual(h1["steered_26b_correct"], 212)
        self.assertEqual(h1["net_correct_gained"], 51)
        self.assertEqual(h1["rescues_n10"], 58)
        self.assertEqual(h1["losses_n01"], 7)
        self.assertEqual(h1["no_trade_silent_count"], 78)
        self.assertGreaterEqual(h1["no_trade_silent_pct"], 25.0)
        self.assertTrue(h1["theorem_p14_2_empirical_audit"]["p14_2_positive_lift_condition_satisfied"])

        # Counterexample F8: 0/7 losses had gpt-oss:20b wrong; 6/7 came from unweighted 50/50 qwen3-coder:30b dilution
        losses = [fl for fl in h1["flip_ledger"] if fl["effect"] == "LOST_CORRECT"]
        self.assertEqual(len(losses), 7)
        self.assertEqual(sum(1 for fl in losses if fl["gptoss20b"] != fl["ground_truth"]), 0)
        self.assertEqual(
            sum(1 for fl in losses if fl["gptoss20b"] == fl["ground_truth"] and fl["qwen30b"] != fl["ground_truth"]),
            6,
        )

        # Preserved honest verdicts for H14.2, H14.3, H14.4
        self.assertEqual(doc["h14_2_within_family_notrade_zero_harm"]["verdict"], "FALSIFIED")
        self.assertEqual(doc["h14_2_within_family_notrade_zero_harm"]["net_flips"], -1)
        self.assertEqual(doc["h14_3_ood_blind_26b_tomography"]["verdict"], "PARTIAL")
        self.assertGreaterEqual(doc["h14_3_ood_blind_26b_tomography"]["conformal_95_coverage_on_26b"], 0.93)
        self.assertEqual(doc["h14_4_cross_family_blindspot_orthogonality"]["verdict"], "FALSIFIED")
        self.assertEqual(doc["h14_4_cross_family_blindspot_orthogonality"]["blindspots_caught_with_qwen30b_orth"], 58)
        self.assertEqual(doc["multiple_testing_holm_bonferroni"]["holm_fwer_rejections"], 5)

        recorded_sha = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), recorded_sha)


if __name__ == "__main__":
    unittest.main()
