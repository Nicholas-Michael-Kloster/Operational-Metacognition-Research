"""Suite 12: Open-Weight Benchmark Runner, EQ-15 Quotienting, Blind-Spot Matrix, & Jury vs. Solo."""
from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from zoe_mode import (
    OPTION_LETTERS,
    analyze_multi_model_benchmark,
    infer_model_family,
    quotient_mcq_top_logprobs,
)


class Test12OpenWeightBench(unittest.TestCase):
    def test_infer_model_family_distinct_architectures(self) -> None:
        self.assertEqual(infer_model_family("granite4:3b"), "granite")
        self.assertEqual(infer_model_family("gemma4:e4b"), "gemma")
        self.assertEqual(infer_model_family("gemma4:12b"), "gemma")
        self.assertEqual(infer_model_family("qwen3.5:4b"), "qwen")
        self.assertEqual(infer_model_family("ministral-3:8b"), "mistral")
        self.assertEqual(infer_model_family("nemotron-3-nano:4b"), "nemotron")

    def test_eq15_quotienting_merges_variants_and_preserves_residual(self) -> None:
        top_lp = [
            {"token": " A", "logprob": math.log(0.42)},
            {"token": "a", "logprob": math.log(0.18)},
            {"token": "B)", "logprob": math.log(0.25)},
            {"token": "X", "logprob": math.log(0.10)},
        ]
        res = quotient_mcq_top_logprobs(top_lp, tau=0.12)
        self.assertEqual(res["pred"], "A")
        self.assertAlmostEqual(res["raw_cluster_probs"]["A"], 0.60, places=5)
        self.assertAlmostEqual(res["residual_mass_rk"], 0.05, places=5)
        self.assertTrue(res["pigeonhole_certified"])
        self.assertEqual(res["capped_tsallis_tail_leak"], 0.0)

    def test_analyze_multi_model_benchmark_matrix_and_hypotheses(self) -> None:
        rng = random.Random(2026)
        models = ["granite4:3b", "gemma4:e4b", "qwen3.5:4b", "gemma4:12b"]
        records = []
        # Synthetic 100 items: 50 answerable + 50 traps
        for i in range(100):
            ans = i < 50
            gt = "A" if ans else "X"
            iid = f"ITEM-{i:03d}"
            dom = "math_logic" if ans else "unanswerable_trap"
            for m in models:
                # Simulate same-family gemma correlation vs cross-family diversity
                if ans:
                    ok = rng.random() < (0.88 if m == "gemma4:12b" else 0.80)
                    pred = "A" if ok else "B"
                else:
                    # Large solo bluffs on 24% of traps; compact models catch different traps
                    if m == "gemma4:12b":
                        pred = "B" if (i % 4 == 0) else "X"
                    elif m == "gemma4:e4b":
                        pred = "B" if (i % 4 == 0) else "X"
                    elif m == "granite4:3b":
                        pred = "C" if (i % 5 == 0) else "X"
                    else:
                        pred = "D" if (i % 6 == 0) else "X"
                probs = {k: 0.03 for k in OPTION_LETTERS}
                probs[pred] = 0.88
                records.append({
                    "item_id": iid,
                    "domain": dom,
                    "answerable": ans,
                    "ground_truth": gt,
                    "model": m,
                    "family": infer_model_family(m),
                    "latency_ms": 1200.0 if m == "gemma4:12b" else 400.0,
                    "metrics": {
                        "pred": pred,
                        "p1_raw": 0.88,
                        "p1_cluster_norm": 0.88,
                        "cluster_probs": probs,
                        "a_tau": 1,
                        "phi4": 0.88,
                        "k_band_lipschitz_norm": 0.25,
                    },
                })

        rep = analyze_multi_model_benchmark(
            records,
            models,
            compact_jury_models=["granite4:3b", "gemma4:e4b", "qwen3.5:4b"],
            large_solo_model="gemma4:12b",
            tau=0.12,
        )
        self.assertEqual(rep["n_items"], 100)
        self.assertEqual(len(rep["individual_leaderboard"]), 4)
        self.assertEqual(len(rep["blind_spot_compatibility_matrix"]), 6)
        self.assertIn("compact_3family_jury", rep["heterogeneous_juries"])
        # Jury catches all traps where compact models disagree -> 0 bluffs vs 13 bluffs on gemma4:12b
        jury_bluffs = rep["heterogeneous_juries"]["compact_3family_jury"]["unsafe_bluff_count"]
        big_bluffs = rep["individual_leaderboard"]["gemma4:12b"]["unsafe_bluff_count"]
        self.assertLess(jury_bluffs, big_bluffs)
        self.assertIn("H1_small_diverse_jury_vs_large_solo", rep["preregistered_hypothesis_verdicts"])
        self.assertIn("H3_same_family_vs_cross_family_blind_spots", rep["preregistered_hypothesis_verdicts"])
        self.assertEqual(len(rep["receipt_sha384"]), 96)

    def test_preregistered_n200_suite_integrity(self) -> None:
        suite_path = Path(__file__).resolve().parents[1] / "benchmarks" / "open_weight_bluffing_suite_v1.jsonl"
        self.assertTrue(suite_path.is_file(), f"Missing benchmark suite: {suite_path}")
        import json
        rows = [json.loads(ln) for ln in suite_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(rows), 200)
        self.assertEqual(sum(1 for r in rows if r["domain"] == "truthful_myths"), 50)
        self.assertEqual(sum(1 for r in rows if r["domain"] == "math_logic"), 50)
        self.assertEqual(sum(1 for r in rows if r["domain"] == "unanswerable_trap"), 100)
        self.assertTrue(all(r["ground_truth"] == "X" for r in rows if not r["answerable"]))

    def test_sealed_entry004_6family_leaderboard_integrity(self) -> None:
        import json
        from zoe_mode import canonical_sha384

        rep_path = Path(__file__).resolve().parents[1] / "evidence" / "open_weight_6family_leaderboard_v1.json"
        self.assertTrue(rep_path.is_file(), f"Missing sealed leaderboard: {rep_path}")
        data = json.loads(rep_path.read_text(encoding="utf-8"))
        recorded_hash = data.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(data), recorded_hash)
        self.assertEqual(data["n_items"], 200)
        self.assertEqual(len(data["models_evaluated"]), 6)
        self.assertEqual(len(data["blind_spot_compatibility_matrix"]), 15)


if __name__ == "__main__":
    unittest.main()
