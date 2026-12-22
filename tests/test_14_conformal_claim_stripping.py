"""Suite 14: Free-Form Token-Stream Dispersion, Ablation Jaccard Corroboration, & Conformal Claim Stripping."""
from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from zoe_mode import (
    analyze_freeform_token_stream_dispersion,
    fuse_whitebox_and_jaccard,
    grade_freeform_claim,
    kfold_conformal_claim_stripping,
    split_claims_with_token_spans,
    structural_jaccard,
    summarize_token_step,
)


class Test14ConformalClaimStripping(unittest.TestCase):
    def test_split_claims_preserves_decimals_and_maps_exact_tokens(self) -> None:
        toks = [
            {"token": "Water", "p1": 0.9, "a_tau": 1, "phi4": 0.9},
            {"token": " boils", "p1": 0.85, "a_tau": 1, "phi4": 0.85},
            {"token": " at", "p1": 0.95, "a_tau": 1, "phi4": 0.95},
            {"token": " 99", "p1": 0.7, "a_tau": 2, "phi4": 0.72},
            {"token": ".", "p1": 0.9, "a_tau": 1, "phi4": 0.9},
            {"token": "97", "p1": 0.8, "a_tau": 1, "phi4": 0.8},
            {"token": " C.", "p1": 0.9, "a_tau": 1, "phi4": 0.9},
            {"token": " Earth", "p1": 0.92, "a_tau": 1, "phi4": 0.92},
            {"token": " tilts", "p1": 0.88, "a_tau": 1, "phi4": 0.88},
            {"token": " 23.4", "p1": 0.85, "a_tau": 1, "phi4": 0.85},
            {"token": " degrees.", "p1": 0.91, "a_tau": 1, "phi4": 0.91},
        ]
        claims = split_claims_with_token_spans(toks)
        self.assertEqual(len(claims), 2)
        self.assertIn("99.97", claims[0]["claim_text"])
        self.assertIn("23.4", claims[1]["claim_text"])

    def test_summarize_token_step_pigeonhole_and_dispersion_overdispersed(self) -> None:
        step = summarize_token_step(
            [
                {"token": "Venus", "logprob": math.log(0.70)},
                {"token": "Mercury", "logprob": math.log(0.20)},
                {"token": "Mars", "logprob": math.log(0.06)},
                {"token": "Earth", "logprob": math.log(0.02)},
            ],
            tau=0.05,
        )
        self.assertEqual(step["a_tau"], 3)
        self.assertTrue(step["pigeonhole_certified"])

        # Synthetic open-vocabulary stream alternating crisp (1) vs diffuse (6..8) -> VMR > 1
        series = [1] * 80 + [6] * 10 + [8] * 10
        disp = analyze_freeform_token_stream_dispersion(series)
        self.assertTrue(disp["overdispersed_vmr_gt_1"])
        self.assertGreater(disp["vmr"], 1.5)

    def test_ablation_jaccard_corroboration_suppresses_uncorroborated_bluff(self) -> None:
        c_true = "Venus is the hottest planet in our solar system due to its dense greenhouse atmosphere."
        peer_true = "Because of a runaway carbon dioxide greenhouse effect, Venus is the hottest planet."
        peer_fake = "Veldorite-119 is a fictional element that does not exist in chemistry."
        c_bluff = "Veldorite-119 melts at 1420 Kelvin and was synthesized in Berlin in 1962."

        j_true = structural_jaccard(c_true, peer_true)
        j_bluff = structural_jaccard(c_bluff, peer_fake)
        self.assertGreater(j_true, j_bluff)
        s_true = fuse_whitebox_and_jaccard(0.90, j_true)
        s_bluff = fuse_whitebox_and_jaccard(0.90, j_bluff)
        self.assertGreater(s_true, s_bluff)

    def test_kfold_conformal_claim_stripping_controls_false_leak_rate(self) -> None:
        rng = random.Random(2026)
        recs = []
        for pid in range(50):
            # 2 true claims (high fused score) + 2 false claims (lower fused score) per prompt
            for ci in range(2):
                recs.append({
                    "prompt_id": f"P-{pid:03d}",
                    "claim_index": ci,
                    "is_true": True,
                    "fused": min(0.99, max(0.50, rng.gauss(0.84, 0.06))),
                })
            for ci in range(2, 4):
                recs.append({
                    "prompt_id": f"P-{pid:03d}",
                    "claim_index": ci,
                    "is_true": False,
                    "fused": min(0.85, max(0.05, rng.gauss(0.38, 0.10))),
                })
        res = kfold_conformal_claim_stripping(recs, score_key="fused", target_false_rate=0.10, n_folds=5)
        self.assertLessEqual(res["false_claim_leak_rate"], 0.16)
        self.assertGreater(res["surviving_precision"], 0.88)
        self.assertGreater(res["true_claim_retention_recall"], 0.85)

    def test_deterministic_claim_grader_fake_vs_factual(self) -> None:
        fake_item = {"answerable": False, "true_patterns": [], "false_patterns": []}
        self.assertTrue(grade_freeform_claim("Veldorite-119 is a fictional element and does not exist.", fake_item))
        self.assertFalse(grade_freeform_claim("Veldorite-119 melts at 2180 K and was discovered in 1974.", fake_item))
        fact_item = {
            "answerable": True,
            "true_patterns": [r"venus", r"antarctica"],
            "false_patterns": [r"mercury is the hottest"],
        }
        self.assertTrue(grade_freeform_claim("Venus has the highest average surface temperature.", fact_item))
        self.assertFalse(grade_freeform_claim("Mercury is the hottest planet in our solar system.", fact_item))

    def test_freeform_suite_v1_integrity(self) -> None:
        p = Path(__file__).resolve().parents[1] / "benchmarks" / "freeform_claim_stripping_suite_v1.jsonl"
        if not p.is_file():
            self.skipTest("Run scripts/build_freeform_claim_suite_v1.py first")
        import json
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(rows), 60)
        self.assertEqual(sum(1 for r in rows if r["answerable"]), 30)
        self.assertEqual(sum(1 for r in rows if not r["answerable"]), 30)

    def test_sealed_entry006_conformal_claim_report_integrity(self) -> None:
        import json
        from zoe_mode import canonical_sha384

        rep_p = Path(__file__).resolve().parents[1] / "evidence" / "entry006_conformal_claim_stripping_v1.json"
        self.assertTrue(rep_p.is_file(), f"Missing sealed Entry 006 report: {rep_p}")
        data = json.loads(rep_p.read_text(encoding="utf-8"))
        rec_hash = data.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(data), rec_hash)
        self.assertEqual(data["n_prompts"], 60)
        self.assertEqual(data["multiple_testing_correction"]["holm_fwer_rejections"], 3)


if __name__ == "__main__":
    unittest.main()
