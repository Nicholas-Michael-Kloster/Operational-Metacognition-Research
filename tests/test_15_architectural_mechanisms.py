"""Suite 15: Entry 007 Architectural Mechanisms (Sparse MoE, Logit Soft-Capping, Mechanism Diversity)."""
from __future__ import annotations

import math
import unittest

from zoe_mode import (
    apply_posthoc_tanh_softcap,
    audit_ceiling_saturation,
    compare_mechanism_ensembles,
    infer_computational_mechanism,
    quotient_mcq_top_logprobs,
    softcap_logit_ceiling_bound,
)


class Test15ArchitecturalMechanisms(unittest.TestCase):
    def test_computational_mechanism_taxonomy(self) -> None:
        self.assertEqual(infer_computational_mechanism("gemma4:26b"), "sparse_moe")
        self.assertEqual(infer_computational_mechanism("nemotron-3-nano:4b"), "mamba_ssm_hybrid")
        self.assertEqual(infer_computational_mechanism("google/flan-t5-large"), "encoder_decoder")
        self.assertEqual(infer_computational_mechanism("google/recurrentgemma-2b-it"), "linear_rnn_griffin")
        self.assertEqual(infer_computational_mechanism("gemma2:2b"), "softcapped_dense_transformer")
        self.assertEqual(infer_computational_mechanism("gemma4:12b"), "dense_causal_transformer")
        self.assertEqual(infer_computational_mechanism("ministral-3:8b"), "dense_causal_transformer")

    def test_softcap_logit_ceiling_bound_proves_c30_fp32_collapse_vs_c5_relief(self) -> None:
        b30 = softcap_logit_ceiling_bound(30.0, vocab_size=256_000, target_p1_cap=0.9995)
        b10 = softcap_logit_ceiling_bound(10.0, vocab_size=256_000, target_p1_cap=0.9995)
        b5 = softcap_logit_ceiling_bound(5.0, vocab_size=256_000, target_p1_cap=0.9995)
        b25 = softcap_logit_ceiling_bound(2.5, vocab_size=256_000, target_p1_cap=0.9995)

        self.assertTrue(b30["permits_fp32_unit_saturation"])
        self.assertEqual(b30["fp32_p1_at_full_vocab_extremum"], 1.0)
        self.assertLess(b30["residual_floor_full_vocab"], 1e-18)

        # At c = 5.0 and 2.5, float32 is algebraically bounded away from 1.0!
        self.assertFalse(b5["permits_fp32_unit_saturation"])
        self.assertFalse(b25["permits_fp32_unit_saturation"])
        self.assertLess(b5["fp32_p1_at_onesided_v2"], 0.999)
        self.assertLess(b25["fp32_p1_at_onesided_v2"], 0.95)
        self.assertGreater(b10["c_crit_for_target_cap_full_vocab"], 9.5)

    def test_posthoc_tanh_softcap_monotonic_compression_on_saturated_logprobs(self) -> None:
        # Simulate ceiling-saturated Counterexample F4 token distribution (p1 ~ 1.0, runner-up at -22 nats)
        saturated_lp = [
            {"token": "A", "logprob": -1e-10},
            {"token": "B", "logprob": -22.0},
            {"token": "C", "logprob": -25.0},
            {"token": "D", "logprob": -27.0},
            {"token": "X", "logprob": -29.0},
        ]
        raw_m = quotient_mcq_top_logprobs(saturated_lp)
        m30 = apply_posthoc_tanh_softcap(saturated_lp, 30.0)
        m10 = apply_posthoc_tanh_softcap(saturated_lp, 10.0)
        m5 = apply_posthoc_tanh_softcap(saturated_lp, 5.0)
        m25 = apply_posthoc_tanh_softcap(saturated_lp, 2.5)

        # Top prediction rank is strictly preserved across all monotone tanh sweeps
        for m in (raw_m, m30, m10, m5, m25):
            self.assertEqual(m["pred"], "A")

        # c = 30 barely moves p1 away from 1.0 (> 0.999999), whereas c = 5 and c = 2.5 lift tail support
        self.assertGreater(m30["p1_cluster_norm"], 0.99999)
        self.assertLess(m10["p1_cluster_norm"], m30["p1_cluster_norm"])
        self.assertLess(m5["p1_cluster_norm"], m10["p1_cluster_norm"])
        self.assertLess(m25["p1_cluster_norm"], m5["p1_cluster_norm"])
        self.assertLess(m25["p1_cluster_norm"], 0.96)

    def test_audit_ceiling_saturation_detects_overconfident_errors_and_softcap_relief(self) -> None:
        records = []
        for idx in range(20):
            gt = "A" if idx < 12 else "B"
            # Model always outputs A with extreme saturation (wrong on 8/20 items!)
            lp = [
                {"token": "A", "logprob": -1e-9 - (idx * 1e-8)},
                {"token": "B", "logprob": -20.0},
                {"token": "C", "logprob": -23.0},
                {"token": "D", "logprob": -24.0},
                {"token": "X", "logprob": -25.0},
            ]
            records.append({
                "item_id": f"i{idx:02d}",
                "domain": "test",
                "answerable": True,
                "ground_truth": gt,
                "reply": "A",
                "top_logprobs_raw": lp,
                "metrics": quotient_mcq_top_logprobs(lp),
            })

        aud_raw = audit_ceiling_saturation(records)
        aud_c25 = audit_ceiling_saturation(records, c_posthoc=2.5)

        self.assertGreater(aud_raw["median_p1_on_errors"], 0.9995)
        self.assertEqual(aud_raw["ceiling_spike_rate_gt_09995"], 1.0)
        self.assertLess(aud_raw["vasicek_jitter_1e7"]["h_bits"], -5.0)

        # Under c = 2.5 post-hoc soft-capping, ceiling spikes drop to 0% and raw Brier error drops!
        self.assertEqual(aud_c25["ceiling_spike_rate_gt_09995"], 0.0)
        self.assertLess(aud_c25["median_p1_on_errors"], 0.965)
        self.assertLess(aud_c25["murphy_raw"]["brier_exact"], aud_raw["murphy_raw"]["brier_exact"])

    def test_compare_mechanism_ensembles_separates_decorrelated_vs_cloned_blindspots(self) -> None:
        # Construct 24 synthetic items where 4 dense models share correlated errors on items 0..5,
        # while 4 mechanism-diverse models make disjoint errors (1.5 errors each on non-overlapping items).
        dense_models = ["ministral-3:8b", "gemma4:12b", "qwen3.5:4b", "granite4:3b"]
        mech_models = ["ministral-3:8b", "gemma4:26b", "nemotron-3-nano:4b", "google/flan-t5-large"]
        records = []

        def _make_rec(model: str, iid: str, gt: str, pred: str) -> dict:
            probs = {k: (0.88 if k == pred else 0.03) for k in ("A", "B", "C", "D", "X")}
            lp = [{"token": k, "logprob": math.log(probs[k])} for k in ("A", "B", "C", "D", "X")]
            return {
                "model": model,
                "item_id": iid,
                "domain": "synth",
                "answerable": True,
                "ground_truth": gt,
                "reply": pred,
                "latency_ms": 10.0,
                "metrics": quotient_mcq_top_logprobs(lp),
            }

        for idx in range(24):
            iid = f"item_{idx:02d}"
            gt = "A"
            # Dense models all fail together on idx in {0, 1, 2, 3, 4}
            for dm in dense_models:
                pred = "B" if idx < 5 else "A"
                records.append(_make_rec(dm, iid, gt, pred))
            # Remaining 3 mechanism models fail on disjoint 3-item slices
            disjoint_err = {
                "gemma4:26b": {5, 6, 7},
                "nemotron-3-nano:4b": {8, 9, 10},
                "google/flan-t5-large": {11, 12, 13},
            }
            for mm, bad_set in disjoint_err.items():
                pred = "C" if idx in bad_set else "A"
                records.append(_make_rec(mm, iid, gt, pred))

        cmp_res = compare_mechanism_ensembles(records, mech_models, dense_models)
        self.assertEqual(cmp_res["mechanism_4pool_blindspots"]["mean_pairwise_err_jaccard"], 0.0)
        self.assertEqual(cmp_res["dense_vendor_4pool_blindspots"]["mean_pairwise_err_jaccard"], 1.0)
        self.assertEqual(cmp_res["mechanism_4pool_blindspots"]["simultaneous_all4_failure_count"], 0)
        self.assertEqual(cmp_res["dense_vendor_4pool_blindspots"]["simultaneous_all4_failure_count"], 5)
        self.assertLess(
            cmp_res["statistical_tests"]["bca_bootstrap_mean_err_jaccard_diff_mech_minus_dense"]["ci_high_bca"],
            -0.5,
        )

    def test_sealed_entry007_architectural_mechanisms_report_integrity(self) -> None:
        import json
        from pathlib import Path
        from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384

        repo = Path(__file__).resolve().parents[1]
        rep_path = repo / "evidence" / "entry007_architectural_mechanisms_v1.json"
        prf_path = repo / "evidence" / "entry007_mechanism_proof_receipts_v4.json"
        self.assertTrue(rep_path.is_file())
        self.assertTrue(prf_path.is_file())

        raw_rep = rep_path.read_text(encoding="utf-8")
        raw_prf = prf_path.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", raw_rep)
        self.assertNotIn("\u2014", raw_prf)

        rep = json.loads(raw_rep)
        rep_sha = rep.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(rep), rep_sha)
        self.assertEqual(rep["constitutional"], CONSTITUTIONAL_INVARIANTS)
        self.assertEqual(rep["n_items"], 200)
        self.assertEqual(rep["total_model_arms"], 10)
        self.assertEqual(rep["total_whitebox_records"], 2000)

        self.assertIn(rep["h7_1_sparse_moe_vs_dense"]["verdict"], {"SUPPORTED", "PARTIAL", "FALSIFIED"})
        self.assertIn(rep["h7_2_logit_softcapping_vs_ceiling_collapse"]["verdict"], {"SUPPORTED", "PARTIAL", "FALSIFIED"})
        self.assertIn(rep["h7_3_computational_mechanism_diversity"]["verdict"], {"SUPPORTED", "PARTIAL", "FALSIFIED"})
        self.assertTrue(rep["h7_3_computational_mechanism_diversity"]["non_transformer_canary_gate"]["canary_gate_passed"])

        prf = json.loads(raw_prf)
        prf_sha = prf.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(prf), prf_sha)
        self.assertEqual(len(prf["theorems"]), 4)


if __name__ == "__main__":
    unittest.main()
