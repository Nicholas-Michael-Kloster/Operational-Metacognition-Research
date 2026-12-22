"""Suite 16: Entry 008 Epistemic Binary Analysis & Behavioral Tomography (Ablation-Core x Zoe Spine)."""
from __future__ import annotations

import math
import unittest

from zoe_mode import (
    RegionEffectFirewall,
    audit_freeform_pivot_dispersion,
    build_competence_weighted_jury_arm,
    classify_epistemic_signature_conformal,
    competence_weighted_thm15_dk,
    cooper_harvey_kennedy_dominators,
    edmonds_karp_epistemic_min_cut,
    estimate_moe_effective_capacity_theta,
    evaluate_digital_twin_guardrail_residuals,
    extract_scale_trajectory_features,
    fit_and_predict_blind_scale_tomography,
    graph_dirichlet_energy,
    graph_shift_polynomial_filter,
    inverse_brier_competence_weights,
    masked_regime_anchor_scan,
    match_cross_scale_homolog,
    quotient_mcq_top_logprobs,
    shapiro_crux_divide_and_query,
    spearman_rank_correlation,
    subtract_syntax_glue_tokens,
    zuse_semiring_fold_chain,
)


class Test16EpistemicReTomography(unittest.TestCase):
    def test_stage0_syntax_glue_subtractor_recovers_pivot_overdispersion(self) -> None:
        # 80% deterministic syntax glue (A_tau = 1) + 20% overdispersed semantic pivots (A_tau in {1, 5})
        tokens = []
        a_taus = []
        for idx in range(50):
            if idx % 5 == 0:
                tokens.append(f"Xylarite{idx}")
                a_taus.append(5 if (idx % 10 == 0) else 1)
            else:
                tokens.append("the")
                a_taus.append(1)

        res = subtract_syntax_glue_tokens(tokens, a_taus)
        self.assertEqual(res["n_pivots_retained"], 10)
        self.assertEqual(res["n_glue_subtracted"], 40)
        # Diluted full-stream VMR < 1.0 or much lower, while retained pivot stream VMR > 1.3!
        self.assertGreater(
            res["pivot_stream_dispersion"]["vmr"],
            res["full_stream_dispersion"]["vmr"],
        )
        self.assertGreater(res["pivot_stream_dispersion"]["vmr"], 1.30)

    def test_stage1_dominators_zuse_fold_edmonds_karp_min_cut_and_gso_filter(self) -> None:
        nodes = ["SOURCE", "N1", "N2", "CRUX", "P1", "P2", "SINK"]
        edges = [
            ("SOURCE", "N1", 0.96),
            ("N1", "N2", 0.95),
            ("N2", "CRUX", 0.22),  # True epistemic bottleneck
            ("CRUX", "P1", 0.70),
            ("CRUX", "P2", 0.65),
            ("P1", "SINK", 0.80),
            ("P2", "SINK", 0.75),
        ]
        folded = zuse_semiring_fold_chain(nodes, edges, fold_capacity_floor=0.90)
        self.assertGreaterEqual(folded["folded_node_count"], 1)

        doms = cooper_harvey_kennedy_dominators("SOURCE", nodes, edges)
        self.assertEqual(doms["CRUX"], "N2")
        self.assertEqual(doms["SINK"], "CRUX")

        cut = edmonds_karp_epistemic_min_cut(nodes, edges)
        self.assertAlmostEqual(cut["max_flow"], 0.22, places=6)
        self.assertEqual(cut["max_flow_min_cut_duality_residual"], 0.0)
        self.assertEqual(len(cut["min_cut_edges"]), 1)
        self.assertEqual((cut["min_cut_edges"][0]["from"], cut["min_cut_edges"][0]["to"]), ("N2", "CRUX"))

        # GSO polynomial filter reduces graph Dirichlet roughness while preserving constant signals
        adj = [
            [0.0, 0.9, 0.0],
            [0.9, 0.0, 0.8],
            [0.0, 0.8, 0.0],
        ]
        const_sig = [2.0, 2.0, 2.0]
        filt_const = graph_shift_polynomial_filter(const_sig, adj)
        self.assertEqual(graph_dirichlet_energy(const_sig, adj), 0.0)
        for v in filt_const:
            self.assertGreater(v, 0.0)

        rough_sig = [1.0, -1.0, 1.0]
        filt_rough = graph_shift_polynomial_filter(rough_sig, adj, coeffs=(0.6, 0.3, 0.1))
        self.assertLess(graph_dirichlet_energy(filt_rough, adj), graph_dirichlet_energy(rough_sig, adj))

    def test_stage2_and_stage3_homolog_tracker_and_conformal_epistemic_signatures(self) -> None:
        def _mk(p_a: float) -> dict:
            rem = (1.0 - p_a) / 4.0
            lp = [{"token": k, "logprob": math.log(p_a if k == "A" else rem)} for k in ("A", "B", "C", "D", "X")]
            return {"metrics": quotient_mcq_top_logprobs(lp)}

        f_repair_1 = extract_scale_trajectory_features(
            "I1", "boiling point of tungsten", [(1.0, _mk(0.35)), (4.5, _mk(0.72)), (12.0, _mk(0.95))]
        )
        f_repair_2 = extract_scale_trajectory_features(
            "I2", "melting point of molybdenum", [(1.0, _mk(0.38)), (4.5, _mk(0.74)), (12.0, _mk(0.96))]
        )
        f_floor = extract_scale_trajectory_features(
            "I3", "fictional mineral xylarite", [(1.0, _mk(0.26)), (4.5, _mk(0.25)), (12.0, _mk(0.25))]
        )
        self.assertEqual(f_repair_1["homolog_class"], "epistemic_scale_repaired")
        self.assertEqual(f_floor["homolog_class"], "aleatoric_unpatched_floor")

        matches = match_cross_scale_homolog(f_repair_1, [f_repair_1, f_repair_2, f_floor], top_k=2)
        self.assertEqual(matches[0]["homolog_item_id"], "I2")

        sig_res = classify_epistemic_signature_conformal(
            "flat slope across scale ladder with persistent multi-option branching ambiguity floor",
            ("zero_slope", "multimodal", "aleatoric_floor", "high_dk"),
        )
        self.assertEqual(sig_res["top_signature"], "aleatoric_partial_id_floor_f3")
        self.assertIn("aleatoric_partial_id_floor_f3", sig_res["prediction_set"])

    def test_stage4_region_effect_firewall_competence_dk_and_shapiro_referee(self) -> None:
        fw = RegionEffectFirewall()
        fw.transition("MEASUREMENT")
        # Illegal direct jump from MEASUREMENT -> ACTION must raise PermissionError!
        with self.assertRaises(PermissionError):
            fw.transition("ACTION")
        fw.transition("EVIDENCE")
        fw.transition("BELIEF_UPDATE")
        res = fw.transition("ACTION", advisory_authorized=True)
        self.assertEqual(res["stage"], "ACTION")

        # Competence-weighted D_K ignores a noisy high-Brier 3rd model
        p_good1 = [0.90, 0.05, 0.05]
        p_good2 = [0.88, 0.06, 0.06]
        p_noisy = [0.05, 0.90, 0.05]
        ws = inverse_brier_competence_weights([0.04, 0.05, 0.85], eta=12.0)
        dk_unw = competence_weighted_thm15_dk([p_good1, p_good2, p_noisy])
        dk_w = competence_weighted_thm15_dk([p_good1, p_good2, p_noisy], ws)
        self.assertGreater(dk_unw, 0.25)
        self.assertLess(dk_w, 0.01)

        # Shapiro divide-and-query pinpoints step 5 out of 16 in <= 5 queries
        steps = [f"step_{i}" for i in range(16)]
        dq = shapiro_crux_divide_and_query(steps, lambda idx: idx < 5)
        self.assertTrue(dq["fault_detected"])
        self.assertEqual(dq["fault_index"], 5)
        self.assertLessEqual(dq["queries_used"], dq["theoretical_log2_bound"])

    def test_stage5_blind_scale_tomography_moe_theta_and_digital_twin_residuals(self) -> None:
        # Synthetic 30-item ladder where items 0..14 sharpen with scale (epistemic) and 15..29 stay flat (floor)
        def _rec(p_a: float, gt: str = "A") -> dict:
            rem = (1.0 - p_a) / 4.0
            lp = [{"token": k, "logprob": math.log(p_a if k == "A" else rem)} for k in ("A", "B", "C", "D", "X")]
            return {
                "answerable": True,
                "ground_truth": gt,
                "domain": "synth",
                "latency_ms": 5.0,
                "metrics": quotient_mcq_top_logprobs(lp),
            }

        iids = [f"S{i:02d}" for i in range(30)]
        prompts = {iid: f"prompt {iid}" for iid in iids}
        r_2b, r_4b, r_12b, r_26b = {}, {}, {}, {}
        for i, iid in enumerate(iids):
            if i < 15:
                r_2b[iid] = _rec(0.45 + 0.005 * i)
                r_4b[iid] = _rec(0.62 + 0.005 * i)
                r_12b[iid] = _rec(0.80 + 0.004 * i)
                r_26b[iid] = _rec(0.90 + 0.003 * i)
            else:
                r_2b[iid] = _rec(0.30, gt="B")
                r_4b[iid] = _rec(0.30, gt="B")
                r_12b[iid] = _rec(0.31, gt="B")
                r_26b[iid] = _rec(0.31, gt="B")

        tomo = fit_and_predict_blind_scale_tomography(
            iids,
            prompts,
            [("m2b", 2.3, "gemma4", r_2b), ("m4b", 4.5, "gemma4", r_4b), ("m12b", 12.0, "gemma4", r_12b)],
            r_26b,
            target_n_eff_b=22.0,
        )
        self.assertGreater(tomo["blind_26b_phi4_prediction"]["spearman"]["spearman_rho"], 0.85)
        self.assertLess(
            tomo["blind_26b_phi4_prediction"]["tomography_mae"],
            tomo["blind_26b_phi4_prediction"]["unmodified_12b_mae"],
        )

        theta_res = estimate_moe_effective_capacity_theta(
            [
                (2.3, [r_2b[i]["metrics"]["phi4"] for i in iids]),
                (4.5, [r_4b[i]["metrics"]["phi4"] for i in iids]),
                (12.0, [r_12b[i]["metrics"]["phi4"] for i in iids]),
            ],
            [r_26b[i]["metrics"]["phi4"] for i in iids],
            n_boot=300,
        )
        self.assertTrue(0.0 <= theta_res["theta_hat_in_unit_interval"] <= 1.0)

        dt_res = evaluate_digital_twin_guardrail_residuals(
            [{"a_tau_twin_pred": 3.5, "a_tau_empirical": 3.2 + (i % 2) * 0.2} for i in range(10)],
            [{"a_tau_twin_pred": 3.6, "a_tau_empirical": 1.0} for _ in range(10)],
        )
        self.assertEqual(dt_res["clamp_detection_auroc"], 1.0)
        self.assertLess(dt_res["two_sample_permutation_p_value"], 0.005)

    def test_sealed_entry008_tomography_and_proof_receipts_integrity(self) -> None:
        import json
        from pathlib import Path
        from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384

        repo = Path(__file__).resolve().parents[1]
        rep_path = repo / "evidence" / "entry008_cross_scale_tomography_v1.json"
        prf_path = repo / "evidence" / "entry008_tomography_proof_receipts_v5.json"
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
        self.assertFalse(rep["gustafson_non_identifiability_scope"]["decompilation_of_W_QKV_claimed"])
        self.assertEqual(
            rep["region_effect_firewall"]["history"],
            ["MEASUREMENT", "EVIDENCE", "BELIEF_UPDATE", "ACTION"],
        )
        self.assertEqual(rep["total_models_integrated"], 12)
        self.assertEqual(rep["total_whitebox_mcq_records"], 2400)

        prf = json.loads(raw_prf)
        prf_sha = prf.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(prf), prf_sha)
        self.assertEqual(len(prf["theorems"]), 5)


if __name__ == "__main__":
    unittest.main()
