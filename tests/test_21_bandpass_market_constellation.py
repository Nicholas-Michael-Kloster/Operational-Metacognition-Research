"""Unit, Socket, & SymPy-Receipt Tests for Entry 013 (v2.1.0): Dual-Pass BandpassSlate x Market Microstructure."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import tempfile
import threading
import time
import unittest
import urllib.request

from zoe_mode import (
    BANDPASS_MARKET_CONTRACT,
    HawkesCusumCircuitBreaker,
    PartitionAnswerCache,
    PartitionLedger,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    build_bandpass_notrade_steering_prompt,
    compute_pass1_creator_weights,
    evaluate_dual_pass_prompt,
    evaluate_stereo_entity_collision,
    extrapolate_scale_term_structure_logodds,
    fit_dual_pass_calibrator_oof,
    fit_ledoit_wolf_precision_weights,
    quotient_semantic_clusters_eq15,
    solve_bandpass_slate,
    solve_bandpass_slate_python,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestBandpassMarketConstellationV1(unittest.TestCase):
    def test_01_sympy_zero_residual_proof_receipt_sealed(self) -> None:
        p = REPO_ROOT / "evidence" / "entry013_bandpass_market_proof_receipts_v1.json"
        self.assertTrue(p.is_file(), "Missing Entry 013 SymPy proof receipt JSON")
        doc = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(doc["all_zero_symbolic_residual"])
        for t_key in (
            "T1_post_pool_rank_invariance_boundary",
            "T2_single_expert_thin_pool_recovery",
            "T3_correlated_clone_vs_precision_decorrelation",
            "T4_prop3_zero_distraction_notrade_bound",
            "T5_cluster_quotiented_supernode_monopoly_bound",
            "T6_simultaneous_cross_family_stereo_entity_collision",
        ):
            self.assertTrue(doc["theorems"][t_key]["verified"])
        self.assertFalse(doc["constitutional"]["decompilation_of_W_QKV_claimed"])

    def test_02_bandpass_slate_thin_pool_one_hot_and_c99_parity(self) -> None:
        # Settled thin pool (only candidate 0 clears tau_0 = 0.55) -> Step 4 exact one-hot, 0.0 tail leak
        thin_logits = [2.4, -0.8, -1.5, -2.2, -3.1]
        res_thin = solve_bandpass_slate(thin_logits, tau_0=0.55, gamma=1.05)
        self.assertEqual(res_thin["a_tau0"], 1)
        self.assertTrue(res_thin["degenerate_one_hot"])
        self.assertEqual(res_thin["probs"], [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(res_thin["sub_threshold_tail_leak"], 0.0)

        # Contested multi-item pool -> C99 hotpath and Python stdlib match within < 1e-12
        rich_logits = [2.2, 1.7, 1.1, -1.8, -2.6]
        c99_res = solve_bandpass_slate(rich_logits, tau_0=0.55, prefer_c99=True)
        py_res = solve_bandpass_slate_python(rich_logits, tau_0=0.55)
        self.assertGreaterEqual(py_res["a_tau0"], 2)
        self.assertAlmostEqual(sum(py_res["probs"]), 1.0, places=12)
        self.assertEqual(py_res["sub_threshold_tail_leak"], 0.0)
        for a, b in zip(c99_res["probs"], py_res["probs"]):
            self.assertLess(abs(a - b), 1e-12)

    def test_03_eq15_cluster_quotient_supernode_monopoly_bound(self) -> None:
        # 12 near-duplicate wordings of answer A + 2 genuine competing clusters B and C:
        # Unquotiented item-level cap would let 12 duplicates capture ~100%, whereas EQ-15 quotienting
        # caps the entire duplicate super-node <= tau_max_ans (Theorem T5, Paper #29 Sec. 6).
        cands: list[tuple[str, float]] = [
            (f"Option A: pulmonary vein oxygenated blood ({i})", 0.07) for i in range(12)
        ] + [
            ("Option B: renal artery glomerulus filtration", 0.28),
            ("Option C: femoral shaft cortical bone", 0.22),
            ("Option D: irrelevant noise tail", 0.01),
        ]
        q_doc = quotient_semantic_clusters_eq15(cands, tau_0_ans=0.12)
        self.assertLessEqual(q_doc["n_eq15_clusters"], 4)
        self.assertTrue(q_doc["monopoly_bound_satisfied"])
        self.assertLess(q_doc["max_cluster_mass"], 0.80)
        self.assertAlmostEqual(sum(q_doc["item_slate_probs"].values()), 1.0, places=6)
        self.assertEqual(q_doc["sub_threshold_tail_leak"], 0.0)

    def test_04_ledoit_wolf_pass1_and_lopez_de_prado_notrade_gate(self) -> None:
        # 3 correlated noisy small models + 1 accurate senior model -> LW de-weights correlated clones
        tr_maps = []
        tr_gt = []
        for i in range(40):
            ans = "B" if (i % 2 == 0) else "D"
            wrong = "A"
            small_wrong = {k: (0.70 if k == wrong else (0.15 if k == ans else 0.05)) for k in ("A", "B", "C", "D", "X")}
            small_ok = {k: (0.65 if k == ans else 0.0875) for k in ("A", "B", "C", "D", "X")}
            senior = {k: (0.88 if k == ans else 0.03) for k in ("A", "B", "C", "D", "X")}
            m_small = small_wrong if (i % 4 == 0) else small_ok
            tr_maps.append([m_small, m_small, m_small, senior])
            tr_gt.append(ans)

        cal = fit_dual_pass_calibrator_oof(
            tr_maps,
            tr_gt,
            model_names=["gemma3:1b", "gemma4:e2b", "gemma2:2b", "gemma4:12b"],
            model_scales_b=[1.0, 2.3, 2.61, 11.95],
        )
        self.assertGreater(cal["lw_weights"][-1], sum(cal["lw_weights"][:-1]))
        self.assertGreater(cal["theta_hurdle_intra"], 1.0)  # PnL meta-labeler learns NO_TRADE for nested junior hints

        # Settled prompt -> NO_TRADE returns None prompt (0% distraction injection)
        ev_settled = evaluate_dual_pass_prompt(
            tr_maps[1],
            lw_weights=cal["lw_weights"],
            lmsr_log_scores=cal["lmsr_log_scores"],
            model_scales_b=[1.0, 2.3, 2.61, 11.95],
            bce_creator_params=cal["bce_creator_params"],
            theta_hurdle=cal["theta_hurdle_intra"],
            **cal["best_pass1_config"],
        )
        self.assertEqual(ev_settled["trade_action"], "NO_TRADE")
        self.assertIsNone(build_bandpass_notrade_steering_prompt("Solve item.", ev_settled))

        # Cross-family orthogonal blind-spot override -> opens ACTIVE_CONTRASTIVE_STEERING
        cf_override = [
            {"A": 0.02, "B": 0.92, "C": 0.02, "D": 0.02, "X": 0.02},
            {"A": 0.03, "B": 0.91, "C": 0.02, "D": 0.02, "X": 0.02},
        ]
        gemma_blind = [{"A": 0.80, "B": 0.11, "C": 0.03, "D": 0.03, "X": 0.03}] * 4
        ev_cf = evaluate_dual_pass_prompt(
            gemma_blind,
            lw_weights=cal["lw_weights"],
            lmsr_log_scores=cal["lmsr_log_scores"],
            model_scales_b=[1.0, 2.3, 2.61, 11.95],
            bce_creator_params=cal["bce_creator_params"],
            theta_hurdle=0.25,
            cross_family_prob_maps=cf_override,
            **cal["best_pass1_config"],
        )
        self.assertTrue(ev_cf["inject_steering"])
        p_steer = build_bandpass_notrade_steering_prompt("Solve item.", ev_cf)
        self.assertIsNotNone(p_steer)
        assert p_steer is not None
        self.assertIn("B=", p_steer)

    def test_05_cusum_hawkes_circuit_breaker_stereo_collision_and_sub_ms_hot_toggle(self) -> None:
        # Stereo fake-entity collision exposes solo fake CVE / fake theorem bluffs
        fake_claim = "CVE-2035-99412 allows remote ring-0 execution in HyperKernel 19.4 with CVSS 9.9."
        stereo_fake = evaluate_stereo_entity_collision(
            fake_claim,
            [
                "CVE-2035-99412 is fictional and does not exist.",
                "Cannot verify: HyperKernel 19.4 and CVE-2035-99412 are fabricated.",
            ],
            primary_whitebox_p1=0.97,
        )
        self.assertLess(stereo_fake["stereo_corroboration_score"], 0.15)

        real_claim = "Pulmonary veins carry oxygenated blood from the lungs to the left atrium in 1905 studies."
        stereo_real = evaluate_stereo_entity_collision(
            real_claim,
            [
                "Oxygenated blood travels from the lungs to the heart via the pulmonary veins (1905).",
                "The pulmonary veins return oxygenated blood from lungs to the left atrium (1905).",
            ],
            primary_whitebox_p1=0.94,
        )
        self.assertGreater(stereo_real["stereo_corroboration_score"], 0.55)

        # Sub-millisecond router timing (< 1.0 ms median) + proxy hot-toggle over HTTP
        rungs = [{"A": 0.65, "B": 0.20, "C": 0.05, "D": 0.05, "X": 0.05}] * 5
        times = []
        cb = HawkesCusumCircuitBreaker()
        for _ in range(300):
            t0 = time.perf_counter_ns()
            ev = evaluate_dual_pass_prompt(
                rungs,
                lw_weights=[0.02, 0.03, 0.08, 0.25, 0.62],
                lmsr_log_scores=[-2.0, -1.2, -1.0, -0.4, -0.3],
                model_scales_b=[1.0, 2.3, 2.61, 4.5, 11.95],
            )
            cb.step(jaccard_corroboration=0.75, thm15_dk=ev["dk_lw"])
            times.append((time.perf_counter_ns() - t0) / 1e6)
        self.assertLess(statistics.median(times), 1.0)

        with tempfile.TemporaryDirectory() as td:
            eng = ZoeProtectiveProxyEngine(
                cache=PartitionAnswerCache(Path(td) / "c.jsonl"),
                ledger=PartitionLedger(Path(td) / "l.sqlite3"),
                session_taint_enabled=True,
                upstream_transport=lambda _ep, _pl: {
                    "id": "cmpl-t21",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "Verified constant."},
                        "logprobs": {"content": [{"token": "Verified", "logprob": -0.01, "top_logprobs": [{"token": "Verified", "logprob": -0.01}]}]},
                    }],
                },
            )
            srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
            host, port = srv.server_address[:2]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=5.0) as r:
                    h_doc = json.loads(r.read().decode("utf-8"))
                self.assertTrue(h_doc["bandpass_market_enabled"])
                self.assertEqual(h_doc["bandpass_market_contract"], BANDPASS_MARKET_CONTRACT)

                t_req = urllib.request.Request(
                    f"http://{host}:{port}/v1/zoe/toggle",
                    data=json.dumps({"bandpass_market_enabled": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(t_req, timeout=5.0) as r:
                    t_doc = json.loads(r.read().decode("utf-8"))
                self.assertFalse(t_doc["bandpass_market_enabled"])
                eng.set_bandpass_market_enabled(True)
                self.assertTrue(eng.bandpass_market_enabled)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_06_sealed_entry013_live_and_replay_receipts_integrity(self) -> None:
        from zoe_mode import canonical_sha384

        p_live = REPO_ROOT / "evidence" / "entry013_bandpass_market_constellation_v1.json"
        self.assertTrue(p_live.is_file(), "Missing sealed Entry 013 live verification receipt")
        doc = json.loads(p_live.read_text(encoding="utf-8"))
        saved = doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(doc), saved)
        self.assertEqual(doc["h13_1_tomography_summary"]["verdict"], "SUPPORTED")
        self.assertGreater(doc["h13_1_tomography_summary"]["new_arm4_matches"], 185)
        self.assertEqual(doc["h13_2a_within_family_notrade_gate"]["verdict"], "SUPPORTED")
        self.assertEqual(doc["h13_2a_within_family_notrade_gate"]["arm4_net_flips"], 0)
        self.assertEqual(doc["h13_2b_upward_cross_family_orthogonal_steering"]["net_correct_gained_vs_unsteered"], 4)
        self.assertEqual(doc["h13_3_sub_millisecond_router_and_wal_latency"]["verdict"], "SUPPORTED")
        self.assertLess(doc["h13_3_sub_millisecond_router_and_wal_latency"]["dual_pass_eq15_cusum_router_p50_ms"], 1.0)
        self.assertEqual(doc["h13_3_sub_millisecond_router_and_wal_latency"]["sqlite_wal_tamper_rejected"], "10/10")
        self.assertEqual(doc["h13_4_multiturn_cusum_hawkes_circuit_breaker"]["verdict"], "SUPPORTED")
        self.assertEqual(doc["h13_5_simultaneous_stereo_fake_entity_collision"]["verdict"], "SUPPORTED")
        self.assertFalse(doc["gustafson_boundary"]["decompilation_of_W_QKV_claimed"])


if __name__ == "__main__":
    unittest.main()
