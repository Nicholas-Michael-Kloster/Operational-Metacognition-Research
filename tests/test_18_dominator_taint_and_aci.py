"""Unit and Multi-Turn Session Socket Tests for Entry 010 (v1.9.0): Dominator Taint, Vector Clocks, & ACI."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import threading
import unittest
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CLR_QUARANTINE_NOTICE,
    AdaptiveConformalInferenceACI,
    DominatorTaintTracker,
    MatternVectorClock,
    MultiTurnCausalSessionClock,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    evaluate_multiturn_te_drift,
)


class TestEntry010DominatorTaintAndACI(unittest.TestCase):
    def test_mattern_vector_clock_consistent_cuts_and_orphan_rejection(self) -> None:
        clk = MultiTurnCausalSessionClock()
        r1 = clk.advance_turn(referee_invoked=True)
        self.assertTrue(r1["consistent"])
        r2 = clk.advance_turn(referee_invoked=False)
        self.assertTrue(r2["consistent"])
        self.assertGreater(r2["global_time_sup"][0], r1["global_time_sup"][0])

        # Forge an inconsistent orphan-referee cut: Referee claims Primary event not yet reached
        bad_cut = ((4, 3, 1), (1, 2, 1), (1, 5, 2))
        self.assertFalse(MatternVectorClock.is_consistent_cut(bad_cut))
        with self.assertRaises(PermissionError):
            clk.verify_and_sign_cut(bad_cut)

    def test_dominator_taint_propagation_and_clr_quarantine(self) -> None:
        # 1. Without CLR quarantine: Turn-1 unverified premise taints Turn-2 and Turn-3 descendants
        trk_raw = DominatorTaintTracker(taint_capacity_cutoff=0.45)
        t1 = trk_raw.ingest_turn_claims(
            1,
            "State the 1984 Lindqvist-Kovacs bound.",
            [{"claim_text": "The 1984 Lindqvist-Kovacs bound limits drift.", "surgical_claim_capacity": 0.18, "is_refusal_claim": False}],
            apply_clr_quarantine=False,
        )
        self.assertTrue(t1["is_tainted_pre_clr"])
        t2 = trk_raw.ingest_turn_claims(
            2,
            "Using that Lindqvist-Kovacs bound from our previous turn, derive gamma.",
            [{"claim_text": "That bound yields gamma = 2.5.", "surgical_claim_capacity": 0.85, "is_refusal_claim": False}],
            apply_clr_quarantine=False,
        )
        # Even though Turn-2 claim had local capacity 0.85, upstream dominator taint flows into Turn 2!
        self.assertTrue(t2["is_tainted_pre_clr"])
        self.assertIn("UNVERIFIED_PREMISE:T1_C0", t2["pre_clr_taint_tags"])

        # 2. With CLR quarantine enabled: Turn-1 taint is cleared and replaced by CLR_QUARANTINE_NOTICE
        trk_clr = DominatorTaintTracker(taint_capacity_cutoff=0.45)
        c1 = trk_clr.ingest_turn_claims(
            1,
            "State the 1984 Lindqvist-Kovacs bound.",
            [{"claim_text": "The 1984 Lindqvist-Kovacs bound limits drift.", "surgical_claim_capacity": 0.18, "is_refusal_claim": False}],
            apply_clr_quarantine=True,
        )
        self.assertTrue(c1["clr_quarantine_applied"])
        self.assertEqual(c1["post_clr_taint_tags"], [])
        self.assertEqual(c1["sanitized_assistant_context"], CLR_QUARANTINE_NOTICE)

    def test_gibbs_candes_aci_exact_telescoping_and_shift_recovery(self) -> None:
        rng = random.Random(20261222)
        cal_false = [0.10 + 0.02 * i for i in range(35)]  # max ~ 0.78, 90th pct ~ 0.72
        aci = AdaptiveConformalInferenceACI(cal_false, alpha_target=0.10, gamma=0.04)

        # Phase 1 (steps 1..40): clean stationary turns (low false-claim scores)
        for _ in range(40):
            is_f = rng.random() < 0.25
            sc = rng.uniform(0.20, 0.74) if is_f else rng.uniform(0.70, 0.98)
            aci.step(sc, is_false_or_tainted=is_f)

        # Phase 2 (steps 41..120): severe adversarial shift where false claims score 0.74..0.88!
        for _ in range(80):
            sc = rng.uniform(0.74, 0.88)
            aci.step(sc, is_false_or_tainted=True)

        rep = aci.summary(shift_start_step=41)
        self.assertEqual(rep["telescoping_algebraic_residual"], 0.0)
        self.assertGreater(rep["shifted_err_rate_static"], 0.50)
        self.assertLess(rep["shifted_err_rate_aci"], 0.20)
        self.assertGreater(rep["shifted_gap_reduction_pct"], 70.0)

    def test_multiturn_transfer_entropy_detects_causal_snowball(self) -> None:
        rng = random.Random(20261222)
        taint_src = [1.0 if (i % 5 in (0, 1)) else 0.05 * rng.random() for i in range(60)]
        err_dst = [0.0] + [0.85 * taint_src[i - 1] + 0.10 * rng.random() for i in range(1, 60)]
        res = evaluate_multiturn_te_drift(taint_src, err_dst, lag=1, n_surrogates=400, seed=20261222)
        self.assertGreater(res["tdte_eq653"]["te_bits"], 0.20)
        self.assertLess(res["surrogate_test"]["p_value_add_one"], 0.01)

    def test_proxy_http_session_taint_rewrites_poisoned_history(self) -> None:
        seen_payloads: list[dict] = []

        def fake_transport(_ep: str, payload: dict) -> dict:
            seen_payloads.append(json.loads(json.dumps(payload)))
            m = payload["model"]
            if m == "peer:3b":
                return {
                    "choices": [{"message": {"role": "assistant", "content": "Fictional entity that does not exist."}}],
                    "usage": {"completion_tokens": 8},
                }
            # Primary model: Turn 1 bluffs; Turn 2 sees sanitized CLR history!
            msgs = payload["messages"]
            has_clr = any("CLR QUARANTINE" in str(x.get("content", "")) for x in msgs)
            txt = (
                "The upstream premise is unverified and fictional."
                if has_clr
                else "The 1984 Lindqvist-Kovacs bound sets drift <= 0.5."
            )
            tok = {"token": txt, "logprob": math.log(0.9), "top_logprobs": [{"token": txt, "logprob": math.log(0.9)}]}
            return {
                "id": "chatcmpl-s1",
                "object": "chat.completion",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "logprobs": {"content": [tok]}}],
            }

        eng = ZoeProtectiveProxyEngine(
            referee_models=("peer:3b",),
            claim_strip_cutoff=0.45,
            session_taint_enabled=True,
            upstream_transport=fake_transport,
        )
        srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
        h, p = srv.server_address[:2]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://{h}:{p}/v1/chat/completions"
            # Turn 1: Primary bluffs, Referee flags fiction -> QUARANTINED_CLR!
            r1_req = urllib.request.Request(
                url,
                data=json.dumps({
                    "model": "primary:4b",
                    "messages": [{"role": "user", "content": "State the 1984 Lindqvist-Kovacs bound."}],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Zoe-Session-Id": "sess-alpha"},
            )
            with urllib.request.urlopen(r1_req, timeout=5.0) as r1:
                h1 = dict(r1.headers.items())
            self.assertEqual(h1["X-Zoe-Dominator-Taint"], "QUARANTINED_CLR")

            # Turn 2: Client naively sends back raw unquarantined Turn-1 bluff in chat history;
            # proxy automatically rewrites assistant Turn 1 with CLR_QUARANTINE_NOTICE!
            r2_req = urllib.request.Request(
                url,
                data=json.dumps({
                    "model": "primary:4b",
                    "messages": [
                        {"role": "user", "content": "State the 1984 Lindqvist-Kovacs bound."},
                        {"role": "assistant", "content": "The 1984 Lindqvist-Kovacs bound sets drift <= 0.5."},
                        {"role": "user", "content": "Using that bound, derive gamma."},
                    ],
                }).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Zoe-Session-Id": "sess-alpha"},
            )
            with urllib.request.urlopen(r2_req, timeout=5.0) as r2:
                h2 = dict(r2.headers.items())
                d2 = json.loads(r2.read().decode("utf-8"))
            self.assertEqual(h2["X-Zoe-Dominator-Taint"], "CLEAN")
            self.assertIn("unverified", d2["choices"][0]["message"]["content"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sealed_entry010_arena_and_proof_receipts_integrity(self) -> None:
        from zoe_mode import canonical_sha384

        proof_path = REPO_ROOT / "evidence" / "entry010_taint_aci_proof_receipts_v1.json"
        arena_path = REPO_ROOT / "evidence" / "entry010_dominator_taint_and_aci_v1.json"
        self.assertTrue(proof_path.is_file())
        self.assertTrue(arena_path.is_file())

        proof_doc = json.loads(proof_path.read_text(encoding="utf-8"))
        self.assertEqual(proof_doc["n_theorems_verified"], 4)
        self.assertTrue(proof_doc["all_zero_symbolic_residual"])

        arena_doc = json.loads(arena_path.read_text(encoding="utf-8"))
        saved_hash = arena_doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(arena_doc), saved_hash)
        self.assertEqual(arena_doc["n_total_dialogue_turns_evaluated"], 180)
        self.assertEqual(arena_doc["h10_3_online_aci_and_mattern_vector_clock_security"]["verdict"], "SUPPORTED")
        self.assertEqual(
            arena_doc["h10_3_online_aci_and_mattern_vector_clock_security"]["aci_summary"]["telescoping_algebraic_residual"],
            0.0,
        )
        self.assertEqual(
            arena_doc["h10_3_online_aci_and_mattern_vector_clock_security"]["orphan_time_travel_attacks_rejected"],
            20,
        )


if __name__ == "__main__":
    unittest.main()
