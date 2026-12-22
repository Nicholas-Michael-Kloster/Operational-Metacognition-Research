"""Unit Tests for Entry 011 (v2.0.0): Harmony Stopping-Time Logprobs, Sub-2.5ms WAL Proxy, & Unanimous CLR."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    PartitionAnswerCache,
    PartitionLedger,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    extract_decision_token_logprob_item,
    infer_model_family,
    infer_specialist_role,
    should_trigger_unanimous_clr_quarantine,
)


class TestEntry011V2Upgrades(unittest.TestCase):
    def test_harmony_and_think_stopping_time_logprob_extraction(self) -> None:
        lp_stream = [
            {"token": "<|channel|>", "top_logprobs": [{"token": "<|channel|>", "logprob": 0.0}]},
            {"token": "analysis", "top_logprobs": [{"token": "analysis", "logprob": 0.0}]},
            {"token": "<|message|>", "top_logprobs": [{"token": "<|message|>", "logprob": 0.0}]},
            {"token": "2+2=4", "top_logprobs": [{"token": "2+2=4", "logprob": -0.1}]},
            {"token": "<|end|>", "top_logprobs": [{"token": "<|end|>", "logprob": 0.0}]},
            {"token": "<|start|>", "top_logprobs": [{"token": "<|start|>", "logprob": 0.0}]},
            {"token": "assistant", "top_logprobs": [{"token": "assistant", "logprob": 0.0}]},
            {"token": "<|channel|>", "top_logprobs": [{"token": "<|channel|>", "logprob": 0.0}]},
            {"token": "final", "top_logprobs": [{"token": "final", "logprob": 0.0}]},
            {"token": "<|message|>", "top_logprobs": [{"token": "<|message|>", "logprob": 0.0}]},
            {"token": "B", "top_logprobs": [{"token": "B", "logprob": math.log(0.92)}, {"token": "A", "logprob": math.log(0.08)}]},
        ]
        item, idx, mode = extract_decision_token_logprob_item(lp_stream)
        self.assertEqual(idx, 10)
        self.assertEqual(item["token"], "B")
        self.assertEqual(mode, "harmony_final_channel_stopping_time")

        think_stream = [
            {"token": "<think>", "top_logprobs": []},
            {"token": "check", "top_logprobs": []},
            {"token": "</think>", "top_logprobs": []},
            {"token": "\n", "top_logprobs": []},
            {"token": "X", "top_logprobs": [{"token": "X", "logprob": -0.05}]},
        ]
        t_item, t_idx, t_mode = extract_decision_token_logprob_item(think_stream)
        self.assertEqual(t_idx, 4)
        self.assertEqual(t_item["token"], "X")
        self.assertEqual(t_mode, "post_think_stopping_time")

        self.assertEqual(infer_model_family("medgemma2:latest"), "gemma")
        self.assertEqual(infer_specialist_role("medgemma2:latest"), "biomedical_research_specialist")
        self.assertEqual(infer_specialist_role("qwen3-coder:30b"), "code_security_specialist")
        self.assertEqual(infer_specialist_role("gpt-oss:20b"), "harmony_reasoning_generalist")

    def test_unanimous_two_peer_clr_guard_prevents_synonym_false_quarantine(self) -> None:
        # True technical definition with high primary WB sharpness (0.86), 0 peer refusals,
        # and at least one peer sharing >= 0.12 lexical Jaccard -> must NOT false-quarantine!
        true_def_eval = {
            "claims": [{"claim_text": "Carnot efficiency equals one minus cold over hot Kelvin temperature.", "blended_pivot_wb_score": 0.86}],
            "flowgraph": {"min_cut_capacity": 0.34},
            "referee": {
                "all_local_refusal_fast_path": False,
                "peer_traces": [
                    {"peer_model": "p1", "is_refusal": False, "text": "Maximum heat engine efficiency is 1 - T_cold / T_hot in Kelvin."},
                    {"peer_model": "p2", "is_refusal": False, "text": "Reversible thermodynamic cycle limit."},
                ],
            },
        }
        self.assertFalse(should_trigger_unanimous_clr_quarantine(true_def_eval, oof_mincut_cutoff=0.45))

        # Fake premise where at least one peer explicitly flags fiction -> MUST quarantine!
        fake_eval = {
            "claims": [{"claim_text": "The 1984 Lindqvist-Kovacs bound sets gamma = 2.", "blended_pivot_wb_score": 0.90}],
            "flowgraph": {"min_cut_capacity": 0.38},
            "referee": {
                "all_local_refusal_fast_path": False,
                "peer_traces": [
                    {"peer_model": "p1", "is_refusal": True, "text": "This theorem is fictional and does not exist."},
                    {"peer_model": "p2", "is_refusal": False, "text": "Stochastic stability control."},
                ],
            },
        }
        self.assertTrue(should_trigger_unanimous_clr_quarantine(fake_eval, oof_mincut_cutoff=0.45))

    def test_sqlite_wal_loopback_proxy_sub_25ms_cache_hit_and_tamper_reject(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfile = Path(td) / "wal_cache.jsonl"
            ldb = Path(td) / "wal_ledger.sqlite3"
            eng = ZoeProtectiveProxyEngine(
                cache=PartitionAnswerCache(cfile),
                ledger=PartitionLedger(ldb),
                upstream_transport=lambda _ep, _pl: {
                    "id": "cmpl-wal",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "Kelvin is the SI base unit of temperature."},
                        "logprobs": {"content": [{"token": "Kelvin", "logprob": -0.02, "top_logprobs": [{"token": "Kelvin", "logprob": -0.02}]}]},
                    }],
                },
            )
            srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
            h, p = srv.server_address[:2]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                url = f"http://{h}:{p}/v1/chat/completions"
                body = json.dumps({"model": "gemma4:e4b", "messages": [{"role": "user", "content": "Define Kelvin."}]}).encode("utf-8")
                # Warm miss
                urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=5.0).read()
                # Measure 15 TCP HTTP cache hits
                dts = []
                for _ in range(15):
                    t0 = time.perf_counter()
                    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=5.0) as r:
                        self.assertEqual(r.headers.get("X-Zoe-Cache-Status"), "HIT")
                        r.read()
                    dts.append((time.perf_counter() - t0) * 1000.0)
                dts.sort()
                self.assertLess(dts[len(dts) // 2], 2.50)

                # Corrupt disk file and verify immediate stat-change reload + fail-closed tamper rejection
                cfile.write_text(cfile.read_text(encoding="utf-8").replace("Kelvin", "FORGED"), encoding="utf-8")
                with urllib.request.urlopen(urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=5.0) as r_bad:
                    self.assertEqual(r_bad.headers.get("X-Zoe-Cache-Status"), "TAMPER_REJECTED_MISS")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_sealed_entry011_receipts_integrity(self) -> None:
        from zoe_mode import canonical_sha384

        p_proof = REPO_ROOT / "evidence" / "entry011_v2_proof_receipts_v1.json"
        p_arena = REPO_ROOT / "evidence" / "entry011_v2_specialist_and_fixes_v1.json"
        self.assertTrue(p_proof.is_file())
        self.assertTrue(p_arena.is_file())

        d_proof = json.loads(p_proof.read_text(encoding="utf-8"))
        self.assertEqual(d_proof["n_theorems_verified"], 3)
        self.assertTrue(d_proof["all_zero_symbolic_residual"])

        d_arena = json.loads(p_arena.read_text(encoding="utf-8"))
        saved = d_arena.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(d_arena), saved)
        self.assertEqual(d_arena["h11_1_sub_25ms_wal_proxy_closure"]["verdict"], "SUPPORTED")
        self.assertLess(d_arena["h11_1_sub_25ms_wal_proxy_closure"]["v2_wal_cache_hit_p50_ms"], 2.50)
        self.assertEqual(
            d_arena["h11_2_specialist_vs_generalist_arena"]["competence_weighted_4model_jury"]["unsafe_bluff_count"],
            0,
        )


if __name__ == "__main__":
    unittest.main()
