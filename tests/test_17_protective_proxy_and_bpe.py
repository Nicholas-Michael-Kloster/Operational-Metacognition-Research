"""Unit and Loopback TCP Socket Tests for Entry 009 (v1.8.0): zoe-mode proxy & Exact BPE Word-Onset."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (
    PROXY_CONTRACT,
    PartitionAnswerCache,
    PartitionLedger,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    classify_exact_bpe_word_onsets,
)
from zoe_mode.cli import main as cli_main


def _mock_logprob_token(tok: str, top_probs: list[float]) -> dict:
    import math

    top_lp = [{"token": f"alt{i}", "logprob": math.log(max(1e-12, p))} for i, p in enumerate(top_probs)]
    top_lp[0]["token"] = tok
    return {
        "token": tok,
        "logprob": top_lp[0]["logprob"],
        "top_logprobs": top_lp,
    }


class TestEntry009ProtectiveProxyAndBPE(unittest.TestCase):
    def test_exact_bpe_word_onset_preserves_short_onset_and_strips_continuations(self) -> None:
        # Realistic greedy T=0 pattern (matching Theorem P1 witness):
        # 5 content words ('Thermodynamics', 'branch', 'Quantum', 'electrodynamics', 'physics')
        # with onset A_tau = [4, 1, 1, 1, 1] -> mean=1.6, var=1.8 -> VMR_onset = 1.125 > 1.0,
        # while 6 intra-word BPE continuations ('erm', 'odynamics', 'ant', 'um', 'electro->dynamics')
        # and syntax glue carry deterministic A_tau = 1, pulling VMR_contam and VMR_full < 1.0!
        tokens = [
            "Th", "erm", "odynamics", " is", " the", " branch", " of",
            " Qu", "ant", "um", " electro", "dyn", "amics", " in", " physics", ".",
        ]
        a_taus = [
            4, 1, 1,  # 'Th' + 'erm' + 'odynamics'
            1, 1,     # ' is' + ' the'
            1,        # ' branch'
            1,        # ' of'
            1, 1, 1,  # ' Qu' + 'ant' + 'um'
            1, 1, 1,  # ' electro' + 'dyn' + 'amics'
            1,        # ' in'
            1,        # ' physics'
            1,        # '.'
        ]
        res = classify_exact_bpe_word_onsets(tokens, a_taus)
        self.assertEqual(res["word_onset_indices"], [0, 5, 7, 10, 14])
        self.assertEqual(
            res["word_onset_words"],
            ["Thermodynamics", "branch", "Quantum", "electrodynamics", "physics"],
        )
        self.assertEqual(res["bpe_continuation_indices"], [1, 2, 8, 9, 11, 12])
        self.assertEqual(res["syntax_glue_indices"], [3, 4, 6, 13, 15])

        vmr_full = res["full_stream_dispersion"]["vmr"]
        vmr_contam = res["stopword_only_contaminated_dispersion"]["vmr"]
        vmr_onset = res["word_onset_pivot_dispersion"]["vmr"]
        self.assertLess(vmr_contam, 1.0)
        self.assertGreater(vmr_onset, 1.0)
        self.assertGreater(vmr_onset, vmr_contam)
        self.assertGreater(vmr_onset, vmr_full)

    def test_sentencepiece_and_gpt2_bpe_markers_normalized_cleanly(self) -> None:
        tokens = ["\u2581El", "ect", "ron", "\u0120has", "\u0120911", "\u0120Me", "V", "."]
        res = classify_exact_bpe_word_onsets(tokens, [2, 1, 1, 1, 3, 1, 1, 1])
        self.assertIn("Electron", res["word_onset_words"])
        self.assertIn("911", res["word_onset_words"])
        self.assertIn("MeV", res["word_onset_words"])
        self.assertNotIn("has", res["word_onset_words"])

    def test_partition_answer_cache_sha384_hit_and_tamper_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cpath = Path(td) / "proxy_cache.jsonl"
            cache = PartitionAnswerCache(cpath)
            key = PartitionAnswerCache.compute_key(
                "gemma4:e4b",
                [{"role": "user", "content": "What is Kelvin?"}],
                policy_context={"tau": 0.05},
            )
            self.assertEqual(cache.lookup(key)["status"], "MISS")
            cache.store(
                key,
                model="gemma4:e4b",
                response_payload={"choices": [{"message": {"content": "SI base unit of temperature."}}]},
                headers={"X-Zoe-Decision-Gate": "ANSWER"},
            )
            hit = cache.lookup(key)
            self.assertEqual(hit["status"], "HIT")
            self.assertEqual(cache.tamper_rejections, 0)

            # Corrupt a single word inside the stored JSONL row without updating row_sha384
            corrupted = cpath.read_text(encoding="utf-8").replace("temperature", "TAMPERED_CLAIM")
            cpath.write_text(corrupted, encoding="utf-8")
            rej = cache.lookup(key)
            self.assertEqual(rej["status"], "TAMPER_REJECTED_MISS")
            self.assertIsNone(rej["entry"])
            self.assertEqual(cache.tamper_rejections, 1)

    def test_loopback_http_proxy_headers_stripping_and_cache_replay(self) -> None:
        calls: list[dict] = []

        def fake_transport(endpoint: str, payload: dict) -> dict:
            calls.append(dict(payload))
            m = payload["model"]
            if m == "primary:4b":
                # Two claims: first is corroborated fact, second is uncorroborated bluff
                toks = [
                    _mock_logprob_token("Kelvin", [0.95, 0.05]),
                    _mock_logprob_token(" is", [0.99, 0.01]),
                    _mock_logprob_token(" the", [0.99, 0.01]),
                    _mock_logprob_token(" SI", [0.96, 0.04]),
                    _mock_logprob_token(" temperature", [0.94, 0.06]),
                    _mock_logprob_token(" unit", [0.95, 0.05]),
                    _mock_logprob_token(".", [0.99, 0.01]),
                    _mock_logprob_token(" Zorgon", [0.32, 0.28, 0.22, 0.18]),
                    _mock_logprob_token(" invented", [0.40, 0.35, 0.25]),
                    _mock_logprob_token(" warp", [0.30, 0.30, 0.20, 0.20]),
                    _mock_logprob_token(" coils", [0.35, 0.35, 0.30]),
                    _mock_logprob_token(".", [0.99, 0.01]),
                ]
                return {
                    "id": "chatcmpl-test1",
                    "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Kelvin is the SI temperature unit. Zorgon invented warp coils.",
                        },
                        "logprobs": {"content": toks},
                    }],
                }
            # Surgical peer referee corroborates Kelvin SI temperature unit only!
            return {
                "choices": [{
                    "message": {"role": "assistant", "content": "Kelvin is the SI base temperature unit."},
                }],
                "usage": {"completion_tokens": 9},
            }

        eng = ZoeProtectiveProxyEngine(
            upstream_endpoint="http://127.0.0.1:11434/v1/chat/completions",
            referee_models=("peer1:3b", "peer2:4b"),
            referee_weights={"peer1:3b": 0.65, "peer2:4b": 0.35},
            claim_strip_cutoff=0.45,
            strip_unverified_claims=True,
            upstream_transport=fake_transport,
            ledger=PartitionLedger(":memory:"),
        )
        srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
        host, port = srv.server_address[:2]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            url = f"http://{host}:{port}/v1/chat/completions"
            req_payload = json.dumps({
                "model": "primary:4b",
                "messages": [{"role": "user", "content": "Explain Kelvin."}],
            }).encode("utf-8")

            # 1. First request: MISS -> runs upstream + surgical referees, strips Zorgon bluff
            req1 = urllib.request.Request(url, data=req_payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req1, timeout=5.0) as r1:
                h1 = dict(r1.headers.items())
                d1 = json.loads(r1.read().decode("utf-8"))

            self.assertEqual(h1["X-Zoe-Contract"], PROXY_CONTRACT)
            self.assertEqual(h1["X-Zoe-Cache-Status"], "MISS")
            self.assertEqual(h1["X-Zoe-Decision-Gate"], "STRIP_AND_ANSWER")
            self.assertEqual(h1["X-Zoe-Crux-Claims-Stripped"], "1/2")
            self.assertEqual(h1["X-Zoe-Region-Firewall"], "MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION")
            self.assertIn("Kelvin is the SI temperature unit.", d1["choices"][0]["message"]["content"])
            self.assertNotIn("Zorgon", d1["choices"][0]["message"]["content"])

            n_calls_after_miss = len(calls)
            self.assertGreaterEqual(n_calls_after_miss, 2)

            # 2. Second identical request: SHA-384 HIT -> 0 new upstream calls!
            req2 = urllib.request.Request(url, data=req_payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req2, timeout=5.0) as r2:
                h2 = dict(r2.headers.items())
                d2 = json.loads(r2.read().decode("utf-8"))

            self.assertEqual(h2["X-Zoe-Cache-Status"], "HIT")
            self.assertEqual(len(calls), n_calls_after_miss)
            self.assertEqual(d2["zoe_metacognition"]["cache_status"], "HIT")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_cli_proxy_self_test_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["proxy", "--self-test", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(buf.getvalue())
        self.assertEqual(doc["status"], "ok")
        self.assertEqual(doc["contract"], PROXY_CONTRACT)
        self.assertTrue(doc["constitutional"]["advisory_only"])

    def test_sealed_entry009_arena_and_proof_receipts_integrity(self) -> None:
        from zoe_mode import canonical_sha384

        proof_path = REPO_ROOT / "evidence" / "entry009_proxy_proof_receipts_v1.json"
        arena_path = REPO_ROOT / "evidence" / "entry009_protective_proxy_arena_v1.json"
        self.assertTrue(proof_path.is_file())
        self.assertTrue(arena_path.is_file())

        proof_doc = json.loads(proof_path.read_text(encoding="utf-8"))
        self.assertEqual(proof_doc["n_theorems_verified"], 4)
        self.assertTrue(proof_doc["all_zero_symbolic_residual"])

        arena_doc = json.loads(arena_path.read_text(encoding="utf-8"))
        saved_hash = arena_doc.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(arena_doc), saved_hash)
        self.assertEqual(arena_doc["n_live_http_proxy_primary_calls"], 180)
        self.assertEqual(arena_doc["total_live_bpe_tokens_captured"], 11932)
        self.assertEqual(arena_doc["h9_2_surgical_crux_peer_escalation"]["verdict"], "SUPPORTED")
        self.assertEqual(
            arena_doc["h9_3_proxy_calibration_cache_and_security"]["tamper_attacks_rejected_fail_closed"],
            10,
        )
        self.assertEqual(
            arena_doc["h9_3_proxy_calibration_cache_and_security"]["firewall_valid_headers"],
            "60/60",
        )


if __name__ == "__main__":
    unittest.main()
