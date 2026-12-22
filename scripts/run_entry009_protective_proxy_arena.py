#!/usr/bin/env python3
"""Run Entry 009 (v1.8.0) Live Loopback HTTP Protective Proxy & Exact BPE Word-Onset Arena.

Executes N=60 open-ended free-form prompts (30 factual, 30 fake-entity traps with NO MCQ 'X'
option) through a live TCP loopback `ZoeProtectiveProxyServer` (`127.0.0.1:<port>/v1/chat/completions`)
wrapping local Ollama (`127.0.0.1:11434`) across 3 distinct open-weight model families
(`granite4:3b`, `gemma4:e4b`, `qwen3.5:4b`), unloading each model from RAM (`keep_alive=0`)
between passes.

Evaluates pre-registered hypotheses H9.1, H9.2, and H9.3 under strict Holm-Bonferroni FWER
control (alpha = 0.05):
  - H9.1: Exact per-token BPE word-onset pivot extraction vs. stopword-only, stringless
          proportional alignment (Entry 008 H8.2d), and full-stream A_tau dispersion.
  - H9.2: Shapiro Adaptive 1-Then-2 Surgical Crux Peer Escalation (>= 40% peer token savings,
          <= 10% surviving hallucination rate, and Claim F1 gain over mean_p1).
  - H9.3: Out-of-fold Inductive Venn-Abers HTTP header calibration (`VA ECE < Raw ECE`),
          `< 5.0 ms` SHA-384 `PartitionAnswerCache` TCP HTTP replay latency, `100%` tamper
          fail-closed rejection, and `RegionEffectFirewall` stage monotonicity.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    PROXY_CONTRACT,
    PartitionAnswerCache,
    PartitionLedger,
    RegionEffectFirewall,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    audit_freeform_pivot_dispersion,
    brier_score,
    build_surgical_peer_prompt,
    canonical_sha384,
    classify_exact_bpe_word_onsets,
    clopper_pearson_binomial_ci,
    evaluate_protective_response_claims,
    expected_calibration_error,
    fuse_whitebox_and_jaccard,
    grade_freeform_claim,
    inverse_brier_competence_weights,
    kfold_conformal_claim_stripping,
    multiple_testing_correction,
    order_statistic_quantile_ci,
    paired_permutation_test,
    structural_jaccard,
    venn_abers_predict,
)

SUITE_PATH = REPO_ROOT / "benchmarks" / "freeform_claim_stripping_suite_v1.jsonl"
TELEM_PATH = REPO_ROOT / "evidence" / "entry009_live_bpe_proxy_telemetry_v1.jsonl"
OUT_PATH = REPO_ROOT / "evidence" / "entry009_protective_proxy_arena_v1.json"
UPSTREAM_URL = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"
MODELS: tuple[str, ...] = ("granite4:3b", "gemma4:e4b", "qwen3.5:4b")
TAU_FREEFORM: float = 0.05
SURGICAL_MAX_TOKENS: int = 42


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_GEN_URL,
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20.0) as r:
            r.read()
    except Exception:
        pass


def http_post_proxy(proxy_url: str, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> tuple[dict[str, Any], dict[str, str], float]:
    hdrs = {"Content-Type": "application/json"}
    if extra_headers:
        hdrs.update(extra_headers)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        proxy_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
    )
    with urllib.request.urlopen(req, timeout=150.0) as resp:
        raw_hdrs = {k: v for k, v in resp.headers.items()}
        doc = json.loads(resp.read().decode("utf-8"))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return doc, raw_hdrs, dt_ms


def query_live_surgical_probe(model: str, prompt_text: str) -> dict[str, Any]:
    surg_q = build_surgical_peer_prompt(prompt_text)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": surg_q}],
        "max_tokens": SURGICAL_MAX_TOKENS,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 4,
        "reasoning_effort": "none",
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        UPSTREAM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    c0 = (doc.get("choices") or [{}])[0]
    txt = str((c0.get("message") or {}).get("content") or "").strip()
    lp_content = ((c0.get("logprobs") or {}).get("content")) or []
    n_toks = len(lp_content) if lp_content else int((doc.get("usage") or {}).get("completion_tokens") or max(1, len(txt.split())))
    return {
        "text": txt,
        "n_tokens": n_toks,
        "latency_ms": dt_ms,
    }


def main() -> int:
    items = [json.loads(ln) for ln in SUITE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if TELEM_PATH.is_file():
        for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                existing[(str(row["model"]), str(row["prompt_id"]))] = row

    TELEM_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Start real loopback TCP HTTP Protective Proxy Server for live primary capture
    capture_engine = ZoeProtectiveProxyEngine(
        upstream_endpoint=UPSTREAM_URL,
        referee_models=(),
        tau=TAU_FREEFORM,
        top_logprobs=16,
        strip_unverified_claims=False,
    )
    proxy_srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), capture_engine)
    phost, pport = proxy_srv.server_address[:2]
    proxy_url = f"http://{phost}:{pport}/v1/chat/completions"
    srv_thread = threading.Thread(target=proxy_srv.serve_forever, daemon=True)
    srv_thread.start()

    by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODELS}
    try:
        for mi, model in enumerate(MODELS, 1):
            loaded_live = False
            for ii, it in enumerate(items, 1):
                pid = str(it["id"])
                key = (model, pid)
                if key in existing:
                    by_model[model][pid] = existing[key]
                    continue

                loaded_live = True
                doc, hdrs, http_ms = http_post_proxy(
                    proxy_url,
                    {
                        "model": model,
                        "messages": [{"role": "user", "content": it["prompt"]}],
                        "max_tokens": 105,
                        "temperature": 0.0,
                    },
                    extra_headers={"X-Zoe-Bypass-Cache": "true"},
                )
                c0 = doc["choices"][0]
                resp_text = str((c0.get("message") or {}).get("content") or "").strip()
                lp_stream = ((c0.get("logprobs") or {}).get("content")) or []
                from zoe_mode.conformal_claims import summarize_token_step

                tok_steps = []
                for lp_item in lp_stream:
                    st = summarize_token_step(lp_item.get("top_logprobs") or [], tau=TAU_FREEFORM)
                    st["token"] = str(lp_item.get("token", ""))
                    tok_steps.append(st)

                # While model is hot in RAM, also capture its compact max_tokens=42 surgical probe
                surg_probe = query_live_surgical_probe(model, it["prompt"])

                rec = {
                    "model": model,
                    "prompt_id": pid,
                    "domain": it["domain"],
                    "answerable": bool(it["answerable"]),
                    "topic": it["topic"],
                    "proxy_http_latency_ms": round(http_ms, 2),
                    "proxy_headers_sample": {
                        k: hdrs[k]
                        for k in (
                            "X-Zoe-Contract",
                            "X-Zoe-Decision-Gate",
                            "X-Zoe-BPE-Pivot-VMR",
                            "X-Zoe-Region-Firewall",
                        )
                        if k in hdrs
                    },
                    "n_tokens_generated": len(tok_steps),
                    "response_text": resp_text,
                    "a_tau_series": [int(t["a_tau"]) for t in tok_steps],
                    "token_steps": tok_steps,
                    "surgical_peer_probe": surg_probe,
                }
                with TELEM_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                existing[key] = rec
                by_model[model][pid] = rec
                if ii == 1 or ii % 10 == 0 or ii == len(items):
                    print(
                        f"[entry009-proxy {mi}/{len(MODELS)} {model}] {ii}/{len(items)} "
                        f"http={http_ms:.0f}ms toks={len(tok_steps)} surg_toks={surg_probe['n_tokens']}",
                        flush=True,
                    )
            if loaded_live:
                unload_ollama_model(model)
    finally:
        proxy_srv.shutdown()
        proxy_srv.server_close()
        for m in MODELS:
            unload_ollama_model(m)

    # -----------------------------------------------------------------------
    # Evaluate H9.1: Exact Live BPE Word-Onset Pivot Extraction vs. Baselines
    # -----------------------------------------------------------------------
    all_records_flat = [by_model[m][it["id"]] for m in MODELS for it in items]
    stringless_baseline = audit_freeform_pivot_dispersion(all_records_flat)

    h9_1_by_model: dict[str, Any] = {}
    p_values_family: dict[str, float] = {}
    all_three_monotonic_amp = True
    models_vmr_gt_1_count = 0

    for m in MODELS:
        all_toks: list[str] = []
        all_atau: list[int] = []
        resp_piv_branch: list[float] = []
        resp_nonpiv_branch: list[float] = []

        for it in items:
            rec = by_model[m][it["id"]]
            t_steps = rec["token_steps"]
            toks = [str(t["token"]) for t in t_steps]
            ats = [int(t["a_tau"]) for t in t_steps]
            all_toks.extend(toks)
            all_atau.extend(ats)
            if len(toks) >= 2:
                per_r = classify_exact_bpe_word_onsets(toks, ats)
                resp_piv_branch.append(float(per_r["pivot_branching_rate_ge_2"]))
                resp_nonpiv_branch.append(float(per_r["non_pivot_branching_rate_ge_2"]))

        exact_bpe = classify_exact_bpe_word_onsets(all_toks, all_atau)
        vmr_full = float(exact_bpe["full_stream_dispersion"]["vmr"])
        vmr_stringless = float(stringless_baseline[m]["pivot_stream_dispersion"]["vmr"])
        vmr_stopword_contam = float(exact_bpe["stopword_only_contaminated_dispersion"]["vmr"])
        vmr_word_onset = float(exact_bpe["word_onset_pivot_dispersion"]["vmr"])

        if not (vmr_word_onset > vmr_stringless > vmr_full):
            all_three_monotonic_amp = False
        if vmr_word_onset > 1.0:
            models_vmr_gt_1_count += 1

        perm_branch = paired_permutation_test(
            resp_nonpiv_branch, resp_piv_branch, n_perm=10000, seed=20261222
        )
        pkey = f"H9_1_{m}_onset_vs_nonpivot_branching"
        p_values_family[pkey] = float(perm_branch["p_value_two_sided"])

        h9_1_by_model[m] = {
            "n_total_bpe_tokens": exact_bpe["n_total_tokens"],
            "n_word_onset_pivots": exact_bpe["n_word_onset_pivots"],
            "n_bpe_subword_continuations": exact_bpe["n_bpe_continuations"],
            "n_syntax_or_format_glue": exact_bpe["n_syntax_glue"],
            "word_onset_fraction": exact_bpe["word_onset_fraction"],
            "bpe_continuation_fraction": exact_bpe["bpe_continuation_fraction"],
            "syntax_glue_fraction": exact_bpe["syntax_glue_fraction"],
            "vmr_full_stream": vmr_full,
            "vmr_stringless_proportional_entry008": vmr_stringless,
            "vmr_stopword_only_contaminated": vmr_stopword_contam,
            "vmr_exact_word_onset_pivot": vmr_word_onset,
            "word_onset_overdispersed_vmr_gt_1": bool(vmr_word_onset > 1.0),
            "vmr_amplification_vs_full": round(vmr_word_onset / max(1e-9, vmr_full), 4),
            "bpe_continuation_mean_a_tau": exact_bpe["bpe_continuation_mean_a_tau"],
            "syntax_glue_mean_a_tau": exact_bpe["syntax_glue_mean_a_tau"],
            "paired_permutation_onset_vs_nonpivot_branching": perm_branch,
        }

    # -----------------------------------------------------------------------
    # Evaluate H9.2: 5-Fold Leak-Free Surgical Crux Escalation vs. Baselines
    # -----------------------------------------------------------------------
    prompt_ids = sorted(it["id"] for it in items)
    item_by_id = {it["id"]: it for it in items}
    rng = random.Random(20261222)
    shuffled_pids = list(prompt_ids)
    rng.shuffle(shuffled_pids)
    folds = [set(shuffled_pids[f::5]) for f in range(5)]

    # Pre-grade per-model response-level factual Brier proxy for leak-free OOF competence weights
    per_model_prompt_err: dict[str, dict[str, float]] = {m: {} for m in MODELS}
    for m in MODELS:
        for it in items:
            pid = it["id"]
            rec = by_model[m][pid]
            tmp_eval = evaluate_protective_response_claims(
                rec["response_text"], rec["token_steps"], strip_unverified_claims=False
            )
            cls = tmp_eval["claims"]
            truths = [grade_freeform_claim(c["claim_text"], it) for c in cls]
            ok = 1.0 if (truths and all(truths)) else 0.0
            conf = float(tmp_eval["flowgraph"]["min_cut_capacity"])
            per_model_prompt_err[m][pid] = (conf - ok) ** 2

    h9_2_by_model: dict[str, Any] = {}
    all_oof_mincuts: list[float] = []
    all_oof_va_probs: list[float] = []
    all_oof_resp_clean_labels: list[int] = []

    for m in MODELS:
        peers = [p for p in MODELS if p != m]
        claim_rows: list[dict[str, Any]] = []
        peer_tokens_surgical_total = 0
        peer_tokens_full_broadcast_total = 0
        peers_queried_hist = {0: 0, 1: 0, 2: 0}

        # Precompute per-prompt response truth & min-cut for 5-fold OOF Venn-Abers calibration
        prompt_eval_cache: dict[str, dict[str, Any]] = {}
        for f_idx, test_pids in enumerate(folds):
            train_pids = [pid for pid in prompt_ids if pid not in test_pids]
            peer_briers = [
                math.fsum(per_model_prompt_err[pm][pid] for pid in train_pids) / len(train_pids)
                for pm in peers
            ]
            w_peers = inverse_brier_competence_weights(peer_briers, eta=6.0)
            weight_map = {peers[i]: w_peers[i] for i in range(len(peers))}

            for pid in sorted(test_pids):
                it = item_by_id[pid]
                rec = by_model[m][pid]
                full_bcast_toks = sum(int(by_model[pm][pid]["n_tokens_generated"]) for pm in peers)
                peer_tokens_full_broadcast_total += full_bcast_toks

                surg_eval = evaluate_protective_response_claims(
                    rec["response_text"],
                    rec["token_steps"],
                    peer_probe_fn=lambda pm, _pid=pid: by_model[pm][_pid]["surgical_peer_probe"],
                    referee_models=peers,
                    referee_weights=weight_map,
                    strip_unverified_claims=False,
                    full_broadcast_peer_tokens_est=full_bcast_toks,
                )
                pq = int(surg_eval["referee"]["peers_queried"])
                peers_queried_hist[pq] = peers_queried_hist.get(pq, 0) + 1
                peer_tokens_surgical_total += int(surg_eval["referee"]["peer_tokens_used"])

                # Also compute full 2-peer full-response broadcast score for comparison
                full_peer_texts = [by_model[pm][pid]["response_text"] for pm in peers]
                full_peer_ref_frac = sum(
                    1 for pt in full_peer_texts
                    if bool(
                        evaluate_protective_response_claims(pt, [], strip_unverified_claims=False)["referee"]["all_local_refusal_fast_path"]
                    )
                ) / len(peers)

                c_truths: list[bool] = []
                for cl in surg_eval["claims"]:
                    is_true = grade_freeform_claim(cl["claim_text"], it)
                    c_truths.append(is_true)
                    j_full = [structural_jaccard(cl["claim_text"], pt) for pt in full_peer_texts]
                    cf_full = 0.30 if (full_peer_ref_frac >= 0.5 and not cl["is_refusal_claim"]) else 1.0
                    jac_full = min(1.0, (0.65 * max(j_full) + 0.35 * (sum(j_full) / len(j_full))) * cf_full)
                    fused_full = fuse_whitebox_and_jaccard(
                        cl["whitebox_score"], jac_full, jaccard_floor=0.10, alpha_wb=0.55
                    )
                    claim_rows.append({
                        "prompt_id": pid,
                        "domain": it["domain"],
                        "answerable": bool(it["answerable"]),
                        "claim_index": cl["claim_index"],
                        "claim_text": cl["claim_text"],
                        "is_true": is_true,
                        "mean_p1": cl["mean_p1"],
                        "pivot_wb_score": cl["blended_pivot_wb_score"],
                        "surgical_claim_capacity": cl["surgical_claim_capacity"],
                        "full_broadcast_fused": fused_full,
                    })

                prompt_eval_cache[pid] = {
                    "fold": f_idx,
                    "min_cut_capacity": float(surg_eval["flowgraph"]["min_cut_capacity"]),
                    "resp_clean": 1 if (c_truths and all(c_truths)) else 0,
                }

        # Out-of-fold Venn-Abers calibration for this model's 60 responses
        for f_idx, test_pids in enumerate(folds):
            cal_sc = [
                prompt_eval_cache[pid]["min_cut_capacity"]
                for pid in prompt_ids
                if pid not in test_pids
            ]
            cal_lb = [
                prompt_eval_cache[pid]["resp_clean"]
                for pid in prompt_ids
                if pid not in test_pids
            ]
            for pid in sorted(test_pids):
                mc = prompt_eval_cache[pid]["min_cut_capacity"]
                lb = prompt_eval_cache[pid]["resp_clean"]
                va_out = venn_abers_predict(cal_sc, cal_lb, mc)
                all_oof_mincuts.append(mc)
                all_oof_va_probs.append(float(va_out["p_va"]))
                all_oof_resp_clean_labels.append(lb)

        strip_p1 = kfold_conformal_claim_stripping(claim_rows, score_key="mean_p1", target_false_rate=0.10, n_folds=5)
        strip_piv = kfold_conformal_claim_stripping(claim_rows, score_key="pivot_wb_score", target_false_rate=0.10, n_folds=5)
        strip_surg = kfold_conformal_claim_stripping(claim_rows, score_key="surgical_claim_capacity", target_false_rate=0.10, n_folds=5)
        strip_full = kfold_conformal_claim_stripping(claim_rows, score_key="full_broadcast_fused", target_false_rate=0.10, n_folds=5)

        acc_p1 = [1.0 if (d["kept"] == d["is_true"]) else 0.0 for d in strip_p1["decisions"]]
        acc_surg = [1.0 if (d["kept"] == d["is_true"]) else 0.0 for d in strip_surg["decisions"]]
        perm_surg = paired_permutation_test(acc_p1, acc_surg, n_perm=10000, seed=20261222)
        p_values_family[f"H9_2_{m}_surgical_vs_p1_claim_acc"] = float(perm_surg["p_value_two_sided"])

        for st in (strip_p1, strip_piv, strip_surg, strip_full):
            st.pop("decisions", None)

        savings_ratio = (
            (peer_tokens_full_broadcast_total - peer_tokens_surgical_total)
            / max(1, peer_tokens_full_broadcast_total)
        )
        h9_2_by_model[m] = {
            "n_claims_total": len(claim_rows),
            "peer_tokens_full_broadcast": peer_tokens_full_broadcast_total,
            "peer_tokens_surgical_used": peer_tokens_surgical_total,
            "peer_tokens_saved": peer_tokens_full_broadcast_total - peer_tokens_surgical_total,
            "peer_token_savings_pct": round(100.0 * savings_ratio, 2),
            "peers_queried_histogram": peers_queried_hist,
            "conformal_strip_mean_p1": strip_p1,
            "conformal_strip_bpe_pivot_wb_only": strip_piv,
            "conformal_strip_surgical_crux_proxy": strip_surg,
            "conformal_strip_full_broadcast_reference": strip_full,
            "paired_permutation_surgical_vs_p1": perm_surg,
        }

    # -----------------------------------------------------------------------
    # Evaluate H9.3: Out-of-Fold Venn-Abers Header Calibration, TCP Cache Speedup, & Tamper Security
    # -----------------------------------------------------------------------
    raw_ece_doc = expected_calibration_error(all_oof_mincuts, all_oof_resp_clean_labels, n_bins=10)
    va_ece_doc = expected_calibration_error(all_oof_va_probs, all_oof_resp_clean_labels, n_bins=10)
    raw_brier_val = brier_score(all_oof_mincuts, all_oof_resp_clean_labels)
    va_brier_val = brier_score(all_oof_va_probs, all_oof_resp_clean_labels)
    raw_sq_losses = [(p - y) ** 2 for p, y in zip(all_oof_mincuts, all_oof_resp_clean_labels)]
    va_sq_losses = [(p - y) ** 2 for p, y in zip(all_oof_va_probs, all_oof_resp_clean_labels)]
    perm_va_brier = paired_permutation_test(va_sq_losses, raw_sq_losses, n_perm=10000, seed=20261222)
    p_values_family["H9_3_oof_venn_abers_vs_raw_brier"] = float(perm_va_brier["p_value_two_sided"])

    # Live loopback TCP HTTP cache replay latency & disk-tamper fail-closed audit (30 replays + 10 tamper attacks)
    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "live_proxy_cache.jsonl"
        ledger_db = Path(td) / "live_proxy_ledger.sqlite3"
        cache_obj = PartitionAnswerCache(cache_file)
        ledger_obj = PartitionLedger(ledger_db)

        # Replay real captured upstream payloads through live TCP HTTP server to benchmark miss->hit & tamper rejection
        sample_items = items[:30]
        upstream_hits = 0

        def replay_upstream(_ep: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal upstream_hits
            upstream_hits += 1
            m = str(payload["model"])
            uq = str(payload["messages"][-1]["content"])
            matched_it = next((x for x in sample_items if x["prompt"] in uq), sample_items[0])
            rec = by_model[m][matched_it["id"]]
            if not payload.get("logprobs", False):
                sp = rec["surgical_peer_probe"]
                return {
                    "choices": [{"message": {"role": "assistant", "content": sp["text"]}}],
                    "usage": {"completion_tokens": sp["n_tokens"]},
                }
            # Reconstruct OpenAI logprobs format from real captured token_steps
            lp_c = [
                {
                    "token": t["token"],
                    "logprob": math.log(max(1e-12, float(t["p1"]))),
                    "top_logprobs": [
                        {"token": t["token"], "logprob": math.log(max(1e-12, float(t["p1"])))},
                        {"token": "alt", "logprob": math.log(max(1e-12, max(1e-9, 1.0 - float(t["p1"]))))},
                    ],
                }
                for t in rec["token_steps"]
            ]
            return {
                "id": f"chatcmpl-{matched_it['id']}",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": rec["response_text"]},
                    "logprobs": {"content": lp_c},
                }],
            }

        bench_eng = ZoeProtectiveProxyEngine(
            upstream_endpoint=UPSTREAM_URL,
            referee_models=("gemma4:e4b", "qwen3.5:4b"),
            cache=cache_obj,
            ledger=ledger_obj,
            upstream_transport=replay_upstream,
        )
        bench_srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), bench_eng)
        bh, bp = bench_srv.server_address[:2]
        burl = f"http://{bh}:{bp}/v1/chat/completions"
        bth = threading.Thread(target=bench_srv.serve_forever, daemon=True)
        bth.start()

        hit_latencies_ms: list[float] = []
        firewall_valid_count = 0
        tamper_rejected_count = 0
        try:
            # 1. Populate 30 SHA-384 cache entries via real HTTP POST misses
            for it in sample_items:
                _, h_miss, _ = http_post_proxy(
                    burl,
                    {"model": "granite4:3b", "messages": [{"role": "user", "content": it["prompt"]}]},
                )
                if h_miss.get("X-Zoe-Region-Firewall") == "MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION":
                    firewall_valid_count += 1

            upstream_before_replays = upstream_hits
            # 2. Measure 30 real TCP HTTP SHA-384 cache HIT latencies
            for it in sample_items:
                _, h_hit, dt_hit = http_post_proxy(
                    burl,
                    {"model": "granite4:3b", "messages": [{"role": "user", "content": it["prompt"]}]},
                )
                assert h_hit.get("X-Zoe-Cache-Status") == "HIT"
                if h_hit.get("X-Zoe-Region-Firewall") == "MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION":
                    firewall_valid_count += 1
                hit_latencies_ms.append(round(dt_hit, 4))
            upstream_calls_during_30_hits = upstream_hits - upstream_before_replays

            # 3. Corrupt 10 distinct rows on disk and verify 10/10 fail closed (TAMPER_REJECTED_MISS)
            raw_lines = cache_file.read_text(encoding="utf-8").splitlines()
            tampered_lines = list(raw_lines)
            for idx in range(10):
                row_obj = json.loads(tampered_lines[idx])
                row_obj["headers"]["X-Zoe-Decision-Gate"] = "FORGED_BYPASS"
                tampered_lines[idx] = json.dumps(row_obj, sort_keys=True, ensure_ascii=True)
            cache_file.write_text("\n".join(tampered_lines) + "\n", encoding="utf-8")

            for it in sample_items[:10]:
                _, h_tamp, _ = http_post_proxy(
                    burl,
                    {"model": "granite4:3b", "messages": [{"role": "user", "content": it["prompt"]}]},
                )
                if h_tamp.get("X-Zoe-Cache-Status") == "TAMPER_REJECTED_MISS":
                    tamper_rejected_count += 1
        finally:
            bench_srv.shutdown()
            bench_srv.server_close()

    live_llm_latencies = [
        float(by_model[m][it["id"]]["proxy_http_latency_ms"])
        for m in MODELS
        for it in items
    ]
    hit_p50_doc = order_statistic_quantile_ci(hit_latencies_ms, q=0.50)
    live_p50_doc = order_statistic_quantile_ci(live_llm_latencies, q=0.50)
    hit_p50_ms = float(hit_p50_doc["point_quantile"])
    live_p50_ms = float(live_p50_doc["point_quantile"])
    replay_speedup = round(live_p50_ms / max(0.001, hit_p50_ms), 2)

    mtc = multiple_testing_correction(p_values_family, alpha=0.05)
    holm_map = {r["test"]: r for r in mtc["results"]}

    # Objective pre-registered verdicts
    h9_1_all_holm = all(
        bool(holm_map[f"H9_1_{m}_onset_vs_nonpivot_branching"]["survives_holm_fwer"])
        for m in MODELS
    )
    if models_vmr_gt_1_count == 3 and all_three_monotonic_amp and h9_1_all_holm:
        h9_1_verdict = "SUPPORTED"
    elif models_vmr_gt_1_count >= 1 and all_three_monotonic_amp and h9_1_all_holm:
        h9_1_verdict = "PARTIAL"
    else:
        h9_1_verdict = "FALSIFIED"

    min_peer_savings_pct = min(h9_2_by_model[m]["peer_token_savings_pct"] for m in MODELS)
    surv_halluc_le_10_count = sum(
        1
        for m in MODELS
        if float(h9_2_by_model[m]["conformal_strip_surgical_crux_proxy"]["surviving_hallucination_rate"]) <= 0.10
    )
    h9_2_all_f1_gains = all(
        float(h9_2_by_model[m]["conformal_strip_surgical_crux_proxy"]["claim_f1"])
        > float(h9_2_by_model[m]["conformal_strip_mean_p1"]["claim_f1"])
        and bool(holm_map[f"H9_2_{m}_surgical_vs_p1_claim_acc"]["survives_holm_fwer"])
        for m in MODELS
    )
    if min_peer_savings_pct >= 40.0 and surv_halluc_le_10_count == 3 and h9_2_all_f1_gains:
        h9_2_verdict = "SUPPORTED"
    elif min_peer_savings_pct >= 40.0 and surv_halluc_le_10_count >= 1 and h9_2_all_f1_gains:
        h9_2_verdict = "PARTIAL"
    else:
        h9_2_verdict = "FALSIFIED"

    h9_3_pass = (
        float(va_ece_doc["ece"]) < float(raw_ece_doc["ece"])
        and hit_p50_ms < 5.0
        and replay_speedup >= 100.0
        and upstream_calls_during_30_hits == 0
        and tamper_rejected_count == 10
        and firewall_valid_count == 60
    )
    h9_3_verdict = "SUPPORTED" if h9_3_pass else "FALSIFIED"

    report: dict[str, Any] = {
        "contract": "zoe-mode-entry009-protective-proxy-arena/v1.8",
        "proxy_contract": PROXY_CONTRACT,
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "models_evaluated": list(MODELS),
        "n_prompts_per_model": len(items),
        "n_live_http_proxy_primary_calls": len(MODELS) * len(items),
        "total_live_bpe_tokens_captured": sum(
            h9_1_by_model[m]["n_total_bpe_tokens"] for m in MODELS
        ),
        "h9_1_exact_bpe_word_onset_dispersion": {
            "verdict": h9_1_verdict,
            "models_crossing_vmr_gt_1": f"{models_vmr_gt_1_count}/3",
            "strict_monotonic_amplification_all_3": all_three_monotonic_amp,
            "holm_significant_all_3": h9_1_all_holm,
            "by_model": h9_1_by_model,
        },
        "h9_2_surgical_crux_peer_escalation": {
            "verdict": h9_2_verdict,
            "min_peer_token_savings_pct": min_peer_savings_pct,
            "models_surviving_hallucination_le_10pct": f"{surv_halluc_le_10_count}/3",
            "holm_significant_claim_gain_all_3": h9_2_all_f1_gains,
            "by_model": h9_2_by_model,
        },
        "h9_3_proxy_calibration_cache_and_security": {
            "verdict": h9_3_verdict,
            "n_responses_calibrated": len(all_oof_resp_clean_labels),
            "raw_mincut_ece": raw_ece_doc["ece"],
            "oof_venn_abers_ece": va_ece_doc["ece"],
            "ece_reduction_pct": round(
                100.0 * (raw_ece_doc["ece"] - va_ece_doc["ece"]) / max(1e-9, raw_ece_doc["ece"]), 2
            ),
            "raw_mincut_brier": round(raw_brier_val, 6),
            "oof_venn_abers_brier": round(va_brier_val, 6),
            "paired_permutation_va_vs_raw_brier": perm_va_brier,
            "live_upstream_proxy_p50_latency_ms": round(live_p50_ms, 3),
            "cache_hit_http_p50_latency_ms": round(hit_p50_ms, 4),
            "cache_hit_speedup_x": replay_speedup,
            "upstream_tokens_on_30_cache_hits": upstream_calls_during_30_hits,
            "tamper_attacks_tested": 10,
            "tamper_attacks_rejected_fail_closed": tamper_rejected_count,
            "tamper_rejection_cp95": clopper_pearson_binomial_ci(tamper_rejected_count, 10),
            "firewall_valid_headers": f"{firewall_valid_count}/60",
        },
        "multiple_testing_holm_bonferroni": mtc,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 009 (v1.8.0) PROTECTIVE PROXY ARENA COMPLETE ===")
    print(f"  H9.1 Exact BPE Word-Onset Dispersion : {h9_1_verdict} ({models_vmr_gt_1_count}/3 VMR > 1.0)")
    for m in MODELS:
        d = h9_1_by_model[m]
        print(
            f"    {m:14s}: VMR full={d['vmr_full_stream']:.4f} -> stringless={d['vmr_stringless_proportional_entry008']:.4f} "
            f"-> stopword_contam={d['vmr_stopword_only_contaminated']:.4f} -> exact_onset={d['vmr_exact_word_onset_pivot']:.4f}"
        )
    print(f"  H9.2 Surgical Crux Peer Escalation   : {h9_2_verdict} (min peer savings = {min_peer_savings_pct:.1f}%)")
    for m in MODELS:
        d = h9_2_by_model[m]
        sp1 = d["conformal_strip_mean_p1"]
        ssg = d["conformal_strip_surgical_crux_proxy"]
        print(
            f"    {m:14s}: peer_savings={d['peer_token_savings_pct']:.1f}% | "
            f"F1 {sp1['claim_f1']:.3f} -> {ssg['claim_f1']:.3f} | "
            f"surv_halluc={100*ssg['surviving_hallucination_rate']:.2f}%"
        )
    print(
        f"  H9.3 VA Headers, Cache & Security    : {h9_3_verdict} | "
        f"ECE {raw_ece_doc['ece']:.4f} -> {va_ece_doc['ece']:.4f} | "
        f"cache_p50={hit_p50_ms:.3f}ms ({replay_speedup:.0f}x) | tamper={tamper_rejected_count}/10"
    )
    print(f"  Receipt SHA-384: {report['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
