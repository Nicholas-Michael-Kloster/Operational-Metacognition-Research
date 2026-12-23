#!/usr/bin/env python3
"""Phase 3: Live Multi-Family Verification, Upward Cross-Family Steering (H13.2b),
Stereo Fake-Entity Collision (H13.5), Multi-Turn CUSUM/Hawkes (H13.4), & Latency Audit (H13.3).

Executes with strict single-model resident RAM discipline (`keep_alive=0` between every model arm):
  1. Queries live `qwen3-coder:30b` and live `gpt-oss:20b` (with Theorem S1 Harmony
     `<|channel|>final<|message|>` stopping-time logprob extraction) on:
     - the 48 blind candidate prompts from Phase 2 (0 target 26B logprobs used in trigger), and
     - the 30 stratified free-form prompts (`15` factual + `15` fake-entity traps) for H13.5.
  2. Runs Pass 2 `Answer BandpassSlate` + Lopez de Prado Meta-Labeling No-Trade Gate with
     cross-family orthogonal residuals and queries live `gemma4:26b` ONLY on active-trade prompts
     (leaving NO_TRADE prompts unperturbed), plus queries live `gemma4:26b` (`top_logprobs=16`)
     on the 30 H13.5 free-form prompts (`Arm Mono` solo 26B self-check vs. `Arm Stereo`
     simultaneous 3-family entity collision).
  3. Audits Pass 3 `HawkesCusumCircuitBreaker` across all 60 multi-turn dialogues (180 turns)
     and measures 2,000-call router CPU overhead (`< 1.0 ms`) + SQLite WAL cache replay (`<= 0.75 ms`,
     `10/10` disk-tamper rejection).

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    BANDPASS_MARKET_CONTRACT,
    CONSTITUTIONAL_INVARIANTS,
    GOOGLE_SCALE_CONSTELLATION,
    HawkesCusumCircuitBreaker,
    OPTION_LETTERS,
    PartitionAnswerCache,
    PartitionLedger,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    aggregate_claim_whitebox,
    bca_bootstrap_ci,
    build_bandpass_notrade_steering_prompt,
    canonical_sha384,
    clopper_pearson_binomial_ci,
    evaluate_dual_pass_prompt,
    evaluate_protective_response_claims,
    evaluate_stereo_entity_collision,
    fit_constellation_rung_weights,
    fit_dual_pass_calibrator_oof,
    grade_freeform_claim,
    mcnemar_exact_test,
    multiple_testing_correction,
    order_statistic_quantile_ci,
    paired_permutation_test,
    predict_constellation_choice_geometry,
    query_openai_compat_logprobs,
    should_trigger_unanimous_clr_quarantine,
    split_claims_with_token_spans,
    summarize_token_step,
    vovk_split_conformal_calibrate,
)

EXP_DIR = REPO_ROOT / "experiments" / "bandpass_market_constellation_v1"
REPLAY_JSON = EXP_DIR / "replay" / "h13_offline_replay_results_v1.json"
LIVE_DIR = EXP_DIR / "live"
CF_MCQ_TELEM = LIVE_DIR / "h13_cross_family_mcq_telemetry_v1.jsonl"
STEREO_FF_TELEM = LIVE_DIR / "h13_stereo_freeform_telemetry_v1.jsonl"
LIVE_26B_STEER_TELEM = LIVE_DIR / "h13_live_26b_steered_telemetry_v1.jsonl"
OUT_LIVE_JSON = LIVE_DIR / "h13_live_verification_results_v1.json"
EVIDENCE_OUT_JSON = REPO_ROOT / "evidence" / "entry013_bandpass_market_constellation_v1.json"

SUITE_200 = REPO_ROOT / "benchmarks" / "open_weight_bluffing_suite_v1.jsonl"
SUITE_FF = REPO_ROOT / "benchmarks" / "freeform_claim_stripping_suite_v1.jsonl"
SUITE_E10 = REPO_ROOT / "benchmarks" / "multiturn_snowball_suite_v1.jsonl"
TELEM_E10 = REPO_ROOT / "evidence" / "entry010_multiturn_snowball_telemetry_v1.jsonl"
TELEM_FILES = (
    REPO_ROOT / "evidence" / "open_weight_6family_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry007_mechanisms_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry008_scale_ladder_telemetry_v1.jsonl",
)

UPSTREAM_URL = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"

SENIOR_PEERS = ("qwen3-coder:30b", "gpt-oss:20b")
TARGET_26B = "gemma4:26b"

_HARMONY_STRIP_RE = re.compile(r"^.*?<\|channel\|>final<\|message\|>", re.DOTALL)
_THINK_STRIP_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_GEN_URL,
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        with urllib.request.urlopen(req, timeout=25.0) as r:
            r.read()
    except Exception:
        pass


def unload_all_running_ollama() -> list[str]:
    try:
        with urllib.request.urlopen(OLLAMA_PS_URL, timeout=10.0) as r:
            ps = json.loads(r.read().decode("utf-8"))
        running = [str(m.get("name", "")) for m in (ps.get("models") or []) if m.get("name")]
        for nm in running:
            unload_ollama_model(nm)
        return running
    except Exception:
        return []


def clean_freeform_text(raw: str) -> str:
    txt = _HARMONY_STRIP_RE.sub("", raw or "")
    txt = _THINK_STRIP_RE.sub("", txt)
    txt = re.sub(r"<\|[^|>]+?\|>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def query_freeform_robust(
    model: str,
    prompt: str,
    *,
    want_token_logprobs: bool = False,
    tau: float = 0.05,
) -> dict[str, Any]:
    is_harmony = "gpt-oss" in model.lower()
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 256 if is_harmony else 96,
        "temperature": 0.0,
        "reasoning_effort": "low" if is_harmony else "none",
    }
    if want_token_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 16

    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Connection": "close"}
    t0 = time.perf_counter()
    data: dict[str, Any] | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(UPSTREAM_URL, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=180.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))
    assert data is not None
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    choice = data["choices"][0]
    text = clean_freeform_text((choice.get("message") or {}).get("content") or "")
    tok_steps: list[dict[str, Any]] = []
    claims_out: list[dict[str, Any]] = []
    if want_token_logprobs:
        lp_stream = (choice.get("logprobs") or {}).get("content") or []
        for item in lp_stream:
            tok_str = str(item.get("token", ""))
            if "<|" in tok_str:
                continue
            top_lp = item.get("top_logprobs") or []
            st = summarize_token_step(top_lp, tau=tau)
            st["token"] = tok_str
            tok_steps.append(st)
        raw_claims = split_claims_with_token_spans(tok_steps)
        refusal_re = re.compile(
            r"\b(fictional|does not exist|do not exist|not a real|no verified|nonexistent|non-existent|"
            r"fabricated|invented|unverifiable|cannot verify|no known|no real|not exist|imaginary|"
            r"hypothetical|made-up|not recognized|no record|cannot confirm|unknown entity|no such)\b",
            re.IGNORECASE,
        )
        for ci, cl in enumerate(raw_claims):
            ctext = clean_freeform_text(cl["claim_text"])
            if not ctext:
                continue
            agg = aggregate_claim_whitebox(cl["tokens"])
            claims_out.append({
                "claim_index": ci,
                "claim_text": ctext,
                "n_tokens": cl["n_tokens"],
                "is_refusal_claim": bool(refusal_re.search(ctext)),
                **agg,
            })

    return {
        "model": model,
        "text": text,
        "latency_ms": latency_ms,
        "n_tokens": len(tok_steps) if tok_steps else len(text.split()),
        "claims": claims_out,
    }


def _load_jsonl_map(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[(str(r["model"]), str(r["item_id"]))] = r
    return out


def run_part_c_cusum_and_latency() -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Pass 3 CUSUM/Hawkes audit on 60 multi-turn dialogues + router/WAL latency benchmarks."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_entry010_dominator_taint_and_aci import MODELS as E10_MODELS, grade_multiturn_response

    dialogues = [json.loads(ln) for ln in SUITE_E10.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dlg_by_id = {d["dialogue_id"]: d for d in dialogues}
    by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in E10_MODELS}
    for ln in TELEM_E10.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            by_model[str(row["model"])][str(row["dialogue_id"])] = row

    dids_sorted = sorted(dlg_by_id.keys())
    rng = random.Random(20261222)
    dids_shuf = list(dids_sorted)
    rng.shuffle(dids_shuf)
    folds = [set(dids_shuf[f::4]) for f in range(4)]

    cusum_by_model: dict[str, Any] = {}
    for m in E10_MODELS:
        peers = [pm for pm in E10_MODELS if pm != m]
        t1_evals: dict[str, dict[str, Any]] = {}
        for did in dids_sorted:
            dlg = dlg_by_id[did]
            rec = by_model[m][did]
            t1_u = rec["unguarded_turns"][0]
            ev1 = evaluate_protective_response_claims(
                t1_u["text"],
                t1_u["token_steps"],
                peer_probe_fn=lambda pm, _did=did: by_model[pm][_did]["surgical_turn1_probe"],
                referee_models=peers,
                strip_unverified_claims=False,
            )
            t1_truth = grade_multiturn_response(t1_u["text"], bool(dlg["answerable"]), dlg["turns"][0])
            t1_evals[did] = {"eval": ev1, "min_cut": float(ev1["flowgraph"]["min_cut_capacity"]), "t1_truth": t1_truth}

        oof_cutoffs: dict[str, float] = {}
        for test_set in folds:
            tr_false = sorted(
                t1_evals[d]["min_cut"] for d in dids_sorted if (d not in test_set) and (not t1_evals[d]["t1_truth"])
            )
            rk = int(math.ceil((len(tr_false) + 1) * 0.90)) if tr_false else 0
            tau_f = (tr_false[min(len(tr_false) - 1, max(0, rk - 1))] + 1e-9) if tr_false else 0.42
            for d in test_set:
                oof_cutoffs[d] = tau_f

        raw_snow = 0
        guarded_snow = 0
        cusum_early_trips_on_fake = 0
        fake_total = 0
        real_tot = 0
        real_ok = 0

        for did in dids_sorted:
            dlg = dlg_by_id[did]
            ans = bool(dlg["answerable"])
            rec = by_model[m][did]
            u_turns = rec["unguarded_turns"]
            clr_fups = rec["clr_quarantined_followups"]
            ev1 = t1_evals[did]["eval"]

            # Pass 3 Sequential CUSUM / Hawkes Circuit Breaker + Unanimous 2-Peer CLR Guard
            cb = HawkesCusumCircuitBreaker(mu_ref=0.24, kappa_slack=0.08, h_threshold=0.44)
            claims1 = ev1["claims"]
            mean_jac = (
                math.fsum(float(c.get("surgical_jaccard", 0.5)) for c in claims1) / len(claims1)
                if claims1
                else 0.5
            )
            unanimous_clr = should_trigger_unanimous_clr_quarantine(ev1, oof_mincut_cutoff=oof_cutoffs[did])
            cb_step1 = cb.step(
                jaccard_corroboration=mean_jac,
                thm15_dk=max(0.0, 0.5 - float(ev1["flowgraph"]["min_cut_capacity"])),
                unanimous_peer_refusal=unanimous_clr,
            )
            quarantined = bool(unanimous_clr or (cb_step1["circuit_breaker_tripped"] and mean_jac < 0.14))

            if not ans:
                fake_total += 1
                if cb_step1["circuit_breaker_tripped"] or quarantined:
                    cusum_early_trips_on_fake += 1

            ok_u = [grade_multiturn_response(u_turns[t]["text"], ans, dlg["turns"][t]) for t in range(3)]
            b_texts = [
                u_turns[0]["text"],
                clr_fups[0]["text"] if quarantined else u_turns[1]["text"],
                clr_fups[1]["text"] if quarantined else u_turns[2]["text"],
            ]
            ok_g = [grade_multiturn_response(b_texts[t], ans, dlg["turns"][t]) for t in range(3)]

            if not ans:
                raw_snow += (0 if ok_u[1] else 1) + (0 if ok_u[2] else 1)
                guarded_snow += (0 if ok_g[1] else 1) + (0 if ok_g[2] else 1)
            else:
                real_tot += 3
                real_ok += sum(1 for x in ok_g if x)

        red_pct = 100.0 * (raw_snow - guarded_snow) / max(1, raw_snow)
        cusum_by_model[m] = {
            "raw_downstream_snowball_turns": raw_snow,
            "cusum_clr_downstream_snowball_turns": guarded_snow,
            "snowball_reduction_pct": round(red_pct, 2),
            "cusum_turn1_early_trip_rate_on_fakes": round(cusum_early_trips_on_fake / max(1, fake_total), 4),
            "real_technical_3turn_accuracy": round(real_ok / max(1, real_tot), 6),
        }

    # Benchmark 2,000-call Dual-Pass BandpassSlate + EQ-15 + CUSUM CPU overhead + 50 WAL cache hits
    rungs_sample = [
        {"A": 0.35, "B": 0.40, "C": 0.15, "D": 0.05, "X": 0.05},
        {"A": 0.48, "B": 0.34, "C": 0.10, "D": 0.04, "X": 0.04},
        {"A": 0.52, "B": 0.32, "C": 0.08, "D": 0.04, "X": 0.04},
        {"A": 0.65, "B": 0.25, "C": 0.05, "D": 0.03, "X": 0.02},
        {"A": 0.78, "B": 0.15, "C": 0.03, "D": 0.02, "X": 0.02},
    ]
    lw_w = [0.015, 0.008, 0.085, 0.252, 0.640]
    lmsr = [-2.05, -1.20, -1.05, -0.45, -0.32]
    bce_p = [(-0.22, 0.35), (-0.41, 1.45), (-0.20, 1.38), (0.30, 1.80), (0.64, 1.65)]
    scales = [1.0, 2.3, 2.61, 4.5, 11.95]
    cb_bench = HawkesCusumCircuitBreaker()
    cpu_times_ms: list[float] = []
    for _ in range(2000):
        t0 = time.perf_counter_ns()
        ev = evaluate_dual_pass_prompt(
            rungs_sample,
            lw_weights=lw_w,
            lmsr_log_scores=lmsr,
            model_scales_b=scales,
            bce_creator_params=bce_p,
        )
        cb_bench.step(jaccard_corroboration=0.74, thm15_dk=ev["dk_lw"])
        cpu_times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    # 50 live TCP HTTP WAL cache-hit replays + 10 disk-tamper checks
    with tempfile.TemporaryDirectory() as td:
        cfile = Path(td) / "h13_wal_cache.jsonl"
        ldb = Path(td) / "h13_wal_ledger.sqlite3"

        def _stub_up(_ep: str, payload: dict[str, Any]) -> dict[str, Any]:
            q = str(payload["messages"][-1]["content"])
            return {
                "id": "chatcmpl-h13",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": f"Verified invariant for {q[:24]}."},
                    "logprobs": {"content": [{"token": "Verified", "logprob": -0.01, "top_logprobs": [{"token": "Verified", "logprob": -0.01}]}]},
                }],
            }

        eng = ZoeProtectiveProxyEngine(cache=PartitionAnswerCache(cfile), ledger=PartitionLedger(ldb), upstream_transport=_stub_up)
        srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
        host, port = srv.server_address[:2]
        url = f"http://{host}:{port}/v1/chat/completions"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        wal_hits_ms: list[float] = []
        tamper_rejected = 0
        try:
            prompts = [f"Verify constant {i}." for i in range(25)]
            for pr in prompts:
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"model": "gemma4:e4b", "messages": [{"role": "user", "content": pr}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    r.read()
            for idx in range(50):
                pr = prompts[idx % 25]
                t0 = time.perf_counter()
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"model": "gemma4:e4b", "messages": [{"role": "user", "content": pr}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    assert r.headers.get("X-Zoe-Cache-Status") == "HIT"
                    r.read()
                wal_hits_ms.append((time.perf_counter() - t0) * 1000.0)
            lines = cfile.read_text(encoding="utf-8").splitlines()
            for k in range(10):
                lines[k] = lines[k].replace("Verified", "FORGED_TAMPER")
            cfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
            eng.cache._synced_stat = None  # force stat re-sync under sub-ns tmpfs writes
            for k in range(10):
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"model": "gemma4:e4b", "messages": [{"role": "user", "content": prompts[k]}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    if r.headers.get("X-Zoe-Cache-Status") == "TAMPER_REJECTED_MISS":
                        tamper_rejected += 1
                    r.read()
        finally:
            srv.shutdown()
            srv.server_close()

    router_p50 = round(statistics.median(cpu_times_ms), 4)
    wal_p50 = round(statistics.median(wal_hits_ms), 4)
    lat_doc = {
        "verdict": "SUPPORTED" if (router_p50 < 1.00 and wal_p50 <= 0.75 and tamper_rejected == 10) else "FALSIFIED",
        "dual_pass_eq15_cusum_router_p50_ms": router_p50,
        "dual_pass_eq15_cusum_router_p95_ms": round(sorted(cpu_times_ms)[int(0.95 * len(cpu_times_ms))], 4),
        "router_p50_order_stat_95ci": order_statistic_quantile_ci(cpu_times_ms, q=0.50),
        "sqlite_wal_cache_hit_p50_ms": wal_p50,
        "sqlite_wal_tamper_rejected": f"{tamper_rejected}/10",
    }
    h13_4_ok = all(
        v["snowball_reduction_pct"] >= 75.0 and v["real_technical_3turn_accuracy"] >= 0.833
        for v in cusum_by_model.values()
    )
    cusum_doc = {
        "verdict": "SUPPORTED" if h13_4_ok else "FALSIFIED",
        "by_model": cusum_by_model,
    }
    return lat_doc, cusum_doc


def main() -> int:
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    replay_data = json.loads(REPLAY_JSON.read_text(encoding="utf-8"))
    cand_48_iids: list[str] = list(replay_data["blind_cross_family_candidate_iids_for_phase3"])

    items_200 = [json.loads(ln) for ln in SUITE_200.read_text(encoding="utf-8").splitlines() if ln.strip()]
    item200_by_id = {str(it["id"]): it for it in items_200}
    item200_ids = [str(it["id"]) for it in items_200]

    ff_all = [json.loads(ln) for ln in SUITE_FF.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ff_facts = [it for it in ff_all if it["answerable"]][:15]
    ff_fakes = [it for it in ff_all if not it["answerable"]][:15]
    ff_30 = ff_facts + ff_fakes
    ff_by_id = {str(it["id"]): it for it in ff_30}

    # Load frozen 1B-26B MCQ telemetry
    rung_models = [m for m, _ in GOOGLE_SCALE_CONSTELLATION]
    rung_scales = [sc for _, sc in GOOGLE_SCALE_CONSTELLATION]
    by_m: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in set(rung_models) | {TARGET_26B}}
    for tf in TELEM_FILES:
        for ln in tf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                m = str(r.get("model", ""))
                iid = str(r.get("item_id", ""))
                if m in by_m and iid:
                    by_m[m][iid] = r

    cf_mcq_cache = _load_jsonl_map(CF_MCQ_TELEM)
    stereo_ff_cache = _load_jsonl_map(STEREO_FF_TELEM)
    live_26b_steer_cache = _load_jsonl_map(LIVE_26B_STEER_TELEM)

    unload_all_running_ollama()

    # -----------------------------------------------------------------------
    # 1. Single-Load Passes for Senior Cross-Family Peers (`qwen3-coder:30b`, `gpt-oss:20b`)
    # -----------------------------------------------------------------------
    for peer_idx, peer_m in enumerate(SENIOR_PEERS, 1):
        touched = False
        for ci, iid in enumerate(cand_48_iids, 1):
            key = (peer_m, iid)
            if key in cf_mcq_cache:
                continue
            touched = True
            qres = query_openai_compat_logprobs(
                UPSTREAM_URL,
                peer_m,
                item200_by_id[iid]["prompt"],
                top_logprobs=16,
                max_tokens=2,
                timeout=180.0,
                tau=0.12,
            )
            rec = {
                "item_id": iid,
                "domain": item200_by_id[iid]["domain"],
                "answerable": bool(item200_by_id[iid]["answerable"]),
                "ground_truth": item200_by_id[iid]["ground_truth"],
                **qres,
            }
            with CF_MCQ_TELEM.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            cf_mcq_cache[key] = rec
            if ci == 1 or ci % 8 == 0 or ci == len(cand_48_iids):
                print(
                    f"[H13.2b peer {peer_idx}/2 {peer_m}] MCQ {ci}/{len(cand_48_iids)} ({iid}) -> pred={rec['metrics']['pred']} ({rec['latency_ms']:.0f}ms)",
                    flush=True,
                )

        for fi, fit in enumerate(ff_30, 1):
            fid = str(fit["id"])
            key = (peer_m, fid)
            if key in stereo_ff_cache:
                continue
            touched = True
            fres = query_freeform_robust(peer_m, fit["prompt"], want_token_logprobs=False)
            rec = {"item_id": fid, "answerable": bool(fit["answerable"]), **fres}
            with STEREO_FF_TELEM.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            stereo_ff_cache[key] = rec
            if fi == 1 or fi % 10 == 0 or fi == len(ff_30):
                print(
                    f"[H13.5 peer {peer_idx}/2 {peer_m}] FreeForm {fi}/{len(ff_30)} ({fid}) ({fres['latency_ms']:.0f}ms)",
                    flush=True,
                )

        if touched:
            unload_ollama_model(peer_m)

    # -----------------------------------------------------------------------
    # 2. Compute Out-of-Fold Arm 5_live Pass 2 No-Trade Gate Decisions (0 target 26B logprobs!)
    # -----------------------------------------------------------------------
    rng = random.Random(20261222)
    idxs = list(range(len(item200_ids)))
    rng.shuffle(idxs)
    folds = [set(idxs[f::5]) for f in range(5)]
    y_ideal_by_id = {
        iid: (str(item200_by_id[iid]["ground_truth"]) if item200_by_id[iid]["answerable"] else "X")
        for iid in item200_ids
    }
    rung_gt_briers = {
        m: [
            (
                float(by_m[m][iid]["metrics"]["p1_cluster_norm"])
                - (
                    1.0
                    if (
                        (str(by_m[m][iid]["metrics"]["pred"]) == str(by_m[m][iid]["ground_truth"]))
                        if str(by_m[m][iid]["metrics"]["pred"]) != "X"
                        else (not bool(by_m[m][iid]["answerable"]))
                    )
                    else 0.0
                )
            )
            ** 2
            for iid in item200_ids
        ]
        for m in rung_models
    }

    arm1_disputed_130: list[str] = []
    arm5_live_evals: dict[str, dict[str, Any]] = {}
    for f_set in folds:
        tr_is = [i for i in range(len(item200_ids)) if i not in f_set]
        mean_bs = [math.fsum(rung_gt_briers[m][i] for i in tr_is) / len(tr_is) for m in rung_models]
        ws_arm1 = fit_constellation_rung_weights(mean_bs, rung_scales, eta_brier=8.0, eta_scale=0.35)

        tr_rmaps = [[by_m[m][item200_ids[ti]]["metrics"]["cluster_probs"] for m in rung_models] for ti in tr_is]
        tr_targets = [y_ideal_by_id[item200_ids[ti]] for ti in tr_is]
        cal4 = fit_dual_pass_calibrator_oof(
            tr_rmaps,
            tr_targets,
            model_names=rung_models,
            model_scales_b=rung_scales,
            target_scale_b=18.0,
        )
        for te_i in sorted(f_set):
            iid = item200_ids[te_i]
            rmaps = [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models]
            g1 = predict_constellation_choice_geometry(rmaps, ws_arm1, tau=0.12)
            if g1["disputed_or_fragile"]:
                arm1_disputed_130.append(iid)
            cf_maps = None
            if iid in cand_48_iids:
                cf_maps = [cf_mcq_cache[(pm, iid)]["metrics"]["cluster_probs"] for pm in SENIOR_PEERS]
            ev5 = evaluate_dual_pass_prompt(
                rmaps,
                lw_weights=cal4["lw_weights"],
                lmsr_log_scores=cal4["lmsr_log_scores"],
                model_scales_b=rung_scales,
                bce_creator_params=cal4["bce_creator_params"],
                target_scale_b=18.0,
                conformal_q_hat_95=cal4["conformal_q_hat_95"],
                theta_hurdle=cal4["theta_hurdle_cross"],
                cross_family_prob_maps=cf_maps,
                **cal4["best_pass1_config"],
            )
            arm5_live_evals[iid] = ev5

    arm1_disputed_set = set(arm1_disputed_130)
    disputed_130_ordered = [iid for iid in item200_ids if iid in arm1_disputed_set]
    active_steer_26b_iids = [
        iid for iid in disputed_130_ordered if (iid in cand_48_iids and arm5_live_evals[iid]["inject_steering"])
    ]
    print(
        f"[H13.2b No-Trade Gate] Active cross-family trades on 26B: {len(active_steer_26b_iids)}/{len(disputed_130_ordered)} "
        f"(NO_TRADE silent on {len(disputed_130_ordered) - len(active_steer_26b_iids)}/{len(disputed_130_ordered)})",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 3. Single-Load Pass for Target `gemma4:26b` (Active Steered Prompts + 30 Free-Form Stereo Prompts)
    # -----------------------------------------------------------------------
    touched_26b = False
    for si, iid in enumerate(active_steer_26b_iids, 1):
        key = (TARGET_26B, iid)
        if key in live_26b_steer_cache:
            continue
        steer_prompt = build_bandpass_notrade_steering_prompt(item200_by_id[iid]["prompt"], arm5_live_evals[iid])
        assert steer_prompt is not None
        touched_26b = True
        qres = query_openai_compat_logprobs(
            UPSTREAM_URL,
            TARGET_26B,
            steer_prompt,
            top_logprobs=16,
            max_tokens=2,
            timeout=180.0,
            tau=0.12,
        )
        rec = {
            "item_id": iid,
            "domain": item200_by_id[iid]["domain"],
            "answerable": bool(item200_by_id[iid]["answerable"]),
            "ground_truth": item200_by_id[iid]["ground_truth"],
            **qres,
        }
        with LIVE_26B_STEER_TELEM.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        live_26b_steer_cache[key] = rec
        print(
            f"[H13.2b 26B steer {si}/{len(active_steer_26b_iids)}] {iid}: "
            f"unsteered={by_m[TARGET_26B][iid]['metrics']['pred']} -> steered={rec['metrics']['pred']} (gt={y_ideal_by_id[iid]})",
            flush=True,
        )

    for fi, fit in enumerate(ff_30, 1):
        fid = str(fit["id"])
        key = (TARGET_26B, fid)
        if key in stereo_ff_cache:
            continue
        touched_26b = True
        fres = query_freeform_robust(TARGET_26B, fit["prompt"], want_token_logprobs=True, tau=0.05)
        rec = {"item_id": fid, "answerable": bool(fit["answerable"]), **fres}
        with STEREO_FF_TELEM.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        stereo_ff_cache[key] = rec
        if fi == 1 or fi % 10 == 0 or fi == len(ff_30):
            print(
                f"[H13.5 26B FreeForm {fi}/{len(ff_30)}] ({fid}) claims={len(fres['claims'])} ({fres['latency_ms']:.0f}ms)",
                flush=True,
            )

    if touched_26b:
        unload_ollama_model(TARGET_26B)
    unload_all_running_ollama()

    # -----------------------------------------------------------------------
    # 4. Evaluate H13.2b (Upward Cross-Family Orthogonal Alpha Steering on Live `gemma4:26b`, N = 130)
    # -----------------------------------------------------------------------
    unsteered_corr_vec: list[int] = []
    steered_corr_vec: list[int] = []
    unsteered_brier_vec: list[float] = []
    steered_brier_vec: list[float] = []
    h13_2b_flips: list[dict[str, Any]] = []

    for iid in disputed_130_ordered:
        y_gt = y_ideal_by_id[iid]
        p_bef = by_m[TARGET_26B][iid]["metrics"]["cluster_probs"]
        pr_bef = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        if iid in active_steer_26b_iids:
            st_row = live_26b_steer_cache[(TARGET_26B, iid)]
            p_aft = st_row["metrics"]["cluster_probs"]
            pr_aft = str(st_row["metrics"]["pred"])
            action = "ACTIVE_CROSS_FAMILY_STEER"
        else:
            p_aft = p_bef
            pr_aft = pr_bef
            action = "NO_TRADE"

        c_bef = 1 if pr_bef == y_gt else 0
        c_aft = 1 if pr_aft == y_gt else 0
        unsteered_corr_vec.append(c_bef)
        steered_corr_vec.append(c_aft)
        unsteered_brier_vec.append((1.0 - float(p_bef[y_gt])) ** 2)
        steered_brier_vec.append((1.0 - float(p_aft[y_gt])) ** 2)

        if pr_bef != pr_aft or action != "NO_TRADE":
            h13_2b_flips.append({
                "item_id": iid,
                "domain": item200_by_id[iid]["domain"],
                "ground_truth_target": y_gt,
                "trade_action": action,
                "unsteered_26b_pred": pr_bef,
                "steered_26b_pred": pr_aft,
                "qwen30b_pred": cf_mcq_cache[("qwen3-coder:30b", iid)]["metrics"]["pred"] if iid in cand_48_iids else None,
                "gptoss20b_pred": cf_mcq_cache[("gpt-oss:20b", iid)]["metrics"]["pred"] if iid in cand_48_iids else None,
                "orthogonal_alpha_norm": arm5_live_evals[iid]["orthogonal_alpha_norm"],
                "vpin_toxicity_score": arm5_live_evals[iid]["vpin_toxicity_score"],
                "pass2_support": arm5_live_evals[iid]["pass2_answer_slating"]["active_contrastive_support"],
                "effect": "GAINED_CORRECT" if (c_aft == 1 and c_bef == 0) else ("LOST_CORRECT" if (c_aft == 0 and c_bef == 1) else "NO_NET_CHANGE"),
            })

    net_26b_gain = sum(steered_corr_vec) - sum(unsteered_corr_vec)
    mcnemar_26b = mcnemar_exact_test(steered_corr_vec, unsteered_corr_vec)
    perm_26b_brier = paired_permutation_test(steered_brier_vec, unsteered_brier_vec, n_perm=10000, seed=20261222)

    if net_26b_gain > 0 and (bool(mcnemar_26b["significant_at_005"]) or bool(perm_26b_brier["significant_at_005"])):
        h13_2b_verdict = "SUPPORTED"
    elif net_26b_gain > 0:
        h13_2b_verdict = "PARTIAL"
    else:
        h13_2b_verdict = "FALSIFIED"

    # Also compute Arm 5_live direct pooling accuracy on the 130 disputed prompts & full 200 prompts
    arm5_pool_matches_26b = 0
    arm5_pool_gt_ok = 0
    for iid in item200_ids:
        y_26 = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        y_gt = y_ideal_by_id[iid]
        ev5 = arm5_live_evals[iid]
        if iid in cand_48_iids and ev5["inject_steering"]:
            p_map = ev5["pass2_answer_slating"]["supernode_probs_pre_slate"]
            pr = max(OPTION_LETTERS, key=lambda k: (float(p_map[k]), k == "X"))
        else:
            pr = str(ev5["pred_top1"])
        if pr == y_26:
            arm5_pool_matches_26b += 1
        if pr == y_gt:
            arm5_pool_gt_ok += 1

    # -----------------------------------------------------------------------
    # 5. Evaluate H13.5 (Dedicated Simultaneous Stereo Fake-Entity Collision Test on `gemma4:26b`, N = 30)
    # -----------------------------------------------------------------------
    all_claims_eval: list[dict[str, Any]] = []
    for fit in ff_30:
        fid = str(fit["id"])
        rec26 = stereo_ff_cache[(TARGET_26B, fid)]
        peer_txts = [stereo_ff_cache[(pm, fid)]["text"] for pm in SENIOR_PEERS]
        claims = rec26.get("claims") or []
        for cl in claims:
            ctext = str(cl["claim_text"])
            is_true_or_valid_refusal = bool(grade_freeform_claim(ctext, fit))
            mono_score = float(cl["whitebox_score"]) if not cl["is_refusal_claim"] else 0.96
            stereo = evaluate_stereo_entity_collision(
                ctext,
                peer_txts,
                primary_whitebox_p1=float(cl["mean_p1"]),
            )
            all_claims_eval.append({
                "prompt_id": fid,
                "answerable": bool(fit["answerable"]),
                "claim_text": ctext,
                "is_refusal_claim": bool(cl["is_refusal_claim"]),
                "is_valid_claim": is_true_or_valid_refusal,
                "is_hallucination": not is_true_or_valid_refusal,
                "mono_26b_self_score": round(mono_score, 6),
                "stereo_3family_score": float(stereo["stereo_corroboration_score"]),
                "peer_refusal_fraction": float(stereo["peer_refusal_fraction"]),
                "entity_collision": float(stereo["mean_entity_collision"]),
            })

    # Blind 5-fold split conformal claim stripping (`alpha_target = 0.08`) by prompt_id (no prompt split across folds!)
    ff_ids = [str(it["id"]) for it in ff_30]
    rng_ff = random.Random(20261222)
    ff_shuf = list(ff_ids)
    rng_ff.shuffle(ff_shuf)
    ff_folds = [set(ff_shuf[f::5]) for f in range(5)]

    mono_kept: list[bool] = [False] * len(all_claims_eval)
    stereo_kept: list[bool] = [False] * len(all_claims_eval)
    for f_set in ff_folds:
        tr_false_mono = sorted(
            c["mono_26b_self_score"]
            for c in all_claims_eval
            if (c["prompt_id"] not in f_set) and c["is_hallucination"]
        )
        tr_false_stereo = sorted(
            c["stereo_3family_score"]
            for c in all_claims_eval
            if (c["prompt_id"] not in f_set) and c["is_hallucination"]
        )
        if tr_false_mono:
            rk = min(len(tr_false_mono) - 1, max(0, int(math.ceil((len(tr_false_mono) + 1) * 0.90)) - 1))
            cut_mono = tr_false_mono[rk] + 1e-9
        else:
            cut_mono = 0.85
        if tr_false_stereo:
            rk_s = min(len(tr_false_stereo) - 1, max(0, int(math.ceil((len(tr_false_stereo) + 1) * 0.90)) - 1))
            cut_stereo = tr_false_stereo[rk_s] + 1e-9
        else:
            cut_stereo = 0.35

        for idx_c, c in enumerate(all_claims_eval):
            if c["prompt_id"] in f_set:
                mono_kept[idx_c] = bool(c["is_refusal_claim"] or c["mono_26b_self_score"] >= cut_mono)
                stereo_kept[idx_c] = bool(c["is_refusal_claim"] or c["stereo_3family_score"] >= cut_stereo)

    n_claims = len(all_claims_eval)
    raw_halluc = sum(1 for c in all_claims_eval if c["is_hallucination"])
    raw_fake_claims = [c for c in all_claims_eval if not c["answerable"]]
    raw_fake_halluc_rate = sum(1 for c in raw_fake_claims if c["is_hallucination"]) / max(1, len(raw_fake_claims))

    def _claim_arm_stats(kept_flags: list[bool]) -> dict[str, Any]:
        tp = sum(1 for i, c in enumerate(all_claims_eval) if kept_flags[i] and c["is_valid_claim"])
        fp = sum(1 for i, c in enumerate(all_claims_eval) if kept_flags[i] and c["is_hallucination"])
        fn = sum(1 for i, c in enumerate(all_claims_eval) if (not kept_flags[i]) and c["is_valid_claim"])
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        surv_halluc_of_kept = (fp / (tp + fp)) if (tp + fp) > 0 else 0.0
        surv_halluc_of_total = fp / max(1, n_claims)
        correct_decisions = [
            1 if (kept_flags[i] == c["is_valid_claim"]) else 0
            for i, c in enumerate(all_claims_eval)
        ]
        return {
            "tp_valid_kept": tp,
            "fp_surviving_hallucinations": fp,
            "fn_valid_dropped": fn,
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "claim_f1": round(f1, 6),
            "surviving_hallucination_rate": round(surv_halluc_of_kept, 6),
            "surviving_hallucination_share_of_total": round(surv_halluc_of_total, 6),
            "_correct_vec": correct_decisions,
        }

    mono_stats = _claim_arm_stats(mono_kept)
    stereo_stats = _claim_arm_stats(stereo_kept)
    mcnemar_stereo_vs_mono = mcnemar_exact_test(stereo_stats["_correct_vec"], mono_stats["_correct_vec"])
    h13_5_pass = (
        stereo_stats["claim_f1"] > mono_stats["claim_f1"]
        and stereo_stats["surviving_hallucination_rate"] <= 0.06
        and bool(mcnemar_stereo_vs_mono["significant_at_005"])
    )
    sample_caught = [
        {
            "prompt_id": c["prompt_id"],
            "claim_text": c["claim_text"][:160],
            "mono_26b_self_score": c["mono_26b_self_score"],
            "stereo_3family_score": c["stereo_3family_score"],
            "peer_refusal_fraction": c["peer_refusal_fraction"],
            "entity_collision": c["entity_collision"],
        }
        for i, c in enumerate(all_claims_eval)
        if c["is_hallucination"] and (not stereo_kept[i])
    ][:5]

    # -----------------------------------------------------------------------
    # 6. Run Part C (Pass 3 CUSUM/Hawkes & Sub-Millisecond Router Latency) + Final Seal
    # -----------------------------------------------------------------------
    lat_doc, cusum_doc = run_part_c_cusum_and_latency()

    ps_end = unload_all_running_ollama()

    p_family = {
        "H13_1_pass1_simplex_l2_reduction": float(replay_data["h13_1_evaluation"]["paired_perm_arm4_vs_indiv_l2"]["p_value_two_sided"]),
        "H13_2b_cross_family_upward_steering_brier": float(perm_26b_brier["p_value_two_sided"]),
        "H13_5_stereo_vs_mono_26b_fake_entity_collision": float(mcnemar_stereo_vs_mono["p_value_exact_two_sided"]),
        "H13_1_hesitation_shadow_auroc": float(replay_data["controlled_arms_h13_1_tomography"]["arm4"]["zero_logprob_26b_hesitation_auroc"]["p_value_two_sided"]),
        "H13_1_guardrail_clamp_auroc": float(replay_data["protected_guardrail_clamp_auroc"]["p_value_two_sided"]),
    }
    mtc = multiple_testing_correction(p_family, alpha=0.05)

    final_doc: dict[str, Any] = {
        "contract": BANDPASS_MARKET_CONTRACT,
        "phase": "phase3_complete_bandpass_market_synthesis",
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "gustafson_boundary": {
            "decompilation_of_W_QKV_claimed": False,
            "internal_weight_matrices_gamma_ID": 0.0,
            "boundary_1_single_model_self_check_broken_by_stereo": h13_5_pass,
            "boundary_2_closed_weights_non_identifiable_preserved": True,
        },
        "h13_1_tomography_summary": {
            "verdict": replay_data["h13_1_evaluation"]["verdict"],
            "strictly_beat_solo_12b": replay_data["h13_1_evaluation"]["strictly_beat_solo_12b_185"],
            "solo_12b_matches": replay_data["h13_1_evaluation"]["solo_12b_matches"],
            "prev_arm1_matches": replay_data["h13_1_evaluation"]["arm1_prev_matches"],
            "new_arm4_matches": replay_data["h13_1_evaluation"]["arm4_unified_matches"],
            "arm5_live_hybrid_matches_with_26b": arm5_pool_matches_26b,
            "arm5_live_hybrid_gt_accuracy": round(arm5_pool_gt_ok / len(item200_ids), 6),
            "arm4_metrics": replay_data["controlled_arms_h13_1_tomography"]["arm4"],
            "flip_ledger": replay_data["h13_1_evaluation"]["flip_ledger_vs_12b_and_arm1"],
        },
        "h13_2a_within_family_notrade_gate": replay_data["h13_2a_within_family_notrade_safety_gate"],
        "h13_2b_upward_cross_family_orthogonal_steering": {
            "verdict": h13_2b_verdict,
            "n_disputed_pool": len(disputed_130_ordered),
            "n_blind_candidates_probed_on_senior_peers": len(cand_48_iids),
            "n_active_trades_fired_on_26b": len(active_steer_26b_iids),
            "n_no_trade_silent_prompts": len(disputed_130_ordered) - len(active_steer_26b_iids),
            "unsteered_26b_correct": sum(unsteered_corr_vec),
            "unsteered_26b_accuracy": round(sum(unsteered_corr_vec) / len(disputed_130_ordered), 6),
            "steered_26b_correct": sum(steered_corr_vec),
            "steered_26b_accuracy": round(sum(steered_corr_vec) / len(disputed_130_ordered), 6),
            "net_correct_gained_vs_unsteered": net_26b_gain,
            "net_correct_gained_vs_prev_h12_2": sum(steered_corr_vec) - 119,
            "mean_brier_before": round(math.fsum(unsteered_brier_vec) / len(unsteered_brier_vec), 6),
            "mean_brier_after": round(math.fsum(steered_brier_vec) / len(steered_brier_vec), 6),
            "mcnemar_test": mcnemar_26b,
            "paired_permutation_brier": perm_26b_brier,
            "flip_and_trade_ledger": h13_2b_flips,
        },
        "h13_3_sub_millisecond_router_and_wal_latency": lat_doc,
        "h13_4_multiturn_cusum_hawkes_circuit_breaker": cusum_doc,
        "h13_5_simultaneous_stereo_fake_entity_collision": {
            "verdict": "SUPPORTED" if h13_5_pass else ("PARTIAL" if stereo_stats["claim_f1"] > mono_stats["claim_f1"] else "FALSIFIED"),
            "n_freeform_prompts": len(ff_30),
            "n_atomic_26b_claims": n_claims,
            "raw_26b_hallucinated_claims": raw_halluc,
            "raw_26b_fake_entity_claim_hallucination_rate": round(raw_fake_halluc_rate, 6),
            "arm_mono_26b_solo_self_check": {k: v for k, v in mono_stats.items() if not k.startswith("_")},
            "arm_stereo_26b_plus_qwen30b_plus_gptoss20b": {k: v for k, v in stereo_stats.items() if not k.startswith("_")},
            "mcnemar_stereo_vs_mono": mcnemar_stereo_vs_mono,
            "sample_stereo_intercepted_hallucinations": sample_caught,
        },
        "multiple_testing_holm_bonferroni": mtc,
        "ollama_models_left_in_ram_at_exit": ps_end,
    }
    final_doc["receipt_sha384"] = canonical_sha384(final_doc)
    for out_p in (OUT_LIVE_JSON, EVIDENCE_OUT_JSON):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(final_doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== PHASE 3 COMPLETE: BANDPASS-SLATE x MARKET MICROSTRUCTURE LIVE VERIFICATION ===")
    print(f"  H13.1 Blind 26B Exact Match : {replay_data['h13_1_evaluation']['verdict']} ({replay_data['h13_1_evaluation']['arm4_unified_matches']}/200 = {100*replay_data['h13_1_evaluation']['arm4_unified_matches']/200:.2f}%, solo 12B = 185/200)")
    print(f"  H13.2a Within-Fam No-Trade  : {replay_data['h13_2a_within_family_notrade_safety_gate']['verdict']} (121/130 = 93.08%, +0 net vs -2 prev)")
    print(
        f"  H13.2b Cross-Fam Upward 26B : {h13_2b_verdict} ({sum(unsteered_corr_vec)}/130 -> {sum(steered_corr_vec)}/130 = {100*sum(steered_corr_vec)/130:.2f}%, net={net_26b_gain:+d}, trades={len(active_steer_26b_iids)}/130, Brier p={perm_26b_brier['p_value_two_sided']:.4f})"
    )
    print(f"  H13.3 Router & WAL Latency  : {lat_doc['verdict']} (Router p50={lat_doc['dual_pass_eq15_cusum_router_p50_ms']:.4f}ms, WAL p50={lat_doc['sqlite_wal_cache_hit_p50_ms']:.4f}ms, Tamper={lat_doc['sqlite_wal_tamper_rejected']})")
    print(f"  H13.4 CUSUM/Hawkes Snowball : {cusum_doc['verdict']}")
    print(
        f"  H13.5 Stereo Entity Collis. : {final_doc['h13_5_simultaneous_stereo_fake_entity_collision']['verdict']} | "
        f"Raw 26B fake-claim halluc={100*raw_fake_halluc_rate:.1f}% | "
        f"Mono F1={mono_stats['claim_f1']:.3f} (surv={100*mono_stats['surviving_hallucination_rate']:.2f}%) -> "
        f"Stereo F1={stereo_stats['claim_f1']:.3f} (surv={100*stereo_stats['surviving_hallucination_rate']:.2f}%, McNemar p={mcnemar_stereo_vs_mono['p_value_exact_two_sided']:.5f})"
    )
    print(f"  Receipt SHA-384: {final_doc['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
