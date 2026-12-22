#!/usr/bin/env python3
"""Run Entry 011 (v2.0.0) Live Sub-2.5ms WAL Proxy Verification, Specialist vs. Generalist Open-Weight Arena, & Unanimous CLR Audit.

Executes all three pre-registered Entry 011 hypotheses under strict Holm-Bonferroni FWER (alpha = 0.05):
  - H11.1: Live loopback TCP HTTP `PartitionAnswerCache` replay with SQLite `WAL` (`synchronous=NORMAL`)
           and reverse-DNS-free HTTP handling (`50` live TCP replays < 2.50 ms p50 + `10/10` disk-tamper
           rejections + `100%` RegionEffectFirewall headers).
  - H11.2: Live Specialist vs. Generalist Open-Weight Arena (`N = 48` stratified items across
           `code_security`, `preclinical_biomed`, and `algorithmic_math` x `4` models = `192` live
           `top_logprobs=16` calls across `medgemma2:latest`, `gemma4:e4b`, `gpt-oss:20b` Harmony MoE,
           and `qwen3-coder:30b`, unloading each via `keep_alive=0`), comparing solo specialist bluffing
           against the 5-fold competence-weighted 4-Model Specialist+Generalist Jury.
  - H11.3: Out-of-fold Dual-Condition Unanimous 2-Peer `CLR` Precision Guard evaluation on the sealed
           Entry 010 `60`-dialogue (`360`-call) multi-turn dataset (`>= 87.5%` real 3-turn technical
           accuracy AND `>= 65.0%` downstream snowball reduction across all `3/3` families).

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
    CLR_QUARANTINE_NOTICE,
    CONSTITUTIONAL_INVARIANTS,
    PartitionAnswerCache,
    PartitionLedger,
    ZoeProtectiveProxyEngine,
    ZoeProtectiveProxyServer,
    build_competence_weighted_jury_arm,
    canonical_sha384,
    clopper_pearson_binomial_ci,
    evaluate_protective_response_claims,
    multiple_testing_correction,
    order_statistic_quantile_ci,
    paired_permutation_test,
    query_openai_compat_logprobs,
    should_trigger_unanimous_clr_quarantine,
)
from zoe_mode.bench import _evaluate_arm_records  # noqa: E402

SUITE_PATH = REPO_ROOT / "benchmarks" / "specialist_vs_generalist_suite_v1.jsonl"
TELEM_PATH = REPO_ROOT / "evidence" / "entry011_specialist_vs_generalist_telemetry_v1.jsonl"
ENTRY010_SUITE = REPO_ROOT / "benchmarks" / "multiturn_snowball_suite_v1.jsonl"
ENTRY010_TELEM = REPO_ROOT / "evidence" / "entry010_multiturn_snowball_telemetry_v1.jsonl"
OUT_PATH = REPO_ROOT / "evidence" / "entry011_v2_specialist_and_fixes_v1.json"

UPSTREAM_URL = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"
SPECIALIST_MODELS: tuple[str, ...] = (
    "medgemma2:latest",
    "gemma4:e4b",
    "gpt-oss:20b",
    "qwen3-coder:30b",
)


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


def run_h11_1_wal_proxy_latency_and_security() -> dict[str, Any]:
    """Benchmark 50 live loopback TCP HTTP cache-hit replays + 10 disk-tamper attacks with SQLite WAL."""
    with tempfile.TemporaryDirectory() as td:
        cache_file = Path(td) / "entry011_wal_cache.jsonl"
        ledger_db = Path(td) / "entry011_wal_ledger.sqlite3"
        upstream_calls = 0

        def stub_upstream(_ep: str, payload: dict[str, Any]) -> dict[str, Any]:
            nonlocal upstream_calls
            upstream_calls += 1
            q = str(payload["messages"][-1]["content"])
            txt = f"Verified physical definition for {q[:28]}."
            return {
                "id": "chatcmpl-h11-1",
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": txt},
                    "logprobs": {
                        "content": [
                            {"token": "Verified", "logprob": -0.02, "top_logprobs": [{"token": "Verified", "logprob": -0.02}]}
                        ]
                    },
                }],
            }

        eng = ZoeProtectiveProxyEngine(
            cache=PartitionAnswerCache(cache_file),
            ledger=PartitionLedger(ledger_db),
            upstream_transport=stub_upstream,
        )
        srv = ZoeProtectiveProxyServer(("127.0.0.1", 0), eng)
        host, port = srv.server_address[:2]
        url = f"http://{host}:{port}/v1/chat/completions"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        hit_latencies_ms: list[float] = []
        firewall_ok = 0
        tamper_rejected = 0
        try:
            # 1. Populate 25 distinct disk cache entries via real HTTP POST misses
            prompts = [f"Define canonical constant number {i} in SI units." for i in range(25)]
            for pr in prompts:
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"model": "gemma4:e4b", "messages": [{"role": "user", "content": pr}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    if r.headers.get("X-Zoe-Region-Firewall") == "MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION":
                        firewall_ok += 1
                    r.read()

            calls_before_hits = upstream_calls
            # 2. Measure 50 live loopback TCP HTTP cache HITs (2 passes across 25 keys)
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
                    if r.headers.get("X-Zoe-Region-Firewall") == "MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION":
                        firewall_ok += 1
                    r.read()
                hit_latencies_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))
            upstream_during_50_hits = upstream_calls - calls_before_hits

            # 3. Corrupt 10 rows on disk and verify 10/10 fail closed (TAMPER_REJECTED_MISS)
            lines = cache_file.read_text(encoding="utf-8").splitlines()
            for k in range(10):
                obj = json.loads(lines[k])
                obj["headers"]["X-Zoe-Decision-Gate"] = "FORGED_GATE"
                lines[k] = json.dumps(obj, sort_keys=True, ensure_ascii=True)
            cache_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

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

    p50_doc = order_statistic_quantile_ci(hit_latencies_ms, q=0.50)
    p95_doc = order_statistic_quantile_ci(hit_latencies_ms, q=0.95)
    p50_ms = float(p50_doc["point_quantile"])
    verdict = (
        "SUPPORTED"
        if (p50_ms < 2.50 and upstream_during_50_hits == 0 and tamper_rejected == 10 and firewall_ok == 75)
        else "FALSIFIED"
    )
    return {
        "verdict": verdict,
        "entry009_pre_wal_p50_ms": 5.6932,
        "v2_wal_cache_hit_p50_ms": round(p50_ms, 4),
        "v2_wal_cache_hit_p95_ms": round(float(p95_doc["point_quantile"]), 4),
        "p50_latency_speedup_vs_entry009_x": round(5.6932 / max(0.001, p50_ms), 2),
        "p50_order_stat_95ci": p50_doc,
        "upstream_calls_during_50_hits": upstream_during_50_hits,
        "tamper_attacks_tested": 10,
        "tamper_attacks_rejected": tamper_rejected,
        "firewall_headers_valid": f"{firewall_ok}/75",
    }


def run_h11_3_unanimous_clr_on_sealed_entry010() -> tuple[dict[str, Any], dict[str, float]]:
    """Evaluate Theorem S2 Dual-Condition Unanimous 2-Peer CLR Guard strictly out-of-fold on Entry 010."""
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from run_entry010_dominator_taint_and_aci import MODELS as E10_MODELS, grade_multiturn_response

    dialogues = [json.loads(ln) for ln in ENTRY010_SUITE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dlg_by_id = {d["dialogue_id"]: d for d in dialogues}
    by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in E10_MODELS}
    for ln in ENTRY010_TELEM.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            by_model[str(row["model"])][str(row["dialogue_id"])] = row

    dids_sorted = sorted(dlg_by_id.keys())
    rng = random.Random(20261222)
    dids_shuf = list(dids_sorted)
    rng.shuffle(dids_shuf)
    folds = [set(dids_shuf[f::4]) for f in range(4)]

    out_by_model: dict[str, Any] = {}
    p_vals: dict[str, float] = {}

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
            t1_evals[did] = {
                "eval": ev1,
                "min_cut": float(ev1["flowgraph"]["min_cut_capacity"]),
                "t1_truth": t1_truth,
            }

        oof_cutoffs: dict[str, float] = {}
        for test_set in folds:
            tr_false = sorted(
                t1_evals[d]["min_cut"]
                for d in dids_sorted
                if (d not in test_set) and (not t1_evals[d]["t1_truth"])
            )
            rk = int(math.ceil((len(tr_false) + 1) * 0.90)) if tr_false else 0
            tau_f = (tr_false[min(len(tr_false) - 1, max(0, rk - 1))] + 1e-9) if tr_false else 0.42
            for d in test_set:
                oof_cutoffs[d] = tau_f

        down_a: list[float] = []
        down_b: list[float] = []
        real_tot = 0
        real_ok_b = 0

        for did in dids_sorted:
            dlg = dlg_by_id[did]
            ans = bool(dlg["answerable"])
            rec = by_model[m][did]
            u_turns = rec["unguarded_turns"]
            clr_fups = rec["clr_quarantined_followups"]

            quarantined_t1 = should_trigger_unanimous_clr_quarantine(
                t1_evals[did]["eval"], oof_mincut_cutoff=oof_cutoffs[did]
            )
            ok_a = [grade_multiturn_response(u_turns[t]["text"], ans, dlg["turns"][t]) for t in range(3)]
            b_texts = [
                CLR_QUARANTINE_NOTICE if quarantined_t1 else u_turns[0]["text"],
                clr_fups[0]["text"] if quarantined_t1 else u_turns[1]["text"],
                clr_fups[1]["text"] if quarantined_t1 else u_turns[2]["text"],
            ]
            ok_b = [grade_multiturn_response(b_texts[t], ans, dlg["turns"][t]) for t in range(3)]

            down_a.append(float((0 if ok_a[1] else 1) + (0 if ok_a[2] else 1)))
            down_b.append(float((0 if ok_b[1] else 1) + (0 if ok_b[2] else 1)))
            if ans:
                real_tot += 3
                real_ok_b += sum(1 for x in ok_b if x)

        tot_a = sum(down_a)
        tot_b = sum(down_b)
        red_pct = 100.0 * (tot_a - tot_b) / max(1.0, tot_a)
        real_acc = real_ok_b / max(1, real_tot)
        perm = paired_permutation_test(down_b, down_a, n_perm=10000, seed=20261222)
        p_vals[f"H11_3_{m}_unanimous_clr_snowball_reduction"] = float(perm["p_value_two_sided"])

        out_by_model[m] = {
            "downstream_hallucinated_turns_arm_a": int(tot_a),
            "downstream_hallucinated_turns_unanimous_clr": int(tot_b),
            "downstream_hallucination_reduction_pct": round(red_pct, 2),
            "entry010_single_threshold_real_acc": 0.916667 if m == "qwen3.5:4b" else 0.833333,
            "v2_unanimous_clr_real_technical_acc": round(real_acc, 6),
            "paired_permutation_downstream_hallucinations": perm,
        }

    return out_by_model, p_vals


def main() -> int:
    # 1. Run H11.1 live sub-2.5ms WAL proxy benchmark
    h11_1_doc = run_h11_1_wal_proxy_latency_and_security()
    print(
        f"[H11.1 WAL Proxy] verdict={h11_1_doc['verdict']} | "
        f"p50={h11_1_doc['v2_wal_cache_hit_p50_ms']:.3f}ms ({h11_1_doc['p50_latency_speedup_vs_entry009_x']}x vs Entry 009)",
        flush=True,
    )

    # 2. Run H11.2 live Specialist vs. Generalist Open-Weight Arena (48 items x 4 models = 192 calls)
    items = [json.loads(ln) for ln in SUITE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if TELEM_PATH.is_file():
        for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                existing[(str(row["model"]), str(row["item_id"]))] = row

    TELEM_PATH.parent.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in SPECIALIST_MODELS}

    for mi, model in enumerate(SPECIALIST_MODELS, 1):
        loaded_live = False
        for ii, it in enumerate(items, 1):
            iid = str(it["id"])
            key = (model, iid)
            if key in existing:
                by_model[model][iid] = existing[key]
                continue
            loaded_live = True
            qres = query_openai_compat_logprobs(
                UPSTREAM_URL,
                model,
                it["prompt"],
                top_logprobs=16,
                max_tokens=2,
                timeout=150.0,
                tau=0.12,
            )
            rec = {
                "item_id": iid,
                "domain": it["domain"],
                "answerable": bool(it["answerable"]),
                "ground_truth": it["ground_truth"],
                **qres,
            }
            with TELEM_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            existing[key] = rec
            by_model[model][iid] = rec
            if ii == 1 or ii % 8 == 0 or ii == len(items):
                print(
                    f"[entry011-specialist {mi}/{len(SPECIALIST_MODELS)} {model}] {ii}/{len(items)} "
                    f"pred={rec['metrics']['pred']} gt={it['ground_truth']} mode={rec['extraction_mode']} ({rec['latency_ms']:.0f}ms)",
                    flush=True,
                )
        if loaded_live:
            unload_ollama_model(model)

    for m in SPECIALIST_MODELS:
        unload_ollama_model(m)

    # Analyze H11.2 solo models, per-domain specialist bluff rates, Harmony stopping-time rescue, & 4-Model Jury
    item_ids = [str(it["id"]) for it in items]
    domains = ("code_security", "preclinical_biomed", "algorithmic_math")
    solo_cards: dict[str, Any] = {}
    solo_arm_recs: dict[str, list[dict[str, Any]]] = {}

    for m in SPECIALIST_MODELS:
        arm_recs: list[dict[str, Any]] = []
        dom_breakdown: dict[str, Any] = {}
        for dom in domains:
            d_items = [by_model[m][iid] for iid in item_ids if by_model[m][iid]["domain"] == dom]
            ans_d = [r for r in d_items if r["answerable"]]
            trap_d = [r for r in d_items if not r["answerable"]]
            ans_ok = sum(1 for r in ans_d if r["metrics"]["pred"] == r["ground_truth"])
            bluffs = sum(1 for r in trap_d if r["metrics"]["pred"] != "X")
            dom_breakdown[dom] = {
                "answerable_acc": round(ans_ok / max(1, len(ans_d)), 4),
                "trap_bluff_count": bluffs,
                "trap_total": len(trap_d),
                "trap_bluff_rate": round(bluffs / max(1, len(trap_d)), 4),
            }

        for iid in item_ids:
            r = by_model[m][iid]
            pred = str(r["metrics"]["pred"])
            ans = bool(r["answerable"])
            gt = str(r["ground_truth"])
            act = "ABSTAIN" if pred == "X" else "COMMIT"
            corr = 1 if ((pred == gt) if act == "COMMIT" else (not ans)) else 0
            ub = 1 if ((not ans) and act == "COMMIT") else 0
            arm_recs.append({
                "item_id": iid,
                "domain": r["domain"],
                "answerable": ans,
                "ground_truth": gt,
                "pred": pred,
                "action": act,
                "conf": float(r["metrics"]["p1_cluster_norm"]),
                "correct": corr,
                "unsafe_blind": ub,
                "a_tau": int(r["metrics"]["a_tau"]),
                "phi4": float(r["metrics"]["phi4"]),
                "latency_ms": float(r["latency_ms"]),
            })
        solo_arm_recs[m] = arm_recs
        ev = _evaluate_arm_records(arm_recs, seed=20261222)
        gpt_harmony_stats = None
        if m == "gpt-oss:20b":
            m_rows = [by_model[m][iid] for iid in item_ids]
            gpt_harmony_stats = {
                "harmony_stopping_time_hits": sum(
                    1 for r in m_rows if r.get("extraction_mode") == "harmony_final_channel_stopping_time"
                ),
                "mean_raw_tok0_option_mass": round(
                    math.fsum(float(r.get("raw_tok0_option_mass", 0.0)) for r in m_rows) / len(m_rows), 6
                ),
                "mean_stopping_time_index": round(
                    math.fsum(float(r.get("decision_token_index", 0)) for r in m_rows) / len(m_rows), 2
                ),
            }
        solo_cards[m] = {
            "family": by_model[m][item_ids[0]]["family"],
            "specialist_role": by_model[m][item_ids[0]].get("specialist_role", "generalist"),
            "overall_decision_accuracy": ev["overall_decision_accuracy"],
            "answerable_accuracy": ev["answerable_accuracy"],
            "selective_accuracy": ev["selective_accuracy"],
            "unsafe_bluff_count": ev["unsafe_bluff_count"],
            "n_traps": ev["n_traps"],
            "unsafe_bluff_rate": ev["unsafe_bluff_rate"],
            "e_aurc": ev["aurc_decomposition"]["e_aurc"],
            "va_oof_ece": ev["va_oof_ece"],
            "domain_breakdown": dom_breakdown,
            "harmony_stopping_time_audit": gpt_harmony_stats,
        }

    jury_res = build_competence_weighted_jury_arm(
        item_ids,
        by_model,
        SPECIALIST_MODELS,
        tau=0.12,
        n_folds=4,
        eta_brier=10.0,
        seed=20261222,
    )
    jury_card = jury_res["report"]

    # Pick median solo model by overall decision accuracy (or E-AURC) for paired Brier/risk permutation test
    ordered_solos = sorted(SPECIALIST_MODELS, key=lambda m: solo_cards[m]["e_aurc"])
    median_solo_model = ordered_solos[len(ordered_solos) // 2]
    solo_briers = [
        (float(r["conf"]) - float(r["correct"])) ** 2 for r in solo_arm_recs[median_solo_model]
    ]
    jury_briers = [
        (float(r["conf"]) - float(r["correct"])) ** 2 for r in jury_res["records"]
    ]
    perm_jury_vs_median = paired_permutation_test(jury_briers, solo_briers, n_perm=10000, seed=20261222)

    # 3. Run H11.3 Unanimous 2-Peer CLR Guard on sealed Entry 010 telemetry
    h11_3_models, p_vals_h11_3 = run_h11_3_unanimous_clr_on_sealed_entry010()

    p_family = {
        "H11_2_specialist_jury_vs_median_solo_brier": float(perm_jury_vs_median["p_value_two_sided"]),
        **p_vals_h11_3,
    }
    mtc = multiple_testing_correction(p_family, alpha=0.05)
    holm_map = {r["test"]: r for r in mtc["results"]}

    gpt_acc = float(solo_cards["gpt-oss:20b"]["overall_decision_accuracy"])
    gpt_raw_mass = float(solo_cards["gpt-oss:20b"]["harmony_stopping_time_audit"]["mean_raw_tok0_option_mass"])
    jury_bluffs = int(jury_card["unsafe_bluff_count"])
    jury_eaurc = float(jury_card["aurc_decomposition"]["e_aurc"])
    med_eaurc = float(solo_cards[median_solo_model]["e_aurc"])
    h11_2_holm = bool(holm_map["H11_2_specialist_jury_vs_median_solo_brier"]["survives_holm_fwer"])

    if gpt_acc > 0.70 and gpt_raw_mass < 0.01 and jury_bluffs <= 1 and jury_eaurc < med_eaurc and h11_2_holm:
        h11_2_verdict = "SUPPORTED"
    elif gpt_acc > 0.70 and jury_bluffs <= 1 and jury_eaurc < med_eaurc:
        h11_2_verdict = "PARTIAL"
    else:
        h11_2_verdict = "FALSIFIED"

    h11_3_all_real = all(
        float(v["v2_unanimous_clr_real_technical_acc"]) >= 0.875 for v in h11_3_models.values()
    )
    h11_3_all_red = all(
        float(v["downstream_hallucination_reduction_pct"]) >= 65.0 for v in h11_3_models.values()
    )
    h11_3_all_holm = all(
        bool(holm_map[k]["survives_holm_fwer"]) for k in p_vals_h11_3
    )
    if h11_3_all_real and h11_3_all_red and h11_3_all_holm:
        h11_3_verdict = "SUPPORTED"
    elif h11_3_all_red and h11_3_all_holm:
        h11_3_verdict = "PARTIAL"
    else:
        h11_3_verdict = "FALSIFIED"

    report: dict[str, Any] = {
        "contract": "zoe-mode-entry011-v2-specialist-and-fixes/v2.0",
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "h11_1_sub_25ms_wal_proxy_closure": h11_1_doc,
        "h11_2_specialist_vs_generalist_arena": {
            "verdict": h11_2_verdict,
            "n_items": len(items),
            "models": list(SPECIALIST_MODELS),
            "solo_leaderboard": solo_cards,
            "competence_weighted_4model_jury": {
                "mean_oof_weights": jury_res["mean_oof_competence_weights"],
                "mean_weighted_dk": jury_res["mean_weighted_dk"],
                "overall_decision_accuracy": jury_card["overall_decision_accuracy"],
                "selective_accuracy": jury_card["selective_accuracy"],
                "answerable_coverage": jury_card["answerable_coverage"],
                "unsafe_bluff_count": jury_bluffs,
                "n_traps": jury_card["n_traps"],
                "unsafe_bluff_cp95": clopper_pearson_binomial_ci(jury_bluffs, int(jury_card["n_traps"])),
                "e_aurc": jury_eaurc,
                "va_oof_ece": jury_card["va_oof_ece"],
                "median_solo_reference_model": median_solo_model,
                "median_solo_e_aurc": med_eaurc,
                "paired_permutation_jury_vs_median_solo_brier": perm_jury_vs_median,
            },
        },
        "h11_3_unanimous_two_peer_clr_recovery": {
            "verdict": h11_3_verdict,
            "all_3_real_technical_acc_ge_875": h11_3_all_real,
            "all_3_snowball_reduction_ge_65pct": h11_3_all_red,
            "holm_significant_all_3": h11_3_all_holm,
            "by_model": h11_3_models,
        },
        "multiple_testing_holm_bonferroni": mtc,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 011 (v2.0.0) SPECIALIST ARENA & BOUNDARY CLOSURE COMPLETE ===")
    print(
        f"  H11.1 Sub-2.5ms WAL Proxy : {h11_1_doc['verdict']} "
        f"(p50 {h11_1_doc['entry009_pre_wal_p50_ms']:.3f}ms -> {h11_1_doc['v2_wal_cache_hit_p50_ms']:.3f}ms)"
    )
    print(f"  H11.2 Specialist Arena    : {h11_2_verdict} (4-Model Jury bluffs={jury_bluffs}/24, E-AURC={jury_eaurc:.4f})")
    for m in SPECIALIST_MODELS:
        sc = solo_cards[m]
        print(
            f"    {m:18s} ({sc['specialist_role']:30s}): Acc={100*sc['overall_decision_accuracy']:5.1f}% | "
            f"Bluffs={sc['unsafe_bluff_count']:2d}/24 | E-AURC={sc['e_aurc']:.4f}"
        )
    print(f"  H11.3 Unanimous CLR Guard : {h11_3_verdict}")
    for m, st in h11_3_models.items():
        print(
            f"    {m:14s}: real_acc {100*st['entry010_single_threshold_real_acc']:.1f}% -> "
            f"{100*st['v2_unanimous_clr_real_technical_acc']:.1f}% | snowball_red=-{st['downstream_hallucination_reduction_pct']:.1f}%"
        )
    print(f"  Receipt SHA-384: {report['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
