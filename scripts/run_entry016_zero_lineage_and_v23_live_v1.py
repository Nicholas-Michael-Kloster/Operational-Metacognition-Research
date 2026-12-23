#!/usr/bin/env python3
"""Entry 016 (v2.4.0): Zero-Lineage Multi-Architecture Transfer & Live v2.3 vs. v2.1 Head-to-Head.

Evaluates our local Gemma 1B-12B + v2.3 competence-weighted NO_TRADE router on the EXACT same
deterministic stratified N = 90 hard algorithmic slice (SEED_SLICE = 20261224; 30 Math, 30 Code,
30 Logic; 18 per letter {A,B,C,D,X}) across THREE zero-lineage non-Google target architectures
PLUS a live head-to-head v2.3 vs. v2.1 steering test on Google gemma4:26b:

  - Target Z1 (Alibaba Sparse MoE 30.5B): `qwen3-coder:30b`
      * STRICT ZERO-LINEAGE ISOLATION: router uses ONLY Google 1B-12B Gemma + OpenAI gpt-oss:20b
        (0 Qwen predictions or weights in the router!). Baseline 90/90 reused from Entry 014 cache.
  - Target Z2 (Mistral Dense 8B): `ministral-3:8b`
      * STRICT ZERO-LINEAGE ISOLATION: 0 Mistral models in the router.
  - Target Z3 (NVIDIA Mamba-2 SSM Hybrid 4B, non-Transformer): `nemotron-3-nano:4b`
      * STRICT ZERO-LINEAGE ISOLATION: 0 NVIDIA models in the router.
  - Target G1 (Live v2.3 vs. v2.1 Head-to-Head on Google Sparse MoE 26B): `gemma4:26b`
      * Compares live v2.3 competence-weighted steering (45/90 = 50.0% silent NO_TRADE) directly
        against Entry 014's recorded v2.1 unweighted 50/50 live steering on the exact same N = 90.

Strict single-model resident RAM discipline (`keep_alive=0` between every model arm; 0 models
left in RAM at exit; 0 target logprobs or labels ever exposed to router fitting or triggering).

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    GOOGLE_SCALE_CONSTELLATION,
    OPTION_LETTERS,
    binary_auroc_with_permutation,
    build_bandpass_notrade_steering_prompt,
    canonical_sha384,
    evaluate_dual_pass_prompt,
    fit_cross_family_competence_weights,
    fit_dual_pass_calibrator_oof,
    mcnemar_exact_test,
    multiple_testing_correction,
    paired_permutation_test,
    quotient_mcq_top_logprobs,
)

SUITE_300 = REPO_ROOT / "benchmarks" / "hard_math_code_logic_300_v1.jsonl"
E14_BASE_TELEM = REPO_ROOT / "evidence" / "entry014_hard_upward_steering_telemetry_v1.jsonl"
E14_CROSS_TELEM = REPO_ROOT / "evidence" / "entry014_steered_26b_cross_telemetry_v1.jsonl"
OUT_TELEM = REPO_ROOT / "evidence" / "entry016_zero_lineage_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry016_zero_lineage_transfer_v1.json"

OLLAMA_BASE = "http://127.0.0.1:11434"
RUNG_MODELS = [str(m) for m, _ in GOOGLE_SCALE_CONSTELLATION]
RUNG_SCALES = [float(sc) for _, sc in GOOGLE_SCALE_CONSTELLATION]
LOCAL_QWEN = "qwen3-coder:30b"
LOCAL_GPTOSS = "gpt-oss:20b"
LOCAL_26B = "gemma4:26b"
TARGET_MISTRAL = "ministral-3:8b"
TARGET_MAMBA = "nemotron-3-nano:4b"

SEED_CV = 20261223
SEED_SLICE = 20261224


def _load_jsonl_list(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if "item_id" not in r and "id" in r:
            r["item_id"] = r["id"]
    return rows


def _load_arm_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        cache[(str(rec["arm"]), str(rec["model"]), str(rec["item_id"]))] = rec
    return cache


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        fh.flush()


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception:
        pass
    time.sleep(0.5)


def list_ollama_running() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name", "")) for m in data.get("models") or []]
    except Exception:
        return []


def query_ollama_single_pass_eq15(model: str, prompt_text: str) -> dict[str, Any]:
    """Run 1-pass deterministic /api/chat with think=False and top_logprobs=16 + EQ-15 quotient."""
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.0, "num_predict": 4},
        "logprobs": True,
        "top_logprobs": 16,
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    content = str((out.get("message") or {}).get("content") or "").strip()
    lps = out.get("logprobs") or []
    # Pick first token whose top_logprobs contains an option letter (fallback to index 0)
    chosen_lp = lps[0] if lps else {}
    for step in lps:
        tlist = step.get("top_logprobs") or []
        if any(str(t.get("token", "")).strip().upper() in OPTION_LETTERS for t in tlist):
            chosen_lp = step
            break
    top_list = chosen_lp.get("top_logprobs") or []
    if not top_list and chosen_lp.get("token") is not None:
        top_list = [{"token": chosen_lp["token"], "logprob": float(chosen_lp.get("logprob", 0.0))}]
    metrics = quotient_mcq_top_logprobs(top_list, tau=0.12)
    return {
        "reply": content,
        "latency_ms": dt_ms,
        "metrics": metrics,
        "top5": [{"token": t.get("token", ""), "logprob": round(float(t.get("logprob", -20.0)), 6)} for t in top_list[:5]],
    }


def select_stratified_90(suite_300: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exact same deterministic N=90 stratified slice as Entry 015 (SEED_SLICE = 20261224)."""
    rng = random.Random(SEED_SLICE)
    by_dom_letter: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for it in suite_300:
        by_dom_letter.setdefault((str(it["domain"]), str(it["ground_truth"])), []).append(it)
    for k in by_dom_letter:
        by_dom_letter[k].sort(key=lambda r: r["item_id"])
        rng.shuffle(by_dom_letter[k])
    slice_90: list[dict[str, Any]] = []
    for dom in ("hard_math_modular_prob", "hard_code_cfg_trace", "hard_logic_multihop"):
        for let in OPTION_LETTERS:
            slice_90.extend(by_dom_letter[(dom, let)][:6])
    slice_90.sort(key=lambda r: r["item_id"])
    return slice_90


def _brier_map(prob_map: dict[str, float], gt: str) -> float:
    return math.fsum((float(prob_map.get(k, 0.0)) - (1.0 if k == gt else 0.0)) ** 2 for k in OPTION_LETTERS)


def main() -> int:
    suite_300 = _load_jsonl_list(SUITE_300)
    slice_90 = select_stratified_90(suite_300)
    ids_300 = [r["item_id"] for r in suite_300]
    gt_by_id = {r["item_id"]: str(r["ground_truth"]) for r in suite_300}

    # Load cached Entry 014 local traces (1B-12B Gemma, qwen3-coder:30b, gpt-oss:20b, gemma4:26b)
    e14_base: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in _load_jsonl_list(E14_BASE_TELEM):
        e14_base[(str(rec["model"]), str(rec["item_id"]))] = rec
    e14_v21_cross: dict[str, dict[str, Any]] = {
        str(rec["item_id"]): rec for rec in _load_jsonl_list(E14_CROSS_TELEM)
    }

    rung_maps_by_id = {
        iid: [{k: float(e14_base[(m, iid)]["metrics"]["cluster_probs"].get(k, 0.0)) for k in OPTION_LETTERS} for m in RUNG_MODELS]
        for iid in ids_300
    }
    qwen_map_by_id = {
        iid: {k: float(e14_base[(LOCAL_QWEN, iid)]["metrics"]["cluster_probs"].get(k, 0.0)) for k in OPTION_LETTERS}
        for iid in ids_300
    }
    gpt_map_by_id = {
        iid: {k: float(e14_base[(LOCAL_GPTOSS, iid)]["metrics"]["cluster_probs"].get(k, 0.0)) for k in OPTION_LETTERS}
        for iid in ids_300
        if (LOCAL_GPTOSS, iid) in e14_base
    }

    # =========================================================================
    # PHASE 1: Leak-Free 5-Fold OOF Calibration (0 Target Labels Exposed!)
    #   - v23_full_evals : Gemma 1B-12B + competence-weighted [Qwen-30B, GPT-OSS-20B]
    #                      (for zero-lineage Mistral 8B, NVIDIA Mamba 4B, & live 26B v2.3 vs v2.1)
    #   - v23_noqwen_evals: Gemma 1B-12B + [GPT-OSS-20B] ONLY (0 Qwen in router!)
    #                      (for strict zero-lineage Alibaba Qwen-Coder 30B target!)
    # =========================================================================
    rng_cv = random.Random(SEED_CV)
    perm_idx = list(range(len(ids_300)))
    rng_cv.shuffle(perm_idx)
    folds = [perm_idx[f::5] for f in range(5)]

    v23_full_evals: dict[str, dict[str, Any]] = {}
    v23_noqwen_evals: dict[str, dict[str, Any]] = {}

    for te_idx in folds:
        tr_idx = [i for i in range(len(ids_300)) if i not in set(te_idx)]
        tr_ids = [ids_300[i] for i in tr_idx]
        tr_rung = [rung_maps_by_id[iid] for iid in tr_ids]
        tr_gt = [gt_by_id[iid] for iid in tr_ids]

        cal = fit_dual_pass_calibrator_oof(
            tr_rung, tr_gt, model_names=RUNG_MODELS, model_scales_b=RUNG_SCALES, target_scale_b=18.0
        )
        tr_esc = [iid for iid in tr_ids if iid in gpt_map_by_id]
        b_q = statistics.fmean(_brier_map(qwen_map_by_id[iid], gt_by_id[iid]) for iid in tr_esc)
        b_g = statistics.fmean(_brier_map(gpt_map_by_id[iid], gt_by_id[iid]) for iid in tr_esc)
        cf_w_full = fit_cross_family_competence_weights([b_q, b_g], beta_cf=6.0)

        cfg = cal["best_pass1_config"]
        base_kw = dict(
            lw_weights=cal["lw_weights"],
            lmsr_log_scores=cal["lmsr_log_scores"],
            model_scales_b=RUNG_SCALES,
            bce_creator_params=cal["bce_creator_params"],
            tau_0_model=float(cfg["tau_0_model"]),
            eta_lw=float(cfg["eta_lw"]),
            eta_drift=float(cfg["eta_drift"]),
            term_blend=float(cfg["term_blend"]),
            satopaa_a=float(cfg["satopaa_a"]),
            conformal_q_hat_95=float(cal["conformal_q_hat_95"]),
            theta_hurdle=float(cal["theta_hurdle_cross"]),
        )
        for i in te_idx:
            iid = ids_300[i]
            has_gpt = iid in gpt_map_by_id
            v23_full_evals[iid] = evaluate_dual_pass_prompt(
                rung_maps_by_id[iid],
                cross_family_prob_maps=[qwen_map_by_id[iid], gpt_map_by_id[iid]] if has_gpt else None,
                cross_family_weights=cf_w_full if has_gpt else None,
                **base_kw,
            )
            # Strict 0-Qwen router for Alibaba qwen3-coder:30b zero-lineage test
            v23_noqwen_evals[iid] = evaluate_dual_pass_prompt(
                rung_maps_by_id[iid],
                cross_family_prob_maps=[gpt_map_by_id[iid]] if has_gpt else None,
                cross_family_weights=[1.0] if has_gpt else None,
                **base_kw,
            )

    active_full_90 = [it for it in slice_90 if v23_full_evals[it["item_id"]]["inject_steering"]]
    active_noqwen_90 = [it for it in slice_90 if v23_noqwen_evals[it["item_id"]]["inject_steering"]]
    print(
        f"[Entry 016 OOF Gates on N=90] Full v2.3 active={len(active_full_90)}/90 (silent {90-len(active_full_90)}/90 = {100*(90-len(active_full_90))/90:.1f}%) | "
        f"0-Qwen active={len(active_noqwen_90)}/90 (silent {90-len(active_noqwen_90)}/90 = {100*(90-len(active_noqwen_90))/90:.1f}%)"
    )

    # =========================================================================
    # PHASE 2: SEQUENTIAL SINGLE-MODEL-IN-RAM LIVE OLLAMA EXECUTION
    # =========================================================================
    cache = _load_arm_cache(OUT_TELEM)

    def run_ollama_arm(arm: str, model: str, jobs: list[tuple[dict[str, Any], str]]) -> None:
        pending = [(it, ptxt) for it, ptxt in jobs if (arm, model, it["item_id"]) not in cache]
        if not pending:
            print(f"[{arm} {model}] all {len(jobs)} items already cached.")
            return
        print(f"[{arm} {model}] Running {len(pending)}/{len(jobs)} live Ollama calls...")
        t_start = time.perf_counter()
        for idx, (it, ptxt) in enumerate(pending, 1):
            iid = it["item_id"]
            res = query_ollama_single_pass_eq15(model, ptxt)
            pred = str(res["metrics"]["pred"])
            rec = {
                "arm": arm,
                "model": model,
                "item_id": iid,
                "domain": str(it["domain"]),
                "subdomain": str(it["subdomain"]),
                "ground_truth": str(it["ground_truth"]),
                "reply": res["reply"],
                "pred": pred,
                "correct": bool(pred == str(it["ground_truth"])),
                "latency_ms": res["latency_ms"],
                "metrics": res["metrics"],
                "top5": res["top5"],
            }
            _append_jsonl(OUT_TELEM, rec)
            cache[(arm, model, iid)] = rec
            if idx == 1 or idx % 15 == 0 or idx == len(pending):
                avg_s = (time.perf_counter() - t_start) / idx
                eta_m = avg_s * (len(pending) - idx) / 60.0
                print(
                    f"  [{arm} {model}] {idx:2d}/{len(pending)} ({iid}) pred={pred} gt={it['ground_truth']} "
                    f"p1={res['metrics']['p1_cluster_norm']:.3f} ({res['latency_ms']:.0f}ms, ETA={eta_m:.1f}m)"
                )

    # 1. Target Z3: NVIDIA nemotron-3-nano:4b (2.8 GB Mamba-2 SSM Hybrid - Baseline + v2.3 Steered)
    run_ollama_arm("H16_3_mamba_base", TARGET_MAMBA, [(it, str(it["prompt"])) for it in slice_90])
    run_ollama_arm(
        "H16_3_mamba_v23_steer",
        TARGET_MAMBA,
        [(it, str(build_bandpass_notrade_steering_prompt(str(it["prompt"]), v23_full_evals[it["item_id"]]))) for it in active_full_90],
    )
    unload_ollama_model(TARGET_MAMBA)

    # 2. Target Z2: Mistral ministral-3:8b (6.0 GB Dense - Baseline + v2.3 Steered)
    run_ollama_arm("H16_2_mistral_base", TARGET_MISTRAL, [(it, str(it["prompt"])) for it in slice_90])
    run_ollama_arm(
        "H16_2_mistral_v23_steer",
        TARGET_MISTRAL,
        [(it, str(build_bandpass_notrade_steering_prompt(str(it["prompt"]), v23_full_evals[it["item_id"]]))) for it in active_full_90],
    )
    unload_ollama_model(TARGET_MISTRAL)

    # 3. Target Z1: Alibaba qwen3-coder:30b (18 GB Sparse MoE - Baseline reused from Entry 014 + 0-Qwen v2.3 Steered)
    run_ollama_arm(
        "H16_1_qwen30b_v23_steer",
        LOCAL_QWEN,
        [(it, str(build_bandpass_notrade_steering_prompt(str(it["prompt"]), v23_noqwen_evals[it["item_id"]]))) for it in active_noqwen_90],
    )
    unload_ollama_model(LOCAL_QWEN)

    # 4. Target G1: Live v2.3 vs. v2.1 Head-to-Head on Google gemma4:26b (9.1 GB Sparse MoE)
    run_ollama_arm(
        "H16_4_gemma26b_v23_steer",
        LOCAL_26B,
        [(it, str(build_bandpass_notrade_steering_prompt(str(it["prompt"]), v23_full_evals[it["item_id"]]))) for it in active_full_90],
    )
    unload_ollama_model(LOCAL_26B)
    ps_end = list_ollama_running()

    # =========================================================================
    # PHASE 3: STATISTICAL AUDIT & PRE-REGISTERED VERDICTS (Zero Goalpost Changes!)
    # =========================================================================
    def audit_target(
        label: str,
        model: str,
        base_getter,
        steer_arm: str,
        eval_map: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        b_corr: list[int] = []
        s_corr: list[int] = []
        b_brier: list[float] = []
        s_brier: list[float] = []
        b_err: list[int] = []
        loc_unc: list[float] = []
        conf_cov = 0
        rescues = 0
        losses = 0
        traded = 0
        traded_err = 0
        traded_ok = 0
        for it in slice_90:
            iid = it["item_id"]
            gt = str(it["ground_truth"])
            bm = base_getter(iid)
            b_pred = str(bm["pred"])
            b_ok = 1 if b_pred == gt else 0
            b_corr.append(b_ok)
            b_err.append(1 - b_ok)
            b_brier.append(_brier_map(bm["cluster_probs"], gt))
            ev = eval_map[iid]
            loc_unc.append(float(ev["shadow_hesitation_risk"]))
            if b_pred in ev["conformal_choice_set_95"]:
                conf_cov += 1
            if (steer_arm, model, iid) in cache:
                sm = cache[(steer_arm, model, iid)]["metrics"]
                s_pred = str(sm["pred"])
                s_ok = 1 if s_pred == gt else 0
                s_corr.append(s_ok)
                s_brier.append(_brier_map(sm["cluster_probs"], gt))
                traded += 1
                if not b_ok:
                    traded_err += 1
                else:
                    traded_ok += 1
                if s_ok and not b_ok:
                    rescues += 1
                elif b_ok and not s_ok:
                    losses += 1
            else:
                s_corr.append(b_ok)
                s_brier.append(_brier_map(bm["cluster_probs"], gt))
        mc = mcnemar_exact_test(s_corr, b_corr)
        bp = paired_permutation_test(s_brier, b_brier, n_perm=10_000, seed=SEED_CV)
        au = binary_auroc_with_permutation(loc_unc, b_err, n_perm=5_000, seed=SEED_CV)
        rho_err = traded_err / max(1, traded)
        r_res = rescues / max(1, traded_err)
        d_hurt = losses / max(1, traded_ok)
        odds_lhs = rho_err / max(1e-9, 1.0 - rho_err)
        odds_rhs = d_hurt / max(1e-9, r_res)
        return {
            "label": label,
            "model": model,
            "n_items": 90,
            "baseline_correct": sum(b_corr),
            "baseline_accuracy": round(sum(b_corr) / 90.0, 6),
            "steered_correct": sum(s_corr),
            "steered_accuracy": round(sum(s_corr) / 90.0, 6),
            "net_gain": sum(s_corr) - sum(b_corr),
            "rescues": rescues,
            "losses": losses,
            "active_trades": traded,
            "silent_no_trade_count": 90 - traded,
            "silent_no_trade_pct": round(100.0 * (90 - traded) / 90.0, 2),
            "mean_brier_before": round(statistics.fmean(b_brier), 6),
            "mean_brier_after": round(statistics.fmean(s_brier), 6),
            "brier_reduction_pct": round(100.0 * (statistics.fmean(b_brier) - statistics.fmean(s_brier)) / max(1e-9, statistics.fmean(b_brier)), 2),
            "blind_conformal_95_coverage": round(conf_cov / 90.0, 6),
            "blind_local_error_auroc": au,
            "mcnemar_exact": mc,
            "paired_perm_brier": bp,
            "p16_1_odds_audit": {
                "rho_err": round(rho_err, 6),
                "r_rescue": round(r_res, 6),
                "delta_hurt": round(d_hurt, 6),
                "odds_lhs": round(odds_lhs, 6),
                "odds_rhs": round(odds_rhs, 6),
                "satisfied": bool(odds_lhs > odds_rhs),
            },
        }

    res_qwen = audit_target(
        "Z1_Alibaba_SparseMoE_30B_ZeroQwenRouter",
        LOCAL_QWEN,
        lambda iid: e14_base[(LOCAL_QWEN, iid)]["metrics"],
        "H16_1_qwen30b_v23_steer",
        v23_noqwen_evals,
    )
    res_mistral = audit_target(
        "Z2_Mistral_Dense_8B",
        TARGET_MISTRAL,
        lambda iid: cache[("H16_2_mistral_base", TARGET_MISTRAL, iid)]["metrics"],
        "H16_2_mistral_v23_steer",
        v23_full_evals,
    )
    res_mamba = audit_target(
        "Z3_NVIDIA_Mamba2_SSM_Hybrid_4B",
        TARGET_MAMBA,
        lambda iid: cache[("H16_3_mamba_base", TARGET_MAMBA, iid)]["metrics"],
        "H16_3_mamba_v23_steer",
        v23_full_evals,
    )
    res_26b_v23 = audit_target(
        "G1_Google_Gemma4_26B_Live_v23",
        LOCAL_26B,
        lambda iid: e14_base[(LOCAL_26B, iid)]["metrics"],
        "H16_4_gemma26b_v23_steer",
        v23_full_evals,
    )

    # Compute exact v2.1 live gemma4:26b performance on the IDENTICAL 90 items for H16.4 head-to-head
    v21_26b_corr: list[int] = []
    v21_26b_brier: list[float] = []
    v21_26b_trades = 0
    v21_26b_rescues = 0
    v21_26b_losses = 0
    v23_26b_corr_vec: list[int] = []
    v23_26b_brier_vec: list[float] = []
    for it in slice_90:
        iid = it["item_id"]
        gt = str(it["ground_truth"])
        bm = e14_base[(LOCAL_26B, iid)]["metrics"]
        b_ok = 1 if bm["pred"] == gt else 0
        if iid in e14_v21_cross:
            m21 = e14_v21_cross[iid]["metrics"]
            ok21 = 1 if m21["pred"] == gt else 0
            v21_26b_trades += 1
            if ok21 and not b_ok:
                v21_26b_rescues += 1
            elif b_ok and not ok21:
                v21_26b_losses += 1
            v21_26b_corr.append(ok21)
            v21_26b_brier.append(_brier_map(m21["cluster_probs"], gt))
        else:
            v21_26b_corr.append(b_ok)
            v21_26b_brier.append(_brier_map(bm["cluster_probs"], gt))
        if ("H16_4_gemma26b_v23_steer", LOCAL_26B, iid) in cache:
            m23 = cache[("H16_4_gemma26b_v23_steer", LOCAL_26B, iid)]["metrics"]
            v23_26b_corr_vec.append(1 if m23["pred"] == gt else 0)
            v23_26b_brier_vec.append(_brier_map(m23["cluster_probs"], gt))
        else:
            v23_26b_corr_vec.append(b_ok)
            v23_26b_brier_vec.append(_brier_map(bm["cluster_probs"], gt))
    mc_v23_vs_v21 = mcnemar_exact_test(v23_26b_corr_vec, v21_26b_corr)
    bp_v23_vs_v21 = paired_permutation_test(v23_26b_brier_vec, v21_26b_brier, n_perm=10_000, seed=SEED_CV)

    # Holm-Bonferroni FWER across the 6 primary zero-lineage accuracy & Brier tests
    p_family = {
        "H16_1_qwen30b_mcnemar": float(res_qwen["mcnemar_exact"]["p_value_exact_two_sided"]),
        "H16_1_qwen30b_brier": float(res_qwen["paired_perm_brier"]["p_value_two_sided"]),
        "H16_2_mistral8b_mcnemar": float(res_mistral["mcnemar_exact"]["p_value_exact_two_sided"]),
        "H16_2_mistral8b_brier": float(res_mistral["paired_perm_brier"]["p_value_two_sided"]),
        "H16_3_mamba4b_mcnemar": float(res_mamba["mcnemar_exact"]["p_value_exact_two_sided"]),
        "H16_3_mamba4b_brier": float(res_mamba["paired_perm_brier"]["p_value_two_sided"]),
    }
    mtc = multiple_testing_correction(p_family, alpha=0.05)
    holm_p = {str(r["test"]): float(r["holm_fwer_p"]) for r in mtc["results"]}

    def grade_zero_lineage(res: dict[str, Any], k_mc: str, k_br: str) -> str:
        acc_ok = res["net_gain"] > 0 and holm_p[k_mc] < 0.05
        br_ok = res["mean_brier_after"] < res["mean_brier_before"] and holm_p[k_br] < 0.05
        sil_ok = res["silent_no_trade_pct"] >= 25.0
        if acc_ok and br_ok and sil_ok:
            return "SUPPORTED"
        if res["net_gain"] > 0 and (acc_ok or br_ok):
            return "PARTIAL"
        return "FALSIFIED"

    v_h16_1 = grade_zero_lineage(res_qwen, "H16_1_qwen30b_mcnemar", "H16_1_qwen30b_brier")
    v_h16_2 = grade_zero_lineage(res_mistral, "H16_2_mistral8b_mcnemar", "H16_2_mistral8b_brier")
    v_h16_3 = grade_zero_lineage(res_mamba, "H16_3_mamba4b_mcnemar", "H16_3_mamba4b_brier")

    # H16.4: Live v2.3 vs. v2.1 on gemma4:26b (N=90)
    v23_better_or_cleaner = (
        res_26b_v23["steered_correct"] >= sum(v21_26b_corr)
        and (
            res_26b_v23["mean_brier_after"] <= statistics.fmean(v21_26b_brier)
            or res_26b_v23["losses"] < v21_26b_losses
            or res_26b_v23["active_trades"] < v21_26b_trades
        )
    )
    v_h16_4 = "SUPPORTED" if v23_better_or_cleaner else ("PARTIAL" if res_26b_v23["net_gain"] > 0 and res_26b_v23["losses"] < v21_26b_losses else "FALSIFIED")

    out_doc: dict[str, Any] = {
        "entry": "Entry 016",
        "contract": "zoe-zero-lineage-transfer-v2.4",
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "slice_n": 90,
        "slice_seed": SEED_SLICE,
        "h16_1_zero_lineage_qwen3_coder_30b": {"verdict": v_h16_1, **res_qwen},
        "h16_2_zero_lineage_ministral_8b": {"verdict": v_h16_2, **res_mistral},
        "h16_3_zero_lineage_nemotron_mamba_4b": {"verdict": v_h16_3, **res_mamba},
        "h16_4_live_v23_vs_v21_gemma26b_head_to_head": {
            "verdict": v_h16_4,
            "v23_live": res_26b_v23,
            "v21_live_on_same_90": {
                "correct": sum(v21_26b_corr),
                "accuracy": round(sum(v21_26b_corr) / 90.0, 6),
                "active_trades": v21_26b_trades,
                "silent_no_trade_pct": round(100.0 * (90 - v21_26b_trades) / 90.0, 2),
                "rescues": v21_26b_rescues,
                "losses": v21_26b_losses,
                "mean_brier": round(statistics.fmean(v21_26b_brier), 6),
            },
            "mcnemar_v23_vs_v21": mc_v23_vs_v21,
            "paired_perm_brier_v23_vs_v21": bp_v23_vs_v21,
        },
        "multiple_testing_holm_bonferroni": mtc,
        "ollama_models_left_in_ram_at_exit": ps_end,
    }
    out_doc["receipt_sha384"] = canonical_sha384(out_doc)
    OUT_JSON.write_text(json.dumps(out_doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 016 COMPLETE: ZERO-LINEAGE MULTI-ARCHITECTURE TRANSFER & LIVE v2.3 vs v2.1 ===")
    for k, v, r in [
        ("H16.1 Alibaba Qwen-30B MoE (0-Qwen)", v_h16_1, res_qwen),
        ("H16.2 Mistral 8B Dense             ", v_h16_2, res_mistral),
        ("H16.3 NVIDIA Mamba-2 SSM 4B        ", v_h16_3, res_mamba),
        ("H16.4 Google Gemma4 26B Live v2.3  ", v_h16_4, res_26b_v23),
    ]:
        print(
            f"  {k} : {v:9s} | {r['baseline_correct']:2d} -> {r['steered_correct']:2d}/90 "
            f"({100*r['baseline_accuracy']:5.1f}% -> {100*r['steered_accuracy']:5.1f}%, net={r['net_gain']:+d}, "
            f"{r['rescues']}:{r['losses']}, p={r['mcnemar_exact']['p_value_exact_two_sided']:.2e}, "
            f"Brier {r['brier_reduction_pct']:+.1f}%, silent={r['silent_no_trade_pct']:.1f}%)"
        )
    print(
        f"  [H16.4 v2.1 vs v2.3 on same 90] v2.1={sum(v21_26b_corr)}/90 (trades={v21_26b_trades}, losses={v21_26b_losses}, "
        f"Brier={statistics.fmean(v21_26b_brier):.4f}) vs v2.3={res_26b_v23['steered_correct']}/90 "
        f"(trades={res_26b_v23['active_trades']}, losses={res_26b_v23['losses']}, Brier={res_26b_v23['mean_brier_after']:.4f})"
    )
    print(f"  Ollama RAM at exit : {ps_end}")
    print(f"  Receipt SHA-384    : {out_doc['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
