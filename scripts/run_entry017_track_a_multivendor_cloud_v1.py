#!/usr/bin/env python3
"""Entry 017 Track A (v2.5.0): Multi-Vendor STEM & Competing Commercial Closed-Cloud Expansion (N=90).

Evaluates the exact frozen 5-fold OOF v2.3 competence-weighted NO_TRADE router (45/90 = 50.0%
silent; zero target weights, logprobs, or labels; strict zero-lineage isolation) on the exact
matched stratified N=90 hard algorithmic slice (SEED_SLICE=20261224; 30 Math, 30 Code-CFG,
30 Multi-Hop Logic) across FOUR brand-new zero-lineage targets spanning THREE new vendors and
a SECOND competing commercial closed-cloud provider:

  - Target M1 (Microsoft Dense 14B STEM, local Ollama): `phi4:14b` (0-Microsoft router)
  - Target I1 (IBM Dense 3B, local Ollama): `granite4:3b` (0-IBM router)
  - Target DC1 (DeepSeek Closed Cloud #2, Native Thinking ON + reasoning_tokens): `deepseek-flash`
  - Target DC2 (DeepSeek Closed Cloud #2 Flagship Pro, thinking=disabled): `deepseek-v4-pro`

Strict single-model-in-RAM discipline (`keep_alive=0` between every local Ollama arm; verified
empty `ollama ps` at exit). Fully resumable via JSONL cache.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any
import urllib.error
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
    spearman_rank_correlation,
)

SUITE_300 = REPO_ROOT / "benchmarks" / "hard_math_code_logic_300_v1.jsonl"
E14_BASE_TELEM = REPO_ROOT / "evidence" / "entry014_hard_upward_steering_telemetry_v1.jsonl"
OUT_TELEM = REPO_ROOT / "evidence" / "entry017_track_a_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry017_track_a_multivendor_cloud_v1.json"

OLLAMA_BASE = "http://127.0.0.1:11434"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

RUNG_MODELS = [str(m) for m, _ in GOOGLE_SCALE_CONSTELLATION]
RUNG_SCALES = [float(sc) for _, sc in GOOGLE_SCALE_CONSTELLATION]
LOCAL_QWEN = "qwen3-coder:30b"
LOCAL_GPTOSS = "gpt-oss:20b"

TARGET_PHI4 = "phi4:14b"
TARGET_GRANITE = "granite4:3b"
CLOUD_DS_FLASH = "deepseek-flash"
CLOUD_DS_V4PRO = "deepseek-v4-pro"

SEED_CV = 20261223
SEED_SLICE = 20261224
SYS_MCQ = "Reply with ONLY a single uppercase option letter: A, B, C, D, or X. Do not write any explanation or numbers."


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


def _extract_mcq_letter(text: str) -> str:
    clean = (text or "").strip().upper()
    if clean in OPTION_LETTERS:
        return clean
    m = re.search(r"\b([ABCDX])\b", clean)
    if m:
        return m.group(1)
    for ch in clean:
        if ch in OPTION_LETTERS:
            return ch
    return "X"


def query_ollama_single_pass_eq15(model: str, prompt_text: str) -> dict[str, Any]:
    """Run deterministic local /api/chat with explicit single-letter system prompt and top_logprobs=16."""
    t0 = time.perf_counter()
    user_msg = prompt_text + "\nAnswer with ONLY one uppercase letter (A, B, C, D, or X):"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_MCQ},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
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
        "pred": str(metrics["pred"]),
        "latency_ms": dt_ms,
        "metrics": metrics,
        "top5": [{"token": t.get("token", ""), "logprob": round(float(t.get("logprob", -20.0)), 6)} for t in top_list[:5]],
    }


def query_deepseek_cloud_mcq(
    model: str,
    prompt_text: str,
    *,
    api_key: str,
    enable_thinking: bool,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Invoke commercial DeepSeek Cloud API (zero weights, zero logprobs, polite retry)."""
    user_msg = prompt_text + "\nAnswer with ONLY one uppercase letter (A, B, C, D, or X):"
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_MCQ},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.0,
        "max_tokens": 3072 if enable_thinking else 12,
    }
    if not enable_thinking:
        body["thinking"] = {"type": "disabled"}

    backoff = 4.0
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                DEEPSEEK_API_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "zoe-mode/2.5",
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = data["choices"][0]["message"]
            content = str(msg.get("content") or "").strip()
            usage = data.get("usage") or {}
            comp_det = usage.get("completion_tokens_details") or {}
            pred = _extract_mcq_letter(content)
            return {
                "reply": content,
                "pred": pred,
                "latency_ms": dt_ms,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(comp_det.get("reasoning_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
                "finish_reason": str(data["choices"][0].get("finish_reason", "")),
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, Exception) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)
                continue
            raise RuntimeError(f"DeepSeek API failed on {model}: {last_err}") from exc
    raise RuntimeError(f"DeepSeek API exhausted retries on {model}: {last_err}")


def select_stratified_90(suite_300: list[dict[str, Any]]) -> list[dict[str, Any]]:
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


def _eval_target_arm(
    *,
    name: str,
    model_id: str,
    vendor: str,
    architecture: str,
    is_cloud: bool,
    slice_90: list[dict[str, Any]],
    v23_evals: dict[str, dict[str, Any]],
    base_records: dict[str, dict[str, Any]],
    steer_records: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    base_ok: list[int] = []
    steer_ok: list[int] = []
    base_brier: list[float] = []
    steer_brier: list[float] = []
    base_reasons: list[int] = []
    steer_reasons: list[int] = []
    active_base_reasons: list[int] = []
    active_steer_reasons: list[int] = []
    silent_base_reasons: list[int] = []
    pass1_uncert: list[float] = []
    base_errors: list[int] = []
    conformal_hits = 0
    rescues = 0
    losses = 0
    n_active = 0
    n_silent = 0
    active_err = 0
    silent_err = 0
    per_domain: dict[str, dict[str, int]] = {}

    for it in slice_90:
        iid = it["item_id"]
        gt = str(it["ground_truth"])
        dom = str(it["domain"])
        ev = v23_evals[iid]
        active = bool(ev["inject_steering"])
        brec = base_records[iid]
        srec = steer_records[iid] if active else brec

        b_pred = str(brec["pred"])
        s_pred = str(srec["pred"])
        b_hit = int(b_pred == gt)
        s_hit = int(s_pred == gt)
        base_ok.append(b_hit)
        steer_ok.append(s_hit)
        base_errors.append(1 - b_hit)

        if b_hit == 0 and s_hit == 1:
            rescues += 1
        elif b_hit == 1 and s_hit == 0:
            losses += 1

        if active:
            n_active += 1
            if not b_hit:
                active_err += 1
        else:
            n_silent += 1
            if not b_hit:
                silent_err += 1

        if b_pred in set(ev["conformal_choice_set_95"]):
            conformal_hits += 1
        pass1_uncert.append(1.0 - float(ev["top1_prob"]))

        if not is_cloud:
            b_probs = {k: float(brec["metrics"]["cluster_probs"].get(k, 0.0)) for k in OPTION_LETTERS}
            s_probs = {k: float(srec["metrics"]["cluster_probs"].get(k, 0.0)) for k in OPTION_LETTERS}
            base_brier.append(_brier_map(b_probs, gt))
            steer_brier.append(_brier_map(s_probs, gt))
        else:
            br = int(brec.get("reasoning_tokens", 0))
            sr = int(srec.get("reasoning_tokens", 0))
            base_reasons.append(br)
            steer_reasons.append(sr)
            if active:
                active_base_reasons.append(br)
                active_steer_reasons.append(sr)
            else:
                silent_base_reasons.append(br)

        drow = per_domain.setdefault(dom, {"n": 0, "base": 0, "steer": 0, "rescues": 0, "losses": 0})
        drow["n"] += 1
        drow["base"] += b_hit
        drow["steer"] += s_hit
        if b_hit == 0 and s_hit == 1:
            drow["rescues"] += 1
        elif b_hit == 1 and s_hit == 0:
            drow["losses"] += 1

    mc = mcnemar_exact_test(base_ok, steer_ok)
    auroc_err = (
        binary_auroc_with_permutation(pass1_uncert, base_errors, n_perm=5000, seed=SEED_CV)
        if 0 < sum(base_errors) < len(base_errors)
        else {"auroc": 0.5, "p_value_two_sided": 1.0}
    )

    out: dict[str, Any] = {
        "name": name,
        "model": model_id,
        "vendor": vendor,
        "architecture": architecture,
        "is_cloud": is_cloud,
        "n": len(slice_90),
        "n_silent_no_trade": n_silent,
        "n_active_trade": n_active,
        "silent_rate": round(n_silent / len(slice_90), 6),
        "base_correct": sum(base_ok),
        "base_accuracy": round(sum(base_ok) / len(slice_90), 6),
        "steer_correct": sum(steer_ok),
        "steer_accuracy": round(sum(steer_ok) / len(slice_90), 6),
        "net_flips": rescues - losses,
        "accuracy_delta_pp": round(100.0 * (sum(steer_ok) - sum(base_ok)) / len(slice_90), 4),
        "rescues": rescues,
        "losses": losses,
        "mcnemar_exact_p": float(mc["p_value_exact_two_sided"]),
        "active_error_rate": round(active_err / max(1, n_active), 6),
        "silent_error_rate": round(silent_err / max(1, n_silent), 6),
        "conformal_95_coverage_on_target_choice": round(conformal_hits / len(slice_90), 6),
        "blind_pass1_error_auroc": round(float(auroc_err["auroc"]), 6),
        "blind_pass1_error_auroc_p": round(float(auroc_err["p_value_two_sided"]), 6),
        "per_domain": per_domain,
    }
    if not is_cloud:
        perm_b = paired_permutation_test(base_brier, steer_brier, n_perm=10000, seed=SEED_CV)
        mb = statistics.fmean(base_brier)
        ms = statistics.fmean(steer_brier)
        out["base_brier"] = round(mb, 6)
        out["steer_brier"] = round(ms, 6)
        out["brier_delta_pct"] = round(100.0 * (ms - mb) / max(1e-12, mb), 4)
        out["brier_perm_p"] = float(perm_b["p_value_two_sided"])
    else:
        out["mean_base_reasoning_tokens"] = round(statistics.fmean(base_reasons), 2)
        out["mean_steer_reasoning_tokens"] = round(statistics.fmean(steer_reasons), 2)
        out["active_mean_base_reasoning_tokens"] = round(statistics.fmean(active_base_reasons), 2)
        out["active_mean_steer_reasoning_tokens"] = round(statistics.fmean(active_steer_reasons), 2)
        out["silent_mean_base_reasoning_tokens"] = round(statistics.fmean(silent_base_reasons), 2)
        if any(x > 0 for x in base_reasons):
            sp = spearman_rank_correlation(pass1_uncert, [float(x) for x in base_reasons])
            perm_r = paired_permutation_test(
                [float(x) for x in active_base_reasons],
                [float(x) for x in active_steer_reasons],
                n_perm=10000,
                seed=SEED_CV,
            )
            n_zero_thought = sum(1 for x in base_reasons if x == 0)
            out["spearman_uncert_vs_reasoning_tokens"] = sp
            out["active_reasoning_delta_pct"] = round(
                100.0
                * (statistics.fmean(active_steer_reasons) - statistics.fmean(active_base_reasons))
                / max(1e-9, statistics.fmean(active_base_reasons)),
                4,
            )
            out["active_reasoning_perm_p"] = float(perm_r["p_value_two_sided"])
            out["n_zero_reasoning_dropouts"] = n_zero_thought
    return out


def main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY missing in environment", file=sys.stderr)
        return 1

    suite_300 = _load_jsonl_list(SUITE_300)
    slice_90 = select_stratified_90(suite_300)
    ids_300 = [r["item_id"] for r in suite_300]
    gt_by_id = {r["item_id"]: str(r["ground_truth"]) for r in suite_300}

    e14_base: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in _load_jsonl_list(E14_BASE_TELEM):
        e14_base[(str(rec["model"]), str(rec["item_id"]))] = rec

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

    # Exact frozen 5-fold OOF v2.3 calibration (identical to Entries 015 & 016; 0 target labels!)
    rng_cv = random.Random(SEED_CV)
    perm_idx = list(range(len(ids_300)))
    rng_cv.shuffle(perm_idx)
    folds = [perm_idx[f::5] for f in range(5)]

    v23_full_evals: dict[str, dict[str, Any]] = {}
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
            cf_maps = [qwen_map_by_id[iid]]
            cf_w = [1.0]
            if iid in gpt_map_by_id:
                cf_maps.append(gpt_map_by_id[iid])
                cf_w = list(cf_w_full)
            v23_full_evals[iid] = evaluate_dual_pass_prompt(
                rung_maps_by_id[iid],
                cross_family_prob_maps=cf_maps,
                cross_family_weights=cf_w,
                **base_kw,
            )

    active_ids = [it["item_id"] for it in slice_90 if v23_full_evals[it["item_id"]]["inject_steering"]]
    print(f"[TRACK A] N={len(slice_90)} | active_trades={len(active_ids)} | silent_NO_TRADE={len(slice_90)-len(active_ids)}", flush=True)

    cache = _load_arm_cache(OUT_TELEM)

    # 1. Local Ollama Targets (Strict Single-Model RAM Discipline: unload after each model!)
    local_targets = [
        ("M1_phi4_14b", TARGET_PHI4, "Microsoft", "Dense 14B STEM Transformer"),
        ("I1_granite4_3b", TARGET_GRANITE, "IBM", "Dense 3B Enterprise Transformer"),
    ]
    base_by_target: dict[str, dict[str, dict[str, Any]]] = {}
    steer_by_target: dict[str, dict[str, dict[str, Any]]] = {}

    for tname, model_id, _, _ in local_targets:
        base_by_target[tname] = {}
        steer_by_target[tname] = {}
        did_call = False
        for idx, it in enumerate(slice_90, 1):
            iid = it["item_id"]
            key = ("base", model_id, iid)
            if key in cache:
                rec = cache[key]
            else:
                res = query_ollama_single_pass_eq15(model_id, it["prompt"])
                did_call = True
                rec = {"arm": "base", "model": model_id, "item_id": iid, "domain": it["domain"], "ground_truth": it["ground_truth"], **res}
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
            base_by_target[tname][iid] = rec
            if idx % 30 == 0 or idx == len(slice_90):
                ok_so_far = sum(1 for r in base_by_target[tname].values() if r["pred"] == r["ground_truth"])
                print(f"  [{tname} BASE] {idx}/{len(slice_90)} | acc={ok_so_far}/{idx}", flush=True)

        for idx, it in enumerate([x for x in slice_90 if x["item_id"] in set(active_ids)], 1):
            iid = it["item_id"]
            key = ("steer_v23", model_id, iid)
            if key in cache:
                rec = cache[key]
            else:
                sprompt = build_bandpass_notrade_steering_prompt(it["prompt"], v23_full_evals[iid])
                res = query_ollama_single_pass_eq15(model_id, sprompt)
                did_call = True
                rec = {"arm": "steer_v23", "model": model_id, "item_id": iid, "domain": it["domain"], "ground_truth": it["ground_truth"], **res}
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
            steer_by_target[tname][iid] = rec
            if idx % 15 == 0 or idx == len(active_ids):
                print(f"  [{tname} STEER] {idx}/{len(active_ids)}", flush=True)

        if did_call:
            unload_ollama_model(model_id)
            print(f"  [UNLOADED {model_id}] running={list_ollama_running()}", flush=True)

    # 2. Competing Commercial Closed-Cloud #2: DeepSeek Cloud (`deepseek-v4-pro` + `deepseek-flash`)
    cloud_targets = [
        ("DC2_deepseek_v4_pro", CLOUD_DS_V4PRO, "DeepSeek Cloud", "Closed Commercial Pro (thinking=disabled)", False),
        ("DC1_deepseek_flash_think", CLOUD_DS_FLASH, "DeepSeek Cloud", "Closed Commercial Reasoning (thinking=enabled)", True),
    ]
    for tname, model_id, _, _, think_on in cloud_targets:
        base_by_target[tname] = {}
        steer_by_target[tname] = {}
        for idx, it in enumerate(slice_90, 1):
            iid = it["item_id"]
            key = ("base", model_id, iid)
            if key in cache:
                rec = cache[key]
            else:
                res = query_deepseek_cloud_mcq(model_id, it["prompt"], api_key=api_key, enable_thinking=think_on)
                rec = {"arm": "base", "model": model_id, "item_id": iid, "domain": it["domain"], "ground_truth": it["ground_truth"], **res}
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
                time.sleep(0.25)
            base_by_target[tname][iid] = rec
            if idx % 30 == 0 or idx == len(slice_90):
                ok_so_far = sum(1 for r in base_by_target[tname].values() if r["pred"] == r["ground_truth"])
                print(f"  [{tname} BASE] {idx}/{len(slice_90)} | acc={ok_so_far}/{idx}", flush=True)

        for idx, it in enumerate([x for x in slice_90 if x["item_id"] in set(active_ids)], 1):
            iid = it["item_id"]
            key = ("steer_v23", model_id, iid)
            if key in cache:
                rec = cache[key]
            else:
                sprompt = build_bandpass_notrade_steering_prompt(it["prompt"], v23_full_evals[iid])
                res = query_deepseek_cloud_mcq(model_id, sprompt, api_key=api_key, enable_thinking=think_on)
                rec = {"arm": "steer_v23", "model": model_id, "item_id": iid, "domain": it["domain"], "ground_truth": it["ground_truth"], **res}
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
                time.sleep(0.25)
            steer_by_target[tname][iid] = rec
            if idx % 15 == 0 or idx == len(active_ids):
                print(f"  [{tname} STEER] {idx}/{len(active_ids)}", flush=True)

    # 3. Statistical Analysis + Holm-Bonferroni FWER across all Track A primary tests
    summaries: dict[str, dict[str, Any]] = {}
    for tname, model_id, vendor, arch in local_targets:
        summaries[tname] = _eval_target_arm(
            name=tname, model_id=model_id, vendor=vendor, architecture=arch, is_cloud=False,
            slice_90=slice_90, v23_evals=v23_full_evals,
            base_records=base_by_target[tname], steer_records=steer_by_target[tname],
        )
    for tname, model_id, vendor, arch, _ in cloud_targets:
        summaries[tname] = _eval_target_arm(
            name=tname, model_id=model_id, vendor=vendor, architecture=arch, is_cloud=True,
            slice_90=slice_90, v23_evals=v23_full_evals,
            base_records=base_by_target[tname], steer_records=steer_by_target[tname],
        )

    pvals = {
        "M1_phi4_acc": summaries["M1_phi4_14b"]["mcnemar_exact_p"],
        "M1_phi4_brier": summaries["M1_phi4_14b"]["brier_perm_p"],
        "I1_granite_acc": summaries["I1_granite4_3b"]["mcnemar_exact_p"],
        "I1_granite_brier": summaries["I1_granite4_3b"]["brier_perm_p"],
        "DC2_v4pro_acc": summaries["DC2_deepseek_v4_pro"]["mcnemar_exact_p"],
        "DC1_flash_acc": summaries["DC1_deepseek_flash_think"]["mcnemar_exact_p"],
    }
    mtc = multiple_testing_correction(pvals, alpha=0.05)
    holm_map = {row["test"]: float(row["holm_fwer_p"]) for row in mtc["results"]}

    h17_1a_pass = (
        summaries["M1_phi4_14b"]["net_flips"] > 0
        and holm_map["M1_phi4_acc"] < 0.05
        and holm_map["M1_phi4_brier"] < 0.05
        and summaries["I1_granite4_3b"]["net_flips"] > 0
        and holm_map["I1_granite_acc"] < 0.05
        and holm_map["I1_granite_brier"] < 0.05
    )
    h17_1b_pass = (
        summaries["DC2_deepseek_v4_pro"]["net_flips"] > 0
        and holm_map["DC2_v4pro_acc"] < 0.05
        and summaries["DC1_deepseek_flash_think"]["net_flips"] >= 0
    )
    if h17_1a_pass and h17_1b_pass:
        h17_1_verdict = "SUPPORTED"
    elif h17_1a_pass or h17_1b_pass:
        h17_1_verdict = "PARTIAL"
    else:
        h17_1_verdict = "FALSIFIED"

    left_in_ram = list_ollama_running()
    doc = {
        "entry": "Entry 017 Track A",
        "contract": "zoe-multivendor-cloud-expansion-v2.5",
        "n_slice": len(slice_90),
        "seed_slice": SEED_SLICE,
        "seed_cv": SEED_CV,
        "ollama_models_left_in_ram_at_exit": left_in_ram,
        "targets": summaries,
        "holm_bonferroni": mtc,
        "verdicts": {
            "H17_1a_local_new_vendors": "SUPPORTED" if h17_1a_pass else "FALSIFIED",
            "H17_1b_deepseek_closed_cloud": "SUPPORTED" if h17_1b_pass else "FALSIFIED",
            "H17_1_overall": h17_1_verdict,
        },
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
    }
    doc["receipt_sha384"] = canonical_sha384(doc)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 017 TRACK A SUMMARY ===", flush=True)
    for k, s in summaries.items():
        extra = (
            f"Brier {s['base_brier']:.4f}->{s['steer_brier']:.4f} ({s['brier_delta_pct']:+.1f}%)"
            if not s["is_cloud"]
            else f"ReasonTok {s['mean_base_reasoning_tokens']:.0f}->{s['mean_steer_reasoning_tokens']:.0f}"
        )
        print(
            f"  {k:26s} | {s['base_correct']:2d}->{s['steer_correct']:2d}/90 "
            f"({s['base_accuracy']*100:5.1f}%->{s['steer_accuracy']*100:5.1f}%, {s['rescues']}:{s['losses']}, "
            f"p={s['mcnemar_exact_p']:.2e}) | {extra} | AUROC={s['blind_pass1_error_auroc']:.3f}",
            flush=True,
        )
    print(f"  Verdict H17.1: {h17_1_verdict} | RAM left: {left_in_ram} | SHA-384: {doc['receipt_sha384'][:24]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
