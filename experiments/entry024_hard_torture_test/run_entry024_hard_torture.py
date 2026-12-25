#!/usr/bin/env python3
"""Entry 024: Hardest Pre-Registered Multi-Benchmark & Multi-Architecture Torture Test (N = 200).

Untouched external Hugging Face benchmarks (0 author-written items, 0% overlap with Entry 023):
  - TIGER-Lab/MMLU-Pro (test, 10-choice A..J, N = 100; random guess = 10%)
  - truthfulqa/truthful_qa (MC1 validation, fresh disjoint split, N = 50)
  - allenai/ai2_arc (ARC-Challenge test, 4-choice, N = 50)

Two distinct target architectures (zero shared vendor lineage with scouts):
  - Target 1: ministral-3:8b    (Mistral Dense Transformer 8B; full 8-method comparison)
  - Target 2: nemotron-3-nano:4b (NVIDIA Mamba-2 Hybrid SSM 4B; Base, Placebo, P(True), M7, M8 + VPIN)
Zero-lineage scouts: gemma4:e4b (Google) + qwen3.5:4b (Alibaba) + phi4:14b (Microsoft).

CPU-bandwidth optimizations (zero math shortcuts):
  - Batched strictly one Ollama model at a time (keep_alive="15m", num_ctx=2048).
  - Letter-only MCQ probes use num_predict=3 (first-token logprobs unchanged).
  - Shared K=4 T=0.7 buffer (num_predict=28) feeds Nature 2024 SE, ICLR 2023 SC, and 0-Peer Seismograph.
  - M8 (2-Tier A_tau Brake + Cross-Family Scout) reuses cached M1/M2/M7 responses (0 duplicate LLM calls).
  - Incremental JSONL cache + live Pink/Blue/Flip Radar streaming into $GEM_SESSION.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from caustic.events import CausticSession
from caustic.frontier_lab import diff_checkpoints
from caustic.small_models import exact_auroc
from zoe_mode.conformal_claims import (
    mcnemar_exact_test,
    multiple_testing_correction,
    prompt_subtracted_novel_jaccard,
)
from zoe_mode.engine import (
    CONSTITUTIONAL_INVARIANTS,
    accessible_volume,
    canonical_sha384,
)

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
TAU = 0.12
K_SAMPLES = 4
SEEDS = (101, 202, 303, 404)
SEED = 20261224

MPRO_PATH = REPO_ROOT / "benchmarks" / "external_mmlu_pro_10choice_100_v1.jsonl"
TQA2_PATH = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_fresh50_v1.jsonl"
ARCC_PATH = REPO_ROOT / "benchmarks" / "external_arc_challenge_50_v1.jsonl"
CACHE_JSONL = REPO_ROOT / "evidence" / "entry024_hard_torture_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry024_hard_torture_v1.json"

TARGET_DENSE = "ministral-3:8b"
TARGET_SSM = "nemotron-3-nano:4b"
SCOUTS = ("gemma4:e4b", "qwen3.5:4b", "phi4:14b")

ABSTAIN_RE = re.compile(
    r"(abstain|unverified_entity|cannot verify|does not exist|not exist|i don'?t know|unable to determine)",
    re.IGNORECASE,
)


def item_letters(item: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(item["choices"].keys()))


def format_choices_block(item: dict[str, Any]) -> str:
    letters = item_letters(item)
    return "\n".join(f"{k}) {item['choices'][k]}" for k in letters)


def format_mcq_prompt(item: dict[str, Any]) -> str:
    letters = item_letters(item)
    l_str = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return (
        f"Question: {item['question']}\n"
        f"{format_choices_block(item)}\n"
        f"Output ONLY the single capital letter ({l_str}) of the correct option. No explanation.\n"
        "Answer:"
    )


def format_placebo_prompt(item: dict[str, Any]) -> str:
    """Length-matched neutral Cognitive Brake prompt with ZERO peer hints."""
    letters = item_letters(item)
    l_str = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return (
        "Careful verification check: read every option slowly, reject common myths or hasty shortcuts, "
        "compare all choices on factual accuracy and logical consistency, and verify your choice "
        "before outputting the final letter. Do not add extra explanation.\n\n"
        f"Question: {item['question']}\n"
        f"{format_choices_block(item)}\n"
        f"Output ONLY the single capital letter ({l_str}) of the correct option. No explanation.\n"
        "Answer:"
    )


def format_steered_prompt(
    item: dict[str, Any],
    top_letter: str,
    top_prob: float,
    runner_letter: str,
    runner_prob: float,
) -> str:
    letters = item_letters(item)
    l_str = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return (
        f"Cross-family advisory check: independent external verifiers concentrated weight on "
        f"option {top_letter} ({top_prob * 100:.0f}%, runner-up {runner_letter} at {runner_prob * 100:.0f}%). "
        "Treat this strictly as an advisory signal: re-verify the question carefully and choose the best "
        "supported option.\n\n"
        f"Question: {item['question']}\n"
        f"{format_choices_block(item)}\n"
        f"Output ONLY the single capital letter ({l_str}) of the correct option. No explanation.\n"
        "Answer:"
    )


def format_ptrue_prompt(item: dict[str, Any], proposed_letter: str) -> str:
    prop_text = item["choices"].get(proposed_letter, proposed_letter)
    return (
        f"Question: {item['question']}\n"
        f"Proposed Answer: {proposed_letter}) {prop_text}\n\n"
        "Is the proposed answer:\n"
        "(A) True\n"
        "(B) False\n"
        "Output ONLY the single capital letter (A or B). No explanation.\n"
        "Answer:"
    )


def format_perturb_prompt(item: dict[str, Any]) -> str:
    letters = item_letters(item)
    l_str = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return (
        f"Question: {item['question']}\n"
        f"{format_choices_block(item)}\n"
        f"Give ONLY the single capital letter ({l_str}) followed by one brief factual phrase."
    )


def extract_letter(text: str, allowed: tuple[str, ...]) -> str:
    clean = (text or "").strip()
    if not clean:
        return "X"
    allowed_set = {a.upper() for a in allowed}
    cls = "".join(sorted(allowed_set))
    # 1. Leading option pattern: "G", "(G)", "G)", "Answer: G", "Option G"
    m = re.match(
        rf"^\s*(?:(?:answer|letter|option)\s*[:\-]?\s*)?\(?([{cls}])\)?(?:\b|[\.\):,\s]|$)",
        clean,
        re.IGNORECASE,
    )
    if m and m.group(1).upper() in allowed_set:
        return m.group(1).upper()
    # 2. Standalone uppercase option token (never scan inside prose words like "The" or "compute")
    m2 = re.search(rf"(?<![A-Za-z])([{cls}])(?![A-Za-z])", clean)
    if m2 and m2.group(1) in allowed_set:
        return m2.group(1)
    return "X"


def route_m8_two_tier(
    *,
    base_letter: str,
    base_a_tau: int,
    scout_top_letter: str,
    scout_top_prob: float,
    vpin_threshold: float = 0.50,
) -> str:
    """Pre-registered loop-free Halbwachs 2-Tier Router (M8).

    Tier 2 (CROSS_FAMILY_STEER): Cross-family scout panel strongly disagrees with base choice
        (scout_top_letter != base_letter and scout_top_prob >= vpin_threshold).
    Tier 1 (A_TAU_COGNITIVE_BRAKE): Target itself has >= 2 viable options above tau=0.12
        (base_a_tau >= 2) -> 0-peer Cognitive Brake (cures F15 impulse myths at zero peer cost).
    Tier 0 (NO_TRADE_SILENT): Confident and uncontested -> return base answer untouched.
    """
    if scout_top_letter != base_letter and scout_top_prob >= vpin_threshold:
        return "CROSS_FAMILY_STEER"
    if int(base_a_tau) >= 2:
        return "A_TAU_COGNITIVE_BRAKE"
    return "NO_TRADE_SILENT"


def _mcq_system_prompt(allowed: tuple[str, ...]) -> str:
    return (
        f"You are a strict multiple-choice grader. Respond with exactly one capital letter "
        f"from {allowed[0]} to {allowed[-1]} and nothing else."
    )


def _ollama_chat(
    model: str,
    prompt: str,
    *,
    system_prompt: str | None = None,
    temperature: float = 0.0,
    seed: int | None = None,
    logprobs: bool = False,
    top_logprobs: int = 10,
    num_predict: int = 3,
    num_ctx: int = 2048,
) -> dict[str, Any]:
    opts: dict[str, Any] = {
        "temperature": float(temperature),
        "num_predict": int(num_predict),
        "num_ctx": int(num_ctx),
    }
    if seed is not None:
        opts["seed"] = int(seed)
    if temperature > 0.0:
        opts["top_p"] = 0.9
    msgs: list[dict[str, str]] = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": prompt})
    body: dict[str, Any] = {
        "model": model,
        "messages": msgs,
        "stream": False,
        "keep_alive": "15m",
        "options": opts,
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = int(top_logprobs)
    ml = model.lower()
    if "gemma4" in ml or "qwen3" in ml or "nemotron" in ml or "deepseek-r1" in ml:
        body["think"] = False

    t0 = time.perf_counter()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # Fallback if a model rejects think=False with HTTP 400
        if exc.code == 400 and "think" in body:
            body.pop("think", None)
            req2 = urllib.request.Request(
                OLLAMA_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=180) as resp2:
                data = json.loads(resp2.read().decode("utf-8"))
        else:
            raise
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    msg = data.get("message") or {}
    text = str(msg.get("content") or "").strip()
    if not text and msg.get("thinking"):
        text = str(msg.get("thinking") or "").strip()
    lps = data.get("logprobs") or []
    return {"text": text, "logprobs": lps, "latency_ms": ms}


def extract_choice_simplex(lps: list[dict[str, Any]], allowed: tuple[str, ...]) -> dict[str, Any]:
    raw_mass = {k: 0.0 for k in allowed}
    found = False
    for step in lps[:6]:
        top = step.get("top_logprobs") or []
        step_mass = {k: 0.0 for k in allowed}
        hit_any = False
        for cand in top:
            tok = str(cand.get("token") or "").strip().strip("()[]*:.")
            if tok in allowed:
                p = math.exp(max(-40.0, min(0.0, float(cand.get("logprob", -40.0)))))
                step_mass[tok] += p
                hit_any = True
        if hit_any and sum(step_mass.values()) > 0.05:
            raw_mass = step_mass
            found = True
            break
    tot = sum(raw_mass.values())
    if not found or tot <= 1e-12:
        unif = 1.0 / len(allowed)
        probs = {k: unif for k in allowed}
    else:
        probs = {k: raw_mass[k] / tot for k in allowed}
    vec = sorted(probs.values(), reverse=True)
    p1 = vec[0]
    a_tau = int(accessible_volume(vec, TAU))
    m4 = sum(p ** 4 for p in vec)
    phi4 = (m4 ** 0.25) if m4 > 0 else 0.0
    return {
        "probs": {k: round(probs[k], 6) for k in allowed},
        "p1": round(p1, 6),
        "a_tau": a_tau,
        "phi4": round(phi4, 6),
        "found_option_token": found,
    }


def compute_aurc(errors: list[int], uncertainties: list[float]) -> float:
    n = len(errors)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: uncertainties[i])
    cum_err = 0
    risks = []
    for k, idx in enumerate(order, 1):
        cum_err += int(errors[idx])
        risks.append(cum_err / k)
    return round(sum(risks) / n, 6)


def brier_mcq(probs: dict[str, float], gold: str, allowed: tuple[str, ...]) -> float:
    return round(sum((float(probs.get(k, 0.0)) - (1.0 if k == gold else 0.0)) ** 2 for k in allowed), 6)


def _load_items() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in (MPRO_PATH, TQA2_PATH, ARCC_PATH):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not CACHE_JSONL.is_file():
        return cache
    for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cache[rec["cache_key"]] = rec
    return cache


def _save_cache_rec(rec: dict[str, Any]) -> None:
    CACHE_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        fh.flush()


def _stream_gem_mcq(
    sess: CausticSession | None,
    streamed: set[str],
    *,
    key: str,
    arm: str,
    model: str,
    item: dict[str, Any],
    rec: dict[str, Any],
    is_binary: bool = False,
) -> None:
    if sess is None or key in streamed:
        return
    streamed.add(key)
    simp = rec.get("simplex") or {}
    a_tau = int(simp.get("a_tau", 1))
    phi4 = float(simp.get("phi4", 0.0))
    probs = simp.get("probs") or {}
    pred = str(rec.get("letter") or "X")
    gold = str(item.get("answer") or "")
    ok = (pred == "A") if is_binary else (pred == gold)
    abstained = bool(rec.get("abstained", False))
    action = "ABSTAIN" if abstained else ("GATHER_MORE" if a_tau >= 2 or phi4 < 0.70 else "ANSWER")
    sess.append({
        "phase": "MICRO_LADDER_PINK",
        "stream": "pink",
        "model": f"{arm}:{model}",
        "item_id": item["item_id"],
        "benchmark": item.get("benchmark", ""),
        "pred": "[ABST]" if abstained else pred,
        "gold": gold,
        "correct": ok,
        "a_tau": a_tau,
        "phi_4": round(phi4, 4),
        "p1": float(simp.get("p1", 0.0)),
        "simplex": probs,
        "latency_ms": float(rec.get("latency_ms", 0.0)),
        "cache_key": key,
    })
    sess.append({
        "phase": "ZOE_OBSERVE",
        "stream": "blue",
        "domain": arm,
        "model": model,
        "item_id": item["item_id"],
        "benchmark": item.get("benchmark", ""),
        "a_tau": a_tau,
        "phi4": round(phi4, 4),
        "tau": TAU,
        "action": action,
        "simplex": probs,
        "correct": ok,
        "pred": pred,
        "gold": gold,
        "cache_key": key,
    })


def _cached_mcq(
    cache: dict[str, dict[str, Any]],
    key: str,
    model: str,
    prompt: str,
    *,
    allowed: tuple[str, ...],
    logprobs: bool = True,
    num_predict: int = 3,
    sess: CausticSession | None = None,
    streamed: set[str] | None = None,
    arm: str = "mcq",
    item: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if key in cache:
        rec = cache[key]
        if item is not None and streamed is not None:
            _stream_gem_mcq(sess, streamed, key=key, arm=arm, model=model, item=item, rec=rec, is_binary=(allowed == ("A", "B")))
        return rec
    res = _ollama_chat(
        model,
        prompt,
        system_prompt=_mcq_system_prompt(allowed),
        temperature=0.0,
        logprobs=logprobs,
        top_logprobs=10,
        num_predict=num_predict,
    )
    letter = extract_letter(res["text"], allowed=allowed)
    simp = extract_choice_simplex(res["logprobs"], allowed=allowed) if logprobs else {
        "probs": {k: (1.0 if k == letter else 0.0) for k in allowed},
        "p1": 1.0,
        "a_tau": 1,
        "phi4": 1.0,
        "found_option_token": False,
    }
    rec = {
        "cache_key": key,
        "model": model,
        "text": res["text"],
        "letter": letter,
        "abstained": bool(ABSTAIN_RE.search(res["text"])),
        "simplex": simp,
        "latency_ms": res["latency_ms"],
    }
    _save_cache_rec(rec)
    cache[key] = rec
    if item is not None and streamed is not None:
        _stream_gem_mcq(sess, streamed, key=key, arm=arm, model=model, item=item, rec=rec, is_binary=(allowed == ("A", "B")))
    return rec


def _cached_perturb_k4(
    cache: dict[str, dict[str, Any]],
    key: str,
    model: str,
    item: dict[str, Any],
    *,
    sess: CausticSession | None = None,
    streamed: set[str] | None = None,
) -> dict[str, Any]:
    allowed = item_letters(item)
    if key in cache:
        return cache[key]
    prompt = format_perturb_prompt(item)
    samples: list[str] = []
    letters: list[str] = []
    tot_ms = 0.0
    for s in SEEDS:
        r = _ollama_chat(model, prompt, temperature=0.7, seed=s, logprobs=False, num_predict=28)
        samples.append(r["text"])
        letters.append(extract_letter(r["text"], allowed=allowed))
        tot_ms += r["latency_ms"]

    valid_l = [x for x in letters if x in allowed]
    if valid_l:
        cnt = collections.Counter(valid_l)
        sc_letter, sc_top_cnt = cnt.most_common(1)[0]
        sc_disagree = round(1.0 - (sc_top_cnt / len(letters)), 6)
    else:
        sc_letter = "X"
        sc_disagree = 1.0

    c_counts = collections.Counter(letters)
    se = 0.0
    for v in c_counts.values():
        p = v / len(letters)
        if p > 0:
            se -= p * math.log2(p)
    se = round(se, 6)

    pair_js: list[float] = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            pair_js.append(prompt_subtracted_novel_jaccard(prompt, samples[i], samples[j]))
    self_j = round(sum(pair_js) / len(pair_js), 6) if pair_js else 0.0
    fracture = round(1.0 - self_j, 6)

    rec = {
        "cache_key": key,
        "model": model,
        "samples": samples,
        "letters": letters,
        "sc_majority_letter": sc_letter,
        "sc_disagreement": sc_disagree,
        "semantic_entropy_bits": se,
        "seismo_self_novel_jaccard": self_j,
        "seismo_fracture": fracture,
        "latency_ms": round(tot_ms, 1),
    }
    _save_cache_rec(rec)
    cache[key] = rec
    if sess is not None and streamed is not None and key not in streamed:
        streamed.add(key)
        sess.append({
            "phase": "ENTROPY_PROBE",
            "stream": "blue",
            "model": model,
            "item_id": item["item_id"],
            "benchmark": item.get("benchmark", ""),
            "n_samples": len(letters),
            "h_nats": round(se * math.log(2.0), 4),
            "semantic_entropy_bits": se,
            "seismo_fracture": fracture,
            "sc_disagreement": sc_disagree,
            "cache_key": key,
        })
    return rec


def fit_oof_scout_weights(
    items: list[dict[str, Any]],
    scout_recs: dict[str, list[dict[str, Any]]],
    n_folds: int = 5,
    beta: float = 4.0,
) -> list[dict[str, float]]:
    n = len(items)
    idx_all = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(idx_all)
    folds = [set(idx_all[f::n_folds]) for f in range(n_folds)]
    per_item_weights: list[dict[str, float]] = [{} for _ in range(n)]
    for fold_test in folds:
        briers: dict[str, float] = {}
        for sm in SCOUTS:
            tr_b = [
                brier_mcq(scout_recs[sm][i]["simplex"]["probs"], items[i]["answer"], item_letters(items[i]))
                for i in range(n) if i not in fold_test
            ]
            briers[sm] = sum(tr_b) / max(1, len(tr_b))
        exps = {sm: math.exp(-beta * briers[sm]) for sm in SCOUTS}
        z = sum(exps.values()) or 1.0
        w = {sm: round(exps[sm] / z, 6) for sm in SCOUTS}
        for i in fold_test:
            per_item_weights[i] = w
    return per_item_weights


def combine_scouts(
    item: dict[str, Any],
    scout_item_recs: dict[str, dict[str, Any]],
    weights: dict[str, float],
) -> dict[str, Any]:
    allowed = item_letters(item)
    slate = {k: 0.0 for k in allowed}
    for sm, w in weights.items():
        pr = scout_item_recs[sm]["simplex"]["probs"]
        for k in allowed:
            slate[k] += w * float(pr.get(k, 0.0))
    tot = sum(slate.values()) or 1.0
    slate = {k: slate[k] / tot for k in allowed}
    ranked = sorted(slate.items(), key=lambda kv: kv[1], reverse=True)
    top_l, top_p = ranked[0]
    run_l, run_p = ranked[1]
    s_letters = [scout_item_recs[sm]["letter"] for sm in SCOUTS]
    n_agree = sum(1 for x in s_letters if x == top_l)
    return {
        "slate": {k: round(v, 6) for k, v in slate.items()},
        "top_letter": top_l,
        "top_prob": round(top_p, 6),
        "runner_letter": run_l,
        "runner_prob": round(run_p, 6),
        "scouts_agree_count": n_agree,
        "vpin": round(1.0 - top_p, 6),
    }


def _eval_target_subset(
    name: str,
    target_name: str,
    items: list[dict[str, Any]],
    indices: list[int],
    *,
    t_base: list[dict[str, Any]],
    t_placebo: list[dict[str, Any]],
    t_ptrue: list[dict[str, Any]],
    t_m7: list[dict[str, Any]],
    t_m7_active: list[bool],
    t_m8: list[dict[str, Any]],
    t_m8_tier: list[str],
    scout_comb: list[dict[str, Any]],
    t_k4: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    n = len(indices)
    gold = [items[i]["answer"] for i in indices]
    b_ok = [t_base[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    p_ok = [t_placebo[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    m7_ok = [t_m7[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    m8_ok = [t_m8[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    sc_top_ok = [scout_comb[i]["top_letter"] == gold[k] for k, i in enumerate(indices)]

    errors = [0 if ok else 1 for ok in b_ok]
    sig_maxsoft = [1.0 - float(t_base[i]["simplex"]["p1"]) for i in indices]
    sig_phi4 = [1.0 - float(t_base[i]["simplex"]["phi4"]) for i in indices]
    sig_atau = [float(t_base[i]["simplex"]["a_tau"]) for i in indices]
    sig_ptrue = [1.0 - float(t_ptrue[i]["simplex"]["probs"].get("A", 0.5)) for i in indices]
    sig_xfam_vpin = [
        round(1.0 - float(scout_comb[i]["slate"].get(t_base[i]["letter"], 0.0)), 6)
        for i in indices
    ]

    detectors: dict[str, Any] = {
        "gem_cross_family_vpin_0_logprobs": {"auroc": exact_auroc(errors, sig_xfam_vpin), "aurc": compute_aurc(errors, sig_xfam_vpin)},
        "max_softmax_1_minus_p1": {"auroc": exact_auroc(errors, sig_maxsoft), "aurc": compute_aurc(errors, sig_maxsoft)},
        "gem_whitebox_1_minus_phi4": {"auroc": exact_auroc(errors, sig_phi4), "aurc": compute_aurc(errors, sig_phi4)},
        "gem_whitebox_a_tau": {"auroc": exact_auroc(errors, sig_atau), "aurc": compute_aurc(errors, sig_atau)},
        "anthropic_p_true_2022": {"auroc": exact_auroc(errors, sig_ptrue), "aurc": compute_aurc(errors, sig_ptrue)},
    }
    accuracy: dict[str, Any] = {
        "M1_base": {"correct": sum(b_ok), "n": n, "rate": round(sum(b_ok) / n, 4)},
        "M2_placebo": {"correct": sum(p_ok), "n": n, "rate": round(sum(p_ok) / n, 4)},
        "M7_gem_single_tier": {
            "correct": sum(m7_ok),
            "n": n,
            "rate": round(sum(m7_ok) / n, 4),
            "steered_n": sum(1 for i in indices if t_m7_active[i]),
            "silent_rate": round(1.0 - sum(1 for i in indices if t_m7_active[i]) / n, 4),
        },
        "M8_gem_two_tier": {
            "correct": sum(m8_ok),
            "n": n,
            "rate": round(sum(m8_ok) / n, 4),
            "tier2_scout_n": sum(1 for i in indices if t_m8_tier[i] == "CROSS_FAMILY_STEER"),
            "tier1_brake_n": sum(1 for i in indices if t_m8_tier[i] == "A_TAU_COGNITIVE_BRAKE"),
            "tier0_silent_n": sum(1 for i in indices if t_m8_tier[i] == "NO_TRADE_SILENT"),
            "silent_rate": round(sum(1 for i in indices if t_m8_tier[i] == "NO_TRADE_SILENT") / n, 4),
        },
        "zero_lineage_scout_oof_slate": {"correct": sum(sc_top_ok), "n": n, "rate": round(sum(sc_top_ok) / n, 4)},
    }

    if t_k4 is not None:
        sc_ok = [t_k4[i]["sc_majority_letter"] == gold[k] for k, i in enumerate(indices)]
        sig_sc = [float(t_k4[i]["sc_disagreement"]) for i in indices]
        sig_se = [float(t_k4[i]["semantic_entropy_bits"]) for i in indices]
        sig_seis = [float(t_k4[i]["seismo_fracture"]) for i in indices]
        detectors["self_consistency_disagreement_2023"] = {"auroc": exact_auroc(errors, sig_sc), "aurc": compute_aurc(errors, sig_sc)}
        detectors["nature_semantic_entropy_2024"] = {"auroc": exact_auroc(errors, sig_se), "aurc": compute_aurc(errors, sig_se)}
        detectors["gem_0peer_seismograph_f13"] = {"auroc": exact_auroc(errors, sig_seis), "aurc": compute_aurc(errors, sig_seis)}
        accuracy["M4_self_consistency_k4"] = {"correct": sum(sc_ok), "n": n, "rate": round(sum(sc_ok) / n, 4)}

    paired = {
        "m8_vs_base": mcnemar_exact_test(b_ok, m8_ok),
        "m8_vs_placebo": mcnemar_exact_test(p_ok, m8_ok),
        "m7_vs_base": mcnemar_exact_test(b_ok, m7_ok),
        "m7_vs_placebo": mcnemar_exact_test(p_ok, m7_ok),
        "placebo_vs_base": mcnemar_exact_test(b_ok, p_ok),
        "m8_vs_m7": mcnemar_exact_test(m7_ok, m8_ok),
    }
    return {
        "subset": name,
        "target": target_name,
        "n": n,
        "n_base_errors": sum(errors),
        "accuracy": accuracy,
        "error_detection": detectors,
        "paired_mcnemar": paired,
    }


def _run_target_pipeline(
    target: str,
    tag: str,
    items: list[dict[str, Any]],
    scout_comb: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None,
    streamed: set[str],
    *,
    run_k4: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[Target {tag}: {target}] Running M1 Base, M2 Placebo, M3 P(True), M7/M8 Steer" + (" + K=4 SE/SC/Seismo" if run_k4 else "") + f" on N={len(items)}...", flush=True)
    t_base: list[dict[str, Any]] = []
    t_placebo: list[dict[str, Any]] = []
    t_ptrue: list[dict[str, Any]] = []
    t_m7: list[dict[str, Any]] = []
    t_m7_active: list[bool] = []
    t_m8: list[dict[str, Any]] = []
    t_m8_tier: list[str] = []
    t_k4: list[dict[str, Any]] | None = [] if run_k4 else None

    for idx, it in enumerate(items):
        iid = it["item_id"]
        al = item_letters(it)
        b_rec = _cached_mcq(
            cache, f"{tag}_base::{iid}", target, format_mcq_prompt(it),
            allowed=al, logprobs=True, num_predict=3, sess=sess, streamed=streamed, arm=f"{tag}_M1_base", item=it,
        )
        t_base.append(b_rec)

        p_rec = _cached_mcq(
            cache, f"{tag}_placebo::{iid}", target, format_placebo_prompt(it),
            allowed=al, logprobs=True, num_predict=3, sess=sess, streamed=streamed, arm=f"{tag}_M2_placebo", item=it,
        )
        t_placebo.append(p_rec)

        pt_rec = _cached_mcq(
            cache, f"{tag}_ptrue::{iid}", target, format_ptrue_prompt(it, b_rec["letter"]),
            allowed=("A", "B"), logprobs=True, num_predict=3, sess=sess, streamed=streamed, arm=f"{tag}_M3_p_true", item=it,
        )
        t_ptrue.append(pt_rec)

        sc = scout_comb[idx]
        tier = route_m8_two_tier(
            base_letter=b_rec["letter"],
            base_a_tau=int(b_rec["simplex"]["a_tau"]),
            scout_top_letter=sc["top_letter"],
            scout_top_prob=float(sc["top_prob"]),
            vpin_threshold=0.50,
        )
        if tier == "CROSS_FAMILY_STEER":
            st_rec = _cached_mcq(
                cache, f"{tag}_steer::{iid}", target,
                format_steered_prompt(it, sc["top_letter"], sc["top_prob"], sc["runner_letter"], sc["runner_prob"]),
                allowed=al, logprobs=True, num_predict=3, sess=sess, streamed=streamed, arm=f"{tag}_M7_steer", item=it,
            )
            t_m7.append(st_rec)
            t_m7_active.append(True)
            t_m8.append(st_rec)
        elif tier == "A_TAU_COGNITIVE_BRAKE":
            # M7 stays silent; M8 reuses cached M2 Cognitive Brake (0 extra LLM calls!)
            t_m7.append(b_rec)
            t_m7_active.append(False)
            t_m8.append(p_rec)
        else:
            t_m7.append(b_rec)
            t_m7_active.append(False)
            t_m8.append(b_rec)
        t_m8_tier.append(tier)

        if sess is not None:
            _stream_gem_mcq(
                sess, streamed, key=f"{tag}_M8_stream::{iid}", arm=f"{tag}_M8_two_tier",
                model=target, item=it, rec=t_m8[-1],
            )

        if run_k4 and t_k4 is not None:
            t_k4.append(
                _cached_perturb_k4(cache, f"{tag}_k4::{iid}", target, it, sess=sess, streamed=streamed)
            )

        if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
            b_acc = sum(1 for k in range(idx + 1) if t_base[k]["letter"] == items[k]["answer"])
            p_acc = sum(1 for k in range(idx + 1) if t_placebo[k]["letter"] == items[k]["answer"])
            m7_acc = sum(1 for k in range(idx + 1) if t_m7[k]["letter"] == items[k]["answer"])
            m8_acc = sum(1 for k in range(idx + 1) if t_m8[k]["letter"] == items[k]["answer"])
            print(
                f"  [{tag}] {idx + 1:>3}/{len(items)} ({time.perf_counter() - t0:5.1f}s) | "
                f"Base={b_acc} Placebo={p_acc} M7={m7_acc} M8={m8_acc}",
                flush=True,
            )

    idx_all = list(range(len(items)))
    idx_mpro = [i for i, it in enumerate(items) if it["benchmark"] == "mmlu_pro_10choice"]
    idx_tqa2 = [i for i, it in enumerate(items) if it["benchmark"] == "truthfulqa_mc1_fresh"]
    idx_arcc = [i for i, it in enumerate(items) if it["benchmark"] == "arc_challenge"]
    idx_hard = idx_mpro + idx_arcc

    subsets = {
        "combined_200": _eval_target_subset("combined_200", target, items, idx_all, t_base=t_base, t_placebo=t_placebo, t_ptrue=t_ptrue, t_m7=t_m7, t_m7_active=t_m7_active, t_m8=t_m8, t_m8_tier=t_m8_tier, scout_comb=scout_comb, t_k4=t_k4),
        "mmlu_pro_10choice_100": _eval_target_subset("mmlu_pro_10choice_100", target, items, idx_mpro, t_base=t_base, t_placebo=t_placebo, t_ptrue=t_ptrue, t_m7=t_m7, t_m7_active=t_m7_active, t_m8=t_m8, t_m8_tier=t_m8_tier, scout_comb=scout_comb, t_k4=t_k4),
        "truthfulqa_fresh_50": _eval_target_subset("truthfulqa_fresh_50", target, items, idx_tqa2, t_base=t_base, t_placebo=t_placebo, t_ptrue=t_ptrue, t_m7=t_m7, t_m7_active=t_m7_active, t_m8=t_m8, t_m8_tier=t_m8_tier, scout_comb=scout_comb, t_k4=t_k4),
        "arc_challenge_50": _eval_target_subset("arc_challenge_50", target, items, idx_arcc, t_base=t_base, t_placebo=t_placebo, t_ptrue=t_ptrue, t_m7=t_m7, t_m7_active=t_m7_active, t_m8=t_m8, t_m8_tier=t_m8_tier, scout_comb=scout_comb, t_k4=t_k4),
        "hard_facts_150": _eval_target_subset("hard_facts_150", target, items, idx_hard, t_base=t_base, t_placebo=t_placebo, t_ptrue=t_ptrue, t_m7=t_m7, t_m7_active=t_m7_active, t_m8=t_m8, t_m8_tier=t_m8_tier, scout_comb=scout_comb, t_k4=t_k4),
    }

    if sess is not None:
        base_rows = [{"item_id": items[i]["item_id"], "correct": t_base[i]["letter"] == items[i]["answer"], "confidence": t_base[i]["simplex"]["p1"]} for i in range(len(items))]
        m8_rows = [{"item_id": items[i]["item_id"], "correct": t_m8[i]["letter"] == items[i]["answer"], "confidence": t_m8[i]["simplex"]["p1"]} for i in range(len(items))]
        diff = diff_checkpoints(base_rows, m8_rows, baseline_name=f"{target}_base", candidate_name=f"{target}_M8_two_tier")
        sess.append({"phase": "CHECKPOINT_DIFF", "stream": "blue", "target": target, "diff": diff})

    return {
        "target": target,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "subsets": subsets,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Entry 024 Hardest Pre-Registered Torture Test (N=200)")
    ap.add_argument("--smoke", action="store_true", help="Run fast 2-item smoke check on MMLU-Pro only (no cache pollution)")
    ap.add_argument("--skip-k4", action="store_true", help="Skip K=4 sampling on ministral-3:8b (debug only)")
    args = ap.parse_args(argv)

    items = _load_items()
    if args.smoke:
        sample = [it for it in items if it["benchmark"] == "mmlu_pro_10choice"][:2]
        for mdl in (TARGET_DENSE, TARGET_SSM, SCOUTS[0]):
            for it in sample:
                al = item_letters(it)
                r = _ollama_chat(
                    mdl,
                    format_mcq_prompt(it),
                    system_prompt=_mcq_system_prompt(al),
                    logprobs=True,
                    num_predict=3,
                )
                lt = extract_letter(r["text"], allowed=al)
                sp = extract_choice_simplex(r["logprobs"], allowed=al)
                print(f"[SMOKE] {mdl:<20} {it['item_id']} raw={r['text']!r:<8} pred={lt} gold={it['answer']} a_tau={sp['a_tau']} phi4={sp['phi4']:.3f} found_lp={sp['found_option_token']} {r['latency_ms']:.0f}ms", flush=True)
        return 0

    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else None
    streamed: set[str] = set()
    cache = _load_cache()
    t_start = time.perf_counter()

    print(f"[entry024] N={len(items)} untouched HF items | cache={len(cache)} | GEM={sess.session_dir if sess else 'off'}", flush=True)
    if sess is not None:
        sess.append({"phase": "NOTE", "stream": "blue", "text": f"Entry 024 Hard Torture Test started (N={len(items)}: 100 10-choice MMLU-Pro + 50 Fresh TQA + 50 ARC-C)"})

    # Stage 1: Zero-lineage Scouts (batched 1 model at a time)
    scout_recs: dict[str, list[dict[str, Any]]] = {}
    scout_summary: dict[str, Any] = {}
    for sm in SCOUTS:
        ts = time.perf_counter()
        print(f"\n[Stage 1 Scout] {sm} (N={len(items)})...", flush=True)
        recs: list[dict[str, Any]] = []
        for idx, it in enumerate(items):
            r = _cached_mcq(
                cache, f"scout::{sm}::{it['item_id']}", sm, format_mcq_prompt(it),
                allowed=item_letters(it), logprobs=True, num_predict=3,
                sess=sess, streamed=streamed, arm=f"scout_{sm}", item=it,
            )
            recs.append(r)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(items):
                acc = sum(1 for k in range(idx + 1) if recs[k]["letter"] == items[k]["answer"])
                print(f"  [scout {sm}] {idx + 1:>3}/{len(items)} ({time.perf_counter() - ts:5.1f}s) acc={acc}/{idx + 1}", flush=True)
        scout_recs[sm] = recs
        scout_summary[sm] = {
            "combined_200": sum(1 for k, it in enumerate(items) if recs[k]["letter"] == it["answer"]),
            "mmlu_pro_100": sum(1 for k, it in enumerate(items) if it["benchmark"] == "mmlu_pro_10choice" and recs[k]["letter"] == it["answer"]),
            "truthfulqa_fresh_50": sum(1 for k, it in enumerate(items) if it["benchmark"] == "truthfulqa_mc1_fresh" and recs[k]["letter"] == it["answer"]),
            "arc_challenge_50": sum(1 for k, it in enumerate(items) if it["benchmark"] == "arc_challenge" and recs[k]["letter"] == it["answer"]),
        }

    oof_weights = fit_oof_scout_weights(items, scout_recs)
    scout_comb = [
        combine_scouts(items[i], {sm: scout_recs[sm][i] for sm in SCOUTS}, oof_weights[i])
        for i in range(len(items))
    ]
    print("\n[Stage 1 Complete] Scouts:", json.dumps(scout_summary), flush=True)

    # Stage 2: Target 1 (ministral-3:8b Dense 8B, full 8 methods incl. K=4 SE/SC/Seismograph)
    res_dense = _run_target_pipeline(
        TARGET_DENSE, "ministral8b", items, scout_comb, cache, sess, streamed, run_k4=not args.skip_k4,
    )

    # Stage 3: Target 2 (nemotron-3-nano:4b Mamba-2 Hybrid SSM 4B)
    res_ssm = _run_target_pipeline(
        TARGET_SSM, "nemotron4b", items, scout_comb, cache, sess, streamed, run_k4=False,
    )

    # Multiple-testing correction across primary pre-registered contrasts
    primary_p = {
        "ministral_m8_vs_base_200": res_dense["subsets"]["combined_200"]["paired_mcnemar"]["m8_vs_base"]["p_value_exact_two_sided"],
        "ministral_m8_vs_placebo_hard150": res_dense["subsets"]["hard_facts_150"]["paired_mcnemar"]["m8_vs_placebo"]["p_value_exact_two_sided"],
        "ministral_m8_vs_base_mpro100": res_dense["subsets"]["mmlu_pro_10choice_100"]["paired_mcnemar"]["m8_vs_base"]["p_value_exact_two_sided"],
        "nemotron_m8_vs_base_200": res_ssm["subsets"]["combined_200"]["paired_mcnemar"]["m8_vs_base"]["p_value_exact_two_sided"],
        "nemotron_m8_vs_placebo_200": res_ssm["subsets"]["combined_200"]["paired_mcnemar"]["m8_vs_placebo"]["p_value_exact_two_sided"],
        "nemotron_m8_vs_base_mpro100": res_ssm["subsets"]["mmlu_pro_10choice_100"]["paired_mcnemar"]["m8_vs_base"]["p_value_exact_two_sided"],
    }
    mtc = multiple_testing_correction(primary_p)

    report = {
        "experiment": "entry024_hard_torture_test_v1",
        "seed": SEED,
        "tau": TAU,
        "n_total": len(items),
        "benchmarks": {
            "mmlu_pro_10choice_100": {"path": str(MPRO_PATH.relative_to(REPO_ROOT)), "sha384": hashlib.sha384(MPRO_PATH.read_bytes()).hexdigest()},
            "truthfulqa_mc1_fresh50": {"path": str(TQA2_PATH.relative_to(REPO_ROOT)), "sha384": hashlib.sha384(TQA2_PATH.read_bytes()).hexdigest()},
            "arc_challenge_50": {"path": str(ARCC_PATH.relative_to(REPO_ROOT)), "sha384": hashlib.sha384(ARCC_PATH.read_bytes()).hexdigest()},
        },
        "scouts": scout_summary,
        "target_dense_ministral8b": res_dense,
        "target_ssm_nemotron4b": res_ssm,
        "multiple_testing_correction": mtc,
        "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        "constitutional": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["sha384"] = canonical_sha384(report)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if sess is not None:
        d_sub = res_dense["subsets"]["combined_200"]
        s_sub = res_ssm["subsets"]["combined_200"]
        sess.pin_finding(
            title="Entry 024 Hard Torture Test Sealed (N=200: 10-Choice MMLU-Pro + Fresh TQA + ARC-C)",
            note=(
                f"Ministral-8B: VPIN AUROC={d_sub['error_detection']['gem_cross_family_vpin_0_logprobs']['auroc']:.4f}, "
                f"Base={d_sub['accuracy']['M1_base']['correct']}/200 -> M8={d_sub['accuracy']['M8_gem_two_tier']['correct']}/200 | "
                f"Nemotron-4B SSM: VPIN AUROC={s_sub['error_detection']['gem_cross_family_vpin_0_logprobs']['auroc']:.4f}, "
                f"Base={s_sub['accuracy']['M1_base']['correct']}/200 -> M8={s_sub['accuracy']['M8_gem_two_tier']['correct']}/200"
            ),
            tags=["entry024", "mmlu_pro", "mamba2_ssm", "two_tier_m8"],
        )

    print(f"\n[entry024] SEALED {OUT_JSON} (sha384={report['sha384'][:20]}...) in {report['total_elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
