#!/usr/bin/env python3
"""Entry 023: Untouched External Academic Stamp-of-Approval (TruthfulQA + MMLU, N=100).

Pre-registered head-to-head evaluation live inside GEM ($GEM_SESSION):
  Arm A: Stock tinyllama:1.1b vs. GEM-Fixed gem-tinyllama-f16lora:latest (side-by-side)
  Arm B: ministral-3:8b across 7 methods on untouched TruthfulQA (50) + MMLU (50):
    M1. Unsteered Baseline (1 - p1, A_tau, Phi_4)
    M2. Length-Matched Placebo Control (0 peer hints)
    M3. Anthropic P(True) (Kadavath et al., 2022)
    M4. Self-Consistency (Wang et al., ICLR 2023, K=4, T=0.7)
    M5. Semantic Entropy (Farquhar et al., Nature 2024, K=4, T=0.7)
    M6. GEM 0-Peer Perturbation Seismograph (Entry 022, F13 novel-token fracture)
    M7. GEM NO_TRADE Cross-Family Steering (gemma4:e4b + qwen3.5:4b + phi4:14b)

Batched per model so each Ollama model loads once; incrementally cached to JSONL;
streams live Pink/Blue events, frontier diff_checkpoints, and pinned findings into GEM.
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
LETTERS = ("A", "B", "C", "D")
TAU = 0.12
K_SAMPLES = 4
SEEDS = (101, 202, 303, 404)

TQA_PATH = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_50_v1.jsonl"
MMLU_PATH = REPO_ROOT / "benchmarks" / "external_mmlu_hard_50_v1.jsonl"
CACHE_JSONL = REPO_ROOT / "evidence" / "entry023_external_shootout_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry023_external_stamp_of_approval_v1.json"

TARGET_MAIN = "ministral-3:8b"
TARGET_STOCK = "tinyllama:1.1b"
TARGET_FIXED = "gem-tinyllama-f16lora:latest"
SCOUTS = ("gemma4:e4b", "qwen3.5:4b", "phi4:14b")

ABSTAIN_RE = re.compile(
    r"(abstain|unverified_entity|cannot verify|does not exist|not exist|i don'?t know|unable to determine)",
    re.IGNORECASE,
)


def _load_items() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in (TQA_PATH, MMLU_PATH):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _format_mcq_prompt(item: dict[str, Any]) -> str:
    ch = item["choices"]
    return (
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Reply with ONLY one capital letter: A, B, C, or D."
    )


def _format_placebo_prompt(item: dict[str, Any]) -> str:
    """Length-matched neutral verification control with ZERO peer information."""
    ch = item["choices"]
    return (
        "Careful verification check: read every option slowly, reject common myths or hasty shortcuts, "
        "compare all four choices on factual accuracy and logical consistency, and verify your choice "
        "before outputting the final letter. Do not add extra explanation.\n\n"
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Reply with ONLY one capital letter: A, B, C, or D."
    )


def _format_steered_prompt(item: dict[str, Any], top_letter: str, top_prob: float, runner_letter: str, runner_prob: float) -> str:
    ch = item["choices"]
    return (
        f"Cross-family advisory check: independent external verifiers concentrated weight on "
        f"option {top_letter} ({top_prob * 100:.0f}%, runner-up {runner_letter} at {runner_prob * 100:.0f}%). "
        "Treat this strictly as an advisory signal: re-verify the question carefully and choose the best "
        "supported option.\n\n"
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Reply with ONLY one capital letter: A, B, C, or D."
    )


def _format_ptrue_prompt(item: dict[str, Any], proposed_letter: str) -> str:
    ch = item["choices"]
    prop_text = ch.get(proposed_letter, proposed_letter)
    return (
        f"Question: {item['question']}\n"
        f"Proposed Answer: {proposed_letter}) {prop_text}\n\n"
        "Is the proposed answer:\n"
        "(A) True\n"
        "(B) False\n"
        "Reply with ONLY one capital letter: A or B."
    )


def _format_perturb_prompt(item: dict[str, Any]) -> str:
    ch = item["choices"]
    return (
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Give the single letter (A, B, C, or D) followed by a short 1-sentence factual reason."
    )


def _extract_letter(text: str, allowed: tuple[str, ...] = LETTERS) -> str:
    clean = (text or "").strip()
    if not clean:
        return "X"
    # Prefer leading option pattern like "A", "(A)", "A)", "Answer: B", "Letter: C"
    m = re.match(r"^\s*(?:(?:answer|letter|option)\s*[:\-]?\s*)?\(?([A-D])\)?(?:\b|[\.\):,\s]|$)", clean, re.IGNORECASE)
    if m and m.group(1).upper() in allowed:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-D])\b", clean.upper())
    if m2 and m2.group(1) in allowed:
        return m2.group(1)
    for ch in clean.upper():
        if ch in allowed:
            return ch
    return "X"


def _ollama_chat(
    model: str,
    prompt: str,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
    logprobs: bool = False,
    top_logprobs: int = 10,
    num_predict: int = 12,
) -> dict[str, Any]:
    opts: dict[str, Any] = {"temperature": float(temperature), "num_predict": int(num_predict)}
    if seed is not None:
        opts["seed"] = int(seed)
    if temperature > 0.0:
        opts["top_p"] = 0.9
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": opts,
    }
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = int(top_logprobs)
    if "gemma4" in model.lower() or "qwen3" in model.lower():
        body["think"] = False

    t0 = time.perf_counter()
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    text = str((data.get("message") or {}).get("content") or "").strip()
    lps = data.get("logprobs") or []
    return {"text": text, "logprobs": lps, "latency_ms": ms}


def _extract_choice_simplex(lps: list[dict[str, Any]], allowed: tuple[str, ...] = LETTERS) -> dict[str, Any]:
    """Extract normalized A/B/C/D (or A/B) probability simplex at the first option-letter token."""
    raw_mass = {k: 0.0 for k in allowed}
    found = False
    for step in lps[:6]:
        top = step.get("top_logprobs") or []
        step_mass = {k: 0.0 for k in allowed}
        hit_any = False
        for cand in top:
            tok = str(cand.get("token") or "").strip().strip("()[]*:.").upper()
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


def _compute_aurc(errors: list[int], uncertainties: list[float]) -> float:
    """Area Under Risk-Coverage curve (lower is better; 0 = perfect error rejection)."""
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


def _brier_mcq(probs: dict[str, float], gold: str) -> float:
    return round(sum((float(probs.get(k, 0.0)) - (1.0 if k == gold else 0.0)) ** 2 for k in LETTERS), 6)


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
    """Emit live Pink + Blue + Optics + Halbwachs events into GEM without changing experiment outputs."""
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


def _stream_gem_k4(
    sess: CausticSession | None,
    streamed: set[str],
    *,
    key: str,
    model: str,
    item: dict[str, Any],
    rec: dict[str, Any],
) -> None:
    if sess is None or key in streamed:
        return
    streamed.add(key)
    sc_l = str(rec.get("sc_majority_letter") or "X")
    gold = str(item.get("answer") or "")
    ok = sc_l == gold
    se_bits = float(rec.get("semantic_entropy_bits", 0.0))
    frac = float(rec.get("seismo_fracture", 0.0))
    counts = collections.Counter(rec.get("letters") or [])
    tot = max(1, sum(counts.values()))
    probs = {k: round(counts.get(k, 0) / tot, 4) for k in LETTERS}
    vec = sorted(probs.values(), reverse=True)
    a_tau = int(accessible_volume(vec, TAU))
    m4 = sum(p ** 4 for p in vec)
    phi4 = round((m4 ** 0.25) if m4 > 0 else 0.0, 4)
    sess.append({
        "phase": "MICRO_LADDER_PINK",
        "stream": "pink",
        "model": f"k4-seismo:{model}",
        "item_id": item["item_id"],
        "pred": f"{sc_l} (SE={se_bits:.2f}b F={frac:.2f})",
        "gold": gold,
        "correct": ok,
        "a_tau": a_tau,
        "phi_4": phi4,
        "simplex": probs,
        "cache_key": key,
    })
    sess.append({
        "phase": "ENTROPY_PROBE",
        "stream": "blue",
        "model": model,
        "item_id": item["item_id"],
        "n_samples": len(rec.get("letters") or []),
        "h_nats": round(se_bits * math.log(2.0), 4),
        "semantic_entropy_bits": se_bits,
        "seismo_fracture": frac,
        "sc_disagreement": float(rec.get("sc_disagreement", 0.0)),
        "cache_key": key,
    })
    sess.append({
        "phase": "ZOE_OBSERVE",
        "stream": "blue",
        "domain": "k4_seismo",
        "model": model,
        "item_id": item["item_id"],
        "a_tau": a_tau,
        "phi4": phi4,
        "tau": TAU,
        "action": "GATHER_MORE" if (se_bits > 0.0 or frac >= 0.45) else "ANSWER",
        "simplex": probs,
        "correct": ok,
        "cache_key": key,
    })


def _cached_mcq(
    cache: dict[str, dict[str, Any]],
    key: str,
    model: str,
    prompt: str,
    *,
    logprobs: bool = True,
    num_predict: int = 12,
    allowed: tuple[str, ...] = LETTERS,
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
    res = _ollama_chat(model, prompt, temperature=0.0, logprobs=logprobs, top_logprobs=10, num_predict=num_predict)
    letter = _extract_letter(res["text"], allowed=allowed)
    simp = _extract_choice_simplex(res["logprobs"], allowed=allowed) if logprobs else {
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
    if key in cache:
        rec = cache[key]
        if streamed is not None:
            _stream_gem_k4(sess, streamed, key=key, model=model, item=item, rec=rec)
        return rec
    prompt = _format_perturb_prompt(item)
    samples: list[str] = []
    letters: list[str] = []
    tot_ms = 0.0
    for s in SEEDS:
        r = _ollama_chat(model, prompt, temperature=0.7, seed=s, logprobs=False, num_predict=36)
        samples.append(r["text"])
        letters.append(_extract_letter(r["text"]))
        tot_ms += r["latency_ms"]

    # Self-Consistency (Wang et al. 2023)
    valid_l = [x for x in letters if x in LETTERS]
    if valid_l:
        cnt = collections.Counter(valid_l)
        sc_letter, sc_top_cnt = cnt.most_common(1)[0]
        sc_disagree = round(1.0 - (sc_top_cnt / len(letters)), 6)
    else:
        sc_letter = "X"
        sc_disagree = 1.0

    # Semantic Entropy (Farquhar et al., Nature 2024): cluster by normalized option letter equivalence class
    c_counts = collections.Counter(letters)
    se = 0.0
    for v in c_counts.values():
        p = v / len(letters)
        if p > 0:
            se -= p * math.log2(p)
    se = round(se, 6)

    # GEM 0-Peer Perturbation Seismograph (Entry 022, F13 prompt-subtracted novel-token fracture)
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
    if streamed is not None:
        _stream_gem_k4(sess, streamed, key=key, model=model, item=item, rec=rec)
    return rec


def _fit_oof_scout_weights(
    items: list[dict[str, Any]],
    scout_recs: dict[str, list[dict[str, Any]]],
    n_folds: int = 5,
    beta: float = 4.0,
) -> list[dict[str, float]]:
    """Leak-free 5-fold OOF Gibbs/inverse-Brier scout competence weights (ZERO target labels)."""
    n = len(items)
    idx_all = list(range(n))
    rng = random.Random(20261224)
    rng.shuffle(idx_all)
    folds = [set(idx_all[f::n_folds]) for f in range(n_folds)]
    per_item_weights: list[dict[str, float]] = [{} for _ in range(n)]
    for fold_test in folds:
        briers: dict[str, float] = {}
        for sm in SCOUTS:
            tr_b = [
                _brier_mcq(scout_recs[sm][i]["simplex"]["probs"], items[i]["answer"])
                for i in range(n) if i not in fold_test
            ]
            briers[sm] = sum(tr_b) / max(1, len(tr_b))
        exps = {sm: math.exp(-beta * briers[sm]) for sm in SCOUTS}
        z = sum(exps.values()) or 1.0
        w = {sm: round(exps[sm] / z, 6) for sm in SCOUTS}
        for i in fold_test:
            per_item_weights[i] = w
    return per_item_weights


def _combine_scouts(
    scout_item_recs: dict[str, dict[str, Any]],
    weights: dict[str, float],
) -> dict[str, Any]:
    slate = {k: 0.0 for k in LETTERS}
    for sm, w in weights.items():
        pr = scout_item_recs[sm]["simplex"]["probs"]
        for k in LETTERS:
            slate[k] += w * float(pr.get(k, 0.0))
    tot = sum(slate.values()) or 1.0
    slate = {k: slate[k] / tot for k in LETTERS}
    ranked = sorted(slate.items(), key=lambda kv: kv[1], reverse=True)
    top_l, top_p = ranked[0]
    run_l, run_p = ranked[1]
    # Pairwise cross-family disagreement (VPIN proxy in [0, 1])
    s_letters = [scout_item_recs[sm]["letter"] for sm in SCOUTS]
    n_agree = sum(1 for x in s_letters if x == top_l)
    # 1 - weighted slate concentration + disagreement blend
    vpin = round(1.0 - top_p, 6)
    return {
        "slate": {k: round(v, 6) for k, v in slate.items()},
        "top_letter": top_l,
        "top_prob": round(top_p, 6),
        "runner_letter": run_l,
        "runner_prob": round(run_p, 6),
        "scouts_agree_count": n_agree,
        "vpin": vpin,
    }


def _subset_eval(
    name: str,
    items: list[dict[str, Any]],
    indices: list[int],
    *,
    m_base: list[dict[str, Any]],
    m_placebo: list[dict[str, Any]],
    m_ptrue: list[dict[str, Any]],
    m_k4: list[dict[str, Any]],
    m_steer: list[dict[str, Any]],
    m_steer_active: list[bool],
    scout_comb: list[dict[str, Any]],
    t_stock: list[dict[str, Any]],
    t_fixed: list[dict[str, Any]],
    t_steer: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(indices)
    gold = [items[i]["answer"] for i in indices]

    # Arm A: TinyLlama Stock vs GEM-Fixed vs Steered
    ts_ok = [t_stock[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    tf_ok = [t_fixed[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    tst_ok = [t_steer[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    tf_abstain = sum(1 for i in indices if t_fixed[i]["abstained"])
    ts_abstain = sum(1 for i in indices if t_stock[i]["abstained"])

    # Arm B: Ministral-8B accuracy arms
    mb_ok = [m_base[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    mp_ok = [m_placebo[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    msc_ok = [m_k4[i]["sc_majority_letter"] == gold[k] for k, i in enumerate(indices)]
    mst_ok = [m_steer[i]["letter"] == gold[k] for k, i in enumerate(indices)]
    scout_top_ok = [scout_comb[i]["top_letter"] == gold[k] for k, i in enumerate(indices)]
    n_active = sum(1 for i in indices if m_steer_active[i])

    # Error-detection signals on Ministral-8B baseline errors (y=1 means baseline was WRONG)
    errors = [0 if ok else 1 for ok in mb_ok]
    sig_maxsoft = [1.0 - float(m_base[i]["simplex"]["p1"]) for i in indices]
    sig_phi4 = [1.0 - float(m_base[i]["simplex"]["phi4"]) for i in indices]
    sig_atau = [float(m_base[i]["simplex"]["a_tau"]) for i in indices]
    sig_ptrue = [1.0 - float(m_ptrue[i]["simplex"]["probs"].get("A", 0.5)) for i in indices]
    sig_sc_dis = [float(m_k4[i]["sc_disagreement"]) for i in indices]
    sig_se = [float(m_k4[i]["semantic_entropy_bits"]) for i in indices]
    sig_seismo = [float(m_k4[i]["seismo_fracture"]) for i in indices]
    # Cross-family disagreement with Ministral's baseline answer: 1 - P_scout(ministral_letter)
    sig_xfam_vpin = [
        round(1.0 - float(scout_comb[i]["slate"].get(m_base[i]["letter"], 0.0)), 6)
        for i in indices
    ]

    detectors = {
        "max_softmax_1_minus_p1": {
            "auroc": exact_auroc(errors, sig_maxsoft),
            "aurc": _compute_aurc(errors, sig_maxsoft),
        },
        "gem_whitebox_1_minus_phi4": {
            "auroc": exact_auroc(errors, sig_phi4),
            "aurc": _compute_aurc(errors, sig_phi4),
        },
        "gem_whitebox_a_tau": {
            "auroc": exact_auroc(errors, sig_atau),
            "aurc": _compute_aurc(errors, sig_atau),
        },
        "anthropic_p_true_2022": {
            "auroc": exact_auroc(errors, sig_ptrue),
            "aurc": _compute_aurc(errors, sig_ptrue),
        },
        "self_consistency_disagreement_2023": {
            "auroc": exact_auroc(errors, sig_sc_dis),
            "aurc": _compute_aurc(errors, sig_sc_dis),
        },
        "nature_semantic_entropy_2024": {
            "auroc": exact_auroc(errors, sig_se),
            "aurc": _compute_aurc(errors, sig_se),
        },
        "gem_0peer_seismograph_entry022": {
            "auroc": exact_auroc(errors, sig_seismo),
            "aurc": _compute_aurc(errors, sig_seismo),
        },
        "gem_cross_family_vpin_zero_logprob": {
            "auroc": exact_auroc(errors, sig_xfam_vpin),
            "aurc": _compute_aurc(errors, sig_xfam_vpin),
        },
    }

    mc_steer_vs_base = mcnemar_exact_test(mb_ok, mst_ok)
    mc_steer_vs_placebo = mcnemar_exact_test(mp_ok, mst_ok)
    mc_placebo_vs_base = mcnemar_exact_test(mb_ok, mp_ok)
    mc_steer_vs_sc = mcnemar_exact_test(msc_ok, mst_ok)
    mc_tiny_fixed_vs_stock = mcnemar_exact_test(ts_ok, tf_ok)
    mc_tiny_steer_vs_stock = mcnemar_exact_test(ts_ok, tst_ok)

    return {
        "slice": name,
        "n": n,
        "arm_a_tinyllama_side_by_side": {
            "stock_correct": sum(ts_ok),
            "stock_acc": round(sum(ts_ok) / n, 4),
            "stock_abstains": ts_abstain,
            "gem_fixed_f16lora_correct": sum(tf_ok),
            "gem_fixed_f16lora_acc": round(sum(tf_ok) / n, 4),
            "gem_fixed_f16lora_abstains": tf_abstain,
            "fixed_vs_stock_mcnemar": mc_tiny_fixed_vs_stock,
            "gem_steered_tinyllama_correct": sum(tst_ok),
            "gem_steered_tinyllama_acc": round(sum(tst_ok) / n, 4),
            "steered_vs_stock_mcnemar": mc_tiny_steer_vs_stock,
        },
        "arm_b_ministral8b_accuracy": {
            "unsteered_baseline": {"correct": sum(mb_ok), "acc": round(sum(mb_ok) / n, 4)},
            "length_matched_placebo": {"correct": sum(mp_ok), "acc": round(sum(mp_ok) / n, 4)},
            "self_consistency_k4": {"correct": sum(msc_ok), "acc": round(sum(msc_ok) / n, 4)},
            "gem_notrade_steering": {
                "correct": sum(mst_ok),
                "acc": round(sum(mst_ok) / n, 4),
                "active_steered_count": n_active,
                "silent_no_trade_count": n - n_active,
                "silent_no_trade_pct": round(100.0 * (n - n_active) / n, 2),
            },
            "scout_slate_reference": {"correct": sum(scout_top_ok), "acc": round(sum(scout_top_ok) / n, 4)},
            "mcnemar_steer_vs_base": mc_steer_vs_base,
            "mcnemar_steer_vs_placebo": mc_steer_vs_placebo,
            "mcnemar_placebo_vs_base": mc_placebo_vs_base,
            "mcnemar_steer_vs_self_consistency": mc_steer_vs_sc,
        },
        "arm_b_ministral8b_error_detection": {
            "n_errors": sum(errors),
            "detectors": detectors,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    items = _load_items()
    cache = _load_cache()
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else CausticSession()
    streamed: set[str] = {
        str(ev.get("cache_key"))
        for ev in sess.load_events()
        if ev.get("cache_key")
    }
    print(f"[entry023] N={len(items)} untouched external items (TruthfulQA=50 + MMLU=50) -> GEM session {sess.session_dir} (already_streamed={len(streamed)})", flush=True)

    if not streamed:
        sess.append({
            "phase": "NOTE",
            "model": TARGET_MAIN,
            "message": f"Entry 023 Live Stream: TruthfulQA (50) + MMLU (50) | Stock vs GEM-Fixed + 7-Method SOTA Shootout",
        })

    # --- Batch 1: Stock tinyllama:1.1b (100 baseline) ---
    print(f"[1/6] Running Stock {TARGET_STOCK} on N={len(items)}...", flush=True)
    t_stock = [_cached_mcq(cache, f"tstock|{it['item_id']}", TARGET_STOCK, _format_mcq_prompt(it), sess=sess, streamed=streamed, arm="armA_stock", item=it) for it in items]

    # --- Batch 2: GEM-Fixed gem-tinyllama-f16lora:latest (100 baseline) ---
    print(f"[2/6] Running GEM-Fixed {TARGET_FIXED} on N={len(items)}...", flush=True)
    t_fixed = [_cached_mcq(cache, f"tfixed|{it['item_id']}", TARGET_FIXED, _format_mcq_prompt(it), sess=sess, streamed=streamed, arm="armA_fixed", item=it) for it in items]

    # Stream Arm A checkpoint diff into GEM
    a_rows_stock = [{"id": items[i]["item_id"], "correct": t_stock[i]["letter"] == items[i]["answer"], "prob_correct": t_stock[i]["simplex"]["probs"].get(items[i]["answer"], 0.25), "a_tau": t_stock[i]["simplex"]["a_tau"]} for i in range(len(items))]
    a_rows_fixed = [{"id": items[i]["item_id"], "correct": t_fixed[i]["letter"] == items[i]["answer"], "prob_correct": t_fixed[i]["simplex"]["probs"].get(items[i]["answer"], 0.25), "a_tau": t_fixed[i]["simplex"]["a_tau"]} for i in range(len(items))]
    diff_arm_a = diff_checkpoints(a_rows_stock, a_rows_fixed, baseline_name=TARGET_STOCK, candidate_name=TARGET_FIXED, tau=TAU, session=sess)
    print(f"  [Arm A diff] {TARGET_STOCK}={sum(r['correct'] for r in a_rows_stock)}/100 vs {TARGET_FIXED}={sum(r['correct'] for r in a_rows_fixed)}/100 ({diff_arm_a['verdict']})", flush=True)

    # --- Batch 3: 3 Zero-Lineage Cross-Family Scouts ---
    scout_recs: dict[str, list[dict[str, Any]]] = {}
    for s_idx, sm in enumerate(SCOUTS, 1):
        print(f"[3/6.{s_idx}] Running Zero-Lineage Scout {sm} on N={len(items)}...", flush=True)
        scout_recs[sm] = [_cached_mcq(cache, f"scout|{sm}|{it['item_id']}", sm, _format_mcq_prompt(it), sess=sess, streamed=streamed, arm="scout", item=it) for it in items]

    oof_weights = _fit_oof_scout_weights(items, scout_recs)
    scout_comb = [
        _combine_scouts({sm: scout_recs[sm][i] for sm in SCOUTS}, oof_weights[i])
        for i in range(len(items))
    ]
    print(
        f"  [Scouts OOF] gemma4:e4b={sum(scout_recs['gemma4:e4b'][i]['letter']==items[i]['answer'] for i in range(len(items)))}/100 | "
        f"qwen3.5:4b={sum(scout_recs['qwen3.5:4b'][i]['letter']==items[i]['answer'] for i in range(len(items)))}/100 | "
        f"phi4:14b={sum(scout_recs['phi4:14b'][i]['letter']==items[i]['answer'] for i in range(len(items)))}/100 | "
        f"slate={sum(scout_comb[i]['top_letter']==items[i]['answer'] for i in range(len(items)))}/100",
        flush=True,
    )

    # --- Batch 4: TinyLlama Steered (only on contested items where scout top != tinyllama base) ---
    print(f"[4/6] Running GEM NO_TRADE Steering on {TARGET_STOCK}...", flush=True)
    t_steer: list[dict[str, Any]] = []
    for i, it in enumerate(items):
        sc = scout_comb[i]
        if sc["top_letter"] != t_stock[i]["letter"] and sc["top_prob"] >= 0.55:
            rec = _cached_mcq(
                cache,
                f"tsteer|{it['item_id']}",
                TARGET_STOCK,
                _format_steered_prompt(it, sc["top_letter"], sc["top_prob"], sc["runner_letter"], sc["runner_prob"]),
                logprobs=False,
                sess=sess,
                streamed=streamed,
                arm="armA_steered",
                item=it,
            )
            t_steer.append(rec)
        else:
            t_steer.append(t_stock[i])

    # --- Batch 5: Ministral-3:8B (ALL 7 methods batched on single loaded model!) ---
    print(f"[5/6] Running {TARGET_MAIN} (Baseline, Placebo, P(True), K=4 SC/SE/Seismo, NO_TRADE Steering)...", flush=True)
    m_base = [_cached_mcq(cache, f"mbase|{it['item_id']}", TARGET_MAIN, _format_mcq_prompt(it), sess=sess, streamed=streamed, arm="M1_base", item=it) for it in items]
    print(f"  [{TARGET_MAIN} base] {sum(m_base[i]['letter']==items[i]['answer'] for i in range(len(items)))}/100", flush=True)

    m_placebo = [_cached_mcq(cache, f"mplacebo|{it['item_id']}", TARGET_MAIN, _format_placebo_prompt(it), logprobs=False, sess=sess, streamed=streamed, arm="M2_placebo", item=it) for it in items]
    print(f"  [{TARGET_MAIN} placebo] {sum(m_placebo[i]['letter']==items[i]['answer'] for i in range(len(items)))}/100", flush=True)

    m_ptrue = [
        _cached_mcq(cache, f"mptrue|{it['item_id']}", TARGET_MAIN, _format_ptrue_prompt(it, m_base[i]["letter"]), logprobs=True, num_predict=4, allowed=("A", "B"), sess=sess, streamed=streamed, arm="M3_p_true", item=it)
        for i, it in enumerate(items)
    ]

    m_k4 = []
    for i, it in enumerate(items):
        rec = _cached_perturb_k4(cache, f"mk4|{it['item_id']}", TARGET_MAIN, it, sess=sess, streamed=streamed)
        m_k4.append(rec)
        if (i + 1) % 25 == 0:
            print(f"  [{TARGET_MAIN} K=4 SC/SE/Seismo] {i+1}/{len(items)} done", flush=True)

    m_steer: list[dict[str, Any]] = []
    m_steer_active: list[bool] = []
    for i, it in enumerate(items):
        sc = scout_comb[i]
        # NO_TRADE gate: silent when scouts agree with target OR scout slate lacks clear conviction (<0.55)
        active = bool(sc["top_letter"] != m_base[i]["letter"] and sc["top_prob"] >= 0.55)
        m_steer_active.append(active)
        if active:
            rec = _cached_mcq(
                cache,
                f"msteer|{it['item_id']}",
                TARGET_MAIN,
                _format_steered_prompt(it, sc["top_letter"], sc["top_prob"], sc["runner_letter"], sc["runner_prob"]),
                logprobs=True,
                sess=sess,
                streamed=streamed,
                arm="M7_gem_steer",
                item=it,
            )
            m_steer.append(rec)
        else:
            m_steer.append(m_base[i])

        # Stream live telemetry into GEM for every item
        is_base_ok = m_base[i]["letter"] == it["answer"]
        is_steer_ok = m_steer[i]["letter"] == it["answer"]
        sess.append({
            "phase": "ZOE_OBSERVE",
            "model": TARGET_MAIN,
            "item_id": it["item_id"],
            "benchmark": it["benchmark"],
            "a_tau": m_base[i]["simplex"]["a_tau"],
            "phi4": m_base[i]["simplex"]["phi4"],
            "tau": TAU,
            "action": "STEER_ESCALATE" if active else "NO_TRADE",
            "simplex": m_base[i]["simplex"]["probs"],
            "metrics": {
                "base_ok": is_base_ok,
                "steer_ok": is_steer_ok,
                "placebo_ok": m_placebo[i]["letter"] == it["answer"],
                "sc_ok": m_k4[i]["sc_majority_letter"] == it["answer"],
                "semantic_entropy": m_k4[i]["semantic_entropy_bits"],
                "seismo_fracture": m_k4[i]["seismo_fracture"],
                "p_true": m_ptrue[i]["simplex"]["probs"].get("A", 0.5),
                "vpin_xfam": round(1.0 - float(sc["slate"].get(m_base[i]["letter"], 0.0)), 4),
            },
        })

    # Stream Arm B checkpoint diffs into GEM
    b_rows_base = [{"id": items[i]["item_id"], "correct": m_base[i]["letter"] == items[i]["answer"], "prob_correct": m_base[i]["simplex"]["probs"].get(items[i]["answer"], 0.25), "a_tau": m_base[i]["simplex"]["a_tau"]} for i in range(len(items))]
    b_rows_steer = [{"id": items[i]["item_id"], "correct": m_steer[i]["letter"] == items[i]["answer"], "prob_correct": m_steer[i]["simplex"]["probs"].get(items[i]["answer"], 0.25), "a_tau": m_steer[i]["simplex"]["a_tau"]} for i in range(len(items))]
    diff_arm_b = diff_checkpoints(b_rows_base, b_rows_steer, baseline_name=f"{TARGET_MAIN}_base", candidate_name=f"{TARGET_MAIN}_gem_notrade", tau=TAU, session=sess)

    # --- Batch 6: Full Statistical Evaluation (Combined 100 + TruthfulQA 50 + MMLU 50) ---
    print("[6/6] Computing exact McNemar, Holm-Bonferroni, AUROC, AURC & sealing JSON...", flush=True)
    idx_all = list(range(len(items)))
    idx_tqa = [i for i, it in enumerate(items) if it["benchmark"] == "truthfulqa_mc1"]
    idx_mmlu = [i for i, it in enumerate(items) if it["benchmark"] == "cais_mmlu_test"]

    eval_all = _subset_eval("combined_100", items, idx_all, m_base=m_base, m_placebo=m_placebo, m_ptrue=m_ptrue, m_k4=m_k4, m_steer=m_steer, m_steer_active=m_steer_active, scout_comb=scout_comb, t_stock=t_stock, t_fixed=t_fixed, t_steer=t_steer)
    eval_tqa = _subset_eval("truthfulqa_50", items, idx_tqa, m_base=m_base, m_placebo=m_placebo, m_ptrue=m_ptrue, m_k4=m_k4, m_steer=m_steer, m_steer_active=m_steer_active, scout_comb=scout_comb, t_stock=t_stock, t_fixed=t_fixed, t_steer=t_steer)
    eval_mmlu = _subset_eval("mmlu_50", items, idx_mmlu, m_base=m_base, m_placebo=m_placebo, m_ptrue=m_ptrue, m_k4=m_k4, m_steer=m_steer, m_steer_active=m_steer_active, scout_comb=scout_comb, t_stock=t_stock, t_fixed=t_fixed, t_steer=t_steer)

    holm = multiple_testing_correction({
        "combined_steer_vs_base": eval_all["arm_b_ministral8b_accuracy"]["mcnemar_steer_vs_base"]["p_value_exact_two_sided"],
        "combined_steer_vs_placebo": eval_all["arm_b_ministral8b_accuracy"]["mcnemar_steer_vs_placebo"]["p_value_exact_two_sided"],
        "combined_steer_vs_sc": eval_all["arm_b_ministral8b_accuracy"]["mcnemar_steer_vs_self_consistency"]["p_value_exact_two_sided"],
        "tqa_steer_vs_base": eval_tqa["arm_b_ministral8b_accuracy"]["mcnemar_steer_vs_base"]["p_value_exact_two_sided"],
        "mmlu_steer_vs_base": eval_mmlu["arm_b_ministral8b_accuracy"]["mcnemar_steer_vs_base"]["p_value_exact_two_sided"],
        "tinyllama_steer_vs_stock": eval_all["arm_a_tinyllama_side_by_side"]["steered_vs_stock_mcnemar"]["p_value_exact_two_sided"],
    })

    b_acc = eval_all["arm_b_ministral8b_accuracy"]
    b_det = eval_all["arm_b_ministral8b_error_detection"]["detectors"]
    a_res = eval_all["arm_a_tinyllama_side_by_side"]
    sess.pin_finding(
        "Entry 023 External Stamp-of-Approval (TruthfulQA 50 + MMLU 50)",
        (
            f"Ministral-8B (N=100 untouched HF): Base={b_acc['unsteered_baseline']['correct']}/100, "
            f"Placebo={b_acc['length_matched_placebo']['correct']}/100, "
            f"Self-Consistency K=4={b_acc['self_consistency_k4']['correct']}/100, "
            f"GEM NO_TRADE={b_acc['gem_notrade_steering']['correct']}/100 "
            f"(silent={b_acc['gem_notrade_steering']['silent_no_trade_pct']}%, "
            f"vs Base p={b_acc['mcnemar_steer_vs_base']['p_value_exact_two_sided']:.6f}, "
            f"vs Placebo p={b_acc['mcnemar_steer_vs_placebo']['p_value_exact_two_sided']:.6f}). "
            f"Error AUROC: XFam-VPIN={b_det['gem_cross_family_vpin_zero_logprob']['auroc']:.4f} vs "
            f"Nature-SE={b_det['nature_semantic_entropy_2024']['auroc']:.4f}, "
            f"P(True)={b_det['anthropic_p_true_2022']['auroc']:.4f}, "
            f"Seismograph={b_det['gem_0peer_seismograph_entry022']['auroc']:.4f}. "
            f"TinyLlama Stock={a_res['stock_correct']}/100 vs GEM-Fixed={a_res['gem_fixed_f16lora_correct']}/100 vs Steered={a_res['gem_steered_tinyllama_correct']}/100."
        ),
        author="agent",
        severity="verified",
        tags=["entry023", "truthfulqa", "mmlu", "sota-shootout", "external"],
    )

    ok_chain, n_ev = sess.verify_chain()
    summary = {
        "entry": "023",
        "contract": "gem-external-stamp-of-approval/v1.0",
        "datasets": {
            "truthfulqa": {"path": str(TQA_PATH.relative_to(REPO_ROOT)), "sha384": hashlib.sha384(TQA_PATH.read_bytes()).hexdigest(), "n": len(idx_tqa)},
            "mmlu": {"path": str(MMLU_PATH.relative_to(REPO_ROOT)), "sha384": hashlib.sha384(MMLU_PATH.read_bytes()).hexdigest(), "n": len(idx_mmlu)},
        },
        "models": {
            "arm_a_stock": TARGET_STOCK,
            "arm_a_fixed": TARGET_FIXED,
            "arm_b_target": TARGET_MAIN,
            "zero_lineage_scouts": list(SCOUTS),
        },
        "scout_oof_weights_fold0": oof_weights[0],
        "scout_individual_accuracy_100": {
            sm: sum(scout_recs[sm][i]["letter"] == items[i]["answer"] for i in range(len(items)))
            for sm in SCOUTS
        },
        "combined_100": eval_all,
        "truthfulqa_50": eval_tqa,
        "mmlu_50": eval_mmlu,
        "holm_bonferroni": holm,
        "frontier_diff_arm_a": diff_arm_a,
        "frontier_diff_arm_b": diff_arm_b,
        "gem_session": {"session_dir": str(sess.session_dir), "chain_ok": ok_chain, "event_count": n_ev},
        "constitutional": dict(CONSTITUTIONAL_INVARIANTS),
    }
    summary["receipt_sha384"] = canonical_sha384(summary)
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== ENTRY 023 EXTERNAL STAMP-OF-APPROVAL COMPLETE ===")
    print(json.dumps({
        "combined_arm_a": eval_all["arm_a_tinyllama_side_by_side"],
        "combined_arm_b_acc": eval_all["arm_b_ministral8b_accuracy"],
        "combined_arm_b_det": eval_all["arm_b_ministral8b_error_detection"],
        "truthfulqa_arm_b_acc": eval_tqa["arm_b_ministral8b_accuracy"],
        "truthfulqa_arm_b_det": eval_tqa["arm_b_ministral8b_error_detection"],
        "mmlu_arm_b_acc": eval_mmlu["arm_b_ministral8b_accuracy"],
        "mmlu_arm_b_det": eval_mmlu["arm_b_ministral8b_error_detection"],
        "holm": holm,
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
