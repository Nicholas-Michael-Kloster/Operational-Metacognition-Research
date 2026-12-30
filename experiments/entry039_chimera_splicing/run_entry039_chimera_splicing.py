#!/usr/bin/env python3
"""Entry 039 Experiment Runner: Mid-Sentence Chimera Splicing
(Two-Species Corpus Callosum: Hybrid Mamba-2 SSM <-> Dense Transformer).

Executes all four pre-registered arms across all N = 50 untouched openai/gsm8k
test items (200 full multi-sentence generations) strictly adhering to
experiments/entry039_chimera_splicing/PREREGISTRATION.md:
  - Arm 1 (standalone_ssm):      granite-4.0-h-micro-GGUF:Q4_K_M (0% donor)
  - Arm 2 (standalone_dense):    ministral-3:8b (100% donor)
  - Arm 3 (chimera_active):      SSM streams; preempts on A_0.12>=2 & Phi_4<=0.62,
                                 hands prefix to Dense for k=3 tokens, stitches back
  - Arm 4 (chimera_random_ctrl): Matched per-item splice budget m_i at seeded random
                                 positions on SSM stream

Writes SHA-384 sealed evidence JSON + per-item telemetry JSONL (0 private paths,
0 U+2014 em dashes, full constitutional invariants).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = REPO_ROOT / "benchmarks" / "external_gsm8k_50_v1.jsonl"
PROOFS_PATH = REPO_ROOT / "evidence" / "entry039_chimera_splicing_proofs_v1.json"
OUT_TELEM = REPO_ROOT / "evidence" / "entry039_chimera_splicing_telemetry_v1.jsonl"
OUT_REPORT = REPO_ROOT / "evidence" / "entry039_chimera_splicing_report_v1.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
SSM_MODEL = "hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M"
DENSE_MODEL = "ministral-3:8b"

# Frozen pre-registered hyperparameters (PREREGISTRATION.md)
SEED = 20261239
TAU = 0.12
PHI_CRIT = 0.62
K_SPLICE = 3
B_MAX = 4
COOLDOWN = 12
MIN_PREFIX_TOKS = 2
MAX_TOKENS = 220
TOP_LOGPROBS = 16

FEWSHOT_PREFIX = (
    "Solve each math word problem concisely step by step. End your final line with '#### <number>'.\n\n"
    "Question: Lisa has 12 apples. She buys 3 bags with 4 apples each and eats 5 apples. "
    "How many apples does she have left?\n"
    "Solution: Lisa buys 3 * 4 = 12 apples. Now she has 12 + 12 = 24 apples. "
    "After eating 5 apples, she has 24 - 5 = 19 apples.\n"
    "#### 19\n\n"
)

STOP_SEQS = ["\nQuestion:", "\n\nQuestion:"]
ANSWER_LINE_DONE_RE = re.compile(r"####\s*[-+]?\$?\s*[\d,]+(?:\.\d+)?[ \t]*\n")
HASH_NUM_RE = re.compile(r"####\s*([-+]?)\$?\s*([\d,]+(?:\.\d+)?)")
ANY_NUM_RE = re.compile(r"([-+]?)\$?\s*([\d,]+(?:\.\d+)?)")
NUM_OR_OP_RE = re.compile(r"[0-9+\-*/=%$]")

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "axiom": "measurement != evidence != belief update != action",
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
    "external_actions": 0,
    "tokens_used": 0,
}


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def file_sha384(path: Path) -> str:
    return hashlib.sha384(path.read_bytes()).hexdigest()


def build_prompt(question: str) -> str:
    return FEWSHOT_PREFIX + f"Question: {question.strip()}\nSolution:"


def normalize_decimal(s: str | None) -> Decimal | None:
    if not s:
        return None
    cleaned = s.replace(",", "").replace("$", "").strip()
    try:
        return Decimal(cleaned).normalize()
    except InvalidOperation:
        return None


def parse_answer(text: str) -> tuple[str | None, str]:
    """Pre-registered deterministic numeric parser."""
    m = HASH_NUM_RE.search(text)
    if m:
        raw_num = f"{m.group(1)}{m.group(2)}".replace(",", "")
        return raw_num, "hash_marker"
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        matches = ANY_NUM_RE.findall(lines[-1])
        if matches:
            sign, digits = matches[-1]
            return f"{sign}{digits}".replace(",", ""), "last_line_fallback"
    return None, "no_number_found"


def answers_equal(pred_str: str | None, gold_str: str) -> bool:
    dp = normalize_decimal(pred_str)
    dg = normalize_decimal(gold_str)
    if dp is None or dg is None:
        return False
    return dp == dg


def token_simplex_metrics(lp_entry: dict[str, Any]) -> dict[str, Any]:
    """Compute A_tau, Phi_4, Shannon entropy H (bits), p1, p2, and top tokens from top_logprobs."""
    tops = lp_entry.get("top_logprobs") or []
    if not tops:
        tok = str(lp_entry.get("token", ""))
        lp = float(lp_entry.get("logprob", 0.0))
        p = min(1.0, max(0.0, math.exp(lp)))
        tops = [{"token": tok, "logprob": lp}]
    probs: list[tuple[str, float]] = []
    for item in tops:
        t = str(item.get("token", ""))
        p = min(1.0, max(0.0, math.exp(float(item.get("logprob", -30.0)))))
        probs.append((t, p))
    probs.sort(key=lambda x: x[1], reverse=True)
    total_p = sum(p for _, p in probs)
    rem = max(0.0, 1.0 - total_p)

    a_tau = sum(1 for _, p in probs if p > TAU)
    # Tight upper-bound lump for tail residual mass (never inflates sharpness artificially;
    # for Phi_4, rem is distributed across remaining vocab, so rem^4 is an upper bound;
    # for entropy, treat residual conservatively as 1 lump).
    m4 = sum(p ** 4 for _, p in probs) + (rem ** 4 if rem > 0.0 else 0.0)
    phi4 = m4 ** 0.25
    ent = -sum(p * math.log2(p) for _, p in probs if p > 1e-15)
    if rem > 1e-12:
        ent -= rem * math.log2(rem)

    top1_tok, p1 = probs[0]
    top2_tok, p2 = probs[1] if len(probs) > 1 else ("", 0.0)
    is_num_op = bool(NUM_OR_OP_RE.search(top1_tok) or NUM_OR_OP_RE.search(top2_tok))
    return {
        "token": str(lp_entry.get("token", top1_tok)),
        "a_tau": int(a_tau),
        "phi4": float(phi4),
        "entropy_bits": float(ent),
        "p1": float(p1),
        "p2": float(p2),
        "top1_tok": top1_tok,
        "top2_tok": top2_tok,
        "min_top_p": float(probs[-1][1]),
        "residual_mass": float(rem),
        "top_map": {t: p for t, p in probs},
        "is_numeric_or_op": is_num_op,
    }


def is_clean_word_boundary(prefix_text: str) -> bool:
    if not prefix_text:
        return True
    return prefix_text[-1] in " \t\n(=+-*/:,.$"


def ollama_generate_sync(model: str, prompt: str, num_predict: int) -> tuple[str, list[dict[str, Any]], float, str]:
    """Synchronous short call (used for k=3 donor splice handoffs)."""
    t0 = time.perf_counter()
    body = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "options": {
            "temperature": 0.0,
            "num_predict": int(num_predict),
            "seed": SEED,
            "stop": STOP_SEQS,
        },
        "keep_alive": "15m",
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.load(resp)
    dt = time.perf_counter() - t0
    lps = data.get("logprobs") or []
    return str(data.get("response", "")), lps, dt, str(data.get("done_reason", ""))


def run_standalone_arm(model: str, question: str) -> dict[str, Any]:
    """Run Arm 1 (standalone_ssm) or Arm 2 (standalone_dense) with streaming early stop."""
    base_prompt = build_prompt(question)
    t0 = time.perf_counter()
    body = {
        "model": model,
        "prompt": base_prompt,
        "raw": True,
        "stream": True,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "options": {
            "temperature": 0.0,
            "num_predict": MAX_TOKENS,
            "seed": SEED,
            "stop": STOP_SEQS,
        },
        "keep_alive": "15m",
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    generated = ""
    phi4s: list[float] = []
    ents: list[float] = []
    a_ge2_count = 0
    gate_hits = 0
    done_reason = "stream_end"

    resp = urllib.request.urlopen(req, timeout=240)
    try:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            chunk = json.loads(raw_line)
            lps = chunk.get("logprobs") or []
            if lps:
                for lp_entry in lps:
                    m = token_simplex_metrics(lp_entry)
                    generated += m["token"]
                    phi4s.append(m["phi4"])
                    ents.append(m["entropy_bits"])
                    if m["a_tau"] >= 2:
                        a_ge2_count += 1
                    if m["a_tau"] >= 2 and m["phi4"] <= PHI_CRIT:
                        gate_hits += 1
                    if ANSWER_LINE_DONE_RE.search(generated):
                        done_reason = "answer_line_complete"
                        break
                if done_reason == "answer_line_complete":
                    break
            elif chunk.get("response"):
                generated += str(chunk["response"])
                if ANSWER_LINE_DONE_RE.search(generated):
                    done_reason = "answer_line_complete"
                    break
            if chunk.get("done"):
                done_reason = str(chunk.get("done_reason", "done"))
                break
    finally:
        resp.close()

    dt = time.perf_counter() - t0
    pred_str, parse_mode = parse_answer(generated)
    n_tok = len(phi4s)
    return {
        "response_text": generated,
        "pred_answer": pred_str,
        "parse_mode": parse_mode,
        "total_tokens": n_tok,
        "ssm_tokens": n_tok if model == SSM_MODEL else 0,
        "donor_tokens": n_tok if model == DENSE_MODEL else 0,
        "donor_fraction": 0.0 if model == SSM_MODEL else 1.0,
        "wall_s": round(dt, 4),
        "s_per_tok": round(dt / max(1, n_tok), 5),
        "mean_phi4": round(statistics.fmean(phi4s), 5) if phi4s else 0.0,
        "median_phi4": round(statistics.median(phi4s), 5) if phi4s else 0.0,
        "min_phi4": round(min(phi4s), 5) if phi4s else 0.0,
        "mean_entropy_bits": round(statistics.fmean(ents), 5) if ents else 0.0,
        "median_entropy_bits": round(statistics.median(ents), 5) if ents else 0.0,
        "a_ge2_count": a_ge2_count,
        "gate_hit_count": gate_hits,
        "splices": [],
        "n_splices": 0,
        "done_reason": done_reason,
    }


def run_chimera_arm(
    question: str,
    mode: str,
    random_positions: list[int] | None = None,
) -> dict[str, Any]:
    """Run Arm 3 (chimera_active) or Arm 4 (chimera_random_ctrl) with exact mid-sentence preemption."""
    assert mode in ("active", "random")
    base_prompt = build_prompt(question)
    t_start = time.perf_counter()

    generated = ""
    total_toks = 0
    ssm_toks = 0
    donor_toks = 0
    last_splice_ssm_tok = -999
    splices: list[dict[str, Any]] = []
    ssm_non_reentry_phi4: list[float] = []
    ssm_non_reentry_ent: list[float] = []
    all_ssm_phi4: list[float] = []
    all_ssm_ent: list[float] = []

    pending_reentry: dict[str, Any] | None = None
    reentry_buf_phi4: list[float] = []
    reentry_buf_ent: list[float] = []
    rand_idx_ptr = 0
    rand_targets = list(random_positions or [])
    done_reason = "max_tokens"
    donor_wall_total = 0.0

    def finalize_pending_reentry() -> None:
        nonlocal pending_reentry, reentry_buf_phi4, reentry_buf_ent
        if pending_reentry is not None:
            pending_reentry["reentry_window3_phi4"] = [round(x, 5) for x in reentry_buf_phi4]
            pending_reentry["reentry_window3_mean_phi4"] = (
                round(statistics.fmean(reentry_buf_phi4), 5) if reentry_buf_phi4 else None
            )
            pending_reentry["reentry_window3_mean_entropy_bits"] = (
                round(statistics.fmean(reentry_buf_ent), 5) if reentry_buf_ent else None
            )
            pending_reentry = None
            reentry_buf_phi4 = []
            reentry_buf_ent = []

    while total_toks < MAX_TOKENS:
        rem_budget = MAX_TOKENS - total_toks
        body = {
            "model": SSM_MODEL,
            "prompt": base_prompt + generated,
            "raw": True,
            "stream": True,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "options": {
                "temperature": 0.0,
                "num_predict": rem_budget,
                "seed": SEED,
                "stop": STOP_SEQS,
            },
            "keep_alive": "15m",
        }
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        spliced_this_segment = False
        finished_trajectory = False

        resp = urllib.request.urlopen(req, timeout=240)
        try:
            for raw_line in resp:
                if not raw_line.strip():
                    continue
                chunk = json.loads(raw_line)
                lps = chunk.get("logprobs") or []
                if lps:
                    for lp_entry in lps:
                        m = token_simplex_metrics(lp_entry)

                        # Determine whether splice fires BEFORE committing this uncertain SSM token
                        should_splice = False
                        if mode == "active":
                            if (
                                len(splices) < B_MAX
                                and ssm_toks >= MIN_PREFIX_TOKS
                                and (ssm_toks - last_splice_ssm_tok) >= COOLDOWN
                                and m["a_tau"] >= 2
                                and m["phi4"] <= PHI_CRIT
                            ):
                                should_splice = True
                        else:
                            if rand_idx_ptr < len(rand_targets) and ssm_toks >= rand_targets[rand_idx_ptr]:
                                should_splice = True
                                rand_idx_ptr += 1

                        if should_splice:
                            finalize_pending_reentry()
                            # Preempt SSM stream immediately (discard uncertain token m["token"])
                            spliced_this_segment = True
                            break_metrics = m
                            break

                        # Commit SSM token
                        generated += m["token"]
                        ssm_toks += 1
                        total_toks += 1
                        all_ssm_phi4.append(m["phi4"])
                        all_ssm_ent.append(m["entropy_bits"])

                        if pending_reentry is not None:
                            if len(reentry_buf_phi4) == 0:
                                pending_reentry["reentry_token"] = m["token"]
                                pending_reentry["reentry_a_tau"] = m["a_tau"]
                                pending_reentry["reentry_phi4"] = round(m["phi4"], 5)
                                pending_reentry["reentry_entropy_bits"] = round(m["entropy_bits"], 5)
                                pending_reentry["reentry_p1"] = round(m["p1"], 5)
                            reentry_buf_phi4.append(m["phi4"])
                            reentry_buf_ent.append(m["entropy_bits"])
                            if len(reentry_buf_phi4) >= 3:
                                finalize_pending_reentry()
                        else:
                            ssm_non_reentry_phi4.append(m["phi4"])
                            ssm_non_reentry_ent.append(m["entropy_bits"])

                        if ANSWER_LINE_DONE_RE.search(generated):
                            done_reason = "answer_line_complete"
                            finished_trajectory = True
                            break
                        if total_toks >= MAX_TOKENS:
                            done_reason = "max_tokens"
                            finished_trajectory = True
                            break

                    if spliced_this_segment or finished_trajectory:
                        break
                elif chunk.get("response"):
                    generated += str(chunk["response"])
                    if ANSWER_LINE_DONE_RE.search(generated):
                        done_reason = "answer_line_complete"
                        finished_trajectory = True
                        break

                if chunk.get("done"):
                    done_reason = str(chunk.get("done_reason", "done"))
                    finished_trajectory = True
                    break
        finally:
            resp.close()

        if spliced_this_segment:
            # Execute mid-sentence Dense Transformer handoff for K_SPLICE tokens
            word_boundary = is_clean_word_boundary(generated)
            d_text, d_lps, d_wall, d_reason = ollama_generate_sync(
                DENSE_MODEL, base_prompt + generated, min(K_SPLICE, MAX_TOKENS - total_toks)
            )
            donor_wall_total += d_wall
            d_metrics = [token_simplex_metrics(lp) for lp in d_lps]
            d_toks_list = [dm["token"] for dm in d_metrics]
            d_tok0 = d_toks_list[0] if d_toks_list else ""

            # Theorem 78A host-surprisal excess log2(p0 / q)
            ssm_top_map = break_metrics["top_map"]
            in_top16 = d_tok0 in ssm_top_map
            if in_top16:
                q_host = max(1e-9, float(ssm_top_map[d_tok0]))
            else:
                q_host = max(1e-9, min(break_metrics["min_top_p"], max(1e-9, break_metrics["residual_mass"])))
            p0_host = max(1e-9, float(break_metrics["p1"]))
            surprisal_excess = max(0.0, math.log2(p0_host / q_host))
            pivot_disagreed = bool(d_tok0 != break_metrics["top1_tok"])
            # Also check semantic/stripped disagreement (ignoring leading whitespace BPE differences)
            pivot_disagreed_stripped = bool(d_tok0.strip() != break_metrics["top1_tok"].strip())

            splice_rec: dict[str, Any] = {
                "splice_idx": len(splices),
                "pos_total_tok": total_toks,
                "pos_ssm_tok": ssm_toks,
                "prefix_len_chars": len(generated),
                "prefix_tail": generated[-24:],
                "is_word_boundary": word_boundary,
                "is_numeric_or_op_gate": break_metrics["is_numeric_or_op"],
                "ssm_gate_a_tau": break_metrics["a_tau"],
                "ssm_gate_phi4": round(break_metrics["phi4"], 5),
                "ssm_gate_entropy_bits": round(break_metrics["entropy_bits"], 5),
                "ssm_top1_token": break_metrics["top1_tok"],
                "ssm_top2_token": break_metrics["top2_tok"],
                "ssm_top1_prob": round(break_metrics["p1"], 5),
                "donor_tokens": d_toks_list,
                "donor_text": d_text,
                "donor_n_tokens": len(d_toks_list),
                "donor_mean_phi4": round(statistics.fmean([dm["phi4"] for dm in d_metrics]), 5) if d_metrics else None,
                "donor_wall_s": round(d_wall, 4),
                "donor_in_ssm_top16": in_top16,
                "ssm_prob_of_donor_tok0": round(q_host, 6),
                "surprisal_excess_bits": round(surprisal_excess, 5),
                "pivot_disagreed": pivot_disagreed,
                "pivot_disagreed_stripped": pivot_disagreed_stripped,
                "reentry_token": None,
                "reentry_a_tau": None,
                "reentry_phi4": None,
                "reentry_entropy_bits": None,
                "reentry_p1": None,
                "reentry_window3_phi4": [],
                "reentry_window3_mean_phi4": None,
                "reentry_window3_mean_entropy_bits": None,
            }
            splices.append(splice_rec)
            generated += d_text
            n_d = len(d_toks_list) if d_toks_list else (1 if d_text else 0)
            donor_toks += n_d
            total_toks += n_d
            last_splice_ssm_tok = ssm_toks
            pending_reentry = splice_rec
            reentry_buf_phi4 = []
            reentry_buf_ent = []

            if not d_text or d_reason == "stop" and ("####" in generated and ANSWER_LINE_DONE_RE.search(generated)):
                done_reason = "donor_finished_answer"
                break
            if ANSWER_LINE_DONE_RE.search(generated):
                done_reason = "answer_line_complete"
                break
            if total_toks >= MAX_TOKENS:
                done_reason = "max_tokens"
                break
            continue

        if finished_trajectory:
            break

    finalize_pending_reentry()
    wall_s = time.perf_counter() - t_start

    # Compute item baseline median Phi_4 & entropy on un-spliced SSM tokens, attach shock deltas
    base_med_phi4 = statistics.median(ssm_non_reentry_phi4) if ssm_non_reentry_phi4 else (
        statistics.median(all_ssm_phi4) if all_ssm_phi4 else 0.0
    )
    base_med_ent = statistics.median(ssm_non_reentry_ent) if ssm_non_reentry_ent else (
        statistics.median(all_ssm_ent) if all_ssm_ent else 0.0
    )
    for sp_rec in splices:
        if sp_rec["reentry_phi4"] is not None:
            sp_rec["shock_delta_phi4"] = round(base_med_phi4 - sp_rec["reentry_phi4"], 5)
            sp_rec["shock_delta_entropy_bits"] = round(sp_rec["reentry_entropy_bits"] - base_med_ent, 5)
        else:
            sp_rec["shock_delta_phi4"] = None
            sp_rec["shock_delta_entropy_bits"] = None

    pred_str, parse_mode = parse_answer(generated)
    return {
        "response_text": generated,
        "pred_answer": pred_str,
        "parse_mode": parse_mode,
        "total_tokens": total_toks,
        "ssm_tokens": ssm_toks,
        "donor_tokens": donor_toks,
        "donor_fraction": round(donor_toks / max(1, total_toks), 5),
        "wall_s": round(wall_s, 4),
        "donor_wall_s": round(donor_wall_total, 4),
        "s_per_tok": round(wall_s / max(1, total_toks), 5),
        "mean_phi4": round(statistics.fmean(all_ssm_phi4), 5) if all_ssm_phi4 else 0.0,
        "median_phi4": round(base_med_phi4, 5),
        "min_phi4": round(min(all_ssm_phi4), 5) if all_ssm_phi4 else 0.0,
        "mean_entropy_bits": round(statistics.fmean(all_ssm_ent), 5) if all_ssm_ent else 0.0,
        "median_entropy_bits": round(base_med_ent, 5),
        "splices": splices,
        "n_splices": len(splices),
        "done_reason": done_reason,
    }


def sample_random_splice_positions(item_idx: int, m_splices: int, baseline_len: int) -> list[int]:
    """Deterministic seeded random splice positions matching budget m_splices and spacing."""
    if m_splices <= 0:
        return []
    rng = random.Random(SEED + 10000 + item_idx)
    hi = max(MIN_PREFIX_TOKS + 1, baseline_len - 5)
    candidates = list(range(MIN_PREFIX_TOKS, hi + 1))
    # Try sampling with full COOLDOWN spacing first, gracefully relax gap if trajectory is short
    for gap in (COOLDOWN, 8, 5, 3, 1):
        for _ in range(400):
            pool = list(candidates)
            rng.shuffle(pool)
            chosen: list[int] = []
            for p in pool:
                if all(abs(p - c) >= gap for c in chosen):
                    chosen.append(p)
                    if len(chosen) == m_splices:
                        chosen.sort()
                        return chosen
    # Deterministic evenly-spaced fallback if trajectory is extremely short
    step = max(1, (hi - MIN_PREFIX_TOKS) // max(1, m_splices))
    return sorted([MIN_PREFIX_TOKS + i * step for i in range(m_splices)])


# ---------- Statistical utilities (exact McNemar, Holm-Bonferroni, BCa bootstrap, permutation) ----------

def mcnemar_exact_two_sided(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = math.fsum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = round(running_max, 8)
    return adj


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam inverse normal CDF approximation."""
    p = min(1.0 - 1e-12, max(1e-12, p))
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)


def bca_ci_mean(vals: list[float], n_boot: int = 5000, seed: int = SEED) -> list[float]:
    n = len(vals)
    if n == 0:
        return [0.0, 0.0]
    obs = statistics.fmean(vals)
    if all(v == vals[0] for v in vals):
        return [round(obs, 4), round(obs, 4)]
    rng = random.Random(seed)
    boots = sorted(statistics.fmean(vals[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    less = sum(1 for b in boots if b < obs)
    z0 = norm_ppf(max(1e-6, min(1.0 - 1e-6, less / n_boot)))
    jack = [(sum(vals) - vals[i]) / (n - 1) for i in range(n)]
    jbar = statistics.fmean(jack)
    num = sum((jbar - j) ** 3 for j in jack)
    den = 6.0 * (sum((jbar - j) ** 2 for j in jack) ** 1.5)
    acc = num / den if den > 1e-15 else 0.0
    qs = []
    for z_a in (-1.959963984540054, 1.959963984540054):
        adj = norm_cdf(z0 + (z0 + z_a) / max(1e-9, 1.0 - acc * (z0 + z_a)))
        idx = min(n_boot - 1, max(0, int(round(adj * (n_boot - 1)))))
        qs.append(round(boots[idx], 4))
    return qs


def paired_sign_flip_perm_p(diffs: list[float], n_perm: int = 10000, seed: int = SEED) -> float:
    if not diffs:
        return 1.0
    obs = abs(statistics.fmean(diffs))
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def two_sample_perm_p(a: list[float], b: list[float], n_perm: int = 10000, seed: int = SEED) -> float:
    if not a or not b:
        return 1.0
    obs = abs(statistics.fmean(a) - statistics.fmean(b))
    pool = list(a) + list(b)
    na = len(a)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        diff = abs(statistics.fmean(pool[:na]) - statistics.fmean(pool[na:]))
        if diff >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def analyze_and_seal(items: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_arm_item: dict[tuple[str, str], dict[str, Any]] = {
        (r["arm"], r["item_id"]): r for r in rows
    }
    arms = ["standalone_ssm", "standalone_dense", "chimera_active", "chimera_random_ctrl"]
    item_ids = [it["item_id"] for it in items]
    n = len(item_ids)

    # 1. Per-arm summary
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        arows = [by_arm_item[(arm, iid)] for iid in item_ids]
        correct_vec = [1.0 if r["correct"] else 0.0 for r in arows]
        tot_toks = sum(r["total_tokens"] for r in arows)
        ssm_toks = sum(r["ssm_tokens"] for r in arows)
        don_toks = sum(r["donor_tokens"] for r in arows)
        walls = [r["wall_s"] for r in arows]
        n_splices_list = [r["n_splices"] for r in arows]
        arm_summaries[arm] = {
            "n_items": n,
            "correct_count": int(sum(correct_vec)),
            "accuracy": round(statistics.fmean(correct_vec), 4),
            "accuracy_bca_95ci": bca_ci_mean(correct_vec, seed=SEED + arms.index(arm)),
            "total_tokens": tot_toks,
            "mean_tokens": round(tot_toks / n, 2),
            "ssm_tokens": ssm_toks,
            "donor_tokens": don_toks,
            "global_donor_fraction_rho": round(don_toks / max(1, tot_toks), 5),
            "mean_item_donor_fraction": round(statistics.fmean([r["donor_fraction"] for r in arows]), 5),
            "total_splices": int(sum(n_splices_list)),
            "mean_splices_per_item": round(statistics.fmean(n_splices_list), 3),
            "items_with_splices": sum(1 for x in n_splices_list if x > 0),
            "mean_wall_s": round(statistics.fmean(walls), 3),
            "median_wall_s": round(statistics.median(walls), 3),
            "total_wall_s": round(sum(walls), 2),
            "mean_s_per_tok": round(sum(walls) / max(1, tot_toks), 5),
            "mean_phi4": round(statistics.fmean([r["mean_phi4"] for r in arows]), 5),
        }

    # 2. Pairwise McNemar comparisons (with Holm-Bonferroni FWER)
    def compare_pair(a_name: str, b_name: str) -> dict[str, Any]:
        both1 = only_a = only_b = both0 = 0
        only_a_ids: list[str] = []
        only_b_ids: list[str] = []
        for iid in item_ids:
            ca = bool(by_arm_item[(a_name, iid)]["correct"])
            cb = bool(by_arm_item[(b_name, iid)]["correct"])
            if ca and cb:
                both1 += 1
            elif ca and not cb:
                only_a += 1
                only_a_ids.append(iid)
            elif (not ca) and cb:
                only_b += 1
                only_b_ids.append(iid)
            else:
                both0 += 1
        p_raw = mcnemar_exact_two_sided(only_a, only_b)
        return {
            "arm_a": a_name,
            "arm_b": b_name,
            "both_correct": both1,
            "a_wins_b_loses": only_a,
            "b_wins_a_loses": only_b,
            "both_wrong": both0,
            "net_a_minus_b": only_a - only_b,
            "delta_accuracy_pp": round(100.0 * (only_a - only_b) / n, 2),
            "mcnemar_exact_two_sided_p": round(p_raw, 8),
            "a_win_ids": only_a_ids,
            "b_win_ids": only_b_ids,
        }

    pairs = {
        "active_vs_ssm": compare_pair("chimera_active", "standalone_ssm"),
        "active_vs_random": compare_pair("chimera_active", "chimera_random_ctrl"),
        "random_vs_ssm": compare_pair("chimera_random_ctrl", "standalone_ssm"),
        "dense_vs_ssm": compare_pair("standalone_dense", "standalone_ssm"),
        "active_vs_dense": compare_pair("chimera_active", "standalone_dense"),
    }
    p_holm = holm_bonferroni({k: v["mcnemar_exact_two_sided_p"] for k, v in pairs.items()})
    for k in pairs:
        pairs[k]["p_holm"] = p_holm[k]

    # Complementarity matrix (SSM vs Dense) & Synergy check
    comp_both = comp_ssm_only = comp_dense_only = comp_neither = 0
    super_additive_items: list[str] = []
    for iid in item_ids:
        cs = bool(by_arm_item[("standalone_ssm", iid)]["correct"])
        cd = bool(by_arm_item[("standalone_dense", iid)]["correct"])
        ca = bool(by_arm_item[("chimera_active", iid)]["correct"])
        if cs and cd:
            comp_both += 1
        elif cs and not cd:
            comp_ssm_only += 1
        elif (not cs) and cd:
            comp_dense_only += 1
        else:
            comp_neither += 1
        if ca and (not cs) and (not cd):
            super_additive_items.append(iid)

    # 3. Theorem 78 Split-Brain Continuation Shock & Cross-Tokenizer Seam Analysis
    def collect_splices(arm_name: str) -> list[dict[str, Any]]:
        out = []
        for iid in item_ids:
            r = by_arm_item[(arm_name, iid)]
            for sp in r["splices"]:
                rec = dict(sp)
                rec["item_id"] = iid
                rec["arm"] = arm_name
                rec["item_correct"] = bool(r["correct"])
                rec["ssm_correct"] = bool(by_arm_item[("standalone_ssm", iid)]["correct"])
                out.append(rec)
        return out

    act_splices = collect_splices("chimera_active")
    rnd_splices = collect_splices("chimera_random_ctrl")
    all_splices = act_splices + rnd_splices

    def shock_stats(sp_list: list[dict[str, Any]], label_seed: int) -> dict[str, Any]:
        valid = [s for s in sp_list if s.get("shock_delta_phi4") is not None]
        dphi = [float(s["shock_delta_phi4"]) for s in valid]
        dent = [float(s["shock_delta_entropy_bits"]) for s in valid]
        surp = [float(s["surprisal_excess_bits"]) for s in sp_list]
        dis = [1.0 if s["pivot_disagreed"] else 0.0 for s in sp_list]
        dis_strip = [1.0 if s["pivot_disagreed_stripped"] else 0.0 for s in sp_list]
        in_top16 = [1.0 if s["donor_in_ssm_top16"] else 0.0 for s in sp_list]
        w3_phi = [float(s["reentry_window3_mean_phi4"]) for s in valid if s.get("reentry_window3_mean_phi4") is not None]
        re0_phi = [float(s["reentry_phi4"]) for s in valid]
        return {
            "n_splices": len(sp_list),
            "n_with_reentry": len(valid),
            "mean_shock_delta_phi4": round(statistics.fmean(dphi), 5) if dphi else 0.0,
            "median_shock_delta_phi4": round(statistics.median(dphi), 5) if dphi else 0.0,
            "shock_delta_phi4_bca_95ci": bca_ci_mean(dphi, seed=label_seed),
            "shock_delta_phi4_perm_p": round(paired_sign_flip_perm_p(dphi, seed=label_seed + 1), 6),
            "mean_shock_delta_entropy_bits": round(statistics.fmean(dent), 5) if dent else 0.0,
            "median_shock_delta_entropy_bits": round(statistics.median(dent), 5) if dent else 0.0,
            "shock_delta_entropy_perm_p": round(paired_sign_flip_perm_p(dent, seed=label_seed + 2), 6),
            "mean_surprisal_excess_bits": round(statistics.fmean(surp), 5) if surp else 0.0,
            "pivot_disagreement_rate": round(statistics.fmean(dis), 4) if dis else 0.0,
            "pivot_disagreement_stripped_rate": round(statistics.fmean(dis_strip), 4) if dis_strip else 0.0,
            "donor_in_ssm_top16_rate": round(statistics.fmean(in_top16), 4) if in_top16 else 0.0,
            "mean_reentry_tok0_phi4": round(statistics.fmean(re0_phi), 5) if re0_phi else 0.0,
            "mean_reentry_window3_phi4": round(statistics.fmean(w3_phi), 5) if w3_phi else 0.0,
        }

    # Stratified shock tests
    valid_all = [s for s in all_splices if s.get("shock_delta_phi4") is not None]
    dis_yes_phi = [float(s["shock_delta_phi4"]) for s in valid_all if s["pivot_disagreed"]]
    dis_no_phi = [float(s["shock_delta_phi4"]) for s in valid_all if not s["pivot_disagreed"]]
    wb_false_phi = [float(s["shock_delta_phi4"]) for s in valid_all if not s["is_word_boundary"]]
    wb_true_phi = [float(s["shock_delta_phi4"]) for s in valid_all if s["is_word_boundary"]]
    wb_false_ent = [float(s["shock_delta_entropy_bits"]) for s in valid_all if not s["is_word_boundary"]]
    wb_true_ent = [float(s["shock_delta_entropy_bits"]) for s in valid_all if s["is_word_boundary"]]
    act_phi = [float(s["shock_delta_phi4"]) for s in act_splices if s.get("shock_delta_phi4") is not None]
    rnd_phi = [float(s["shock_delta_phi4"]) for s in rnd_splices if s.get("shock_delta_phi4") is not None]

    # Lexical prose vs numeric/operator gate breakdown (F42d)
    act_num = [s for s in act_splices if s["is_numeric_or_op_gate"]]
    act_lex = [s for s in act_splices if not s["is_numeric_or_op_gate"]]

    # Post-hoc forensic discovery: Exit-Seam Mid-Integer Guillotine (donor_text ending on digit vs delimiter)
    def fisher_exact_2x2_two_sided(a: int, b: int, c: int, d: int) -> float:
        r1, r2, c1, tot = a + b, c + d, a + c, a + b + c + d
        if tot == 0:
            return 1.0
        def hyp(x: int) -> float:
            return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(tot, c1)
        p_obs = hyp(a)
        lo, hi = max(0, c1 - r2), min(r1, c1)
        return min(1.0, math.fsum(hyp(x) for x in range(lo, hi + 1) if hyp(x) <= p_obs + 1e-12))

    digit_exit_phi = [float(s["shock_delta_phi4"]) for s in valid_all if (s.get("donor_text") or "")[-1:].isdigit()]
    alpha_exit_phi = [float(s["shock_delta_phi4"]) for s in valid_all if (s.get("donor_text") or "")[-1:].isalpha()]
    clean_exit_phi = [float(s["shock_delta_phi4"]) for s in valid_all if not ((s.get("donor_text") or "")[-1:].isalnum())]
    digit_exit_ent = [float(s["shock_delta_entropy_bits"]) for s in valid_all if (s.get("donor_text") or "")[-1:].isdigit()]
    clean_exit_ent = [float(s["shock_delta_entropy_bits"]) for s in valid_all if not ((s.get("donor_text") or "")[-1:].isalnum())]

    exit_break_stats: dict[str, Any] = {}
    pool_dig_brk = pool_dig_ok = pool_nod_brk = pool_nod_ok = 0
    for arm_name in ("chimera_active", "chimera_random_ctrl"):
        d_brk = d_ok = n_brk = n_ok = 0
        for iid in item_ids:
            if not by_arm_item[("standalone_ssm", iid)]["correct"]:
                continue
            cr = by_arm_item[(arm_name, iid)]
            has_dig = any((sp.get("donor_text") or "")[-1:].isdigit() for sp in cr["splices"])
            if has_dig:
                if cr["correct"]: d_ok += 1
                else: d_brk += 1
            else:
                if cr["correct"]: n_ok += 1
                else: n_brk += 1
        exit_break_stats[arm_name] = {
            "with_digit_exit_broken": d_brk,
            "with_digit_exit_total": d_brk + d_ok,
            "with_digit_exit_rate": round(d_brk / max(1, d_brk + d_ok), 4),
            "without_digit_exit_broken": n_brk,
            "without_digit_exit_total": n_brk + n_ok,
            "without_digit_exit_rate": round(n_brk / max(1, n_brk + n_ok), 4),
        }
        pool_dig_brk += d_brk
        pool_dig_ok += d_ok
        pool_nod_brk += n_brk
        pool_nod_ok += n_ok

    post_hoc_forensics: dict[str, Any] = {
        "note": "Post-hoc forensic root-cause dissection of F42a/F42b on the sealed untouched 200-trajectory telemetry (distinct from pre-registered H39.1-H39.4).",
        "mid_integer_guillotine_exit_seam": {
            "n_trailing_digit_exit": len(digit_exit_phi),
            "n_trailing_alpha_exit": len(alpha_exit_phi),
            "n_clean_delim_exit": len(clean_exit_phi),
            "digit_exit_mean_shock_delta_phi4": round(statistics.fmean(digit_exit_phi), 5) if digit_exit_phi else None,
            "alpha_exit_mean_shock_delta_phi4": round(statistics.fmean(alpha_exit_phi), 5) if alpha_exit_phi else None,
            "clean_exit_mean_shock_delta_phi4": round(statistics.fmean(clean_exit_phi), 5) if clean_exit_phi else None,
            "digit_exit_mean_shock_delta_entropy": round(statistics.fmean(digit_exit_ent), 5) if digit_exit_ent else None,
            "clean_exit_mean_shock_delta_entropy": round(statistics.fmean(clean_exit_ent), 5) if clean_exit_ent else None,
            "perm_p_digit_vs_clean_phi4": round(two_sample_perm_p(digit_exit_phi, clean_exit_phi, seed=SEED + 601), 6) if (digit_exit_phi and clean_exit_phi) else None,
            "ssm_solved_breakage_by_arm": exit_break_stats,
            "pooled_ssm_solved_with_digit_exit_broken": pool_dig_brk,
            "pooled_ssm_solved_with_digit_exit_total": pool_dig_brk + pool_dig_ok,
            "pooled_ssm_solved_without_digit_exit_broken": pool_nod_brk,
            "pooled_ssm_solved_without_digit_exit_total": pool_nod_brk + pool_nod_ok,
            "pooled_fisher_exact_two_sided_p": round(fisher_exact_2x2_two_sided(pool_dig_brk, pool_dig_ok, pool_nod_brk, pool_nod_ok), 6),
        },
    }

    # 4. Theorem 79 Compute & Wall-Clock Pareto Frontier
    s_per_tok_ssm = arm_summaries["standalone_ssm"]["mean_s_per_tok"]
    s_per_tok_dense = arm_summaries["standalone_dense"]["mean_s_per_tok"]
    gamma_emp = s_per_tok_dense / max(1e-9, s_per_tok_ssm)
    rho_act = arm_summaries["chimera_active"]["global_donor_fraction_rho"]
    kappa_tok_beta0 = (1.0 + rho_act * (gamma_emp - 1.0)) / max(1e-9, gamma_emp)
    mu_tok_beta0 = 1.0 + rho_act * (gamma_emp - 1.0)
    kappa_wall_real = arm_summaries["chimera_active"]["mean_wall_s"] / max(1e-9, arm_summaries["standalone_dense"]["mean_wall_s"])
    mu_wall_real = arm_summaries["chimera_active"]["mean_wall_s"] / max(1e-9, arm_summaries["standalone_ssm"]["mean_wall_s"])

    # Empirical per-handoff sync overhead beta_hat (in SSM-token equivalents)
    # C_chim_wall = ssm_toks * c_S + donor_toks * c_D + total_splices * c_sync
    tot_wall_act = arm_summaries["chimera_active"]["total_wall_s"]
    exp_no_sync_wall = (
        arm_summaries["chimera_active"]["ssm_tokens"] * s_per_tok_ssm
        + arm_summaries["chimera_active"]["donor_tokens"] * s_per_tok_dense
    )
    tot_splices_act = max(1, arm_summaries["chimera_active"]["total_splices"])
    sync_s_per_handoff = (tot_wall_act - exp_no_sync_wall) / tot_splices_act
    beta_hat = sync_s_per_handoff / max(1e-9, s_per_tok_ssm)
    rho_star_emp = (gamma_emp - 1.0) / max(1e-9, (gamma_emp - 1.0) + max(0.0, beta_hat) / K_SPLICE)

    # 5. Evaluate Pre-Registered Hypotheses H39.1 - H39.4 honestly
    p_as = pairs["active_vs_ssm"]
    p_ar = pairs["active_vs_random"]
    h39_1_pass = bool(
        p_as["net_a_minus_b"] > 0
        and rho_act < 0.20
    )
    h39_1_stat_sig = bool(p_as["net_a_minus_b"] > 0 and p_as["mcnemar_exact_two_sided_p"] < 0.05)

    # Losses on SSM-correct items
    act_losses_on_ssm_ok = p_as["b_wins_a_loses"]
    rnd_losses_on_ssm_ok = pairs["random_vs_ssm"]["b_wins_a_loses"]
    h39_2_pass = bool(
        p_ar["net_a_minus_b"] > 0
        or (p_ar["net_a_minus_b"] >= 0 and act_losses_on_ssm_ok < rnd_losses_on_ssm_ok)
    )

    all_shock = shock_stats(all_splices, SEED + 100)
    act_shock = shock_stats(act_splices, SEED + 200)
    rnd_shock = shock_stats(rnd_splices, SEED + 300)
    h39_3_pass = bool(
        all_shock["mean_shock_delta_phi4"] > 0.0 and all_shock["shock_delta_phi4_perm_p"] < 0.05
    )
    h39_4_pass = bool(kappa_tok_beta0 < 1.0)

    # 6. Counterexamples F42a-F42d (strictly grounded in measured rows)
    counterexamples = [
        {
            "id": "F42a",
            "title": "Split-Brain Token Rejection and Collateral Breakage on SSM-Solved Items",
            "observed": True if (act_losses_on_ssm_ok > 0 or rnd_losses_on_ssm_ok > 0 or all_shock["mean_shock_delta_phi4"] > 0) else False,
            "active_ssm_breakages": act_losses_on_ssm_ok,
            "active_breakage_ids": p_as["b_win_ids"],
            "random_ssm_breakages": rnd_losses_on_ssm_ok,
            "random_breakage_ids": pairs["random_vs_ssm"]["b_win_ids"],
            "pooled_mean_shock_delta_phi4": all_shock["mean_shock_delta_phi4"],
            "pooled_mean_shock_delta_entropy_bits": all_shock["mean_shock_delta_entropy_bits"],
            "pooled_shock_perm_p": all_shock["shock_delta_phi4_perm_p"],
        },
        {
            "id": "F42b",
            "title": "Cross-Tokenizer Mid-Word / Mid-Number BPE Seam Amplification",
            "n_mid_word_seams": len(wb_false_phi),
            "n_clean_boundaries": len(wb_true_phi),
            "mid_word_mean_shock_delta_phi4": round(statistics.fmean(wb_false_phi), 5) if wb_false_phi else None,
            "clean_boundary_mean_shock_delta_phi4": round(statistics.fmean(wb_true_phi), 5) if wb_true_phi else None,
            "mid_word_mean_shock_delta_entropy": round(statistics.fmean(wb_false_ent), 5) if wb_false_ent else None,
            "clean_boundary_mean_shock_delta_entropy": round(statistics.fmean(wb_true_ent), 5) if wb_true_ent else None,
            "perm_p_phi4": round(two_sample_perm_p(wb_false_phi, wb_true_phi, seed=SEED + 401), 6) if (wb_false_phi and wb_true_phi) else None,
            "perm_p_entropy": round(two_sample_perm_p(wb_false_ent, wb_true_ent, seed=SEED + 402), 6) if (wb_false_ent and wb_true_ent) else None,
        },
        {
            "id": "F42c",
            "title": "Stateless HTTP Prefix Re-Prefill Wall-Clock Overhead Erosion (Theorem 79)",
            "gamma_emp_dense_to_ssm": round(gamma_emp, 4),
            "donor_fraction_rho": rho_act,
            "ideal_token_cost_ratio_kappa_beta0": round(kappa_tok_beta0, 4),
            "real_wall_clock_ratio_kappa_wall": round(kappa_wall_real, 4),
            "inferred_sync_s_per_handoff": round(sync_s_per_handoff, 4),
            "inferred_beta_ssm_tok_equiv": round(beta_hat, 3),
            "thm79_breakeven_rho_star": round(rho_star_emp, 4),
            "wall_clock_slower_than_ideal": bool(kappa_wall_real > kappa_tok_beta0),
        },
        {
            "id": "F42d",
            "title": "Lexical-Prose Ambiguity Hijacking of Fixed Splice Budget B_MAX",
            "total_active_splices": len(act_splices),
            "lexical_prose_splices": len(act_lex),
            "numeric_or_op_splices": len(act_num),
            "lexical_prose_fraction": round(len(act_lex) / max(1, len(act_splices)), 4),
            "items_hitting_bmax_cap": sum(1 for iid in item_ids if by_arm_item[("chimera_active", iid)]["n_splices"] >= B_MAX),
        },
    ]

    pdoc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "contract": "omr-entry039-chimera-splicing/v1.0",
        "entry": "039",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "benchmark": {
            "path": "benchmarks/external_gsm8k_50_v1.jsonl",
            "n_items": n,
            "sha384": file_sha384(BENCH_PATH),
        },
        "models": {
            "host_ssm": SSM_MODEL,
            "donor_dense": DENSE_MODEL,
        },
        "frozen_hyperparameters": {
            "tau": TAU,
            "phi_crit": PHI_CRIT,
            "k_splice": K_SPLICE,
            "b_max": B_MAX,
            "cooldown": COOLDOWN,
            "min_prefix_toks": MIN_PREFIX_TOKS,
            "max_tokens": MAX_TOKENS,
            "top_logprobs": TOP_LOGPROBS,
            "temperature": 0.0,
        },
        "proofs": {
            "file": "evidence/entry039_chimera_splicing_proofs_v1.json",
            "proofs_sha384": pdoc["proofs_sha384"],
            "cumulative_omr_proofs": pdoc["cumulative_omr_proofs"],
            "all_zero_residual": pdoc["all_zero_residual"],
        },
        "total_trajectories": len(rows),
        "arm_summaries": arm_summaries,
        "pairwise_mcnemar": pairs,
        "species_complementarity": {
            "both_ssm_and_dense_correct": comp_both,
            "ssm_only_correct": comp_ssm_only,
            "dense_only_correct": comp_dense_only,
            "neither_correct": comp_neither,
            "oracle_union_accuracy": round((comp_both + comp_ssm_only + comp_dense_only) / n, 4),
            "chimera_super_additive_count": len(super_additive_items),
            "chimera_super_additive_ids": super_additive_items,
        },
        "hypotheses": {
            "H39_1_active_chimera_lift_vs_ssm": {
                "passed_directional": h39_1_pass,
                "stat_sig_p_lt_0_05": h39_1_stat_sig,
                "ssm_acc": arm_summaries["standalone_ssm"]["accuracy"],
                "active_acc": arm_summaries["chimera_active"]["accuracy"],
                "dense_acc": arm_summaries["standalone_dense"]["accuracy"],
                "wins_losses": [p_as["a_wins_b_loses"], p_as["b_wins_a_loses"]],
                "net_flips": p_as["net_a_minus_b"],
                "mcnemar_p": p_as["mcnemar_exact_two_sided_p"],
                "p_holm": p_as["p_holm"],
                "donor_fraction_rho": rho_act,
            },
            "H39_2_active_dominates_matched_random_ctrl": {
                "passed_directional": h39_2_pass,
                "active_acc": arm_summaries["chimera_active"]["accuracy"],
                "random_acc": arm_summaries["chimera_random_ctrl"]["accuracy"],
                "wins_losses": [p_ar["a_wins_b_loses"], p_ar["b_wins_a_loses"]],
                "net_flips": p_ar["net_a_minus_b"],
                "mcnemar_p": p_ar["mcnemar_exact_two_sided_p"],
                "p_holm": p_ar["p_holm"],
                "active_collateral_breakages": act_losses_on_ssm_ok,
                "random_collateral_breakages": rnd_losses_on_ssm_ok,
            },
            "H39_3_split_brain_continuation_shock": {
                "passed_shock_detected": h39_3_pass,
                "pooled": all_shock,
                "chimera_active": act_shock,
                "chimera_random_ctrl": rnd_shock,
                "disagree_vs_agree_shock_phi4": {
                    "n_disagree": len(dis_yes_phi),
                    "mean_disagree": round(statistics.fmean(dis_yes_phi), 5) if dis_yes_phi else None,
                    "n_agree": len(dis_no_phi),
                    "mean_agree": round(statistics.fmean(dis_no_phi), 5) if dis_no_phi else None,
                    "perm_p": round(two_sample_perm_p(dis_yes_phi, dis_no_phi, seed=SEED + 501), 6) if (dis_yes_phi and dis_no_phi) else None,
                },
                "random_vs_active_shock_phi4": {
                    "mean_random": round(statistics.fmean(rnd_phi), 5) if rnd_phi else None,
                    "mean_active": round(statistics.fmean(act_phi), 5) if act_phi else None,
                    "perm_p": round(two_sample_perm_p(rnd_phi, act_phi, seed=SEED + 502), 6) if (rnd_phi and act_phi) else None,
                },
            },
            "H39_4_compute_pareto_vs_http_reprefill": {
                "passed_ideal_token_pareto": h39_4_pass,
                "gamma_emp": round(gamma_emp, 4),
                "donor_fraction_rho": rho_act,
                "kappa_tok_beta0": round(kappa_tok_beta0, 4),
                "mu_tok_beta0": round(mu_tok_beta0, 4),
                "kappa_wall_real": round(kappa_wall_real, 4),
                "mu_wall_real": round(mu_wall_real, 4),
                "inferred_sync_s_per_handoff": round(sync_s_per_handoff, 4),
                "inferred_beta_ssm_tok_equiv": round(beta_hat, 3),
                "thm79_breakeven_rho_star": round(rho_star_emp, 4),
                "wall_clock_beats_dense": bool(kappa_wall_real < 1.0),
            },
        },
        "counterexamples": counterexamples,
        "post_hoc_forensics": post_hoc_forensics,
        "constitutional": CONSTITUTIONAL_INVARIANTS,
    }
    report["report_sha384"] = canonical_sha384(report)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Entry 039 Mid-Sentence Chimera Splicing experiment")
    ap.add_argument("--limit", type=int, default=50, help="Number of GSM8K items (default 50 = full pre-registered set)")
    ap.add_argument("--analyze-only", action="store_true", help="Recompute sealed report from existing telemetry JSONL")
    args = ap.parse_args()

    items = [json.loads(ln) for ln in BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()][: args.limit]
    assert len(items) == args.limit

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if OUT_TELEM.is_file():
        for ln in OUT_TELEM.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing[(rec["arm"], rec["item_id"])] = rec

    if not args.analyze_only:
        OUT_TELEM.parent.mkdir(parents=True, exist_ok=True)
        # Warm both models so item 1 timing isn't skewed by cold load
        print("[WARMUP] Co-loading Host SSM + Donor Dense in Ollama...", flush=True)
        ollama_generate_sync(SSM_MODEL, "1+1=", 1)
        ollama_generate_sync(DENSE_MODEL, "1+1=", 1)

        with OUT_TELEM.open("a", encoding="utf-8") as fout:
            for idx, it in enumerate(items):
                iid = it["item_id"]
                q = it["question"]
                gold = str(it["gold_answer"])

                def ensure_arm(arm_name: str, fn) -> dict[str, Any]:
                    key = (arm_name, iid)
                    if key in existing:
                        return existing[key]
                    res = fn()
                    row = {
                        "entry": "039",
                        "item_idx": idx,
                        "item_id": iid,
                        "arm": arm_name,
                        "gold_answer": gold,
                        "correct": answers_equal(res["pred_answer"], gold),
                        **res,
                    }
                    fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                    fout.flush()
                    existing[key] = row
                    return row

                r1 = ensure_arm("standalone_ssm", lambda: run_standalone_arm(SSM_MODEL, q))
                r2 = ensure_arm("standalone_dense", lambda: run_standalone_arm(DENSE_MODEL, q))
                r3 = ensure_arm("chimera_active", lambda: run_chimera_arm(q, mode="active"))
                rand_pos = sample_random_splice_positions(idx, r3["n_splices"], r1["total_tokens"])
                r4 = ensure_arm("chimera_random_ctrl", lambda: run_chimera_arm(q, mode="random", random_positions=rand_pos))

                done_n = idx + 1
                s1 = sum(1 for j in range(done_n) if existing[("standalone_ssm", items[j]["item_id"])]["correct"])
                s2 = sum(1 for j in range(done_n) if existing[("standalone_dense", items[j]["item_id"])]["correct"])
                s3 = sum(1 for j in range(done_n) if existing[("chimera_active", items[j]["item_id"])]["correct"])
                s4 = sum(1 for j in range(done_n) if existing[("chimera_random_ctrl", items[j]["item_id"])]["correct"])
                print(
                    f"[{done_n:2d}/{len(items)}] {iid} gold={gold:>6s} | "
                    f"SSM={int(r1['correct'])}({r1['total_tokens']}t,{r1['wall_s']:.1f}s) "
                    f"Dense={int(r2['correct'])}({r2['total_tokens']}t,{r2['wall_s']:.1f}s) "
                    f"Act={int(r3['correct'])}(m={r3['n_splices']},{r3['wall_s']:.1f}s) "
                    f"Rnd={int(r4['correct'])}(m={r4['n_splices']},{r4['wall_s']:.1f}s) | "
                    f"Cum: SSM {s1}/{done_n} Dense {s2}/{done_n} Act {s3}/{done_n} Rnd {s4}/{done_n}",
                    flush=True,
                )

    all_rows = [existing[(arm, it["item_id"])] for it in items for arm in ("standalone_ssm", "standalone_dense", "chimera_active", "chimera_random_ctrl")]
    # Rewrite clean deduplicated JSONL in deterministic order
    OUT_TELEM.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in all_rows) + "\n", encoding="utf-8")
    report = analyze_and_seal(items, all_rows)
    print("\n=== ENTRY 039 SEALED REPORT SUMMARY ===")
    for arm, st in report["arm_summaries"].items():
        print(
            f"  {arm:22s}: {st['correct_count']:2d}/{st['n_items']} ({st['accuracy']*100:5.1f}%, CI {st['accuracy_bca_95ci']}) | "
            f"rho={st['global_donor_fraction_rho']:.3f} | wall={st['mean_wall_s']:.2f}s | tok={st['mean_tokens']:.1f}"
        )
    print("  Active vs SSM:   ", report["pairwise_mcnemar"]["active_vs_ssm"]["a_wins_b_loses"], ":", report["pairwise_mcnemar"]["active_vs_ssm"]["b_wins_a_loses"], "p=", report["pairwise_mcnemar"]["active_vs_ssm"]["mcnemar_exact_two_sided_p"])
    print("  Active vs Random:", report["pairwise_mcnemar"]["active_vs_random"]["a_wins_b_loses"], ":", report["pairwise_mcnemar"]["active_vs_random"]["b_wins_a_loses"], "p=", report["pairwise_mcnemar"]["active_vs_random"]["mcnemar_exact_two_sided_p"])
    print("  Pooled Shock:    ", report["hypotheses"]["H39_3_split_brain_continuation_shock"]["pooled"])
    print("  Theorem 79:      ", report["hypotheses"]["H39_4_compute_pareto_vs_http_reprefill"])
    print("  report_sha384:   ", report["report_sha384"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
