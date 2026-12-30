#!/usr/bin/env python3
"""Entry 040 Experiment Runner: Curing F42b (Mid-Integer Guillotine) & F42d
(Lexical-Prose Hijacking) via Lexeme-Complete, Clause-Gated Chimera Splicing.

Executes 175 live multi-sentence GSM8K trajectories across two distinct Hybrid
Mamba-2 SSM architectures strictly adhering to PREREGISTRATION.md:
  Track A (Granite-4.0-H-Micro 3.2B <-> Ministral-3 8B, N = 50 GSM8K):
    - A1_lexeme_complete_k3_8:    1-factor causal ablation of F42b (clean entry +
                                  lexeme-complete delimiter exit k=3..8)
    - A2_clause_complete_calc_v2: combined F42b + F42d cure (clean entry + calc/clause
                                  pivot gate + clause-complete horizon k=4..18, B_max=2)
  Track B (Unseen NVIDIA Nemotron-3-Nano 4B <-> Ministral-3 8B, N = 25 GSM8K):
    - B0_nemotron_standalone_ssm: solo NVIDIA Mamba-2 SSM baseline
    - B1_nemotron_naive_k3:       Entry 039 fixed k=3 protocol (replicates F42b)
    - B2_nemotron_clause_complete_v2: zero-retuning transfer of A2

Pairs Track A directly against Entry 039 sealed baselines (SSM 38/50, Dense 48/50,
Entry 039 Active Naive k=3 34/50) and seals SHA-384 evidence JSON + telemetry JSONL.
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
E039_TELEM = REPO_ROOT / "evidence" / "entry039_chimera_splicing_telemetry_v1.jsonl"
E039_REPORT = REPO_ROOT / "evidence" / "entry039_chimera_splicing_report_v1.json"
PROOFS_PATH = REPO_ROOT / "evidence" / "entry040_lexeme_complete_chimera_proofs_v1.json"
OUT_TELEM = REPO_ROOT / "evidence" / "entry040_lexeme_complete_chimera_telemetry_v1.jsonl"
OUT_REPORT = REPO_ROOT / "evidence" / "entry040_lexeme_complete_chimera_report_v1.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
GRANITE_SSM = "hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M"
NEMOTRON_SSM = "nemotron-3-nano:4b"
DENSE_MODEL = "ministral-3:8b"

SEED = 20261240
TAU = 0.12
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
    m = HASH_NUM_RE.search(text)
    if m:
        return f"{m.group(1)}{m.group(2)}".replace(",", ""), "hash_marker"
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
    return dp is not None and dg is not None and dp == dg


def token_simplex_metrics(lp_entry: dict[str, Any]) -> dict[str, Any]:
    tops = lp_entry.get("top_logprobs") or []
    if not tops:
        tok = str(lp_entry.get("token", ""))
        lp = float(lp_entry.get("logprob", 0.0))
        tops = [{"token": tok, "logprob": lp}]
    probs = [
        (str(item.get("token", "")), min(1.0, max(0.0, math.exp(float(item.get("logprob", -30.0))))))
        for item in tops
    ]
    probs.sort(key=lambda x: x[1], reverse=True)
    total_p = sum(p for _, p in probs)
    rem = max(0.0, 1.0 - total_p)

    a_tau = sum(1 for _, p in probs if p > TAU)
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


def is_clean_entry_boundary(prefix_text: str) -> bool:
    if not prefix_text:
        return True
    return prefix_text[-1] in " \t\n(=+-*/:,.$"


def is_lexeme_complete_exit(text: str) -> bool:
    if not text:
        return False
    if ANSWER_LINE_DONE_RE.search(text):
        return True
    if text[-1] in " \t\n,;:!?)]}":
        return True
    if len(text) >= 2 and text[-1] == "." and not text[-2].isdigit():
        return True
    return False


def is_clause_complete_exit(text: str, n_tok: int) -> bool:
    if not text:
        return False
    if ANSWER_LINE_DONE_RE.search(text):
        return True
    if "\n" in text or text.endswith(". "):
        return True
    if len(text) >= 2 and text[-1] == "." and not text[-2].isdigit():
        return True
    if n_tok >= 14 and is_lexeme_complete_exit(text):
        return True
    return False


def is_calc_or_clause_pivot(prefix_text: str, metrics: dict[str, Any]) -> bool:
    if metrics["is_numeric_or_op"]:
        return True
    stripped = prefix_text.rstrip(" \t")
    if not stripped:
        return True
    return stripped[-1] in ".\n=:"


def ollama_unload(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_URL,
            data=json.dumps({"model": model, "prompt": "", "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=20).read()
    except Exception:
        pass


def ollama_donor_stream(
    prompt: str,
    full_prefix_generated: str,
    mode: str,
    k_min: int,
    k_max: int,
    rem_budget: int,
) -> tuple[str, list[dict[str, Any]], float, str]:
    """Deterministic zero-abort synchronous donor call (exact prefix slice on T=0.0)."""
    t0 = time.perf_counter()
    cap = min(k_max, max(1, rem_budget))
    body = {
        "model": DENSE_MODEL,
        "prompt": prompt + full_prefix_generated,
        "raw": True,
        "stream": False,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "options": {
            "temperature": 0.0,
            "num_predict": int(cap),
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
    data: dict[str, Any] = {}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0)

    raw_lps = data.get("logprobs") or []
    donor_text = ""
    donor_lps: list[dict[str, Any]] = []
    done_reason = str(data.get("done_reason", "cap_reached"))
    for lp_entry in raw_lps:
        donor_lps.append(lp_entry)
        donor_text += str(lp_entry.get("token", ""))
        n_t = len(donor_lps)
        if ANSWER_LINE_DONE_RE.search(full_prefix_generated + donor_text):
            done_reason = "answer_line_complete"
            break
        if mode == "fixed_k" and n_t >= k_min:
            done_reason = "fixed_k"
            break
        if mode == "lexeme" and n_t >= k_min and is_lexeme_complete_exit(donor_text):
            done_reason = "lexeme_complete"
            break
        if mode == "clause" and n_t >= k_min and is_clause_complete_exit(donor_text, n_t):
            done_reason = "clause_complete"
            break
        if n_t >= cap:
            done_reason = "k_max_cap"
            break
    dt = time.perf_counter() - t0
    return donor_text, donor_lps, dt, done_reason


def run_standalone_ssm(model: str, question: str) -> dict[str, Any]:
    base_prompt = build_prompt(question)
    t0 = time.perf_counter()
    body = {
        "model": model,
        "prompt": base_prompt,
        "raw": True,
        "stream": False,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "options": {"temperature": 0.0, "num_predict": MAX_TOKENS, "seed": SEED, "stop": STOP_SEQS},
        "keep_alive": "15m",
    }
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    data: dict[str, Any] = {}
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.load(resp)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0)
    generated = ""
    phi4s: list[float] = []
    ents: list[float] = []
    done_reason = str(data.get("done_reason", "done"))
    for lp_entry in (data.get("logprobs") or []):
        m = token_simplex_metrics(lp_entry)
        generated += m["token"]
        phi4s.append(m["phi4"])
        ents.append(m["entropy_bits"])
        if ANSWER_LINE_DONE_RE.search(generated):
            done_reason = "answer_line_complete"
            break
    dt = time.perf_counter() - t0
    pred_str, parse_mode = parse_answer(generated)
    n_tok = len(phi4s)
    return {
        "response_text": generated,
        "pred_answer": pred_str,
        "parse_mode": parse_mode,
        "total_tokens": n_tok,
        "ssm_tokens": n_tok,
        "donor_tokens": 0,
        "donor_fraction": 0.0,
        "wall_s": round(dt, 4),
        "donor_wall_s": 0.0,
        "s_per_tok": round(dt / max(1, n_tok), 5),
        "mean_phi4": round(statistics.fmean(phi4s), 5) if phi4s else 0.0,
        "median_phi4": round(statistics.median(phi4s), 5) if phi4s else 0.0,
        "mean_entropy_bits": round(statistics.fmean(ents), 5) if ents else 0.0,
        "median_entropy_bits": round(statistics.median(ents), 5) if ents else 0.0,
        "splices": [],
        "n_splices": 0,
        "done_reason": done_reason,
    }


def run_chimera_protocol(
    host_model: str,
    question: str,
    protocol: str,
) -> dict[str, Any]:
    """Run one of three pre-registered chimera protocols:
      - 'naive_k3':  Entry 039 baseline (Phi_crit=0.62, k=3 fixed, B_max=4, cooldown=12, no boundary guard)
      - 'lexeme_v2': A1 (Phi_crit=0.62, clean entry, lexeme exit k=3..8, B_max=4, cooldown=12)
      - 'clause_v2': A2 / B2 (Phi_crit=0.70, clean entry, calc/clause gate, clause exit k=4..18, B_max=2, cooldown=14)
    """
    if protocol == "naive_k3":
        phi_crit, b_max, cooldown, min_pref = 0.62, 4, 12, 2
        require_clean_entry, require_calc_pivot = False, False
        donor_mode, k_min, k_max = "fixed_k", 3, 3
    elif protocol == "lexeme_v2":
        phi_crit, b_max, cooldown, min_pref = 0.62, 4, 12, 2
        require_clean_entry, require_calc_pivot = True, False
        donor_mode, k_min, k_max = "lexeme", 3, 8
    elif protocol == "clause_v2":
        phi_crit, b_max, cooldown, min_pref = 0.70, 2, 14, 2
        require_clean_entry, require_calc_pivot = True, True
        donor_mode, k_min, k_max = "clause", 4, 18
    else:
        raise ValueError(f"Unknown protocol {protocol}")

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
        # Synchronous chunked generation (zero TCP mid-stream aborts on Ollama -np 1)
        chunk_sz = min(20, rem_budget)
        body = {
            "model": host_model,
            "prompt": base_prompt + generated,
            "raw": True,
            "stream": False,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "options": {"temperature": 0.0, "num_predict": chunk_sz, "seed": SEED, "stop": STOP_SEQS},
            "keep_alive": "15m",
        }
        req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
        spliced = False
        finished = False
        break_metrics: dict[str, Any] = {}
        data: dict[str, Any] = {}
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.load(resp)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2.0)

        lps = data.get("logprobs") or []
        if not lps:
            done_reason = str(data.get("done_reason", "empty"))
            finished = True
        else:
            for lp_entry in lps:
                m = token_simplex_metrics(lp_entry)

                should_splice = False
                if (
                    len(splices) < b_max
                    and ssm_toks >= min_pref
                    and (ssm_toks - last_splice_ssm_tok) >= cooldown
                    and m["a_tau"] >= 2
                    and m["phi4"] <= phi_crit
                ):
                    clean_ent = is_clean_entry_boundary(generated)
                    calc_piv = is_calc_or_clause_pivot(generated, m)
                    if (not require_clean_entry or clean_ent) and (not require_calc_pivot or calc_piv):
                        should_splice = True

                if should_splice:
                    finalize_pending_reentry()
                    spliced = True
                    break_metrics = m
                    break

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
                    finished = True
                    break
                if total_toks >= MAX_TOKENS:
                    done_reason = "max_tokens"
                    finished = True
                    break

            if (not spliced) and (not finished) and str(data.get("done_reason", "")) == "stop":
                done_reason = "stop"
                finished = True

        if spliced:
            word_boundary = is_clean_entry_boundary(generated)
            calc_pivot = is_calc_or_clause_pivot(generated, break_metrics)
            d_text, d_lps, d_wall, d_reason = ollama_donor_stream(
                base_prompt, generated, donor_mode, k_min, k_max, MAX_TOKENS - total_toks
            )
            donor_wall_total += d_wall
            d_metrics = [token_simplex_metrics(lp) for lp in d_lps]
            d_toks_list = [dm["token"] for dm in d_metrics]
            d_tok0 = d_toks_list[0] if d_toks_list else ""

            ssm_top_map = break_metrics["top_map"]
            in_top16 = d_tok0 in ssm_top_map
            if in_top16:
                q_host = max(1e-9, float(ssm_top_map[d_tok0]))
            else:
                q_host = max(1e-9, min(break_metrics["min_top_p"], max(1e-9, break_metrics["residual_mass"])))
            p0_host = max(1e-9, float(break_metrics["p1"]))
            surprisal_excess = max(0.0, math.log2(p0_host / q_host))

            splice_rec: dict[str, Any] = {
                "splice_idx": len(splices),
                "pos_total_tok": total_toks,
                "pos_ssm_tok": ssm_toks,
                "prefix_tail": generated[-24:],
                "is_word_boundary": word_boundary,
                "is_calc_or_clause_pivot": calc_pivot,
                "is_numeric_or_op_gate": break_metrics["is_numeric_or_op"],
                "ssm_gate_a_tau": break_metrics["a_tau"],
                "ssm_gate_phi4": round(break_metrics["phi4"], 5),
                "ssm_gate_entropy_bits": round(break_metrics["entropy_bits"], 5),
                "ssm_top1_token": break_metrics["top1_tok"],
                "donor_tokens": d_toks_list,
                "donor_text": d_text,
                "donor_n_tokens": len(d_toks_list),
                "donor_stop_reason": d_reason,
                "donor_ends_on_digit": bool(d_text and d_text[-1].isdigit()),
                "donor_is_lexeme_complete": is_lexeme_complete_exit(d_text),
                "donor_wall_s": round(d_wall, 4),
                "surprisal_excess_bits": round(surprisal_excess, 5),
                "pivot_disagreed": bool(d_tok0 != break_metrics["top1_tok"]),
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

            if not d_text or ANSWER_LINE_DONE_RE.search(generated):
                done_reason = "donor_finished_answer"
                break
            if total_toks >= MAX_TOKENS:
                done_reason = "max_tokens"
                break
            continue

        if finished:
            break

    finalize_pending_reentry()
    wall_s = time.perf_counter() - t_start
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
        "mean_entropy_bits": round(statistics.fmean(all_ssm_ent), 5) if all_ssm_ent else 0.0,
        "median_entropy_bits": round(base_med_ent, 5),
        "splices": splices,
        "n_splices": len(splices),
        "done_reason": done_reason,
    }


# ---------- Exact statistical helpers ----------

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
    p = min(1.0 - 1e-12, max(1e-12, p))
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1.0 - 0.02425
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
    ge = sum(1 for _ in range(n_perm) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)) >= obs - 1e-12)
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
        if abs(statistics.fmean(pool[:na]) - statistics.fmean(pool[na:])) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def summarize_arm(arm_rows: list[dict[str, Any]], seed_off: int) -> dict[str, Any]:
    n = len(arm_rows)
    correct_vec = [1.0 if r["correct"] else 0.0 for r in arm_rows]
    tot_toks = sum(r["total_tokens"] for r in arm_rows)
    ssm_toks = sum(r["ssm_tokens"] for r in arm_rows)
    don_toks = sum(r["donor_tokens"] for r in arm_rows)
    walls = [r["wall_s"] for r in arm_rows]
    all_sp = [sp for r in arm_rows for sp in r["splices"]]
    valid_sp = [sp for sp in all_sp if sp.get("shock_delta_phi4") is not None]
    dphi = [float(sp["shock_delta_phi4"]) for sp in valid_sp]
    dent = [float(sp["shock_delta_entropy_bits"]) for sp in valid_sp]
    dig_exits = sum(1 for sp in all_sp if (sp.get("donor_text") or "")[-1:].isdigit())
    lex_exits = sum(1 for sp in all_sp if is_lexeme_complete_exit(sp.get("donor_text") or ""))
    spans = [int(sp["donor_n_tokens"]) for sp in all_sp if sp.get("donor_n_tokens") is not None]
    return {
        "n_items": n,
        "correct_count": int(sum(correct_vec)),
        "accuracy": round(statistics.fmean(correct_vec), 4),
        "accuracy_bca_95ci": bca_ci_mean(correct_vec, seed=SEED + seed_off),
        "total_tokens": tot_toks,
        "mean_tokens": round(tot_toks / max(1, n), 2),
        "ssm_tokens": ssm_toks,
        "donor_tokens": don_toks,
        "global_donor_fraction_rho": round(don_toks / max(1, tot_toks), 5),
        "total_splices": len(all_sp),
        "mean_splices_per_item": round(len(all_sp) / max(1, n), 3),
        "mean_splice_span_k": round(statistics.fmean(spans), 3) if spans else 0.0,
        "trailing_digit_exits": dig_exits,
        "lexeme_complete_exits": lex_exits,
        "mean_wall_s": round(statistics.fmean(walls), 3),
        "total_wall_s": round(sum(walls), 2),
        "mean_shock_delta_phi4": round(statistics.fmean(dphi), 5) if dphi else 0.0,
        "median_shock_delta_phi4": round(statistics.median(dphi), 5) if dphi else 0.0,
        "shock_delta_phi4_perm_p": round(paired_sign_flip_perm_p(dphi, seed=SEED + seed_off + 10), 6) if dphi else 1.0,
        "mean_shock_delta_entropy_bits": round(statistics.fmean(dent), 5) if dent else 0.0,
        "shock_delta_entropy_perm_p": round(paired_sign_flip_perm_p(dent, seed=SEED + seed_off + 20), 6) if dent else 1.0,
    }


def pair_mcnemar(rows_a: dict[str, dict[str, Any]], rows_b: dict[str, dict[str, Any]], ids: list[str], a_lbl: str, b_lbl: str) -> dict[str, Any]:
    b1 = oa = ob = b0 = 0
    oa_ids, ob_ids = [], []
    for iid in ids:
        ca, cb = bool(rows_a[iid]["correct"]), bool(rows_b[iid]["correct"])
        if ca and cb: b1 += 1
        elif ca and not cb: oa += 1; oa_ids.append(iid)
        elif (not ca) and cb: ob += 1; ob_ids.append(iid)
        else: b0 += 1
    return {
        "arm_a": a_lbl,
        "arm_b": b_lbl,
        "both_correct": b1,
        "a_wins_b_loses": oa,
        "b_wins_a_loses": ob,
        "both_wrong": b0,
        "net_a_minus_b": oa - ob,
        "delta_accuracy_pp": round(100.0 * (oa - ob) / max(1, len(ids)), 2),
        "mcnemar_exact_two_sided_p": round(mcnemar_exact_two_sided(oa, ob), 8),
        "a_win_ids": oa_ids,
        "b_win_ids": ob_ids,
    }


def analyze_and_seal(items_50: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    e39_rows = [json.loads(ln) for ln in E039_TELEM.read_text(encoding="utf-8").splitlines() if ln.strip()]
    e39_by = {(r["arm"], r["item_id"]): r for r in e39_rows}
    by = {(r["arm"], r["item_id"]): r for r in rows}

    ids_50 = [it["item_id"] for it in items_50]
    ids_25 = ids_50[:25]

    e39_ssm = {iid: e39_by[("standalone_ssm", iid)] for iid in ids_50}
    e39_dense = {iid: e39_by[("standalone_dense", iid)] for iid in ids_50}
    e39_act = {iid: e39_by[("chimera_active", iid)] for iid in ids_50}

    a1_map = {iid: by[("A1_lexeme_complete_k3_8", iid)] for iid in ids_50}
    a2_map = {iid: by[("A2_clause_complete_calc_v2", iid)] for iid in ids_50}
    b0_map = {iid: by[("B0_nemotron_standalone_ssm", iid)] for iid in ids_25}
    b1_map = {iid: by[("B1_nemotron_naive_k3", iid)] for iid in ids_25}
    b2_map = {iid: by[("B2_nemotron_clause_complete_v2", iid)] for iid in ids_25}

    track_a_arms = {
        "E039_standalone_ssm": summarize_arm([e39_ssm[i] for i in ids_50], 1),
        "E039_standalone_dense": summarize_arm([e39_dense[i] for i in ids_50], 2),
        "E039_active_naive_k3": summarize_arm([e39_act[i] for i in ids_50], 3),
        "A1_lexeme_complete_k3_8": summarize_arm([a1_map[i] for i in ids_50], 4),
        "A2_clause_complete_calc_v2": summarize_arm([a2_map[i] for i in ids_50], 5),
    }
    track_b_arms = {
        "B0_nemotron_standalone_ssm": summarize_arm([b0_map[i] for i in ids_25], 11),
        "B1_nemotron_naive_k3": summarize_arm([b1_map[i] for i in ids_25], 12),
        "B2_nemotron_clause_complete_v2": summarize_arm([b2_map[i] for i in ids_25], 13),
    }

    pairs = {
        "A1_vs_E039_naive": pair_mcnemar(a1_map, e39_act, ids_50, "A1_lexeme_complete_k3_8", "E039_active_naive_k3"),
        "A1_vs_SSM": pair_mcnemar(a1_map, e39_ssm, ids_50, "A1_lexeme_complete_k3_8", "E039_standalone_ssm"),
        "A2_vs_E039_naive": pair_mcnemar(a2_map, e39_act, ids_50, "A2_clause_complete_calc_v2", "E039_active_naive_k3"),
        "A2_vs_SSM": pair_mcnemar(a2_map, e39_ssm, ids_50, "A2_clause_complete_calc_v2", "E039_standalone_ssm"),
        "A2_vs_Dense": pair_mcnemar(a2_map, e39_dense, ids_50, "A2_clause_complete_calc_v2", "E039_standalone_dense"),
        "B1_vs_B0_nemotron": pair_mcnemar(b1_map, b0_map, ids_25, "B1_nemotron_naive_k3", "B0_nemotron_standalone_ssm"),
        "B2_vs_B1_nemotron": pair_mcnemar(b2_map, b1_map, ids_25, "B2_nemotron_clause_complete_v2", "B1_nemotron_naive_k3"),
        "B2_vs_B0_nemotron": pair_mcnemar(b2_map, b0_map, ids_25, "B2_nemotron_clause_complete_v2", "B0_nemotron_standalone_ssm"),
    }
    p_holm = holm_bonferroni({k: v["mcnemar_exact_two_sided_p"] for k, v in pairs.items()})
    for k in pairs:
        pairs[k]["p_holm"] = p_holm[k]

    # Shock comparison tests: A1 vs E039 Active, A2 vs E039 Active, B2 vs B1
    def sh_vec(rmap: dict[str, dict[str, Any]], key: str) -> list[float]:
        return [float(sp[key]) for r in rmap.values() for sp in r["splices"] if sp.get(key) is not None]

    e39_phi = sh_vec(e39_act, "shock_delta_phi4")
    e39_ent = sh_vec(e39_act, "shock_delta_entropy_bits")
    a1_phi = sh_vec(a1_map, "shock_delta_phi4")
    a1_ent = sh_vec(a1_map, "shock_delta_entropy_bits")
    a2_phi = sh_vec(a2_map, "shock_delta_phi4")
    a2_ent = sh_vec(a2_map, "shock_delta_entropy_bits")
    b1_phi = sh_vec(b1_map, "shock_delta_phi4")
    b2_phi = sh_vec(b2_map, "shock_delta_phi4")

    p_a1_vs_e39_phi = round(two_sample_perm_p(a1_phi, e39_phi, seed=SEED + 101), 6)
    p_a1_vs_e39_ent = round(two_sample_perm_p(a1_ent, e39_ent, seed=SEED + 102), 6)
    p_a2_vs_e39_phi = round(two_sample_perm_p(a2_phi, e39_phi, seed=SEED + 103), 6)
    p_b2_vs_b1_phi = round(two_sample_perm_p(b2_phi, b1_phi, seed=SEED + 104), 6)

    # H40.1: F42b guillotine elimination + shock drop + fewer breakages
    e39_dig = track_a_arms["E039_active_naive_k3"]["trailing_digit_exits"]
    a1_dig = track_a_arms["A1_lexeme_complete_k3_8"]["trailing_digit_exits"]
    a2_dig = track_a_arms["A2_clause_complete_calc_v2"]["trailing_digit_exits"]
    a1_breakages = pairs["A1_vs_SSM"]["b_wins_a_loses"]
    a2_breakages = pairs["A2_vs_SSM"]["b_wins_a_loses"]
    h40_1_pass = bool(
        a1_dig <= max(0, int(0.1 * e39_dig))
        and track_a_arms["A1_lexeme_complete_k3_8"]["mean_shock_delta_phi4"] < track_a_arms["E039_active_naive_k3"]["mean_shock_delta_phi4"]
        and p_a1_vs_e39_phi < 0.01
        and a1_breakages < 5
    )

    # H40.2: Combined F42b+F42d cure accuracy lift over BOTH E039 (34/50) and Standalone SSM (38/50)
    h40_2_beats_e39 = bool(track_a_arms["A2_clause_complete_calc_v2"]["correct_count"] > track_a_arms["E039_active_naive_k3"]["correct_count"])
    h40_2_beats_ssm = bool(track_a_arms["A2_clause_complete_calc_v2"]["correct_count"] > track_a_arms["E039_standalone_ssm"]["correct_count"])

    # H40.3: Theorem 82 wall-clock & sync amortization
    dense_wall = track_a_arms["E039_standalone_dense"]["mean_wall_s"]
    a1_kappa_wall = round(track_a_arms["A1_lexeme_complete_k3_8"]["mean_wall_s"] / max(1e-9, dense_wall), 4)
    a2_kappa_wall = round(track_a_arms["A2_clause_complete_calc_v2"]["mean_wall_s"] / max(1e-9, dense_wall), 4)
    h40_3_pass = bool(a2_kappa_wall < 1.0 and track_a_arms["A2_clause_complete_calc_v2"]["mean_splice_span_k"] > 3.0)

    # H40.4: Track B Nemotron zero-retuning transfer
    b1_shock_sig = bool(track_b_arms["B1_nemotron_naive_k3"]["mean_shock_delta_phi4"] > 0 and track_b_arms["B1_nemotron_naive_k3"]["shock_delta_phi4_perm_p"] < 0.01)
    b2_shock_lower = bool(track_b_arms["B2_nemotron_clause_complete_v2"]["mean_shock_delta_phi4"] < track_b_arms["B1_nemotron_naive_k3"]["mean_shock_delta_phi4"])
    b2_beats_b1 = bool(
        track_b_arms["B2_nemotron_clause_complete_v2"]["correct_count"] > track_b_arms["B1_nemotron_naive_k3"]["correct_count"]
        or (
            track_b_arms["B2_nemotron_clause_complete_v2"]["correct_count"] >= track_b_arms["B1_nemotron_naive_k3"]["correct_count"]
            and pairs["B2_vs_B0_nemotron"]["b_wins_a_loses"] < pairs["B1_vs_B0_nemotron"]["b_wins_a_loses"]
        )
    )
    h40_4_pass = bool(b1_shock_sig and b2_shock_lower and b2_beats_b1)

    # Counterexamples F43a-F43c grounded in exact measured items
    # F43b: SSM error items where A2 had 0 splices OR never tripped gate on the wrong step
    ssm_err_ids = [iid for iid in ids_50 if not e39_ssm[iid]["correct"]]
    a2_zero_splice_on_ssm_err = [iid for iid in ssm_err_ids if a2_map[iid]["n_splices"] == 0]
    a2_still_wrong_ssm_err = [iid for iid in ssm_err_ids if not a2_map[iid]["correct"]]
    a2_slower_than_dense = [iid for iid in ids_50 if a2_map[iid]["wall_s"] >= e39_dense[iid]["wall_s"]]

    counterexamples = [
        {
            "id": "F43a",
            "title": "Clean-Seam Plan-Switch Divergence Despite Zero Digit Guillotine",
            "a1_remaining_ssm_breakages": a1_breakages,
            "a1_breakage_ids": pairs["A1_vs_SSM"]["b_win_ids"],
            "a2_remaining_ssm_breakages": a2_breakages,
            "a2_breakage_ids": pairs["A2_vs_SSM"]["b_win_ids"],
            "b2_nemotron_breakages": pairs["B2_vs_B0_nemotron"]["b_wins_a_loses"],
            "b2_nemotron_breakage_ids": pairs["B2_vs_B0_nemotron"]["b_win_ids"],
        },
        {
            "id": "F43b",
            "title": "Overconfident Host Arithmetic Error Gate Miss (Single-Model Sharpness Blindness)",
            "track_a_ssm_errors_total": len(ssm_err_ids),
            "a2_rescued_of_ssm_errors": pairs["A2_vs_SSM"]["a_wins_b_loses"],
            "a2_rescued_ids": pairs["A2_vs_SSM"]["a_win_ids"],
            "a2_unrescued_ssm_errors": len(a2_still_wrong_ssm_err),
            "a2_zero_splice_on_ssm_errors": len(a2_zero_splice_on_ssm_err),
            "a2_zero_splice_ids": a2_zero_splice_on_ssm_err,
        },
        {
            "id": "F43c",
            "title": "Clause-Horizon Per-Item Latency Tail Under Extended Donor Spans",
            "a2_items_slower_than_dense": len(a2_slower_than_dense),
            "a2_slower_ids": a2_slower_than_dense,
            "a2_mean_kappa_wall": a2_kappa_wall,
            "a2_global_donor_fraction_rho": track_a_arms["A2_clause_complete_calc_v2"]["global_donor_fraction_rho"],
        },
    ]

    pdoc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "contract": "omr-entry040-lexeme-complete-chimera/v1.0",
        "entry": "040",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": SEED,
        "benchmark": {
            "path": "benchmarks/external_gsm8k_50_v1.jsonl",
            "track_a_n": 50,
            "track_b_n": 25,
            "sha384": file_sha384(BENCH_PATH),
        },
        "models": {
            "track_a_host_ssm": GRANITE_SSM,
            "track_b_host_ssm": NEMOTRON_SSM,
            "donor_dense": DENSE_MODEL,
        },
        "proofs": {
            "file": "evidence/entry040_lexeme_complete_chimera_proofs_v1.json",
            "proofs_sha384": pdoc["proofs_sha384"],
            "cumulative_omr_proofs": pdoc["cumulative_omr_proofs"],
            "all_zero_residual": pdoc["all_zero_residual"],
        },
        "total_new_trajectories": len(rows),
        "track_a_arms": track_a_arms,
        "track_b_arms": track_b_arms,
        "pairwise_mcnemar": pairs,
        "hypotheses": {
            "H40_1_f42b_guillotine_elimination_and_shock_collapse": {
                "passed": h40_1_pass,
                "e039_active_digit_exits": e39_dig,
                "a1_lexeme_digit_exits": a1_dig,
                "a2_clause_digit_exits": a2_dig,
                "e039_mean_shock_delta_phi4": track_a_arms["E039_active_naive_k3"]["mean_shock_delta_phi4"],
                "a1_mean_shock_delta_phi4": track_a_arms["A1_lexeme_complete_k3_8"]["mean_shock_delta_phi4"],
                "a2_mean_shock_delta_phi4": track_a_arms["A2_clause_complete_calc_v2"]["mean_shock_delta_phi4"],
                "perm_p_a1_vs_e039_phi4": p_a1_vs_e39_phi,
                "perm_p_a1_vs_e039_entropy": p_a1_vs_e39_ent,
                "perm_p_a2_vs_e039_phi4": p_a2_vs_e39_phi,
                "e039_breakages": 5,
                "a1_breakages": a1_breakages,
                "a2_breakages": a2_breakages,
            },
            "H40_2_combined_cure_accuracy_lift": {
                "passed_full": bool(h40_2_beats_e39 and h40_2_beats_ssm),
                "beats_e039_naive": h40_2_beats_e39,
                "beats_standalone_ssm": h40_2_beats_ssm,
                "ssm_acc": track_a_arms["E039_standalone_ssm"]["accuracy"],
                "e039_naive_acc": track_a_arms["E039_active_naive_k3"]["accuracy"],
                "a1_lexeme_acc": track_a_arms["A1_lexeme_complete_k3_8"]["accuracy"],
                "a2_clause_acc": track_a_arms["A2_clause_complete_calc_v2"]["accuracy"],
                "dense_acc": track_a_arms["E039_standalone_dense"]["accuracy"],
                "a2_vs_e039_wins_losses": [pairs["A2_vs_E039_naive"]["a_wins_b_loses"], pairs["A2_vs_E039_naive"]["b_wins_a_loses"]],
                "a2_vs_e039_p": pairs["A2_vs_E039_naive"]["mcnemar_exact_two_sided_p"],
                "a2_vs_ssm_wins_losses": [pairs["A2_vs_SSM"]["a_wins_b_loses"], pairs["A2_vs_SSM"]["b_wins_a_loses"]],
                "a2_vs_ssm_p": pairs["A2_vs_SSM"]["mcnemar_exact_two_sided_p"],
            },
            "H40_3_clause_amortization_and_wallclock_speedup": {
                "passed": h40_3_pass,
                "dense_mean_wall_s": dense_wall,
                "a1_mean_wall_s": track_a_arms["A1_lexeme_complete_k3_8"]["mean_wall_s"],
                "a1_kappa_wall": a1_kappa_wall,
                "a2_mean_wall_s": track_a_arms["A2_clause_complete_calc_v2"]["mean_wall_s"],
                "a2_kappa_wall": a2_kappa_wall,
                "a1_mean_span_k": track_a_arms["A1_lexeme_complete_k3_8"]["mean_splice_span_k"],
                "a2_mean_span_k": track_a_arms["A2_clause_complete_calc_v2"]["mean_splice_span_k"],
                "a2_donor_rho": track_a_arms["A2_clause_complete_calc_v2"]["global_donor_fraction_rho"],
            },
            "H40_4_nemotron_cross_ssm_zero_retuning_transfer": {
                "passed": h40_4_pass,
                "b1_replicates_shock_sig": b1_shock_sig,
                "b2_lowers_shock": b2_shock_lower,
                "b2_beats_b1": b2_beats_b1,
                "b0_ssm_acc": track_b_arms["B0_nemotron_standalone_ssm"]["accuracy"],
                "b1_naive_acc": track_b_arms["B1_nemotron_naive_k3"]["accuracy"],
                "b2_clause_acc": track_b_arms["B2_nemotron_clause_complete_v2"]["accuracy"],
                "b1_digit_exits": track_b_arms["B1_nemotron_naive_k3"]["trailing_digit_exits"],
                "b2_digit_exits": track_b_arms["B2_nemotron_clause_complete_v2"]["trailing_digit_exits"],
                "b1_mean_shock_phi4": track_b_arms["B1_nemotron_naive_k3"]["mean_shock_delta_phi4"],
                "b2_mean_shock_phi4": track_b_arms["B2_nemotron_clause_complete_v2"]["mean_shock_delta_phi4"],
                "perm_p_b2_vs_b1_phi4": p_b2_vs_b1_phi,
                "b2_vs_b1_wins_losses": [pairs["B2_vs_B1_nemotron"]["a_wins_b_loses"], pairs["B2_vs_B1_nemotron"]["b_wins_a_loses"]],
                "b2_vs_b0_wins_losses": [pairs["B2_vs_B0_nemotron"]["a_wins_b_loses"], pairs["B2_vs_B0_nemotron"]["b_wins_a_loses"]],
            },
        },
        "counterexamples": counterexamples,
        "constitutional": CONSTITUTIONAL_INVARIANTS,
    }
    report["report_sha384"] = canonical_sha384(report)
    OUT_REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Entry 040 Lexeme-Complete & Clause-Gated Chimera Splicing")
    ap.add_argument("--analyze-only", action="store_true", help="Recompute sealed report from existing JSONL")
    args = ap.parse_args()

    items_50 = [json.loads(ln) for ln in BENCH_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()][:50]
    items_25 = items_50[:25]

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if OUT_TELEM.is_file():
        for ln in OUT_TELEM.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing[(rec["arm"], rec["item_id"])] = rec

    if not args.analyze_only:
        OUT_TELEM.parent.mkdir(parents=True, exist_ok=True)
        # Track A: Granite-4.0-H-Micro + Ministral-3 8B (skip warmup if all 100 cached)
        track_a_pending = any(
            (arm, it["item_id"]) not in existing
            for it in items_50
            for arm in ("A1_lexeme_complete_k3_8", "A2_clause_complete_calc_v2")
        )
        if track_a_pending:
            print("[TRACK A WARMUP] Co-loading Granite-4.0-H-Micro SSM + Ministral-3 8B...", flush=True)
            ollama_unload(NEMOTRON_SSM)
            run_standalone_ssm(GRANITE_SSM, "What is 2 + 2?")
            ollama_donor_stream("1+1=", "", "fixed_k", 1, 1, 1)

        with OUT_TELEM.open("a", encoding="utf-8") as fout:
            def ensure(arm_name: str, idx: int, it: dict[str, Any], fn) -> dict[str, Any]:
                key = (arm_name, it["item_id"])
                if key in existing:
                    return existing[key]
                res = fn()
                row = {
                    "entry": "040",
                    "item_idx": idx,
                    "item_id": it["item_id"],
                    "arm": arm_name,
                    "gold_answer": str(it["gold_answer"]),
                    "correct": answers_equal(res["pred_answer"], str(it["gold_answer"])),
                    **res,
                }
                fout.write(json.dumps(row, ensure_ascii=True) + "\n")
                fout.flush()
                existing[key] = row
                return row

            for idx, it in enumerate(items_50):
                q = it["question"]
                r_a1 = ensure("A1_lexeme_complete_k3_8", idx, it, lambda: run_chimera_protocol(GRANITE_SSM, q, "lexeme_v2"))
                r_a2 = ensure("A2_clause_complete_calc_v2", idx, it, lambda: run_chimera_protocol(GRANITE_SSM, q, "clause_v2"))
                dn = idx + 1
                c1 = sum(1 for j in range(dn) if existing[("A1_lexeme_complete_k3_8", items_50[j]["item_id"])]["correct"])
                c2 = sum(1 for j in range(dn) if existing[("A2_clause_complete_calc_v2", items_50[j]["item_id"])]["correct"])
                print(
                    f"[A {dn:2d}/50] {it['item_id']} | A1={int(r_a1['correct'])}(m={r_a1['n_splices']},{r_a1['wall_s']:.1f}s) "
                    f"A2={int(r_a2['correct'])}(m={r_a2['n_splices']},{r_a2['wall_s']:.1f}s) | Cum: A1 {c1}/{dn} A2 {c2}/{dn}",
                    flush=True,
                )

            # Unload Granite before loading Nemotron so RAM stays ~8.8 GB with zero eviction
            print("[TRACK B WARMUP] Unloading Granite SSM; co-loading Nemotron-3-Nano 4B + Ministral-3 8B...", flush=True)
            ollama_unload(GRANITE_SSM)
            run_standalone_ssm(NEMOTRON_SSM, "What is 2 + 2?")

            for idx, it in enumerate(items_25):
                q = it["question"]
                r_b0 = ensure("B0_nemotron_standalone_ssm", idx, it, lambda: run_standalone_ssm(NEMOTRON_SSM, q))
                r_b1 = ensure("B1_nemotron_naive_k3", idx, it, lambda: run_chimera_protocol(NEMOTRON_SSM, q, "naive_k3"))
                r_b2 = ensure("B2_nemotron_clause_complete_v2", idx, it, lambda: run_chimera_protocol(NEMOTRON_SSM, q, "clause_v2"))
                dn = idx + 1
                cb0 = sum(1 for j in range(dn) if existing[("B0_nemotron_standalone_ssm", items_25[j]["item_id"])]["correct"])
                cb1 = sum(1 for j in range(dn) if existing[("B1_nemotron_naive_k3", items_25[j]["item_id"])]["correct"])
                cb2 = sum(1 for j in range(dn) if existing[("B2_nemotron_clause_complete_v2", items_25[j]["item_id"])]["correct"])
                print(
                    f"[B {dn:2d}/25] {it['item_id']} | B0={int(r_b0['correct'])}({r_b0['wall_s']:.1f}s) "
                    f"B1={int(r_b1['correct'])}(m={r_b1['n_splices']},{r_b1['wall_s']:.1f}s) "
                    f"B2={int(r_b2['correct'])}(m={r_b2['n_splices']},{r_b2['wall_s']:.1f}s) | Cum: B0 {cb0}/{dn} B1 {cb1}/{dn} B2 {cb2}/{dn}",
                    flush=True,
                )

    ordered = (
        [existing[(arm, it["item_id"])] for it in items_50 for arm in ("A1_lexeme_complete_k3_8", "A2_clause_complete_calc_v2")]
        + [existing[(arm, it["item_id"])] for it in items_25 for arm in ("B0_nemotron_standalone_ssm", "B1_nemotron_naive_k3", "B2_nemotron_clause_complete_v2")]
    )
    OUT_TELEM.write_text("\n".join(json.dumps(r, ensure_ascii=True) for r in ordered) + "\n", encoding="utf-8")
    report = analyze_and_seal(items_50, ordered)
    print("\n=== ENTRY 040 SEALED REPORT SUMMARY ===")
    for k, st in report["track_a_arms"].items():
        print(f"  [Track A] {k:28s}: {st['correct_count']:2d}/50 ({st['accuracy']*100:5.1f}%) | dig_exit={st['trailing_digit_exits']:2d} | shock={st['mean_shock_delta_phi4']:+.4f} | rho={st['global_donor_fraction_rho']:.3f} | wall={st['mean_wall_s']:.2f}s")
    for k, st in report["track_b_arms"].items():
        print(f"  [Track B] {k:28s}: {st['correct_count']:2d}/25 ({st['accuracy']*100:5.1f}%) | dig_exit={st['trailing_digit_exits']:2d} | shock={st['mean_shock_delta_phi4']:+.4f} | rho={st['global_donor_fraction_rho']:.3f} | wall={st['mean_wall_s']:.2f}s")
    print("  H40.1:", report["hypotheses"]["H40_1_f42b_guillotine_elimination_and_shock_collapse"])
    print("  H40.2:", report["hypotheses"]["H40_2_combined_cure_accuracy_lift"])
    print("  H40.3:", report["hypotheses"]["H40_3_clause_amortization_and_wallclock_speedup"])
    print("  H40.4:", report["hypotheses"]["H40_4_nemotron_cross_ssm_zero_retuning_transfer"])
    print("  report_sha384:", report["report_sha384"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
