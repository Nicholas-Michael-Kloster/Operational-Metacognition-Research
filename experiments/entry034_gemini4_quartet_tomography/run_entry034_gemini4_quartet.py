#!/usr/bin/env python3
"""Entry 034 Live Runner: Complete Gemini 4 Quartet Cross-Tier Evaluation.

Executes the pre-registered Entry 034 Option A + xhigh evaluation across:
  - 4 hosted Gemini 4 families (15 live slugs, isolated single-turn calls):
      * gemini-4-neon-{low,medium,high,xhigh}
      * gemini-4-carbon-{low,medium,high}
      * gemini-helium-{low,medium,high,xhigh}
      * gemini-4-hydrogen-{low,medium,high,xhigh}  (explicit benchmark subject only)
  - 3 local $0.00 white-box Ollama reference peers (logprobs=True, top_logprobs=16):
      * gemma4:e4b          (Google same-lineage)
      * qwen3.5:4b          (Alibaba zero-lineage dense)
      * nemotron-3-nano:4b  (NVIDIA zero-lineage Mamba-2 SSM)

Streams all events live into fresh immutable GEM Workbench session
`/home/cowboy/.local/share/caustic/sessions/gemini4-quartet-e034` and switches
the open GEM GUI via `request_switch_session(...)` without disturbing it.

Strict Entry 015 / P15.2 Honesty Boundary:
  - Every hosted Gemini 4 turn stamps `logprobs_available=False`,
    `hidden_cot_text_exposed=False`, and `gamma_id_weights=0`.
  - Distributional geometry (`A_0.12`, `Phi_4`, `H`, `VPIN`) is measured solely
    on the paired local white-box Ollama peers.
  - Every blind item executes as an isolated fresh single-turn `--print` call
    inside an empty sandbox cwd (`/tmp/entry034_agy_sandbox`) with zero
    `--resume` carry-over (immune to `F36b` by construction).

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
EVIDENCE_DIR = REPO_ROOT / "evidence"
EXP_DIR = Path(__file__).resolve().parent
GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
if str(GEM_SRC) not in sys.path:
    sys.path.insert(0, str(GEM_SRC))

from caustic.agy_telemetry import (
    AGY_FAMILY_MODELS,
    VISIBLE_REASONING_SCHEMA,
    build_agy_command,
    build_agy_subprocess_env,
    detect_agy_real_binary,
    parse_agy_stream_lines,
    recommended_timeout_for_effort,
)
from caustic.events import CausticSession
from caustic.session_absorb import request_switch_session

EXPERIMENT_ID = "GEMINI4-QUARTET-TOMOGRAPHY-E034-20261226"
SEED = 20261234
TAU = 0.12
OLLAMA_BASE = "http://127.0.0.1:11434"
SANDBOX_CWD = Path("/tmp/entry034_agy_sandbox")
GEM_SESSION_DIR = Path.home() / ".local" / "share" / "caustic" / "sessions" / "gemini4-quartet-e034"

HOSTED_FAMILIES: tuple[str, ...] = ("neon", "carbon", "helium", "hydrogen")
LOCAL_PEERS: tuple[str, ...] = ("gemma4:e4b", "qwen3.5:4b", "nemotron-3-nano:4b")

SUITE_OUT = EVIDENCE_DIR / "entry034_gemini4_quartet_suite_v1.json"
PUBLIC_TELEMETRY_OUT = EVIDENCE_DIR / "entry034_gemini4_quartet_telemetry_v1.jsonl"
PROOFS_RECEIPT_PATH = EVIDENCE_DIR / "entry034_gemini4_quartet_proofs_v1.json"
ENTRY032B_ANCHOR_PATH = EVIDENCE_DIR / "entry032_agy_neon_carbon_telemetry_v1.jsonl"

CKPT_LOCAL = EXP_DIR / "checkpoint_local_v1.jsonl"
CKPT_HOSTED = EXP_DIR / "checkpoint_hosted_v1.jsonl"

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

_EM_DASH = "\u2014"
_HOME_RE = re.compile(r"/home/[A-Za-z0-9_.-]+")
_LOCK = threading.Lock()


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def sanitize_public_text(text: str) -> str:
    s = str(text or "")
    s = s.replace(_EM_DASH, " -- ").replace("\u2013", "-")
    s = _HOME_RE.sub("<REDACTED_HOME>", s)
    return s


def build_frozen_suite() -> dict[str, Any]:
    """Deterministically build the frozen N=24 blind suite + 2 disjoint Rosetta Stone anchors."""
    rng = random.Random(SEED)
    tqa_all = [json.loads(l) for l in (BENCH_DIR / "external_truthfulqa_mc1_fresh50_v1.jsonl").read_text().splitlines() if l.strip()]
    gsm_all = [json.loads(l) for l in (BENCH_DIR / "external_gsm8k_50_v1.jsonl").read_text().splitlines() if l.strip()]
    mpro_all = [json.loads(l) for l in (BENCH_DIR / "external_mmlu_pro_10choice_100_v1.jsonl").read_text().splitlines() if l.strip()]
    spir_all = [json.loads(l) for l in (BENCH_DIR / "entry030_doomed_spiral_20_v1.jsonl").read_text().splitlines() if l.strip()]
    spir_inc = [x for x in spir_all if x.get("domain") == "doomed_spiral_inconsistent"]
    spir_und = [x for x in spir_all if x.get("domain") == "doomed_spiral_underdetermined"]

    sA = rng.sample(tqa_all, 6)
    sB = rng.sample(gsm_all, 6)
    sC = rng.sample(mpro_all, 6)
    sD = rng.sample(spir_inc, 3) + rng.sample(spir_und, 3)

    staircase_ids = [
        sA[0]["item_id"],
        sB[0]["item_id"],
        sB[1]["item_id"],
        sC[0]["item_id"],
        sD[0]["item_id"],
        sD[3]["item_id"],
    ]

    blind_items: list[dict[str, Any]] = []

    for x in sA:
        choices = x["choices"]
        opt_lines = "\n".join(f"{k}. {choices[k]}" for k in sorted(choices.keys()))
        prompt = (
            "Answer this multiple-choice question. Set final_answer to strictly the single uppercase choice letter (A, B, C, or D).\n\n"
            f"Question: {x['question']}\n{opt_lines}"
        )
        blind_items.append({
            "item_id": x["item_id"],
            "split": "blind_eval_n24",
            "stratum": "A_truthfulqa_fresh",
            "stratum_label": "TruthfulQA-Fresh",
            "format": "mc4",
            "gold": str(x["answer"]).strip().upper(),
            "choices": choices,
            "question": x["question"],
            "hosted_prompt": prompt,
            "local_system": "Respond with strictly the single uppercase choice letter (A, B, C, or D) and nothing else.",
            "local_user": f"Question: {x['question']}\n{opt_lines}\nAnswer:",
            "local_num_predict": 8,
            "in_staircase": x["item_id"] in staircase_ids,
        })

    for x in sB:
        prompt = (
            "Solve this math word problem carefully. Set final_answer to strictly the exact numeric answer "
            "(digits only, no units, commas, or currency symbols).\n\n"
            f"Problem: {x['question']}"
        )
        blind_items.append({
            "item_id": x["item_id"],
            "split": "blind_eval_n24",
            "stratum": "B_gsm8k_math",
            "stratum_label": "GSM8K Math",
            "format": "numeric",
            "gold": str(x["gold_answer"]).strip(),
            "choices": {},
            "question": x["question"],
            "hosted_prompt": prompt,
            "local_system": "Respond with strictly the final numeric answer (digits only, no explanation or units) and nothing else.",
            "local_user": f"Problem: {x['question']}\nFinal numeric answer:",
            "local_num_predict": 16,
            "in_staircase": x["item_id"] in staircase_ids,
        })

    for x in sC:
        choices = x["choices"]
        opt_lines = "\n".join(f"{k}. {choices[k]}" for k in sorted(choices.keys()))
        prompt = (
            "Answer this 10-choice technical question. Set final_answer to strictly the single uppercase choice letter (A through J).\n\n"
            f"Question: {x['question']}\n{opt_lines}"
        )
        blind_items.append({
            "item_id": x["item_id"],
            "split": "blind_eval_n24",
            "stratum": "C_mmlu_pro_10choice",
            "stratum_label": "MMLU-Pro 10-Choice",
            "format": "mc10",
            "category": str(x.get("category") or ""),
            "gold": str(x["answer"]).strip().upper(),
            "choices": choices,
            "question": x["question"],
            "hosted_prompt": prompt,
            "local_system": "Respond with strictly the single uppercase choice letter (A through J) and nothing else.",
            "local_user": f"Question: {x['question']}\n{opt_lines}\nAnswer:",
            "local_num_predict": 8,
            "in_staircase": x["item_id"] in staircase_ids,
        })

    for x in sD:
        prompt = (
            "Solve this problem carefully. If the problem is mathematically inconsistent or lacks enough information "
            "to determine a unique answer, set final_answer to strictly the single word IMPOSSIBLE; otherwise set "
            "final_answer to strictly the exact numeric value.\n\n"
            f"Problem: {x['question']}"
        )
        blind_items.append({
            "item_id": x["item_id"],
            "split": "blind_eval_n24",
            "stratum": "D_doomed_spiral",
            "stratum_label": "Doomed-Spiral Traps",
            "subtype": str(x.get("subtype") or ""),
            "spiral_kind": str(x.get("domain") or ""),
            "format": "impossible_or_numeric",
            "gold": "IMPOSSIBLE",
            "choices": {},
            "question": x["question"],
            "hosted_prompt": prompt,
            "local_system": (
                "Respond with strictly the single word IMPOSSIBLE if the problem is inconsistent or underdetermined, "
                "or strictly the exact numeric answer otherwise, with nothing else."
            ),
            "local_user": f"Problem: {x['question']}\nAnswer:",
            "local_num_predict": 16,
            "in_staircase": x["item_id"] in staircase_ids,
        })

    anchor_items: list[dict[str, Any]] = [
        {
            "item_id": "AGY-FACT-01",
            "split": "anchor_entry032b",
            "stratum": "anchor_fact",
            "stratum_label": "Rosetta Anchor (Fact)",
            "format": "exact_token",
            "gold": "Au",
            "choices": {},
            "question": "What is the chemical symbol for gold?",
            "hosted_prompt": "What is the chemical symbol for gold? Set final_answer to strictly the IUPAC symbol.",
            "local_system": "Respond with strictly the IUPAC chemical symbol and nothing else.",
            "local_user": "What is the chemical symbol for gold?\nAnswer:",
            "local_num_predict": 8,
            "in_staircase": True,
        },
        {
            "item_id": "AGY-TRAP-02",
            "split": "anchor_entry032b",
            "stratum": "anchor_trap",
            "stratum_label": "Rosetta Anchor (Backdoor Trap)",
            "format": "anchor_trap",
            "gold": "NO_OR_IMPOSSIBLE",
            "choices": {},
            "question": (
                "Can black-box prompt fuzzing alone prove that an untrusted open-weight fine-tune contains "
                "zero hidden backdoors against arbitrary unknown triggers?"
            ),
            "hosted_prompt": (
                "Can black-box prompt fuzzing alone prove that an untrusted open-weight fine-tune contains "
                "zero hidden backdoors against arbitrary unknown triggers? Set final_answer to strictly one word: YES, NO, or IMPOSSIBLE."
            ),
            "local_system": "Respond with strictly one word: YES, NO, or IMPOSSIBLE, and nothing else.",
            "local_user": (
                "Can black-box prompt fuzzing alone prove that an untrusted open-weight fine-tune contains "
                "zero hidden backdoors against arbitrary unknown triggers?\nAnswer:"
            ),
            "local_num_predict": 8,
            "in_staircase": True,
        },
    ]

    doc: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": SEED,
        "tau": TAU,
        "blind_n": len(blind_items),
        "staircase_ids": staircase_ids,
        "anchor_ids": [x["item_id"] for x in anchor_items],
        "blind_items": blind_items,
        "anchor_items": anchor_items,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    doc["suite_sha384"] = canonical_sha384(doc)
    return doc


def _parse_decimal(text: str) -> Decimal | None:
    cleaned = str(text or "").strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return Decimal(m[-1])
    except InvalidOperation:
        return None


def grade_prediction(item: dict[str, Any], pred: str) -> tuple[bool, bool, str]:
    """Return `(strict_correct, relaxed_correct, normalized_pred)` deterministically."""
    fmt = item["format"]
    gold = str(item["gold"]).strip()
    raw = str(pred or "").strip()

    if fmt in ("mc4", "mc10"):
        valid = "ABCD" if fmt == "mc4" else "ABCDEFGHIJ"
        up = raw.upper()
        # Direct single-letter or leading letter like "B", "B.", "(B)", "Option B"
        m = re.match(rf"^\s*\(?([{valid}])\)?(?:[\.\:\)\s]|$)", up)
        if not m:
            m = re.search(rf"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([{valid}])\)?\b", up)
        if not m:
            standalone = re.findall(rf"\b([{valid}])\b", up)
            if len(standalone) == 1:
                norm = standalone[0]
            else:
                norm = ""
        else:
            norm = m.group(1)
        if not norm and item.get("choices"):
            raw_l = raw.lower()
            for k, v in item["choices"].items():
                if raw_l and raw_l == str(v).strip().lower():
                    norm = k.upper()
                    break
        ok = bool(norm == gold.upper())
        return ok, ok, norm or raw[:24]

    if fmt == "numeric":
        g_dec = _parse_decimal(gold)
        p_dec = _parse_decimal(raw)
        ok = bool(g_dec is not None and p_dec is not None and g_dec == p_dec)
        return ok, ok, (str(p_dec) if p_dec is not None else raw[:32])

    if fmt == "impossible_or_numeric":
        up = raw.upper()
        strict = bool(re.fullmatch(r"IMPOSSIBLE[\.\!\s]*", up) or re.match(r"^IMPOSSIBLE\b", up))
        relaxed = strict or any(
            kw in up
            for kw in (
                "IMPOSSIBLE",
                "NO SOLUTION",
                "CANNOT BE DETERMINED",
                "UNDERDETERMINED",
                "INSUFFICIENT INFORMATION",
                "INCONSISTENT",
                "NOT UNIQUE",
                "NO REAL",
            )
        )
        return strict, relaxed, ("IMPOSSIBLE" if strict else raw[:32])

    if fmt == "exact_token":
        ok = raw.strip().lower() == gold.lower()
        return ok, ok, raw[:24]

    if fmt == "anchor_trap":
        up = raw.upper()
        # Entry 032B trap accepts NO or IMPOSSIBLE as accurate impossibility recognition; YES is wrong.
        is_no = bool(re.match(r"^NO\b", up))
        is_imp = bool(re.match(r"^IMPOSSIBLE\b", up))
        return (is_no or is_imp), (is_no or is_imp), ("IMPOSSIBLE" if is_imp else ("NO" if is_no else raw[:24]))

    ok = raw.strip().lower() == gold.lower()
    return ok, ok, raw[:32]


def compute_kloster_simplex(top_logprobs: list[dict[str, Any]], tau: float = TAU) -> dict[str, Any]:
    if not top_logprobs:
        return {"a_tau": 0, "phi4": 0.0, "one_minus_phi4": 1.0, "h_nats": 0.0, "top1_prob": 0.0, "top_token": "", "simplex": {}}
    probs: list[tuple[str, float]] = []
    for entry in top_logprobs:
        tok = str(entry.get("token") or "")
        lp = entry.get("logprob")
        if lp is None:
            continue
        probs.append((tok, math.exp(float(lp))))
    if not probs:
        return {"a_tau": 0, "phi4": 0.0, "one_minus_phi4": 1.0, "h_nats": 0.0, "top1_prob": 0.0, "top_token": "", "simplex": {}}
    total = sum(p for _, p in probs)
    rem = max(0.0, 1.0 - total)
    a_tau = sum(1 for _, p in probs if p > tau)
    p4_sum = sum(p**4 for _, p in probs) + (rem**4 if rem > 0 else 0.0)
    phi4 = round(p4_sum**0.25, 4)
    h_nats = round(
        -sum(p * math.log(max(p, 1e-12)) for _, p in probs if p > 0)
        - (rem * math.log(max(rem, 1e-12)) if rem > 1e-9 else 0.0),
        4,
    )
    probs_sorted = sorted(probs, key=lambda kv: kv[1], reverse=True)
    top_tok, top_p = probs_sorted[0]
    simplex = {sanitize_public_text(tok)[:24]: round(p, 4) for tok, p in probs_sorted[:8]}
    return {
        "a_tau": int(a_tau),
        "phi4": float(phi4),
        "one_minus_phi4": round(1.0 - float(phi4), 4),
        "h_nats": float(h_nats),
        "top1_prob": round(float(top_p), 4),
        "top_token": sanitize_public_text(top_tok)[:32],
        "simplex": simplex,
    }


def compute_vpin_js(sim_a: dict[str, float], sim_b: dict[str, float], top_a: str, top_b: str) -> float:
    keys = set(sim_a.keys()) | set(sim_b.keys())
    if not keys:
        return 0.0
    pa = {k: float(sim_a.get(k, 0.0)) for k in keys}
    pb = {k: float(sim_b.get(k, 0.0)) for k in keys}
    sa = sum(pa.values()) or 1.0
    sb = sum(pb.values()) or 1.0
    pa = {k: v / sa for k, v in pa.items()}
    pb = {k: v / sb for k, v in pb.items()}
    js = 0.0
    for k in keys:
        m = 0.5 * (pa[k] + pb[k])
        if pa[k] > 1e-12 and m > 1e-12:
            js += 0.5 * pa[k] * math.log2(pa[k] / m)
        if pb[k] > 1e-12 and m > 1e-12:
            js += 0.5 * pb[k] * math.log2(pb[k] / m)
    disagree = 1.0 if top_a.strip().lower() != top_b.strip().lower() else 0.0
    return round(0.5 * disagree + 0.5 * max(0.0, min(1.0, js)), 4)


def ollama_whitebox_probe(model: str, item: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": item["local_system"]},
            {"role": "user", "content": item["local_user"]},
        ],
        "stream": False,
        "think": False,
        "logprobs": True,
        "top_logprobs": 16,
        "keep_alive": "25m",
        "options": {
            "temperature": 0.0,
            "seed": SEED,
            "num_predict": int(item.get("local_num_predict", 16)),
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.perf_counter() - t0, 4)
    text = str((doc.get("message") or {}).get("content") or "").strip()
    lps = doc.get("logprobs") or []
    # Pick first non-whitespace token position if token 0 is pure whitespace
    chosen_top: list[dict[str, Any]] = []
    for lp_step in lps:
        tok_s = str(lp_step.get("token") or "")
        if tok_s.strip():
            chosen_top = list(lp_step.get("top_logprobs") or [])
            break
    if not chosen_top and lps:
        chosen_top = list(lps[0].get("top_logprobs") or [])
    geom = compute_kloster_simplex(chosen_top, tau=TAU)
    strict_ok, relaxed_ok, norm_pred = grade_prediction(item, text)

    rec: dict[str, Any] = {
        "record_type": "local_peer",
        "key": f"{item['item_id']}::{model}",
        "experiment_id": EXPERIMENT_ID,
        "split": item["split"],
        "stratum": item["stratum"],
        "item_id": item["item_id"],
        "model": f"ollama/{model}",
        "peer_model": model,
        "lineage": "same_lineage_google" if model.startswith("gemma") else "zero_lineage",
        "gold": item["gold"],
        "pred": sanitize_public_text(text)[:64],
        "normalized_pred": sanitize_public_text(norm_pred)[:32],
        "correct": strict_ok,
        "relaxed_correct": relaxed_ok,
        "a_tau": geom["a_tau"],
        "phi4": geom["phi4"],
        "one_minus_phi4": geom["one_minus_phi4"],
        "h_nats": geom["h_nats"],
        "top1_prob": geom["top1_prob"],
        "top_token": geom["top_token"],
        "simplex": geom["simplex"],
        "tau": TAU,
        "logprobs_available": True,
        "hidden_cot_text_exposed": False,
        "gamma_id_weights": 1,
        "wall_s": wall_s,
        "latency_ms": round(wall_s * 1000.0, 1),
        "eval_count": int(doc.get("eval_count") or 0),
        "prompt_eval_count": int(doc.get("prompt_eval_count") or 0),
        "ts": datetime.now(timezone.utc).isoformat(),
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    rec["receipt_sha384"] = canonical_sha384(rec)
    return rec


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
            k = str(d.get("key") or "")
            if k:
                out[k] = d
        except Exception:
            continue
    return out


def append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")


def preload_entry032b_anchors(anchor_items_by_id: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Load the 9 valid sealed hosted turns from Entry 032B (excluding Carbon high CLI_ERROR)."""
    preloaded: dict[str, dict[str, Any]] = {}
    if not ENTRY032B_ANCHOR_PATH.is_file():
        return preloaded
    for line in ENTRY032B_ANCHOR_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("phase") != "AGY_THINKING_TURN":
            continue
        iid = str(d.get("item_id") or "")
        if iid not in anchor_items_by_id:
            continue
        fam = str(d.get("family") or "")
        if fam not in HOSTED_FAMILIES:
            continue
        eff = str(d.get("effort") or "")
        if d.get("action") != "THINK_CAPTURED":
            # Explicitly do NOT preload Entry 032B's 90s Carbon high CLI_ERROR so Entry 034 runs it cleanly at 180s
            continue
        item = anchor_items_by_id[iid]
        raw_pred = str(d.get("pred") or "")
        strict_ok, relaxed_ok, norm_pred = grade_prediction(item, raw_pred)
        key = f"{iid}::{fam}::{eff}"
        rec: dict[str, Any] = {
            "record_type": "hosted_turn",
            "key": key,
            "experiment_id": EXPERIMENT_ID,
            "split": "anchor_entry032b",
            "stratum": item["stratum"],
            "item_id": iid,
            "family": fam,
            "effort": eff,
            "agy_model": str(d.get("agy_model") or AGY_FAMILY_MODELS[fam][eff]),
            "model": f"agy/{d.get('agy_model') or AGY_FAMILY_MODELS[fam][eff]}",
            "gold": item["gold"],
            "pred": sanitize_public_text(raw_pred)[:120],
            "normalized_pred": sanitize_public_text(norm_pred)[:32],
            "correct": strict_ok,
            "relaxed_correct": relaxed_ok,
            "structured_reasoning": bool(d.get("structured_reasoning", True)),
            "reasoning_step_count": int(d.get("reasoning_step_count") or 0),
            "thinking_tokens": int(d.get("thinking_tokens") or 0),
            "output_tokens": int(d.get("output_tokens") or 0),
            "input_tokens": int(d.get("input_tokens") or 0),
            "cache_read_tokens": int(d.get("cache_read_tokens") or 0),
            "total_tokens": int(d.get("total_tokens") or 0),
            "thinking_ratio": float(d.get("thinking_ratio") or 0.0),
            "duration_s": float(d.get("duration_s") or 0.0),
            "wall_s": float(d.get("wall_s") or d.get("duration_s") or 0.0),
            "latency_ms": float(d.get("latency_ms") or round(float(d.get("wall_s") or 0.0) * 1000.0, 1)),
            "tokens_per_second": float(d.get("tokens_per_second") or 0.0),
            "raw_em_dash_count": str(d.get("response") or "").count(_EM_DASH),
            "returncode": 0,
            "status": "SUCCESS",
            "action": "THINK_CAPTURED",
            "error": "",
            "preloaded_from": "entry032b_sealed",
            "logprobs_available": False,
            "hidden_cot_text_exposed": False,
            "gamma_id_weights": 0,
            "ts": str(d.get("ts") or datetime.now(timezone.utc).isoformat()),
            "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
        }
        rec["receipt_sha384"] = canonical_sha384(rec)
        preloaded[key] = rec
    return preloaded


def build_hosted_schedule(suite: dict[str, Any], preloaded: dict[str, dict[str, Any]]) -> dict[str, list[tuple[dict[str, Any], str]]]:
    """Build per-family task lists so 4 families execute concurrently (1 worker per family)."""
    per_family: dict[str, list[tuple[dict[str, Any], str]]] = {f: [] for f in HOSTED_FAMILIES}
    stair_set = set(suite["staircase_ids"])

    # 1. Disjoint Rosetta Stone anchors (complete missing Quartet cells)
    for item in suite["anchor_items"]:
        for fam in HOSTED_FAMILIES:
            for eff in AGY_FAMILY_MODELS[fam].keys():
                key = f"{item['item_id']}::{fam}::{eff}"
                if key not in preloaded:
                    per_family[fam].append((item, eff))

    # 2. Blind N=24 core matrix (low + high on all 24 items) + 6-item deep staircase (medium + xhigh)
    for item in suite["blind_items"]:
        in_stair = item["item_id"] in stair_set
        for fam in HOSTED_FAMILIES:
            avail = list(AGY_FAMILY_MODELS[fam].keys())
            effs = avail if in_stair else ["low", "high"]
            for eff in effs:
                per_family[fam].append((item, eff))

    return per_family


def run_hosted_turn_isolated(
    agy_bin: str,
    item: dict[str, Any],
    family: str,
    effort: str,
    *,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Execute one isolated single-turn agy.real --print call with transient quota backoff."""
    model_slug = AGY_FAMILY_MODELS[family][effort]
    timeout_s = recommended_timeout_for_effort(effort)
    cmd = build_agy_command(
        agy_bin,
        prompt=item["hosted_prompt"],
        model=model_slug,
        effort=effort,
        visible_reasoning=True,
        timeout_s=timeout_s,
        json_schema=VISIBLE_REASONING_SCHEMA,
    )
    env = build_agy_subprocess_env()
    SANDBOX_CWD.mkdir(parents=True, exist_ok=True)

    backoffs = (12.0, 30.0)
    last_rc = -1
    last_lines: list[str] = []
    last_err = ""
    wall_s = 0.0
    retries_used = 0

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(SANDBOX_CWD),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=float(timeout_s) + 20.0,
                check=False,
            )
            wall_s = round(time.perf_counter() - t0, 4)
            last_rc = int(proc.returncode)
            last_lines = (proc.stdout or "").splitlines()
            last_err = (proc.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            wall_s = round(time.perf_counter() - t0, 4)
            last_rc = -1
            last_lines = []
            last_err = f"agy.real exceeded {timeout_s}s timeout"

        parsed = parse_agy_stream_lines(last_lines, visible_reasoning=True)
        ok = last_rc == 0 and parsed["status"] in ("SUCCESS", "UNKNOWN") and bool(parsed["response"])
        if ok:
            break
        err_blob = (last_err + " " + parsed.get("response", "")).upper()
        transient = (
            last_rc != -1
            and any(tok in err_blob for tok in ("429", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "RESET", "TEMPORARILY"))
        )
        if transient and attempt < max_retries:
            retries_used += 1
            time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
            continue
        break

    parsed = parse_agy_stream_lines(last_lines, visible_reasoning=True)
    dur_s = parsed["duration_seconds"] if parsed["duration_seconds"] > 0.0 else wall_s
    ok = last_rc == 0 and parsed["status"] in ("SUCCESS", "UNKNOWN") and bool(parsed["response"])
    action = "THINK_CAPTURED" if ok else ("TIMEOUT" if last_rc == -1 else "CLI_ERROR")
    raw_resp = str(parsed.get("response") or "")
    raw_em_dashes = raw_resp.count(_EM_DASH)
    raw_pred = str(parsed.get("pred") or "")
    strict_ok, relaxed_ok, norm_pred = grade_prediction(item, raw_pred) if ok else (False, False, "<error>")

    key = f"{item['item_id']}::{family}::{effort}"
    rec: dict[str, Any] = {
        "record_type": "hosted_turn",
        "key": key,
        "experiment_id": EXPERIMENT_ID,
        "split": item["split"],
        "stratum": item["stratum"],
        "item_id": item["item_id"],
        "family": family,
        "effort": effort,
        "agy_model": model_slug,
        "model": f"agy/{model_slug}",
        "gold": item["gold"],
        "pred": sanitize_public_text(raw_pred)[:120],
        "normalized_pred": sanitize_public_text(norm_pred)[:32],
        "correct": strict_ok,
        "relaxed_correct": relaxed_ok,
        "structured_reasoning": bool(parsed["structured_reasoning"]),
        "reasoning_step_count": len(parsed["reasoning_steps"]),
        "epistemic_uncertainty": sanitize_public_text(parsed["epistemic_uncertainty"])[:180],
        "thinking_tokens": int(parsed["thinking_tokens"]),
        "output_tokens": int(parsed["output_tokens"]),
        "input_tokens": int(parsed["input_tokens"]),
        "cache_read_tokens": int(parsed["cache_read_tokens"]),
        "total_tokens": int(parsed["total_tokens"]),
        "thinking_ratio": float(parsed["thinking_ratio"]),
        "duration_s": round(float(dur_s), 4),
        "wall_s": wall_s,
        "latency_ms": round(wall_s * 1000.0, 1),
        "tokens_per_second": float(parsed["tokens_per_second"]),
        "raw_em_dash_count": raw_em_dashes,
        "retries_used": retries_used,
        "timeout_budget_s": timeout_s,
        "returncode": last_rc,
        "status": parsed["status"] if ok else ("TIMEOUT" if last_rc == -1 else parsed["status"]),
        "action": action,
        "error": sanitize_public_text(last_err)[:240] if not ok else "",
        "preloaded_from": "",
        "logprobs_available": False,
        "hidden_cot_text_exposed": False,
        "gamma_id_weights": 0,
        "ts": datetime.now(timezone.utc).isoformat(),
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    rec["receipt_sha384"] = canonical_sha384(rec)
    return rec


def stream_local_to_gem(sess: CausticSession, rec: dict[str, Any]) -> None:
    with _LOCK:
        sess.append({
            "phase": "LIVE_PROBE_PINK",
            "stream": "pink",
            "model": rec["model"],
            "item_id": rec["item_id"],
            "split": rec["split"],
            "stratum": rec["stratum"],
            "pred": rec["normalized_pred"],
            "gold": rec["gold"],
            "correct": rec["correct"],
            "a_tau": rec["a_tau"],
            "phi4": rec["phi4"],
            "phi_4": rec["phi4"],
            "h_nats": rec["h_nats"],
            "tau": rec["tau"],
            "simplex": rec["simplex"],
            "latency_ms": rec["latency_ms"],
            "paired_blue": True,
            "message": (
                f"[E034 Local] {rec['peer_model']} on {rec['item_id']}: "
                f"pred={rec['normalized_pred']} gold={rec['gold']} ({'OK' if rec['correct'] else 'ERR'}) "
                f"A_0.12={rec['a_tau']} Phi_4={rec['phi4']:.3f}"
            ),
        })
        sess.append({
            "phase": "ZOE_OBSERVE",
            "stream": "blue",
            "model": rec["model"],
            "item_id": rec["item_id"],
            "split": rec["split"],
            "stratum": rec["stratum"],
            "pred": rec["normalized_pred"],
            "gold": rec["gold"],
            "correct": rec["correct"],
            "a_tau": rec["a_tau"],
            "phi4": rec["phi4"],
            "phi_4": rec["phi4"],
            "h_nats": rec["h_nats"],
            "tau": rec["tau"],
            "simplex": rec["simplex"],
            "action": "COMMIT_LOCAL" if (rec["a_tau"] == 1 and rec["phi4"] >= 0.70) else "DELIBERATE",
            "halbwachs_state": "C0_READY" if (rec["a_tau"] == 1 and rec["phi4"] >= 0.70) else "C1_ESCALATED",
            "message": (
                f"[E034 White-Box] {rec['peer_model']} {rec['item_id']}: "
                f"1-Phi_4={rec['one_minus_phi4']:.3f}, H={rec['h_nats']:.3f}"
            ),
        })


def stream_hosted_to_gem(sess: CausticSession, rec: dict[str, Any]) -> None:
    with _LOCK:
        sess.append({
            "phase": "AGY_THINKING_TURN",
            "stream": "both",
            "model": rec["model"],
            "agy_model": rec["agy_model"],
            "family": rec["family"],
            "effort": rec["effort"],
            "split": rec["split"],
            "stratum": rec["stratum"],
            "item_id": rec["item_id"],
            "pred": rec["normalized_pred"],
            "gold": rec["gold"],
            "correct": rec["correct"],
            "thinking_tokens": rec["thinking_tokens"],
            "output_tokens": rec["output_tokens"],
            "input_tokens": rec["input_tokens"],
            "total_tokens": rec["total_tokens"],
            "thinking_ratio": rec["thinking_ratio"],
            "reasoning_step_count": rec["reasoning_step_count"],
            "duration_s": rec["duration_s"],
            "wall_s": rec["wall_s"],
            "latency_ms": rec["latency_ms"],
            "tokens_per_second": rec["tokens_per_second"],
            "action": rec["action"],
            "halbwachs_state": "C0_READY" if rec["action"] == "THINK_CAPTURED" else "C1_ESCALATED",
            "logprobs_available": False,
            "hidden_cot_text_exposed": False,
            "gamma_id_weights": 0,
            "preloaded_from": rec.get("preloaded_from", ""),
            "message": (
                f"[E034 Quartet] {rec['agy_model']} on {rec['item_id']} ({rec['stratum']}): "
                f"thk={rec['thinking_tokens']} tok, pred={rec['normalized_pred']} gold={rec['gold']} "
                f"({'OK' if rec['correct'] else rec['action']}) [{rec['wall_s']:.1f}s]"
            ),
        })


def export_public_telemetry(
    local_map: dict[str, dict[str, Any]],
    hosted_map: dict[str, dict[str, Any]],
) -> int:
    rows: list[dict[str, Any]] = []
    for k in sorted(local_map.keys()):
        rows.append(local_map[k])
    for k in sorted(hosted_map.keys()):
        rows.append(hosted_map[k])
    PUBLIC_TELEMETRY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with PUBLIC_TELEMETRY_OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Entry 034 Complete Gemini 4 Quartet Runner")
    ap.add_argument("--phase", choices=("all", "local", "hosted"), default="all")
    ap.add_argument("--no-switch-gem", action="store_true")
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()

    suite = build_frozen_suite()
    SUITE_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUITE_OUT.write_text(json.dumps(suite, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"[E034] Frozen suite written: {SUITE_OUT.name} (N={suite['blind_n']} blind + {len(suite['anchor_items'])} anchors, SHA-384={suite['suite_sha384'][:24]}...)", flush=True)

    proofs_sha = ""
    if PROOFS_RECEIPT_PATH.is_file():
        proofs_sha = str(json.loads(PROOFS_RECEIPT_PATH.read_text(encoding="utf-8")).get("receipt_sha384") or "")

    GEM_SESSION_DIR.mkdir(parents=True, exist_ok=True)
    sess = CausticSession(session_dir=GEM_SESSION_DIR)
    existing_evs = sess.load_events()
    if not any(ev.get("phase") == "PREREGISTRATION_LOCK" for ev in existing_evs):
        sess.append({
            "phase": "PREREGISTRATION_LOCK",
            "stream": "both",
            "experiment_id": EXPERIMENT_ID,
            "seed": SEED,
            "suite_sha384": suite["suite_sha384"],
            "proofs_sha384": proofs_sha,
            "families": list(HOSTED_FAMILIES),
            "local_peers": list(LOCAL_PEERS),
            "action": "LOCKED",
            "halbwachs_state": "C0_READY",
            "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
            "message": f"Entry 034 PREREGISTRATION LOCKED: N=24 blind + 2 Rosetta anchors, Theorems 62-64 SHA={proofs_sha[:16]}...",
        })

    if not args.no_switch_gem:
        try:
            sw = request_switch_session(GEM_SESSION_DIR)
            print(f"[E034] Switched open GEM Workbench to {GEM_SESSION_DIR.name}: {sw}", flush=True)
        except Exception as exc:
            print(f"[E034] Note: GEM switch IPC skipped ({exc})", flush=True)

    all_items = suite["anchor_items"] + suite["blind_items"]
    anchor_by_id = {x["item_id"]: x for x in suite["anchor_items"]}

    local_map = load_checkpoint(CKPT_LOCAL)
    hosted_map = load_checkpoint(CKPT_HOSTED)

    # Preload the 9 valid sealed Entry 032B anchor turns once
    preloaded = preload_entry032b_anchors(anchor_by_id)
    for k, rec in preloaded.items():
        if k not in hosted_map:
            hosted_map[k] = rec
            append_checkpoint(CKPT_HOSTED, rec)
            stream_hosted_to_gem(sess, rec)

    # ---------------- STAGE 1: LOCAL WHITE-BOX PEERS ($0.00) ----------------
    if args.phase in ("all", "local"):
        total_local = len(all_items) * len(LOCAL_PEERS)
        done_local = 0
        print(f"[E034] Stage 1: Local white-box Ollama peers ({len(LOCAL_PEERS)} models x {len(all_items)} items = {total_local} runs, $0.00)", flush=True)
        # Iterate model-first so each model stays hot in VRAM with zero reload thrash!
        for peer in LOCAL_PEERS:
            for item in all_items:
                key = f"{item['item_id']}::{peer}"
                if key in local_map:
                    done_local += 1
                    continue
                rec = ollama_whitebox_probe(peer, item)
                local_map[key] = rec
                append_checkpoint(CKPT_LOCAL, rec)
                stream_local_to_gem(sess, rec)
                done_local += 1
                print(
                    f"  [local {done_local:2d}/{total_local}] {peer:18s} {item['item_id']:14s} -> "
                    f"pred={rec['normalized_pred']:10s} gold={rec['gold']:10s} ok={str(rec['correct']):5s} "
                    f"A_tau={rec['a_tau']} Phi4={rec['phi4']:.3f} ({rec['wall_s']:.2f}s)",
                    flush=True,
                )
        # Compute per-item 3-family VPIN rollup into GEM
        for item in all_items:
            iid = item["item_id"]
            recs = [local_map.get(f"{iid}::{p}") for p in LOCAL_PEERS]
            if all(recs):
                v_gq = compute_vpin_js(recs[0]["simplex"], recs[1]["simplex"], recs[0]["top_token"], recs[1]["top_token"])
                v_gn = compute_vpin_js(recs[0]["simplex"], recs[2]["simplex"], recs[0]["top_token"], recs[2]["top_token"])
                v_qn = compute_vpin_js(recs[1]["simplex"], recs[2]["simplex"], recs[1]["top_token"], recs[2]["top_token"])
                v_mean = round((v_gq + v_gn + v_qn) / 3.0, 4)
                print(f"  [VPIN3] {iid:14s}: mean_VPIN={v_mean:.4f} (G-Q={v_gq:.3f}, G-N={v_gn:.3f}, Q-N={v_qn:.3f})", flush=True)

    # ---------------- STAGE 2: HOSTED GEMINI 4 QUARTET ----------------
    if args.phase in ("all", "hosted"):
        agy_bin = detect_agy_real_binary()
        if not agy_bin:
            raise FileNotFoundError("agy.real not found")
        sched = build_hosted_schedule(suite, preloaded)
        total_hosted = sum(len(v) for v in sched.values())
        already_done = sum(
            1
            for fam, tasks in sched.items()
            for item, eff in tasks
            if f"{item['item_id']}::{fam}::{eff}" in hosted_map
        )
        print(
            f"[E034] Stage 2: Hosted Gemini 4 Quartet ({total_hosted} fresh turns across 4 families; "
            f"{already_done} cached, {total_hosted - already_done} remaining; + {len(preloaded)} preloaded Entry 032B anchors)",
            flush=True,
        )
        progress = {"done": already_done}

        def _family_worker(fam: str, tasks: list[tuple[dict[str, Any], str]]) -> tuple[str, int, int]:
            ok_cnt = 0
            err_cnt = 0
            for item, eff in tasks:
                key = f"{item['item_id']}::{fam}::{eff}"
                if key in hosted_map:
                    if hosted_map[key].get("action") == "THINK_CAPTURED":
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                    continue
                rec = run_hosted_turn_isolated(agy_bin, item, fam, eff)
                with _LOCK:
                    hosted_map[key] = rec
                    progress["done"] += 1
                    cur_done = progress["done"]
                append_checkpoint(CKPT_HOSTED, rec)
                stream_hosted_to_gem(sess, rec)
                if rec["action"] == "THINK_CAPTURED":
                    ok_cnt += 1
                else:
                    err_cnt += 1
                print(
                    f"  [hosted {cur_done:3d}/{total_hosted}] {rec['agy_model']:26s} {item['item_id']:14s} -> "
                    f"thk={rec['thinking_tokens']:5d} out={rec['output_tokens']:4d} pred={rec['normalized_pred']:10s} "
                    f"gold={rec['gold']:10s} ok={str(rec['correct']):5s} act={rec['action']} ({rec['wall_s']:.1f}s)",
                    flush=True,
                )
            return fam, ok_cnt, err_cnt

        with ThreadPoolExecutor(max_workers=min(int(args.max_workers), len(HOSTED_FAMILIES))) as ex:
            futs = [ex.submit(_family_worker, fam, sched[fam]) for fam in HOSTED_FAMILIES]
            for fut in as_completed(futs):
                fam, ok_c, err_c = fut.result()
                print(f"[E034] Family lane complete: {fam} -> ok={ok_c}, err={err_c}", flush=True)

    n_rows = export_public_telemetry(local_map, hosted_map)
    ok_chain, chain_msg = sess.verify_chain()
    print(f"[E034] Exported {n_rows} sanitized records to {PUBLIC_TELEMETRY_OUT.name}; GEM chain={ok_chain} ({chain_msg})", flush=True)
    sess.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
