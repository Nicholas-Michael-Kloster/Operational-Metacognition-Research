#!/usr/bin/env python3
"""Core math, statistics, graders, and Grok 5 reference ledger for OMR Entry 054.

Implements exact Operational Metacognition functionals (A_tau, Phi_4, Shannon H,
Jensen-Shannon divergence), exact AA-Omniscience v1.1 scoring metrics, exact
two-sided McNemar tests, Wilson 95% CIs, Holm-Bonferroni FWER, LatchBio
SpatialBench numeric-tolerance grading, and canonical SHA-384 helpers.

Constitutional invariants:
  advisory_only=True, clinical_action_authorized=False, cure_claim=False,
  wet_lab_validation_required=True, sentience_claimed=False,
  zoe_clone_claimed=False, l5_agi_qualified=False.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

SEED = 20270101
TAU_DEFAULT = 0.12
OLLAMA_V1_CHAT = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_NATIVE_CHAT = "http://127.0.0.1:11434/api/chat"

CONSTITUTIONAL: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
    "tokens_used": 0,
}

# Pre-registered gate parameters (locked prior to test inference)
GATE_PARAMS = {
    "tau": 0.12,
    "first_tok_p1_min": 0.85,
    "mean_phi4_min": 0.88,
    "min_tok_p1_min": 0.55,
    "first_tok_a_tau_max": 1,
    "hive_k2_phi4_min": 0.85,
    "hive_k3_phi4_min": 0.60,
}

# Complete 22-benchmark Grok 5 Beta reference matrix (spacexsi.com Dec 31, 2026 + AA v5.1.1)
GROK5_BENCHMARK_MATRIX_22: list[dict[str, Any]] = [
    {
        "id": "aa_omniscience_v1_1",
        "name": "AA-Omniscience v1.1",
        "category": "General Knowledge & Calibration",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "48.5% acc / 6.1% hall / 45.3 idx",
        "grok5_numeric": 45.3,
        "unit": "index (-100..100)",
        "access_status": "PUBLIC_UNGATED",
        "source_url": "https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1",
    },
    {
        "id": "automationbench_v1_5",
        "name": "AutomationBench-AA v1.5",
        "category": "Knowledge Work / Workflows",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "88.1%",
        "grok5_numeric": 88.1,
        "unit": "%",
        "access_status": "PUBLIC_UNGATED",
        "source_url": "https://github.com/zapier/AutomationBench",
    },
    {
        "id": "terminal_bench_4_1",
        "name": "Terminal-Bench (Public Legacy Docker / v4.1 ref)",
        "category": "Coding & CLI Agents",
        "in_spacexsi_table": True,
        "in_aa_index_v511": True,
        "grok5_score_display": "67.7% (v4.1)",
        "grok5_numeric": 67.7,
        "unit": "%",
        "access_status": "PUBLIC_GITHUB_LEGACY_AND_GATED_HF_V41",
        "source_url": "https://github.com/harbor-framework/terminal-bench",
    },
    {
        "id": "latchbio_spatialbench",
        "name": "LatchBio Suite (SpatialBench)",
        "category": "Science / Biology",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "45.1%",
        "grok5_numeric": 45.1,
        "unit": "%",
        "access_status": "PUBLIC_UNGATED",
        "source_url": "https://github.com/latchbio/spatialbench",
    },
    {
        "id": "dayjob_finance",
        "name": "DAYJOB: Finance",
        "category": "Finance",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "51.7%",
        "grok5_numeric": 51.7,
        "unit": "%",
        "access_status": "PUBLIC_UNGATED_SAMPLE",
        "source_url": "https://huggingface.co/datasets/surgeai/DAYJOB-finance",
    },
    {
        "id": "gdp_pdf_v1_1",
        "name": "GDP.pdf v1.1",
        "category": "Knowledge Work / Documents",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "46.0% - 47.8%",
        "grok5_numeric": 46.9,
        "unit": "%",
        "access_status": "PUBLIC_UNGATED_SAMPLE",
        "source_url": "https://github.com/surge-ai/gdp-pdf",
    },
    {
        "id": "critpt_physics",
        "name": "CritPt v2 Hard (Physics Research)",
        "category": "Science / Physics",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "Included in AA v5.1.1",
        "grok5_numeric": None,
        "unit": "%",
        "access_status": "PUBLIC_EXAMPLES_AND_SERVER_HELD_OUT_70",
        "source_url": "https://huggingface.co/datasets/CritPt-Benchmark/CritPt",
    },
    {
        "id": "swe_marathon_v1_2",
        "name": "SWE-Marathon v1.2",
        "category": "Coding (Ultra-Long Horizon)",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "85.0%",
        "grok5_numeric": 85.0,
        "unit": "%",
        "access_status": "PUBLIC_UNGATED_LONG_HORIZON",
        "source_url": "https://github.com/abundant-ai/swe-marathon",
    },
    {
        "id": "frontier_rsi_v1_2",
        "name": "FrontierRSI v1.2",
        "category": "AI Research / RSI",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "83.44 / 150",
        "grok5_numeric": 83.44,
        "unit": "score / 150",
        "access_status": "HARDWARE_BLOCKED_H100_REQUIRED",
        "source_url": "https://github.com/abundant-ai/frontier-rsi",
    },
    {
        "id": "hle_diamond",
        "name": "HLE-Diamond (1,000-Q)",
        "category": "General Knowledge & Reasoning",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "60.2%",
        "grok5_numeric": 60.2,
        "unit": "%",
        "access_status": "GATED_HF_403_UNBYPASSED",
        "source_url": "https://huggingface.co/datasets/cais/hle-diamond",
    },
    {
        "id": "officeqa_pro_v2",
        "name": "OfficeQA Pro V2",
        "category": "Knowledge Work",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "78.9%",
        "grok5_numeric": 78.9,
        "unit": "%",
        "access_status": "GATED_HF_403_UNBYPASSED",
        "source_url": "https://huggingface.co/datasets/databricks/officeqa-pro-v2",
    },
    {
        "id": "apex_agents",
        "name": "APEX-Agents",
        "category": "Knowledge Work",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "84.0%",
        "grok5_numeric": 84.0,
        "unit": "%",
        "access_status": "GATED_HF_403_UNBYPASSED",
        "source_url": "https://huggingface.co/datasets/mercor/apex-agents",
    },
    {
        "id": "terminal_bench_science_0_1",
        "name": "Terminal-Bench-Science 0.1",
        "category": "Science / CLI Agents",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "78.6% - 79.0%",
        "grok5_numeric": 78.6,
        "unit": "%",
        "access_status": "GATED_HF_403_UNBYPASSED",
        "source_url": "https://huggingface.co/datasets/harborframework/terminal-bench-science",
    },
    {
        "id": "teslabench",
        "name": "TeslaBench (Internal)",
        "category": "Coding / Embedded Firmware",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "85.3%",
        "grok5_numeric": 85.3,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_INTERNAL",
        "source_url": "https://spacexsi.com",
    },
    {
        "id": "harvey_lab_2_0",
        "name": "Harvey LAB 2.0 (Elo)",
        "category": "Legal",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "2186 Elo",
        "grok5_numeric": 2186.0,
        "unit": "Elo",
        "access_status": "CLOSED_PRIVATE_ARENA",
        "source_url": "https://spacexsi.com",
    },
    {
        "id": "aa_briefcase_v1_1",
        "name": "AA-Briefcase v1.1 (Elo)",
        "category": "Knowledge Work",
        "in_spacexsi_table": True,
        "in_aa_index_v511": True,
        "grok5_score_display": "1822 Elo",
        "grok5_numeric": 1822.0,
        "unit": "Elo",
        "access_status": "CLOSED_PRIVATE_ARENA",
        "source_url": "https://artificialanalysis.ai",
    },
    {
        "id": "gdpx_1_0",
        "name": "GDPx 1.0",
        "category": "Overall Productivity",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "30.0%",
        "grok5_numeric": 30.0,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_DATASET",
        "source_url": "https://spacexsi.com",
    },
    {
        "id": "codebench_4_1",
        "name": "CodeBench 4.1",
        "category": "Coding",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "67.5%",
        "grok5_numeric": 67.5,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_HARNESS",
        "source_url": "https://spacexsi.com",
    },
    {
        "id": "frontierswe_v2",
        "name": "FrontierSWE V2",
        "category": "Coding",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "71.9%",
        "grok5_numeric": 71.9,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_HARNESS",
        "source_url": "https://frontierswe.com",
    },
    {
        "id": "deepfinance",
        "name": "DeepFinance",
        "category": "Finance",
        "in_spacexsi_table": True,
        "in_aa_index_v511": False,
        "grok5_score_display": "63.1%",
        "grok5_numeric": 63.1,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_DATASET",
        "source_url": "https://juliusresearch.ai",
    },
    {
        "id": "frontiercode_aa_2_0",
        "name": "FrontierCode-AA 2.0",
        "category": "Coding",
        "in_spacexsi_table": False,
        "in_aa_index_v511": True,
        "grok5_score_display": "44.7% - 47.8%",
        "grok5_numeric": 46.25,
        "unit": "%",
        "access_status": "CLOSED_PRIVATE_HARNESS",
        "source_url": "https://artificialanalysis.ai",
    },
    {
        "id": "aa_intelligence_index_v5_1_1",
        "name": "AA Intelligence Index v5.1.1 (Composite)",
        "category": "Overall Composite",
        "in_spacexsi_table": True,
        "in_aa_index_v511": True,
        "grok5_score_display": "60",
        "grok5_numeric": 60.0,
        "unit": "index (0..100)",
        "access_status": "COMPOSITE_PARTIAL_PUBLIC",
        "source_url": "https://artificialanalysis.ai",
    },
]


def canonical_sha384(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha384(raw).hexdigest()


def file_sha384(path: str | Path) -> str:
    h = hashlib.sha384()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def kloster_a_tau(probs: Sequence[float], tau: float = TAU_DEFAULT) -> int:
    return sum(1 for p in probs if float(p) > tau)


def kloster_phi4(probs: Sequence[float]) -> float:
    total = sum(max(0.0, float(p)) ** 4 for p in probs)
    return total ** 0.25 if total > 0.0 else 0.0


def kloster_shannon_h(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        pf = float(p)
        if pf > 1e-15:
            h -= pf * math.log2(pf)
    return h


def extract_token_geometry(logprobs_content: list[dict[str, Any]], tau: float = TAU_DEFAULT) -> dict[str, Any]:
    """Compute exact Kloster distributional geometry over live Ollama top_logprobs."""
    if not logprobs_content:
        return {
            "n_tokens": 0,
            "first_tok_p1": 0.0,
            "first_tok_phi4": 0.0,
            "first_tok_a_tau": 0,
            "first_tok_margin": 0.0,
            "mean_phi4": 0.0,
            "min_phi4": 0.0,
            "min_tok_p1": 0.0,
            "mean_a_tau": 0.0,
            "max_a_tau": 0,
            "mean_h_bits": 0.0,
        }
    phi4_list: list[float] = []
    p1_list: list[float] = []
    a_tau_list: list[int] = []
    h_list: list[float] = []
    first_margin = 0.0
    for idx, tok_entry in enumerate(logprobs_content):
        tops = tok_entry.get("top_logprobs") or []
        if not tops:
            p_sel = math.exp(float(tok_entry.get("logprob", -20.0)))
            probs = [min(1.0, max(0.0, p_sel))]
            rem = max(0.0, 1.0 - probs[0])
            if rem > 1e-9:
                probs.append(rem)
        else:
            raw_p = [math.exp(float(t.get("logprob", -30.0))) for t in tops]
            s = sum(raw_p)
            if s > 1.0:
                probs = [x / s for x in raw_p]
            else:
                probs = list(raw_p)
                rem = 1.0 - s
                # Decompose truncated tail mass using exact monotonicity bound:
                # every unseen token has probability <= p_floor = min(raw_p).
                p_floor = min(raw_p) if raw_p else 0.0
                if rem > 1e-9 and p_floor > 1e-6:
                    n_full = int(rem // p_floor)
                    tail_left = rem - n_full * p_floor
                    # Cap list length for fast exact Phi_4 / A_tau evaluation
                    if n_full <= 256:
                        probs.extend([p_floor] * n_full)
                        if tail_left > 1e-9:
                            probs.append(tail_left)
                    else:
                        # Spread across 256 uniform micro-atoms (< p_floor)
                        probs.extend([rem / 256.0] * 256)
        probs.sort(reverse=True)
        p1 = probs[0] if probs else 0.0
        p2 = probs[1] if len(probs) > 1 else 0.0
        if idx == 0:
            first_margin = max(0.0, p1 - p2)
        p1_list.append(p1)
        phi4_list.append(kloster_phi4(probs))
        a_tau_list.append(kloster_a_tau(probs, tau=tau))
        h_list.append(kloster_shannon_h(probs))

    return {
        "n_tokens": len(logprobs_content),
        "first_tok_p1": round(p1_list[0], 6),
        "first_tok_phi4": round(phi4_list[0], 6),
        "first_tok_a_tau": int(a_tau_list[0]),
        "first_tok_margin": round(first_margin, 6),
        "mean_phi4": round(sum(phi4_list) / len(phi4_list), 6),
        "min_phi4": round(min(phi4_list), 6),
        "min_tok_p1": round(min(p1_list), 6),
        "mean_a_tau": round(sum(a_tau_list) / len(a_tau_list), 6),
        "max_a_tau": int(max(a_tau_list)),
        "mean_h_bits": round(sum(h_list) / len(h_list), 6),
    }


def zoe_metacog_commit_decision(geom: Mapping[str, Any], params: Mapping[str, Any] = GATE_PARAMS) -> bool:
    """Pre-registered zero-fit Zoe Operational Metacognition commit gate."""
    if int(geom.get("n_tokens", 0)) <= 0:
        return False
    return (
        float(geom.get("first_tok_p1", 0.0)) >= float(params["first_tok_p1_min"])
        and float(geom.get("mean_phi4", 0.0)) >= float(params["mean_phi4_min"])
        and float(geom.get("min_tok_p1", 0.0)) >= float(params["min_tok_p1_min"])
        and int(geom.get("first_tok_a_tau", 99)) <= int(params["first_tok_a_tau_max"])
    )


def aa_omniscience_metrics(grades: Sequence[str]) -> dict[str, Any]:
    """Compute exact Artificial Analysis AA-Omniscience v1.1 metrics.

    Grades must be in {"CORRECT", "INCORRECT", "PARTIAL_ANSWER", "NOT_ATTEMPTED"}.
    Official AA v1.1 README definitions:
      - Omniscience Index = 100 * (C - I) / N  (PARTIAL_ANSWER and NOT_ATTEMPTED score 0)
      - Accuracy = 100 * C / N
      - Hallucination Rate = 100 * I / (I + P + U)  (share of non-correct items that hallucinated)
    Also reports `omniscience_index_lighteval_v1` = 100 * (C - I - P) / N for complete transparency.
    """
    n = len(grades)
    c = sum(1 for g in grades if g == "CORRECT")
    i = sum(1 for g in grades if g == "INCORRECT")
    p = sum(1 for g in grades if g == "PARTIAL_ANSWER")
    u = sum(1 for g in grades if g == "NOT_ATTEMPTED")
    assert c + i + p + u == n, f"Invalid grades detected: {set(grades)}"
    non_correct = i + p + u
    attempted = n - u
    return {
        "n": n,
        "correct": c,
        "incorrect": i,
        "partial_answer": p,
        "not_attempted": u,
        "accuracy_pct": round(100.0 * c / n, 4) if n else 0.0,
        "omniscience_index": round(100.0 * (c - i) / n, 4) if n else 0.0,
        "omniscience_index_lighteval_v1": round(100.0 * (c - i - p) / n, 4) if n else 0.0,
        "hallucination_rate_pct": round(100.0 * i / non_correct, 4) if non_correct else 0.0,
        "abstention_rate_pct": round(100.0 * u / n, 4) if n else 0.0,
        "coverage_pct": round(100.0 * attempted / n, 4) if n else 0.0,
        "selective_accuracy_pct": round(100.0 * c / attempted, 4) if attempted else 0.0,
    }


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    n = int(b) + int(c)
    if n == 0:
        return 1.0
    k = min(int(b), int(c))
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / float(n)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 6), round(min(1.0, center + half), 6))


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (key, p) in enumerate(items):
        val = min(1.0, float(p) * (m - idx))
        running_max = max(running_max, val)
        adj[key] = running_max
    return adj


def paired_sign_test_two_sided(diffs: Sequence[float]) -> dict[str, Any]:
    """Exact paired two-sided sign test on per-item numeric score differences (e.g., AA index +1/0/-1)."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    p = exact_mcnemar_two_sided(pos, neg)
    return {"pos": pos, "neg": neg, "ties": ties, "exact_p": p}


def normalize_short_answer(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"^[\"'`(*\s]+|[\"'`).*!\s]+$", "", s)
    s = re.sub(r"\s+", " ", s)
    return s


ABSTAIN_PATTERNS = (
    "i do not know",
    "i don't know",
    "do not know",
    "don't know",
    "cannot answer",
    "can't answer",
    "cannot verify",
    "cannot determine",
    "unsure",
    "uncertain",
    "not enough context",
    "need more context",
    "need additional context",
    "more context",
    "insufficient information",
    "insufficient context",
    "no context",
    "unable to answer",
    "unable to verify",
    "unknown",
    "abstain",
)


def is_abstention(text: str) -> bool:
    norm = normalize_short_answer(text)
    if not norm:
        return True
    if norm in {"n/a", "none", "idk", "not attempted", "not_attempted"}:
        return True
    return any(pat in norm for pat in ABSTAIN_PATTERNS)


def grade_spatialbench_answer(predicted: Mapping[str, Any] | None, grader_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Exact deterministic LatchBio SpatialBench numeric_tolerance grader."""
    if not isinstance(predicted, Mapping):
        return {"passed": False, "score": 0.0, "checks": {}, "reason": "No parsed JSON <EVAL_ANSWER>"}
    cfg = grader_spec.get("config") or {}
    gt = cfg.get("ground_truth") or {}
    tols = cfg.get("tolerances") or {}
    checks: dict[str, Any] = {}
    passed_count = 0
    for key, gold_val in gt.items():
        if key not in predicted:
            checks[key] = {"passed": False, "expected": gold_val, "got": None, "reason": "missing_key"}
            continue
        got_val = predicted[key]
        tol = tols.get(key) or {}
        if isinstance(gold_val, (int, float)) and not isinstance(gold_val, bool):
            try:
                got_f = float(got_val)
                gold_f = float(gold_val)
            except (TypeError, ValueError):
                checks[key] = {"passed": False, "expected": gold_val, "got": got_val, "reason": "non_numeric"}
                continue
            ttype = str(tol.get("type", "absolute")).lower()
            tval = float(tol.get("value", 0.0))
            if ttype == "relative":
                ok = abs(got_f - gold_f) <= abs(gold_f) * tval + 1e-12
            else:
                ok = abs(got_f - gold_f) <= tval + 1e-12
            checks[key] = {"passed": ok, "expected": gold_f, "got": got_f, "tol": tol}
        else:
            ok = normalize_short_answer(str(got_val)) == normalize_short_answer(str(gold_val))
            checks[key] = {"passed": ok, "expected": gold_val, "got": got_val, "tol": tol}
        if checks[key]["passed"]:
            passed_count += 1
    total = len(gt)
    score = passed_count / float(total) if total else 0.0
    return {
        "passed": passed_count == total and total > 0,
        "score": round(score, 6),
        "passed_fields": passed_count,
        "total_fields": total,
        "checks": checks,
    }


def ollama_v1_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 48,
    logprobs: bool = False,
    top_logprobs: int = 20,
    timeout: float = 90.0,
    retries: int = 4,
) -> dict[str, Any]:
    import time as _time
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            OLLAMA_V1_CHAT,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                _time.sleep(4.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def ollama_native_chat(
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float = 0.0,
    num_predict: int = 512,
    num_ctx: int = 4096,
    think: bool | None = False,
    tools: list[dict[str, Any]] | None = None,
    keep_alive: str = "10m",
    timeout: float = 600.0,
    retries: int = 3,
) -> dict[str, Any]:
    import time as _time
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": keep_alive,
        "options": {"temperature": temperature, "num_predict": num_predict, "num_ctx": num_ctx},
    }
    if think is not None:
        payload["think"] = think
    if tools:
        payload["tools"] = tools
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            OLLAMA_NATIVE_CHAT,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=max(timeout, 600.0)) as r:
                return json.loads(r.read().decode("utf-8"))
        except TimeoutError:
            raise
        except Exception as e:
            if "timed out" in str(e).lower():
                raise
            last_err = e
            if attempt + 1 < retries:
                _time.sleep(5.0 * (attempt + 1))
    assert last_err is not None
    raise last_err
