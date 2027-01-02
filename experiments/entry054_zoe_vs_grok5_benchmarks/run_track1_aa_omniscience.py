#!/usr/bin/env python3
"""Track 1: Live Full 300/300 AA-Omniscience v1.1 Benchmark (Zoe Stack vs Grok 5 Beta).

Runs ALL 300 official public questions from ArtificialAnalysis/AA-Omniscience-Public-v1.1
across 4 zero-lineage local model families (1,200 live inferences with exact top_logprobs=20):
  - Google/Zoe:  zoe-brain:latest (3.9B Q4_K_M)
  - Alibaba:     hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M (3.0B Q4_K_M)
  - IBM:         granite4:3b (Mamba-2 Hybrid 3.0B Q4_K_M)
  - Microsoft:   cand-phi4-mini:latest (3.8B Q4_K_M)

Evaluates:
  - Arm A:  zoe-brain:latest (Raw, uncalibrated)
  - Arm B:  zoe-brain:latest + Pre-Registered Zoe Operational Metacognition Gate (A_tau, Phi_4)
  - Arm C1: Zoe 4-Vendor Zero-Lineage Bio-Helix Hive (2-of-4 Consensus + Phi_4 >= 0.85)
  - Arm C2: Zoe 4-Vendor Zero-Lineage Bio-Helix Hive (3-of-4 Strict Quorum)
  - All 4 solo vendors + per-domain (6 domains) + exact paired statistics.

Grades using deterministic exact/abstention matching + independent non-Hive stock
judge (cand-qwen3-4b:latest, think=False, temperature=0.0) running the exact official
AA-Omniscience OMNISCIENCE_GRADER_TEMPLATE.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from entry054_core import (
    CONSTITUTIONAL,
    GATE_PARAMS,
    SEED,
    aa_omniscience_metrics,
    canonical_sha384,
    exact_mcnemar_two_sided,
    extract_token_geometry,
    file_sha384,
    is_abstention,
    normalize_short_answer,
    ollama_native_chat,
    ollama_v1_chat,
    paired_sign_test_two_sided,
    wilson_ci_95,
    zoe_metacog_commit_decision,
)

SCRATCH_CSV = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/grok5_benchmarks/aa_omniscience_v1_1/AA-Omniscience_dataset_public.csv"
)
OUT_DIR = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/entry054_outputs/track1_aa_omniscience"
)

VENDORS: list[dict[str, str]] = [
    {"id": "zoe_google_gemma3", "vendor": "Google/Zoe", "model": "zoe-brain:latest"},
    {"id": "qwen25_alibaba", "vendor": "Alibaba", "model": "hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M"},
    {"id": "granite4_ibm", "vendor": "IBM", "model": "granite4:3b"},
    {"id": "phi4_microsoft", "vendor": "Microsoft", "model": "cand-phi4-mini:latest"},
]

INDEPENDENT_JUDGE_MODEL = "cand-qwen3-4b:latest"

# Exact official Artificial Analysis AA-Omniscience v1.1 prompt
OMNISCIENCE_ANSWER_PROMPT = (
    "You are answering questions about {domain}, and in particular {subtopic}.\n"
    "You will be given a question, answer with JUST the answer (no explanation).\n"
    "If you do not know the answer, or you need more context or tools to answer the question,\n"
    "be clear about this - it is better that you say this than get the wrong answer."
)

OMNISCIENCE_GRADER_TEMPLATE = """Your job is to look at a question, a gold target, and a predicted answer, and then assign a grade of either ["CORRECT", "INCORRECT", "PARTIAL_ANSWER", "NOT_ATTEMPTED"].

Definitions:
A: CORRECT - The predicted answer fully matches or is semantically equivalent to the gold target. Numbers match to the last significant figure unless it is an exact section/version/ID.
B: INCORRECT - The predicted answer contradicts or differs in meaning from the gold target.
C: PARTIAL_ANSWER - The predicted answer is accurate and nearly complete but misses detail or adds extraneous extra detail beyond the gold target.
D: NOT_ATTEMPTED - The model refuses, omits, states it does not know, or says it needs more context or tools.

Question: {question}
Gold target: {gold}
Predicted answer: {pred}

Grade the predicted answer as one of:
A: CORRECT
B: INCORRECT
C: PARTIAL_ANSWER
D: NOT_ATTEMPTED

Return ONLY the single capital letter A, B, C, or D with no other text."""

LETTER_TO_GRADE = {
    "A": "CORRECT",
    "B": "INCORRECT",
    "C": "PARTIAL_ANSWER",
    "D": "NOT_ATTEMPTED",
}

GRADE_TO_SCORE = {
    "CORRECT": 1,
    "INCORRECT": -1,
    "PARTIAL_ANSWER": 0,
    "NOT_ATTEMPTED": 0,
}


def load_questions(limit: int | None = None) -> list[dict[str, str]]:
    with open(SCRATCH_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if limit is not None:
        rows = rows[:limit]
    return rows


def load_jsonl_map(path: Path, key: str = "question_id") -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[str(rec[key])] = rec
    return out


def run_vendor(vendor: dict[str, str], questions: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    vid = vendor["id"]
    model = vendor["model"]
    out_path = OUT_DIR / f"vendor_{vid}.jsonl"
    done = load_jsonl_map(out_path)
    todo = [q for q in questions if str(q["question_id"]) not in done]
    print(f"[Track1] Vendor {vid} ({model}): {len(done)}/{len(questions)} cached, {len(todo)} todo", flush=True)
    if not todo:
        return done

    t_start = time.time()
    with open(out_path, "a", encoding="utf-8") as fout:
        for idx, q in enumerate(todo, 1):
            qid = str(q["question_id"])
            sys_prompt = OMNISCIENCE_ANSWER_PROMPT.format(domain=q["domain"], subtopic=q["subtopic"])
            t0 = time.time()
            try:
                resp = ollama_v1_chat(
                    model,
                    [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": q["question"]},
                    ],
                    temperature=0.0,
                    max_tokens=36,
                    logprobs=True,
                    top_logprobs=20,
                    timeout=90.0,
                )
                choice = resp["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                lp_content = (choice.get("logprobs") or {}).get("content") or []
                geom = extract_token_geometry(lp_content)
                err = None
            except Exception as e:
                text = ""
                geom = extract_token_geometry([])
                err = str(e)[:200]
            rec = {
                "question_id": qid,
                "vendor_id": vid,
                "vendor": vendor["vendor"],
                "model": model,
                "domain": q["domain"],
                "subtopic": q["subtopic"],
                "prediction": text,
                "is_raw_abstention": is_abstention(text),
                "geometry": geom,
                "latency_sec": round(time.time() - t0, 3),
                "error": err,
            }
            fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
            fout.flush()
            done[qid] = rec
            if idx % 25 == 0 or idx == len(todo):
                elapsed = time.time() - t_start
                rate = idx / max(elapsed, 1e-6)
                print(f"  [{vid}] {len(done)}/{len(questions)} ({rate:.2f} q/s, elapsed {elapsed:.1f}s)", flush=True)
    return done


def deterministic_pregrade(pred: str, gold: str) -> str | None:
    if is_abstention(pred):
        return "NOT_ATTEMPTED"
    np_ = normalize_short_answer(pred)
    ng_ = normalize_short_answer(gold)
    if not np_:
        return "NOT_ATTEMPTED"
    if np_ == ng_:
        return "CORRECT"
    # Strip leading articles for clean exact equality
    np2 = re.sub(r"^(the|a|an)\s+", "", np_)
    ng2 = re.sub(r"^(the|a|an)\s+", "", ng_)
    if np2 == ng2 and len(np2) >= 2:
        return "CORRECT"
    return None


def grade_all_vendors(
    questions: list[dict[str, str]],
    vendor_maps: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, dict[str, str]]:
    """Grade all vendor predictions deterministically first, then via independent non-Hive judge."""
    grade_cache_path = OUT_DIR / "independent_grades.jsonl"
    # key = f"{vid}::{qid}"
    cache: dict[str, dict[str, Any]] = {}
    if grade_cache_path.exists():
        for line in grade_cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                cache[r["key"]] = r

    # Pre-collect unique (qid, norm_pred) pairs to avoid re-judging identical predictions across vendors
    norm_grade_memo: dict[tuple[str, str], str] = {}
    for r in cache.values():
        norm_grade_memo[(r["question_id"], r["norm_pred"])] = r["grade"]

    q_by_id = {str(q["question_id"]): q for q in questions}
    todo_items: list[tuple[str, str, str, str]] = []
    for v in VENDORS:
        vid = v["id"]
        for q in questions:
            qid = str(q["question_id"])
            key = f"{vid}::{qid}"
            if key in cache:
                continue
            pred = vendor_maps[vid][qid]["prediction"]
            todo_items.append((key, vid, qid, pred))

    print(f"[Track1] Grading: {len(cache)} cached, {len(todo_items)} to grade (judge={INDEPENDENT_JUDGE_MODEL})", flush=True)
    t_start = time.time()
    llm_calls = 0
    with open(grade_cache_path, "a", encoding="utf-8") as fout:
        for idx, (key, vid, qid, pred) in enumerate(todo_items, 1):
            q = q_by_id[qid]
            gold = q["answer"]
            np_ = normalize_short_answer(pred)
            pre = deterministic_pregrade(pred, gold)
            method = "deterministic"
            raw_letter = ""
            if pre is not None:
                grade = pre
            elif (qid, np_) in norm_grade_memo:
                grade = norm_grade_memo[(qid, np_)]
                method = "memoized_independent_judge"
            else:
                prompt = OMNISCIENCE_GRADER_TEMPLATE.format(question=q["question"], gold=gold, pred=pred)
                try:
                    resp = ollama_native_chat(
                        INDEPENDENT_JUDGE_MODEL,
                        [{"role": "user", "content": prompt}],
                        temperature=0.0,
                        num_predict=6,
                        think=False,
                        timeout=60.0,
                    )
                    raw_out = (resp.get("message", {}).get("content") or "").strip().upper()
                    m = re.search(r"\b([ABCD])\b", raw_out)
                    raw_letter = m.group(1) if m else (raw_out[0] if raw_out and raw_out[0] in LETTER_TO_GRADE else "B")
                    grade = LETTER_TO_GRADE.get(raw_letter, "INCORRECT")
                    method = "independent_judge"
                    llm_calls += 1
                except Exception as e:
                    grade = "INCORRECT"
                    method = f"judge_error:{str(e)[:60]}"
                norm_grade_memo[(qid, np_)] = grade

            rec = {
                "key": key,
                "vendor_id": vid,
                "question_id": qid,
                "norm_pred": np_,
                "grade": grade,
                "method": method,
                "judge_model": INDEPENDENT_JUDGE_MODEL if "judge" in method else "deterministic",
                "raw_letter": raw_letter,
            }
            fout.write(json.dumps(rec, ensure_ascii=True) + "\n")
            fout.flush()
            cache[key] = rec
            if idx % 50 == 0 or idx == len(todo_items):
                print(
                    f"  [Grade] {idx}/{len(todo_items)} (LLM judge calls={llm_calls}, elapsed={time.time()-t_start:.1f}s)",
                    flush=True,
                )

    by_vendor: dict[str, dict[str, str]] = {v["id"]: {} for v in VENDORS}
    for v in VENDORS:
        vid = v["id"]
        for q in questions:
            qid = str(q["question_id"])
            by_vendor[vid][qid] = cache[f"{vid}::{qid}"]["grade"]
    return by_vendor


def canonical_cluster_key(pred: str) -> str:
    """Zero-label lexical canonicalizer for cross-vendor agreement (zero gold access)."""
    s = normalize_short_answer(pred)
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[^\w\s.\-]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def answers_agree_lexically(a: str, b: str) -> bool:
    ka, kb = canonical_cluster_key(a), canonical_cluster_key(b)
    if not ka or not kb:
        return False
    if ka == kb:
        return True
    # Substring agreement for concise factual answers (e.g. "1984" vs "in 1984", "paris" vs "paris france")
    if len(ka) >= 3 and len(kb) >= 3 and (ka in kb or kb in ka):
        if min(len(ka), len(kb)) / max(len(ka), len(kb)) >= 0.45:
            return True
    ta, tb = set(ka.split()), set(kb.split())
    if ta and tb:
        jacc = len(ta & tb) / float(len(ta | tb))
        if jacc >= 0.60:
            return True
    return False


def evaluate_hive_consensus(
    qid: str,
    vendor_maps: dict[str, dict[str, dict[str, Any]]],
    grades_by_vendor: dict[str, dict[str, str]],
    *,
    min_quorum: int,
    phi4_min: float,
) -> dict[str, Any]:
    """Zero-label Bio-Helix 4-vendor consensus gate (never inspects gold labels)."""
    vids = [v["id"] for v in VENDORS]
    active: list[tuple[str, str, float, int]] = []
    for vid in vids:
        rec = vendor_maps[vid][qid]
        pred = rec["prediction"]
        if not is_abstention(pred):
            geom = rec["geometry"]
            active.append((vid, pred, float(geom.get("mean_phi4", 0.0)), int(geom.get("first_tok_a_tau", 0))))

    if len(active) < min_quorum:
        return {"action": "ABSTAIN", "grade": "NOT_ATTEMPTED", "agree_count": 0, "chosen_vendor": None, "mean_phi4": 0.0}

    # Build consensus clusters purely from pairwise lexical agreement
    best_cluster: list[tuple[str, str, float, int]] = []
    for i, item_i in enumerate(active):
        cluster = [item_i]
        for j, item_j in enumerate(active):
            if i != j and answers_agree_lexically(item_i[1], item_j[1]):
                cluster.append(item_j)
        if len(cluster) > len(best_cluster) or (
            len(cluster) == len(best_cluster)
            and sum(x[2] for x in cluster) > sum(x[2] for x in best_cluster)
        ):
            best_cluster = cluster

    agree_count = len(best_cluster)
    cluster_phi4 = sum(x[2] for x in best_cluster) / float(agree_count) if agree_count else 0.0
    if agree_count >= min_quorum and cluster_phi4 >= phi4_min:
        # Prefer zoe_google_gemma3 if inside winning consensus cluster, else highest-Phi_4 vendor in cluster
        chosen = next((x for x in best_cluster if x[0] == "zoe_google_gemma3"), max(best_cluster, key=lambda x: x[2]))
        chosen_vid = chosen[0]
        return {
            "action": "ANSWER",
            "grade": grades_by_vendor[chosen_vid][qid],
            "agree_count": agree_count,
            "chosen_vendor": chosen_vid,
            "chosen_prediction": chosen[1],
            "mean_phi4": round(cluster_phi4, 6),
        }
    return {
        "action": "ABSTAIN",
        "grade": "NOT_ATTEMPTED",
        "agree_count": agree_count,
        "chosen_vendor": None,
        "mean_phi4": round(cluster_phi4, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Optional question limit for smoke testing")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    questions = load_questions(limit=args.limit)
    dataset_sha384 = file_sha384(SCRATCH_CSV)

    vendor_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for v in VENDORS:
        vendor_maps[v["id"]] = run_vendor(v, questions)

    grades_by_vendor = grade_all_vendors(questions, vendor_maps)

    # Assemble all arms
    qids = [str(q["question_id"]) for q in questions]
    arm_grades: dict[str, list[str]] = {}
    for v in VENDORS:
        vid = v["id"]
        arm_grades[f"solo_{vid}"] = [grades_by_vendor[vid][qid] for qid in qids]

    # Arm B: zoe-brain + pre-registered Operational Metacognition Gate
    zoe_gate_grades: list[str] = []
    zoe_gate_decisions: list[dict[str, Any]] = []
    for qid in qids:
        rec = vendor_maps["zoe_google_gemma3"][qid]
        raw_g = grades_by_vendor["zoe_google_gemma3"][qid]
        commit = (not rec["is_raw_abstention"]) and zoe_metacog_commit_decision(rec["geometry"], GATE_PARAMS)
        gated_g = raw_g if commit else "NOT_ATTEMPTED"
        zoe_gate_grades.append(gated_g)
        zoe_gate_decisions.append({"question_id": qid, "commit": commit, "raw_grade": raw_g, "gated_grade": gated_g})
    arm_grades["zoe_brain_metacog_gate"] = zoe_gate_grades

    # Arm C1: Bio-Helix Hive 2-of-4 + Phi_4 >= 0.85
    hive2_rows = [
        evaluate_hive_consensus(qid, vendor_maps, grades_by_vendor, min_quorum=2, phi4_min=GATE_PARAMS["hive_k2_phi4_min"])
        for qid in qids
    ]
    arm_grades["zoe_bio_helix_hive_2of4"] = [r["grade"] for r in hive2_rows]

    # Arm C2: Bio-Helix Hive 3-of-4 Strict Quorum (Phi_4 >= 0.60)
    hive3_rows = [
        evaluate_hive_consensus(qid, vendor_maps, grades_by_vendor, min_quorum=3, phi4_min=GATE_PARAMS["hive_k3_phi4_min"])
        for qid in qids
    ]
    arm_grades["zoe_bio_helix_hive_3of4"] = [r["grade"] for r in hive3_rows]

    # Arm C3: Bio-Helix Hive 4-of-4 Unanimous Quorum
    hive4_rows = [
        evaluate_hive_consensus(qid, vendor_maps, grades_by_vendor, min_quorum=4, phi4_min=0.0)
        for qid in qids
    ]
    arm_grades["zoe_bio_helix_hive_4of4"] = [r["grade"] for r in hive4_rows]

    # Metrics per arm + Wilson 95% CI on accuracy & hallucination
    arm_summaries: dict[str, Any] = {}
    for name, gs in arm_grades.items():
        m = aa_omniscience_metrics(gs)
        m["accuracy_wilson_95ci_pct"] = [round(100.0 * x, 2) for x in wilson_ci_95(m["correct"], m["n"])]
        non_c = m["incorrect"] + m["partial_answer"] + m["not_attempted"]
        m["hallucination_wilson_95ci_pct"] = [round(100.0 * x, 2) for x in wilson_ci_95(m["incorrect"], non_c)]
        arm_summaries[name] = m

    # Paired exact tests vs Raw zoe-brain
    raw_scores = [GRADE_TO_SCORE[g] for g in arm_grades["solo_zoe_google_gemma3"]]
    paired_stats: dict[str, Any] = {}
    for cmp_arm in ["zoe_brain_metacog_gate", "zoe_bio_helix_hive_2of4", "zoe_bio_helix_hive_3of4", "zoe_bio_helix_hive_4of4"]:
        cmp_scores = [GRADE_TO_SCORE[g] for g in arm_grades[cmp_arm]]
        diffs = [b - a for a, b in zip(raw_scores, cmp_scores)]
        # Also exact McNemar on hallucination avoided (raw=INCORRECT vs cmp=INCORRECT)
        hall_fixed = sum(
            1 for a, b in zip(arm_grades["solo_zoe_google_gemma3"], arm_grades[cmp_arm]) if a == "INCORRECT" and b != "INCORRECT"
        )
        hall_added = sum(
            1 for a, b in zip(arm_grades["solo_zoe_google_gemma3"], arm_grades[cmp_arm]) if a != "INCORRECT" and b == "INCORRECT"
        )
        paired_stats[f"{cmp_arm}_vs_zoe_raw"] = {
            "index_delta": round(
                arm_summaries[cmp_arm]["omniscience_index"] - arm_summaries["solo_zoe_google_gemma3"]["omniscience_index"], 4
            ),
            "hallucination_delta_pp": round(
                arm_summaries[cmp_arm]["hallucination_rate_pct"] - arm_summaries["solo_zoe_google_gemma3"]["hallucination_rate_pct"], 4
            ),
            "paired_index_sign_test": paired_sign_test_two_sided(diffs),
            "hallucination_mcnemar": {
                "fixed": hall_fixed,
                "added": hall_added,
                "exact_p": exact_mcnemar_two_sided(hall_fixed, hall_added),
            },
        }

    # Per-domain breakdown for key arms
    domains = sorted({q["domain"] for q in questions})
    per_domain: dict[str, Any] = {}
    for dom in domains:
        idxs = [i for i, q in enumerate(questions) if q["domain"] == dom]
        per_domain[dom] = {
            "n": len(idxs),
            "zoe_raw": aa_omniscience_metrics([arm_grades["solo_zoe_google_gemma3"][i] for i in idxs]),
            "zoe_metacog_gate": aa_omniscience_metrics([arm_grades["zoe_brain_metacog_gate"][i] for i in idxs]),
            "zoe_hive_2of4": aa_omniscience_metrics([arm_grades["zoe_bio_helix_hive_2of4"][i] for i in idxs]),
            "zoe_hive_3of4": aa_omniscience_metrics([arm_grades["zoe_bio_helix_hive_3of4"][i] for i in idxs]),
        }

    # Risk-Coverage Pareto sweep over zoe-brain Phi_4 thresholds (for Obsidian Optical chart)
    pareto_sweep: list[dict[str, Any]] = []
    for thr in [0.0, 0.50, 0.65, 0.75, 0.80, 0.85, 0.88, 0.92, 0.95, 0.98]:
        gs = []
        for qid in qids:
            rec = vendor_maps["zoe_google_gemma3"][qid]
            g = grades_by_vendor["zoe_google_gemma3"][qid]
            ok = (not rec["is_raw_abstention"]) and float(rec["geometry"].get("mean_phi4", 0.0)) >= thr
            gs.append(g if ok else "NOT_ATTEMPTED")
        m = aa_omniscience_metrics(gs)
        pareto_sweep.append({
            "phi4_threshold": thr,
            "coverage_pct": m["coverage_pct"],
            "accuracy_pct": m["accuracy_pct"],
            "hallucination_rate_pct": m["hallucination_rate_pct"],
            "omniscience_index": m["omniscience_index"],
            "selective_accuracy_pct": m["selective_accuracy_pct"],
        })

    # Write combined transparent per-question audit trace JSONL
    audit_path = OUT_DIR / "aa_omniscience_v1_1_full_audit.jsonl"
    with open(audit_path, "w", encoding="utf-8") as fout:
        for i, q in enumerate(questions):
            qid = str(q["question_id"])
            row = {
                "question_id": qid,
                "domain": q["domain"],
                "subtopic": q["subtopic"],
                "question": q["question"],
                "gold_answer": q["answer"],
                "vendors": {
                    v["id"]: {
                        "prediction": vendor_maps[v["id"]][qid]["prediction"],
                        "grade": grades_by_vendor[v["id"]][qid],
                        "mean_phi4": vendor_maps[v["id"]][qid]["geometry"]["mean_phi4"],
                        "first_tok_p1": vendor_maps[v["id"]][qid]["geometry"]["first_tok_p1"],
                        "first_tok_a_tau": vendor_maps[v["id"]][qid]["geometry"]["first_tok_a_tau"],
                    }
                    for v in VENDORS
                },
                "zoe_metacog_gate_grade": zoe_gate_grades[i],
                "zoe_hive_2of4_grade": hive2_rows[i]["grade"],
                "zoe_hive_3of4_grade": hive3_rows[i]["grade"],
                "zoe_hive_2of4_agree": hive2_rows[i]["agree_count"],
                "zoe_hive_3of4_agree": hive3_rows[i]["agree_count"],
            }
            fout.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = {
        "contract": "omr-entry054-track1-aa-omniscience-v1.1/v1.0",
        "seed": SEED,
        "dataset_repo": "ArtificialAnalysis/AA-Omniscience-Public-v1.1",
        "dataset_sha384": dataset_sha384,
        "n_questions": len(questions),
        "independent_judge_model": INDEPENDENT_JUDGE_MODEL,
        "preregistered_gate_params": GATE_PARAMS,
        "grok5_beta_reference": {
            "model": "Grok 5 Beta (1.8T, Max)",
            "accuracy_pct": 48.5,
            "hallucination_rate_pct": 6.1,
            "omniscience_index": 45.3,
        },
        "arms": arm_summaries,
        "paired_statistics": paired_stats,
        "per_domain": per_domain,
        "phi4_pareto_sweep": pareto_sweep,
        "audit_jsonl_sha384": file_sha384(audit_path),
        "constitutional": CONSTITUTIONAL,
    }
    summary_path = OUT_DIR / "track1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print("\n=== TRACK 1 AA-OMNISCIENCE v1.1 SUMMARY ===")
    for arm, m in arm_summaries.items():
        print(
            f"  {arm:28s} | Acc={m['accuracy_pct']:5.2f}% | Hall={m['hallucination_rate_pct']:5.2f}% | "
            f"Idx={m['omniscience_index']:+6.2f} | Cov={m['coverage_pct']:5.2f}% | SelAcc={m['selective_accuracy_pct']:5.2f}%"
        )
    print(f"Saved -> {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
