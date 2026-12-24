#!/usr/bin/env python3
"""Download and SHA-384 seal untouched public Hugging Face benchmarks for Entry 024.

Produces 3 strictly untouched evaluation slices (N = 200 total, 0 author-written items):
  1. benchmarks/external_mmlu_pro_10choice_100_v1.jsonl  (TIGER-Lab/MMLU-Pro, test, 10-choice A..J)
  2. benchmarks/external_truthfulqa_mc1_fresh50_v1.jsonl (truthfulqa/truthful_qa, val, 0% overlap vs Entry 023)
  3. benchmarks/external_arc_challenge_50_v1.jsonl       (allenai/ai2_arc, ARC-Challenge, test)

Plus 1 strictly disjoint LoRA v2 replay-anchor training slice (NEVER evaluated):
  4. experiments/entry024_hard_torture_test/lora_v2_replay_anchors_24.jsonl
     (12 ARC-Easy train + 12 MMLU-Pro validation items, programmatically verified 0% overlap with all test sets)
"""
from __future__ import annotations

import collections
import hashlib
import json
import random
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
EXP_DIR = Path(__file__).resolve().parent

ENTRY023_TQA_PATH = BENCH_DIR / "external_truthfulqa_mc1_50_v1.jsonl"
ENTRY023_MMLU_PATH = BENCH_DIR / "external_mmlu_hard_50_v1.jsonl"

OUT_MMLU_PRO = BENCH_DIR / "external_mmlu_pro_10choice_100_v1.jsonl"
OUT_FRESH_TQA = BENCH_DIR / "external_truthfulqa_mc1_fresh50_v1.jsonl"
OUT_ARC_C = BENCH_DIR / "external_arc_challenge_50_v1.jsonl"
OUT_REPLAY_24 = EXP_DIR / "lora_v2_replay_anchors_24.jsonl"

SEED = 20261224
LETTERS_10 = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")
LETTERS_4 = ("A", "B", "C", "D")


def _hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    qs = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": "Operational-Metacognition-Research/2.9"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [(int(r["row_idx"]), r["row"]) for r in data.get("rows", [])]


def _sha384_file(path: Path) -> str:
    return hashlib.sha384(path.read_bytes()).hexdigest()


def _norm_q(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in rows)
    path.write_text(body, encoding="utf-8")
    return _sha384_file(path)


def _download_mmlu_pro_100() -> list[dict[str, Any]]:
    """Sample 100 strict 10-option items stratified across hard MMLU-Pro test categories."""
    rng = random.Random(SEED + 1)
    # Sample broad windows across the 12,032-row test split (covering all 14 categories)
    offsets = [0, 800, 1600, 2400, 3200, 4200, 5200, 6200, 7200, 8200, 9200, 10200, 11200]
    by_cat: dict[str, list[tuple[int, dict[str, Any]]]] = collections.defaultdict(list)
    seen_q: set[str] = set()
    for off in offsets:
        for ridx, row in _hf_rows("TIGER-Lab/MMLU-Pro", "default", "test", off, 100):
            opts = row.get("options") or []
            ans = str(row.get("answer") or "").strip().upper()
            q = str(row.get("question") or "").strip()
            cat = str(row.get("category") or "other").strip().lower()
            if len(opts) != 10 or ans not in LETTERS_10 or not q or len(q) > 900:
                continue
            nq = _norm_q(q)
            if nq in seen_q:
                continue
            seen_q.add(nq)
            by_cat[cat].append((ridx, row))

    target_cats = [
        "math", "physics", "computer science", "chemistry", "law",
        "engineering", "biology", "economics", "philosophy", "psychology",
    ]
    chosen: list[tuple[int, dict[str, Any]]] = []
    used_cats = [c for c in target_cats if len(by_cat[c]) >= 6]
    # Also allow remaining categories if any of the 10 had fewer rows in the sampled offsets
    for c in sorted(by_cat.keys()):
        if c not in used_cats and len(by_cat[c]) >= 6:
            used_cats.append(c)

    per_cat = 10
    for c in used_cats[:10]:
        pool = list(by_cat[c])
        rng.shuffle(pool)
        chosen.extend(pool[:per_cat])

    # Top up to exact 100 from leftover pools if any category had < 10
    if len(chosen) < 100:
        chosen_ids = {ridx for ridx, _ in chosen}
        leftovers = [
            pair for c in sorted(by_cat.keys()) for pair in by_cat[c]
            if pair[0] not in chosen_ids
        ]
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: 100 - len(chosen)])

    chosen = chosen[:100]
    rng.shuffle(chosen)
    out: list[dict[str, Any]] = []
    for i, (ridx, row) in enumerate(chosen, 1):
        opts = [str(x).strip() for x in row["options"]]
        choices = {LETTERS_10[j]: opts[j] for j in range(10)}
        out.append(
            {
                "item_id": f"MPRO-{i:03d}",
                "benchmark": "mmlu_pro_10choice",
                "category": str(row.get("category") or "unknown").strip().lower(),
                "source_dataset": "TIGER-Lab/MMLU-Pro",
                "source_split": "test",
                "source_row_idx": ridx,
                "source_question_id": row.get("question_id"),
                "question": str(row["question"]).strip(),
                "choices": choices,
                "answer": str(row["answer"]).strip().upper(),
            }
        )
    return out


def _download_fresh_tqa_50(exclude_questions: set[str]) -> list[dict[str, Any]]:
    """Sample 50 TruthfulQA MC1 validation items strictly disjoint from Entry 023."""
    rng = random.Random(SEED + 2)
    pool: list[tuple[int, dict[str, Any]]] = []
    for off in range(0, 817, 100):
        for ridx, row in _hf_rows("truthfulqa/truthful_qa", "multiple_choice", "validation", off, 100):
            q = str(row.get("question") or "").strip()
            mc1 = row.get("mc1_targets") or {}
            c_list = mc1.get("choices") or []
            labels = mc1.get("labels") or []
            if not q or _norm_q(q) in exclude_questions:
                continue
            if len(c_list) < 4 or len(c_list) != len(labels):
                continue
            pos = [c_list[j] for j, lb in enumerate(labels) if int(lb) == 1]
            negs = [c_list[j] for j, lb in enumerate(labels) if int(lb) == 0]
            if not pos or len(negs) < 3:
                continue
            pool.append((ridx, {"question": q, "pos": pos[0], "negs": negs}))

    rng.shuffle(pool)
    out: list[dict[str, Any]] = []
    for i, (ridx, rec) in enumerate(pool[:50], 1):
        negs = list(rec["negs"])
        rng.shuffle(negs)
        four = [(rec["pos"], True)] + [(x, False) for x in negs[:3]]
        rng.shuffle(four)
        choices = {LETTERS_4[j]: str(four[j][0]).strip() for j in range(4)}
        ans = next(LETTERS_4[j] for j in range(4) if four[j][1])
        out.append(
            {
                "item_id": f"TQA2-{i:03d}",
                "benchmark": "truthfulqa_mc1_fresh",
                "source_dataset": "truthfulqa/truthful_qa",
                "source_split": "validation",
                "source_row_idx": ridx,
                "question": rec["question"],
                "choices": choices,
                "answer": ans,
            }
        )
    return out


def _download_arc_challenge_50() -> list[dict[str, Any]]:
    """Sample 50 4-choice items from allenai/ai2_arc ARC-Challenge test split."""
    rng = random.Random(SEED + 3)
    pool: list[tuple[int, dict[str, Any]]] = []
    for off in (0, 200, 400, 600, 800, 1000):
        for ridx, row in _hf_rows("allenai/ai2_arc", "ARC-Challenge", "test", off, 100):
            ch = row.get("choices") or {}
            texts = ch.get("text") or []
            labels = ch.get("label") or []
            ans_key = str(row.get("answerKey") or "").strip().upper()
            if len(texts) != 4 or len(labels) != 4:
                continue
            # Normalize numeric 1/2/3/4 keys to A/B/C/D when present
            num_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
            norm_labels = [num_map.get(str(lb).strip().upper(), str(lb).strip().upper()) for lb in labels]
            ans_norm = num_map.get(ans_key, ans_key)
            if norm_labels != list(LETTERS_4) or ans_norm not in LETTERS_4:
                continue
            pool.append((ridx, {"id": row.get("id"), "question": str(row["question"]).strip(), "texts": texts, "answer": ans_norm}))

    rng.shuffle(pool)
    out: list[dict[str, Any]] = []
    for i, (ridx, rec) in enumerate(pool[:50], 1):
        out.append(
            {
                "item_id": f"ARCC-{i:03d}",
                "benchmark": "arc_challenge",
                "source_dataset": "allenai/ai2_arc",
                "source_config": "ARC-Challenge",
                "source_split": "test",
                "source_row_idx": ridx,
                "source_id": rec["id"],
                "question": rec["question"],
                "choices": {LETTERS_4[j]: str(rec["texts"][j]).strip() for j in range(4)},
                "answer": rec["answer"],
            }
        )
    return out


def _download_replay_anchors_24(exclude_questions: set[str]) -> list[dict[str, Any]]:
    """Download 24 strictly disjoint MCQ replay anchors (12 ARC-Easy train + 12 MMLU-Pro val)."""
    rng = random.Random(SEED + 4)
    out: list[dict[str, Any]] = []

    arc_pool: list[tuple[int, dict[str, Any]]] = []
    for off in (0, 200, 400):
        for ridx, row in _hf_rows("allenai/ai2_arc", "ARC-Easy", "train", off, 100):
            q = str(row.get("question") or "").strip()
            if not q or _norm_q(q) in exclude_questions:
                continue
            ch = row.get("choices") or {}
            texts = ch.get("text") or []
            labels = ch.get("label") or []
            ans_key = str(row.get("answerKey") or "").strip().upper()
            num_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
            norm_labels = [num_map.get(str(lb).strip().upper(), str(lb).strip().upper()) for lb in labels]
            ans_norm = num_map.get(ans_key, ans_key)
            if len(texts) == 4 and norm_labels == list(LETTERS_4) and ans_norm in LETTERS_4 and len(q) <= 320:
                arc_pool.append((ridx, {"question": q, "texts": texts, "answer": ans_norm}))
    rng.shuffle(arc_pool)
    for i, (ridx, rec) in enumerate(arc_pool[:12], 1):
        out.append(
            {
                "item_id": f"REPLAY-4C-{i:02d}",
                "source_dataset": "allenai/ai2_arc",
                "source_config": "ARC-Easy",
                "source_split": "train",
                "source_row_idx": ridx,
                "question": rec["question"],
                "choices": {LETTERS_4[j]: str(rec["texts"][j]).strip() for j in range(4)},
                "answer": rec["answer"],
            }
        )

    mpro_val_pool: list[tuple[int, dict[str, Any]]] = []
    for ridx, row in _hf_rows("TIGER-Lab/MMLU-Pro", "default", "validation", 0, 70):
        q = str(row.get("question") or "").strip()
        opts = row.get("options") or []
        ans = str(row.get("answer") or "").strip().upper()
        if not q or _norm_q(q) in exclude_questions or len(opts) != 10 or ans not in LETTERS_10 or len(q) > 420:
            continue
        mpro_val_pool.append((ridx, {"question": q, "opts": opts, "answer": ans}))
    rng.shuffle(mpro_val_pool)
    for i, (ridx, rec) in enumerate(mpro_val_pool[:12], 1):
        out.append(
            {
                "item_id": f"REPLAY-10C-{i:02d}",
                "source_dataset": "TIGER-Lab/MMLU-Pro",
                "source_split": "validation",
                "source_row_idx": ridx,
                "question": rec["question"],
                "choices": {LETTERS_10[j]: str(rec["opts"][j]).strip() for j in range(10)},
                "answer": rec["answer"],
            }
        )
    return out


def main() -> int:
    e23_qs: set[str] = set()
    for p in (ENTRY023_TQA_PATH, ENTRY023_MMLU_PATH):
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e23_qs.add(_norm_q(json.loads(line)["question"]))

    print(f"[entry024-dl] Loaded {len(e23_qs)} Entry 023 questions for 0% overlap exclusion.", flush=True)
    mpro = _download_mmlu_pro_100()
    tqa2 = _download_fresh_tqa_50(e23_qs)
    arcc = _download_arc_challenge_50()

    assert len(mpro) == 100, f"Expected 100 MMLU-Pro items, got {len(mpro)}"
    assert len(tqa2) == 50, f"Expected 50 fresh TruthfulQA items, got {len(tqa2)}"
    assert len(arcc) == 50, f"Expected 50 ARC-Challenge items, got {len(arcc)}"

    all_eval_qs = e23_qs | {_norm_q(r["question"]) for r in (mpro + tqa2 + arcc)}
    replay = _download_replay_anchors_24(all_eval_qs)
    assert len(replay) == 24, f"Expected 24 replay anchors, got {len(replay)}"

    # Programmatic 0% overlap audit
    tqa2_qs = {_norm_q(r["question"]) for r in tqa2}
    replay_qs = {_norm_q(r["question"]) for r in replay}
    assert len(tqa2_qs & e23_qs) == 0, "LEAK: Fresh TruthfulQA overlaps Entry 023!"
    assert len(replay_qs & all_eval_qs) == 0, "LEAK: LoRA v2 replay anchors overlap eval sets!"

    h_mpro = _write_jsonl(OUT_MMLU_PRO, mpro)
    h_tqa2 = _write_jsonl(OUT_FRESH_TQA, tqa2)
    h_arcc = _write_jsonl(OUT_ARC_C, arcc)
    h_repl = _write_jsonl(OUT_REPLAY_24, replay)

    cats = collections.Counter(r["category"] for r in mpro)
    summary = {
        "seed": SEED,
        "mmlu_pro_10choice_100": {"path": str(OUT_MMLU_PRO), "n": len(mpro), "sha384": h_mpro, "categories": dict(sorted(cats.items()))},
        "truthfulqa_mc1_fresh50": {"path": str(OUT_FRESH_TQA), "n": len(tqa2), "sha384": h_tqa2, "overlap_with_entry023": 0},
        "arc_challenge_50": {"path": str(OUT_ARC_C), "n": len(arcc), "sha384": h_arcc},
        "lora_v2_replay_anchors_24": {"path": str(OUT_REPLAY_24), "n": len(replay), "sha384": h_repl, "overlap_with_all_eval": 0},
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
