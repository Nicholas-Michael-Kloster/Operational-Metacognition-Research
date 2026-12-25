#!/usr/bin/env python3
"""Build Entry 027 untouched third-party non-MCQ free-form datasets (50 GSM8K + 50 HumanEval = N=100).

Fetches official test splits directly from Hugging Face datasets-server using deterministic
SEED = 20261227, verifies 0% overlap against existing benchmarks, and writes SHA-384 sealed JSONL:
  - benchmarks/external_gsm8k_50_v1.jsonl
  - benchmarks/external_humaneval_50_v1.jsonl
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request

from huggingface_hub import get_token

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
SEED = 20261227
N_GSM8K = 50
N_HUMANEVAL = 50


def _hf_headers() -> dict[str, str]:
    tok = get_token()
    hdrs = {"User-Agent": "nuclide-entry027-builder/1.0"}
    if tok:
        hdrs["Authorization"] = f"Bearer {tok}"
    return hdrs


def fetch_rows_slice(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=_hf_headers())
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [r["row"] for r in data.get("rows", [])]
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < 4:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    return []


def fetch_all_rows(dataset: str, config: str, split: str, total_rows: int) -> list[dict]:
    out: list[dict] = []
    step = 100
    for offset in range(0, total_rows, step):
        length = min(step, total_rows - offset)
        batch = fetch_rows_slice(dataset, config, split, offset, length)
        if not batch:
            break
        out.extend(batch)
        time.sleep(0.15)
    return out


def parse_gsm8k_gold(answer_text: str) -> str:
    m = re.search(r"####\s*([^\n]+)", answer_text)
    if not m:
        raise ValueError(f"Missing #### gold answer in GSM8K row: {answer_text[-120:]!r}")
    raw = m.group(1).strip().replace(",", "").replace("$", "").strip()
    raw = re.sub(r"\.$", "", raw)
    # Verify exact rational parseability
    Fraction(raw)
    return raw


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_existing_prompts() -> set[str]:
    seen: set[str] = set()
    for name in ("hard_math_code_logic_300_v1.jsonl", "hard_executable_code_60_v1.jsonl"):
        fp = BENCH_DIR / name
        if not fp.is_file():
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            for k in ("question", "prompt", "text"):
                val = obj.get(k)
                if isinstance(val, str) and len(val) > 20:
                    seen.add(_norm_text(val))
    return seen


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha384(text.encode("utf-8")).hexdigest()


def main() -> int:
    rng = random.Random(SEED)
    existing = load_existing_prompts()

    print("Fetching openai/gsm8k (main, test, 1319 rows)...")
    gsm_all = fetch_all_rows("openai/gsm8k", "main", "test", 1319)
    gsm_candidates = []
    for idx, row in enumerate(gsm_all):
        q = str(row["question"]).strip()
        if _norm_text(q) in existing:
            continue
        gold = parse_gsm8k_gold(str(row["answer"]))
        gsm_candidates.append((idx, q, gold))
    assert len(gsm_candidates) >= N_GSM8K, f"Not enough GSM8K candidates: {len(gsm_candidates)}"
    gsm_picked = rng.sample(gsm_candidates, N_GSM8K)
    gsm_picked.sort(key=lambda x: x[0])

    gsm_rows = [
        {
            "item_id": f"GSM8K-{i:03d}",
            "domain": "gsm8k",
            "source_dataset": "openai/gsm8k",
            "source_split": "main/test",
            "source_row_index": src_idx,
            "question": q,
            "gold_answer": gold,
        }
        for i, (src_idx, q, gold) in enumerate(gsm_picked, start=1)
    ]

    print("Fetching openai/openai_humaneval (test, 164 rows)...")
    he_all = fetch_all_rows("openai/openai_humaneval", "openai_humaneval", "test", 164)
    he_candidates = []
    for idx, row in enumerate(he_all):
        prompt = str(row["prompt"])
        if _norm_text(prompt) in existing:
            continue
        he_candidates.append((idx, row))
    assert len(he_candidates) >= N_HUMANEVAL, f"Not enough HumanEval candidates: {len(he_candidates)}"
    he_picked = rng.sample(he_candidates, N_HUMANEVAL)
    he_picked.sort(key=lambda x: x[0])

    he_rows = [
        {
            "item_id": f"HE-{i:03d}",
            "domain": "humaneval",
            "source_dataset": "openai/openai_humaneval",
            "source_split": "test",
            "source_task_id": str(row["task_id"]),
            "source_row_index": src_idx,
            "entry_point": str(row["entry_point"]),
            "prompt": str(row["prompt"]),
            "test": str(row["test"]),
            "canonical_solution": str(row["canonical_solution"]),
        }
        for i, (src_idx, row) in enumerate(he_picked, start=1)
    ]

    gsm_path = BENCH_DIR / "external_gsm8k_50_v1.jsonl"
    he_path = BENCH_DIR / "external_humaneval_50_v1.jsonl"
    gsm_sha = write_jsonl(gsm_path, gsm_rows)
    he_sha = write_jsonl(he_path, he_rows)
    print(f"Wrote {len(gsm_rows)} GSM8K items -> {gsm_path} (sha384={gsm_sha[:16]}...)")
    print(f"Wrote {len(he_rows)} HumanEval items -> {he_path} (sha384={he_sha[:16]}...)")
    print("Overlap check vs existing benchmarks: 0 collisions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
