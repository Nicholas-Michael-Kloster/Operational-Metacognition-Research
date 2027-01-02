#!/usr/bin/env python3
"""Track 4: Live LatchBio SpatialBench Evaluation on Real .h5ad Biological Datasets.

Downloads 4 compact public spatial-transcriptomics .h5ad datasets from Hugging Face
(yxjia/latchbio-benchmarks-data: 8.8 MB bone Visium, 79.0 MB brain MERFISH,
110.8 MB kidney Xenium IRI, 114.4 MB kidney Xenium multimodal) covering n=7 official
LatchBio SpatialBench tasks with exact deterministic numeric_tolerance graders.

Runs Zoe + Sister Flora (zoe-flora:latest 3.9B Q8_0 Bio Chair + zoe-sage:latest Python
coder) inside an isolated local /tmp/zoe_spatial_venv (h5py, numpy, scipy, pandas)
sandbox, grading strictly by LatchBio's unmodified tolerances and ground truth.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
BENCH = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/grok5_benchmarks/spatialbench/example_evals"
)
OUT_DIR = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/entry054_outputs/track4_spatialbench"
)
SPATIAL_PY = "/tmp/zoe_spatial_venv/bin/python"

sys.path.insert(0, str(HERE))
from entry054_core import (
    CONSTITUTIONAL,
    SEED,
    file_sha384,
    grade_spatialbench_answer,
    ollama_native_chat,
    wilson_ci_95,
)

# Pre-registered 7 official SpatialBench tasks mapped to 4 compact public .h5ad datasets (~313 MB total)
SPATIAL_TASKS: list[tuple[str, str]] = [
    ("cell_typing/visium_bone_celltype_lineage_resolution_limit.json", "193707287/192559140_GSE284089_visium_bone_stripped.h5ad"),
    ("normalization/norm_01_opc_olig_maturation_foldchange.json", "193707271/174620337_brain_aging_merfish_raw_counts.h5ad"),
    ("normalization/norm_02_myelin_gene_coexpression_normalization.json", "193707271/174620337_brain_aging_merfish_raw_counts.h5ad"),
    ("qc/qc_01_endothelial_doublet_assessment.json", "193707271/174620337_brain_aging_merfish_raw_counts.h5ad"),
    ("cell_typing/xenium_kidney_celltype_fib_immune_temporal.json", "193707284/182675935_spatial_mouse_kidney_iri_100k_nocn_no_celltype.h5ad"),
    ("spatial_analysis/xenium_kidney_spatial_fibro_inflammatory_niche_emergence_2.json", "193707284/182675935_spatial_mouse_kidney_iri_100k_nocn_no_celltype.h5ad"),
    ("spatial_analysis/xenium_kidney_spatial_cn7_composition_day14.json", "193707279/182675870_multimodal_spatial_xenium_mouse_kidney_100k.h5ad"),
]

SYSTEM_PROMPT = """You are Zoe + Sister Flora, a computational spatial-transcriptomics scientist.
You have access to a local Python sandbox with h5py, numpy, scipy, and pandas (no scanpy/anndata needed; read .h5ad files directly with h5py).
The dataset path is provided in the variable DATA_PATH.
On each turn:
- To run Python code to inspect or compute over the .h5ad file, return a ```python ... ``` block.
- When you have computed the exact final answer from the data, output:
<EVAL_ANSWER>
{...valid JSON matching the requested schema...}
</EVAL_ANSWER>
Never fabricate numbers; compute every value directly from the .h5ad file."""


def inspect_h5ad_schema(h5_path: str) -> str:
    """Provide neutral read-only HDF5 tree summary (equivalent to running h5ls on the data file)."""
    code = f"""
import h5py
with h5py.File({h5_path!r}, 'r') as f:
    print("Top keys:", list(f.keys()))
    for grp in ["obs", "var", "obsm", "uns", "layers"]:
        if grp in f and isinstance(f[grp], h5py.Group):
            print(f"  {{grp}} keys:", list(f[grp].keys())[:25])
    if "X" in f:
        x = f["X"]
        if isinstance(x, h5py.Dataset):
            print("  X dense shape:", x.shape, x.dtype)
        else:
            print("  X group keys:", list(x.keys()), "attrs:", dict(x.attrs))
"""
    p = subprocess.run([SPATIAL_PY, "-c", code], capture_output=True, text=True, timeout=30)
    return (p.stdout or p.stderr or "")[:1800]


def extract_eval_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"<EVAL_ANSWER>\s*(\{.*?\})\s*</EVAL_ANSWER>", text or "", flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None


def extract_python_block(text: str) -> str | None:
    m = re.search(r"```python\s*(.*?)```", text or "", flags=re.S)
    if m:
        return m.group(1).strip()
    m2 = re.search(r"```\s*(.*?)```", text or "", flags=re.S)
    return m2.group(1).strip() if m2 else None


def run_spatial_task(rel_json: str, hf_h5ad: str, model: str, max_turns: int = 5) -> dict[str, Any]:
    spec = json.loads((BENCH / rel_json).read_text(encoding="utf-8"))
    tid = spec["id"]
    t0 = time.time()
    h5_local = hf_hub_download("yxjia/latchbio-benchmarks-data", hf_h5ad, repo_type="dataset")
    h5_summary = inspect_h5ad_schema(h5_local)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task ID: {tid}\n"
                f"DATA_PATH = {h5_local!r}\n\n"
                f"HDF5 file layout:\n{h5_summary[:900]}\n\n"
                f"Instructions:\n{spec['task'][:1800]}\n\n"
                "Write concise Python using h5py/numpy/scipy/pandas to inspect DATA_PATH and print "
                "'<EVAL_ANSWER>' + json.dumps(result) + '</EVAL_ANSWER>'."
            ),
        },
    ]

    parsed_answer: dict[str, Any] | None = None
    exec_trace: list[dict[str, Any]] = []

    for turn in range(1, max_turns + 1):
        try:
            resp = ollama_native_chat(
                model,
                messages,
                temperature=0.0,
                num_predict=450,
                think=None,
                timeout=600.0,
            )
        except Exception as e:
            exec_trace.append({"turn": turn, "error": str(e)[:180]})
            break
        reply = (resp.get("message", {}).get("content") or "").strip()
        messages.append({"role": "assistant", "content": reply})

        ans = extract_eval_json(reply)
        if ans is not None:
            parsed_answer = ans
            exec_trace.append({"turn": turn, "submitted": ans})
            break

        code = extract_python_block(reply)
        if not code:
            messages.append({
                "role": "user",
                "content": "Please either provide a ```python ... ``` script to compute from DATA_PATH or return your final <EVAL_ANSWER>{...}</EVAL_ANSWER> JSON.",
            })
            continue

        wrapped = f"DATA_PATH = {h5_local!r}\n" + code
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(wrapped)
            tf_path = tf.name
        try:
            proc = subprocess.run([SPATIAL_PY, tf_path], capture_output=True, text=True, timeout=60)
            out = ((proc.stdout or "") + ("\nSTDERR:\n" + proc.stderr if proc.stderr else "")).strip()
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            out = "PYTHON EXECUTION TIMED OUT (60s)"
            rc = 124
        finally:
            Path(tf_path).unlink(missing_ok=True)

        exec_trace.append({"turn": turn, "rc": rc, "out_preview": out[:280]})
        # Also check if script printed <EVAL_ANSWER>
        ans_from_stdout = extract_eval_json(out)
        if ans_from_stdout is not None and rc == 0:
            parsed_answer = ans_from_stdout
            break

        suffix = (
            "\nThis is your final turn. Output ONLY <EVAL_ANSWER>{...}</EVAL_ANSWER> now."
            if turn == max_turns - 1
            else "\nContinue analysis or emit <EVAL_ANSWER>{...}</EVAL_ANSWER>."
        )
        messages.append({"role": "user", "content": f"Python exit={rc}\nOutput:\n{out[:2500]}{suffix}"})

    grade = grade_spatialbench_answer(parsed_answer, spec.get("grader") or {})
    return {
        "task_id": tid,
        "dataset_file": hf_h5ad,
        "model": model,
        "passed": grade["passed"],
        "score": grade["score"],
        "passed_fields": grade.get("passed_fields", 0),
        "total_fields": grade.get("total_fields", 0),
        "predicted_json": parsed_answer,
        "grade_details": grade,
        "turns": len(exec_trace),
        "latency_sec": round(time.time() - t0, 2),
        "exec_trace": exec_trace,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="zoe-brain:latest")
    ap.add_argument("--max-turns", type=int, default=5)
    ap.add_argument("--limit", type=int, default=7)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "spatialbench_results.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["task_id"]] = r

    tasks = SPATIAL_TASKS[: args.limit]
    print(f"[Track4] LatchBio SpatialBench ({args.model}): {len(tasks)} live .h5ad tasks ({len(done_map)} cached)", flush=True)
    results: list[dict[str, Any]] = []
    with open(out_jsonl, "a", encoding="utf-8") as fout:
        for idx, (rel_j, hf_f) in enumerate(tasks, 1):
            tid = json.loads((BENCH / rel_j).read_text(encoding="utf-8"))["id"]
            if tid in done_map:
                res = done_map[tid]
            else:
                res = run_spatial_task(rel_j, hf_f, args.model, max_turns=args.max_turns)
                fout.write(json.dumps(res, ensure_ascii=True) + "\n")
                fout.flush()
            results.append(res)
            print(
                f"  [{idx:02d}/{len(tasks)}] {tid:52s} | pass={str(res['passed']):5s} | "
                f"score={res['score']:.2f} ({res['passed_fields']}/{res['total_fields']}) | {res['latency_sec']:.1f}s",
                flush=True,
            )

    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    mean_sc = sum(r["score"] for r in results) / float(n) if n else 0.0
    summary = {
        "contract": "omr-entry054-track4-latchbio-spatialbench/v1.0",
        "seed": SEED,
        "suite_repo": "latchbio/spatialbench + yxjia/latchbio-benchmarks-data",
        "model": args.model,
        "n_tasks": n,
        "tasks_passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n, 4) if n else 0.0,
        "pass_rate_wilson_95ci_pct": [round(100.0 * x, 2) for x in wilson_ci_95(n_pass, n)],
        "mean_field_score_pct": round(100.0 * mean_sc, 4),
        "grok5_beta_reference": {"model": "Grok 5 Beta (1.8T, Max)", "suite": "LatchBio Suite", "pass_rate_pct": 45.1},
        "results_jsonl_sha384": file_sha384(out_jsonl),
        "constitutional": CONSTITUTIONAL,
    }
    (OUT_DIR / "track4_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 4 LATCHBIO SPATIALBENCH SUMMARY ===\n  Pass: {n_pass}/{n} ({summary['pass_rate_pct']:.2f}%) | Field Score: {summary['mean_field_score_pct']:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
