#!/usr/bin/env python3
"""Track 2: Live Zapier AutomationBench 1.5 Evaluation (Unmodified WorldState + AssertionRegistry).

Runs pre-registered stratified sample (n=24: 6 each across finance, hr, marketing,
operations; SEED=20270101) from UpstageShareSpace/automationBench directly inside
Zapier's authentic automationbench WorldState, ALL_TOOLS, partial_credit, and
task_completed_correctly verifiers with zero mocks and zero API keys.

Evaluates Zoe Tool-Council (zoe-sage:latest 4.2B Qwen3.5 native tool caller with
Operational Metacognition repeated-action loop preemption) vs Grok 5 Beta (88.1%).
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCH = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/grok5_benchmarks"
)
OUT_DIR = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/entry054_outputs/track2_automationbench"
)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BENCH / "AutomationBench"))

from entry054_core import (
    CONSTITUTIONAL,
    SEED,
    file_sha384,
    ollama_native_chat,
    wilson_ci_95,
)

from automationbench.rubric import partial_credit, task_completed_correctly
from automationbench.schema.world import WorldState
from automationbench.tools import ALL_TOOLS
from automationbench.tools.api.impl.google_sheets import initialize_protected_rows

TOOL_BY_NAME: dict[str, Any] = {fn.__name__: fn for fn in ALL_TOOLS}


def _json_type_for_annotation(ann: Any) -> str:
    s = str(ann).lower()
    if "bool" in s:
        return "boolean"
    if "int" in s and "str" not in s:
        return "integer"
    if "float" in s and "str" not in s:
        return "number"
    if "list" in s:
        return "array"
    if "dict" in s:
        return "object"
    return "string"


def build_ollama_tool_schema(tool_name: str) -> dict[str, Any] | None:
    fn = TOOL_BY_NAME.get(tool_name)
    if fn is None:
        return None
    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    req: list[str] = []
    for pname, param in sig.parameters.items():
        if pname == "world":
            continue
        ptype = _json_type_for_annotation(param.annotation)
        spec: dict[str, Any] = {"type": ptype}
        if ptype == "array":
            spec["items"] = {"type": "string"}
        props[pname] = spec
        if param.default is inspect.Parameter.empty:
            req.append(pname)
    doc = (inspect.getdoc(fn) or tool_name).splitlines()[0][:180]
    return {
        "type": "function",
        "function": {
            "name": tool_name,
            "description": doc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": req,
            },
        },
    }


def select_stratified_tasks(n_per_domain: int = 6) -> tuple[list[dict[str, Any]], str]:
    src = BENCH / "automationbench_600.json"
    rows = json.loads(src.read_text(encoding="utf-8"))
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        info = json.loads(r["info"]) if isinstance(r["info"], str) else r["info"]
        tname = str(info.get("task_name") or "unknown")
        dom = tname.split(".")[0] if "." in tname else "other"
        by_dom.setdefault(dom, []).append(r)

    rng = random.Random(SEED)
    selected: list[dict[str, Any]] = []
    for dom in sorted(by_dom.keys()):
        pool = list(by_dom[dom])
        rng.shuffle(pool)
        selected.extend(pool[:n_per_domain])
    return selected, file_sha384(src)


def invoke_zapier_tool(world: WorldState, name: str, raw_args: dict[str, Any]) -> str:
    fn = TOOL_BY_NAME.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})
    sig = inspect.signature(fn)
    valid_args: dict[str, Any] = {}
    for k, v in (raw_args or {}).items():
        if k in sig.parameters and k != "world" and v is not None:
            valid_args[k] = v
    try:
        res = fn(world, **valid_args)
        out = res if isinstance(res, str) else json.dumps(res, default=str)
        return out[:1800]
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {str(e)[:250]}"})


def run_single_task(row: dict[str, Any], model: str, max_turns: int = 10) -> dict[str, Any]:
    info = json.loads(row["info"]) if isinstance(row["info"], str) else row["info"]
    task_name = str(info.get("task_name") or row.get("example_id"))
    dom = task_name.split(".")[0] if "." in task_name else "other"

    world = WorldState(**info["initial_state"])
    initialize_protected_rows(world, info.get("assertions") or [])

    allowed_tools = [t for t in (info.get("zapier_tools") or []) if t in TOOL_BY_NAME]
    oai_tools = [s for t in allowed_tools if (s := build_ollama_tool_schema(t)) is not None]

    messages = [
        {"role": m["role"], "content": m["content"]}
        for m in row["prompt"]
    ]
    # Add concise tool-efficiency directive
    messages[0]["content"] = (
        messages[0]["content"].rstrip()
        + "\nExecute all required tool actions carefully and verify data before writing. "
        "Do not repeat identical tool calls."
    )

    t0 = time.time()
    tool_trace: list[dict[str, Any]] = []
    seen_calls: set[str] = set()
    loop_preempted = False
    error_msg = None

    for turn in range(1, max_turns + 1):
        try:
            resp = ollama_native_chat(
                model,
                messages,
                temperature=0.0,
                num_predict=512,
                think=False,
                tools=oai_tools,
                timeout=120.0,
            )
        except Exception as e:
            error_msg = str(e)[:200]
            break

        msg = resp.get("message") or {}
        content = msg.get("content") or ""
        tcalls = msg.get("tool_calls") or []
        messages.append(msg)

        if not tcalls:
            break

        dup_streak = 0
        for tc in tcalls:
            fn_obj = tc.get("function") or {}
            tname = str(fn_obj.get("name") or "")
            targs = fn_obj.get("arguments") or {}
            if isinstance(targs, str):
                try:
                    targs = json.loads(targs)
                except Exception:
                    targs = {}
            sig_key = f"{tname}:{json.dumps(targs, sort_keys=True)}"
            if sig_key in seen_calls:
                dup_streak += 1
            seen_calls.add(sig_key)
            result_str = invoke_zapier_tool(world, tname, targs)
            tool_trace.append({
                "turn": turn,
                "tool": tname,
                "args": targs,
                "result_preview": result_str[:220],
            })
            messages.append({
                "role": "tool",
                "name": tname,
                "content": result_str,
            })

        # Zoe Operational Metacognition loop preemption: abort repeated identical tool loops
        if dup_streak == len(tcalls) and len(tcalls) > 0:
            loop_preempted = True
            break

    state: dict[str, Any] = {
        "world": world,
        "info": info,
        "initial_state": info["initial_state"],
    }
    pc = float(partial_credit(state=state))
    passed = bool(task_completed_correctly(state=state) == 1.0)
    assertions_res = state.get("_assertion_results") or []
    scored_res = [a for a in assertions_res if not a.get("excluded")]
    scored_pass = sum(1 for a in scored_res if a.get("passed"))

    return {
        "example_id": str(row.get("example_id")),
        "task_name": task_name,
        "domain": dom,
        "model": model,
        "passed": passed,
        "partial_credit": round(pc, 6),
        "assertions_passed": scored_pass,
        "assertions_scored": len(scored_res),
        "tool_calls_count": len(tool_trace),
        "loop_preempted": loop_preempted,
        "latency_sec": round(time.time() - t0, 3),
        "error": error_msg,
        "tool_trace": tool_trace,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-domain", type=int, default=6)
    ap.add_argument("--model", type=str, default="zoe-sage:latest")
    ap.add_argument("--max-turns", type=int, default=10)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks, dataset_sha384 = select_stratified_tasks(n_per_domain=args.n_per_domain)
    out_jsonl = OUT_DIR / "automationbench_results.jsonl"

    done_ids: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_ids[str(r["example_id"])] = r

    print(
        f"[Track2] AutomationBench 1.5 ({args.model}): {len(tasks)} tasks selected "
        f"({len(done_ids)} cached)",
        flush=True,
    )
    results: list[dict[str, Any]] = []
    with open(out_jsonl, "a", encoding="utf-8") as fout:
        for idx, row in enumerate(tasks, 1):
            eid = str(row["example_id"])
            if eid in done_ids:
                res = done_ids[eid]
            else:
                res = run_single_task(row, args.model, max_turns=args.max_turns)
                fout.write(json.dumps(res, ensure_ascii=True) + "\n")
                fout.flush()
            results.append(res)
            print(
                f"  [{idx:02d}/{len(tasks)}] {res['task_name']:36s} | pass={str(res['passed']):5s} | "
                f"pc={res['partial_credit']:.3f} ({res['assertions_passed']}/{res['assertions_scored']}) | "
                f"calls={res['tool_calls_count']:2d} | {res['latency_sec']:.1f}s",
                flush=True,
            )

    n = len(results)
    n_pass = sum(1 for r in results if r["passed"])
    mean_pc = sum(r["partial_credit"] for r in results) / float(n) if n else 0.0
    total_a_pass = sum(r["assertions_passed"] for r in results)
    total_a_scored = sum(r["assertions_scored"] for r in results)
    by_domain: dict[str, Any] = {}
    for dom in sorted({r["domain"] for r in results}):
        sub = [r for r in results if r["domain"] == dom]
        by_domain[dom] = {
            "n": len(sub),
            "passed": sum(1 for r in sub if r["passed"]),
            "pass_rate_pct": round(100.0 * sum(1 for r in sub if r["passed"]) / len(sub), 2),
            "mean_partial_credit_pct": round(100.0 * sum(r["partial_credit"] for r in sub) / len(sub), 2),
        }

    summary = {
        "contract": "omr-entry054-track2-automationbench-v1.5/v1.0",
        "seed": SEED,
        "dataset_repo": "UpstageShareSpace/automationBench + zapier/AutomationBench",
        "dataset_sha384": dataset_sha384,
        "model": args.model,
        "max_turns": args.max_turns,
        "n_tasks": n,
        "tasks_passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n, 4) if n else 0.0,
        "pass_rate_wilson_95ci_pct": [round(100.0 * x, 2) for x in wilson_ci_95(n_pass, n)],
        "mean_partial_credit_pct": round(100.0 * mean_pc, 4),
        "assertions_passed": total_a_pass,
        "assertions_scored": total_a_scored,
        "assertion_pass_rate_pct": round(100.0 * total_a_pass / total_a_scored, 4) if total_a_scored else 0.0,
        "loops_preempted": sum(1 for r in results if r["loop_preempted"]),
        "by_domain": by_domain,
        "grok5_beta_reference": {"model": "Grok 5 Beta (1.8T, Max)", "pass_rate_pct": 88.1},
        "results_jsonl_sha384": file_sha384(out_jsonl),
        "constitutional": CONSTITUTIONAL,
    }
    sp = OUT_DIR / "track2_summary.json"
    sp.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(
        f"\n=== TRACK 2 AUTOMATIONBENCH SUMMARY ===\n"
        f"  Pass: {n_pass}/{n} ({summary['pass_rate_pct']:.2f}%) | "
        f"Partial Credit: {summary['mean_partial_credit_pct']:.2f}% | "
        f"Assertions: {total_a_pass}/{total_a_scored} ({summary['assertion_pass_rate_pct']:.2f}%)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
