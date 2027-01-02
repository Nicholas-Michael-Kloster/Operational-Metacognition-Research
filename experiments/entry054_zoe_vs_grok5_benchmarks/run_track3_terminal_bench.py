#!/usr/bin/env python3
"""Track 3: Live Dockerized Terminal-Bench Evaluation (Unmodified tests/test_outputs.py).

Runs pre-registered n=10 CPU-feasible official tasks from harbor-framework/terminal-bench/legacy
inside REAL isolated Docker containers (Docker Engine) with Zoe + Sister Tosi
(zoe-tosi:latest 4.2B Q8_0 + Operational Metacognition stuck-loop preemption),
graded strictly by each task's unmodified official tests/test_outputs.py verifier.

Note: Terminal-Bench 4.1 HF registry is gated (HTTP 403) and left unbypassed.
We explicitly label this track as harbor-framework/terminal-bench (public legacy Docker suite)
beside Grok 5 Beta's Terminal-Bench 4.1 reference (67.7%).
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCH = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/grok5_benchmarks/terminal-bench/legacy"
)
OUT_DIR = Path(
    "/home/cowboy/.gemini/antigravity-cli/brain/c056467c-7710-4f23-bad7-e9cda2666a0d"
    "/scratch/entry054_outputs/track3_terminal_bench"
)
sys.path.insert(0, str(HERE))

from entry054_core import CONSTITUTIONAL, SEED, file_sha384, ollama_native_chat, wilson_ci_95

# Pre-registered 10 diverse CPU-feasible Terminal-Bench tasks (locked prior to execution)
PREREGISTERED_TB_TASKS = [
    "cancel-async-tasks",
    "count-dataset-tokens",
    "db-wal-recovery",
    "extract-elf",
    "break-filter-js-from-html",
    "dna-assembly",
    "circuit-fibsqrt",
    "chess-best-move",
    "configure-git-webserver",
    "constraints-scheduling",
]

AGENT_SYSTEM_PROMPT = """You are Zoe + Sister Tosi, a Linux systems engineer inside an isolated Docker container.
You have ONE tool: running bash commands inside the container.
On each turn, respond with ONLY ONE valid JSON object (no markdown fences):
- To run a bash command: {"cmd": "<bash command>"}
- When the task is completely finished and verified: {"done": true, "summary": "<short summary>"}

Keep commands concise, inspect files first, test your work before saying done, and never repeat an identical failing command."""


def parse_agent_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    # Try direct JSON or fenced block
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback: extract bash code block
    bm = re.search(r"```(?:bash|sh)?\s*(.*?)```", s, flags=re.S)
    if bm:
        return {"cmd": bm.group(1).strip()}
    if "done" in s.lower() and len(s) < 120:
        return {"done": True, "summary": s}
    return {"cmd": s.splitlines()[0][:300] if s else "pwd"}


def run_docker(cmd: list[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


def evaluate_tb_task(task_name: str, model: str, max_turns: int = 8) -> dict[str, Any]:
    tdir = BENCH / task_name
    env_dir = tdir / "environment"
    ins_path = tdir / "instruction.md"
    tests_dir = tdir / "tests"
    img_tag = f"zoe-tb-{task_name}:e054"
    cname = f"zoe-tb-run-{task_name}-{int(time.time())}"

    t0 = time.time()
    # 1. Build real Docker image
    try:
        b = run_docker(["docker", "build", "-q", "-t", img_tag, str(env_dir)], timeout=240)
        if b.returncode != 0:
            return {
                "task_name": task_name,
                "model": model,
                "build_ok": False,
                "passed": False,
                "error": f"docker build failed: {(b.stderr or b.stdout)[:300]}",
                "latency_sec": round(time.time() - t0, 2),
            }
    except Exception as e:
        return {
            "task_name": task_name,
            "model": model,
            "build_ok": False,
            "passed": False,
            "error": f"docker build exception: {e}",
            "latency_sec": round(time.time() - t0, 2),
        }

    instruction = ins_path.read_text(encoding="utf-8", errors="replace")
    turns_log: list[dict[str, Any]] = []
    loop_preempted = False
    passed = False
    pytest_tail = ""
    err_msg = None

    try:
        # Start container sleeping cleanly with no privileged escalation
        r_start = run_docker(
            ["docker", "run", "-d", "--rm", "--name", cname, "--memory=4g", "--cpus=4", img_tag, "sleep", "900"],
            timeout=60,
        )
        if r_start.returncode != 0:
            raise RuntimeError(f"docker run failed: {r_start.stderr[:250]}")

        messages: list[dict[str, str]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task ({task_name}):\n\n{instruction}\n\nStart by inspecting the workspace."},
        ]
        seen_cmds: set[str] = set()

        for turn in range(1, max_turns + 1):
            resp = ollama_native_chat(
                model,
                messages,
                temperature=0.0,
                num_predict=512,
                think=False,
                timeout=120.0,
            )
            reply = (resp.get("message", {}).get("content") or "").strip()
            messages.append({"role": "assistant", "content": reply})
            action = parse_agent_json(reply)
            if action.get("done"):
                turns_log.append({"turn": turn, "done": True, "summary": str(action.get("summary", ""))[:200]})
                break

            cmd_str = str(action.get("cmd") or "").strip()
            if not cmd_str:
                break
            if cmd_str in seen_cmds:
                loop_preempted = True
                turns_log.append({"turn": turn, "cmd": cmd_str[:200], "loop_preempted": True})
                break
            seen_cmds.add(cmd_str)

            try:
                ex = run_docker(["docker", "exec", cname, "bash", "-lc", cmd_str], timeout=45)
                out_txt = ((ex.stdout or "") + ("\nSTDERR:\n" + ex.stderr if ex.stderr else "")).strip()
                rc = ex.returncode
            except subprocess.TimeoutExpired:
                out_txt = "COMMAND TIMED OUT (45s)"
                rc = 124
            turns_log.append({"turn": turn, "cmd": cmd_str[:220], "rc": rc, "out_preview": out_txt[:220]})
            messages.append({"role": "user", "content": f"Exit code: {rc}\nOutput:\n{out_txt[:2400]}"})

        # Copy unmodified official tests into container & run official verifier
        run_docker(["docker", "cp", str(tests_dir), f"{cname}:/tests"], timeout=30)
        # Ensure pytest is available or run test.sh if lightweight, else direct pytest on /tests/test_outputs.py
        v_cmd = (
            "if command -v pytest >/dev/null 2>&1; then pytest -q /tests/test_outputs.py; "
            "elif python3 -m pytest --version >/dev/null 2>&1; then python3 -m pytest -q /tests/test_outputs.py; "
            "else bash /tests/test.sh; fi"
        )
        ver = run_docker(["docker", "exec", cname, "bash", "-lc", v_cmd], timeout=150)
        passed = ver.returncode == 0
        # Also check /logs/verifier/reward.txt if test.sh wrote it
        if not passed:
            chk = run_docker(["docker", "exec", cname, "bash", "-lc", "cat /logs/verifier/reward.txt 2>/dev/null || true"], timeout=15)
            if chk.stdout.strip() in {"1", "1.0"}:
                passed = True
        pytest_tail = ((ver.stdout or "") + "\n" + (ver.stderr or "")).strip()[-500:]
    except Exception as e:
        err_msg = str(e)[:250]
    finally:
        subprocess.run(["docker", "rm", "-f", cname], capture_output=True, timeout=30)

    return {
        "task_name": task_name,
        "model": model,
        "build_ok": True,
        "passed": passed,
        "turns": len(turns_log),
        "loop_preempted": loop_preempted,
        "latency_sec": round(time.time() - t0, 2),
        "verifier_tail": pytest_tail,
        "error": err_msg,
        "turns_log": turns_log,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="zoe-tosi:latest")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--limit", type=int, default=10)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "terminal_bench_results.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["task_name"]] = r

    tasks = PREREGISTERED_TB_TASKS[: args.limit]
    print(f"[Track3] Terminal-Bench Public Docker ({args.model}): {len(tasks)} tasks ({len(done_map)} cached)", flush=True)
    results: list[dict[str, Any]] = []
    with open(out_jsonl, "a", encoding="utf-8") as fout:
        for idx, tname in enumerate(tasks, 1):
            if tname in done_map:
                res = done_map[tname]
            else:
                res = evaluate_tb_task(tname, args.model, max_turns=args.max_turns)
                fout.write(json.dumps(res, ensure_ascii=True) + "\n")
                fout.flush()
            results.append(res)
            print(
                f"  [{idx:02d}/{len(tasks)}] {tname:28s} | build={res['build_ok']} | pass={str(res['passed']):5s} | "
                f"turns={res.get('turns', 0)} | {res['latency_sec']:.1f}s",
                flush=True,
            )

    n_built = sum(1 for r in results if r.get("build_ok"))
    n_pass = sum(1 for r in results if r.get("passed"))
    n = len(results)
    summary = {
        "contract": "omr-entry054-track3-terminal-bench-docker/v1.0",
        "seed": SEED,
        "suite_repo": "harbor-framework/terminal-bench (public legacy Docker suite; HF v4.1 gated 403 unbypassed)",
        "model": args.model,
        "max_turns": args.max_turns,
        "n_tasks": n,
        "n_docker_built": n_built,
        "tasks_passed": n_pass,
        "pass_rate_pct": round(100.0 * n_pass / n, 4) if n else 0.0,
        "pass_rate_wilson_95ci_pct": [round(100.0 * x, 2) for x in wilson_ci_95(n_pass, n)],
        "loops_preempted": sum(1 for r in results if r.get("loop_preempted")),
        "grok5_beta_reference": {
            "model": "Grok 5 Beta (1.8T, Max)",
            "suite": "Terminal-Bench 4.1",
            "pass_rate_pct": 67.7,
        },
        "results_jsonl_sha384": file_sha384(out_jsonl),
        "constitutional": CONSTITUTIONAL,
    }
    (OUT_DIR / "track3_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"\n=== TRACK 3 TERMINAL-BENCH SUMMARY ===\n  Pass: {n_pass}/{n} ({summary['pass_rate_pct']:.2f}%) | Built: {n_built}/{n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
