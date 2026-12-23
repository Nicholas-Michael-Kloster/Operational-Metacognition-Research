#!/usr/bin/env python3
"""Build and sandbox-verify the N=60 Hard Open-Ended Executable Python Coding Suite (Entry 017).

Assembles 60 original algorithmic, cryptographic/bitwise, and stateful parser/protocol tasks
across 3 balanced domains (20 each), executes EVERY reference solution inside an isolated
subprocess sandbox against ALL public examples AND ALL hidden adversarial unit tests, and
seals `benchmarks/hard_executable_code_60_v1.jsonl` (zero multiple-choice questions).
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

from _code60_d1 import TASKS_D1  # noqa: E402
from _code60_d2 import TASKS_D2  # noqa: E402
from _code60_d3 import TASKS_D3  # noqa: E402

OUT_PATH = REPO_ROOT / "benchmarks" / "hard_executable_code_60_v1.jsonl"


def _normalize(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_normalize(x) for x in obj]
    if isinstance(obj, list):
        return [_normalize(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _normalize(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    return obj


def _verify_task_in_sandbox(task: dict[str, Any]) -> tuple[bool, str]:
    tests = list(task["public_examples"]) + list(task["hidden_tests"])
    runner = f"""
import json, sys
{task['reference_code']}
fn = globals()[{task['fn_name']!r}]
tests = json.loads(sys.stdin.read())
def norm(x):
    if isinstance(x, tuple): return [norm(v) for v in x]
    if isinstance(x, list): return [norm(v) for v in x]
    if isinstance(x, dict): return {{str(k): norm(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}}
    return x
for idx, t in enumerate(tests):
    got = fn(*t['args'])
    exp = t['expected']
    if norm(got) != norm(exp):
        print(f"FAIL idx={{idx}} args={{t['args']!r}} got={{got!r}} exp={{exp!r}}")
        sys.exit(1)
print(f"OK {{len(tests)}}")
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", runner],
        input=json.dumps(tests),
        capture_output=True,
        text=True,
        timeout=8,
    )
    if proc.returncode != 0:
        return False, (proc.stdout + proc.stderr).strip()
    return True, proc.stdout.strip()


def _format_prompt(task: dict[str, Any]) -> str:
    ex_lines = []
    for ex in task["public_examples"]:
        args_str = ", ".join(repr(a) for a in ex["args"])
        ex_lines.append(f"  {task['fn_name']}({args_str}) == {ex['expected']!r}")
    return (
        f"Write a self-contained Python 3 function using only the Python standard library.\n"
        f"Signature:\n{task['signature']}\n\n"
        f"Specification:\n{task['spec']}\n\n"
        f"Public examples (note: tuples/lists compare structurally equivalent in tests):\n"
        + "\n".join(ex_lines)
        + "\n\nReturn ONLY a single ```python ... ``` code block implementing the exact function name and signature above."
    )


def main() -> int:
    all_tasks = TASKS_D1 + TASKS_D2 + TASKS_D3
    assert len(all_tasks) == 60, f"Expected 60 tasks, got {len(all_tasks)}"
    seen_ids = set()
    seen_fns = set()
    total_tests = 0
    failed = []
    out_rows = []
    for t in all_tasks:
        assert t["id"] not in seen_ids, f"Duplicate id {t['id']}"
        assert t["fn_name"] not in seen_fns, f"Duplicate fn {t['fn_name']}"
        seen_ids.add(t["id"])
        seen_fns.add(t["fn_name"])
        ok, msg = _verify_task_in_sandbox(t)
        if not ok:
            failed.append((t["id"], msg))
            print(f"[FAIL] {t['id']} ({t['fn_name']}): {msg}")
        else:
            total_tests += len(t["public_examples"]) + len(t["hidden_tests"])
        row = dict(t)
        row["prompt"] = _format_prompt(t)
        out_rows.append(row)
    if failed:
        print(f"VERIFICATION FAILED on {len(failed)}/60 tasks!")
        return 1
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    print(f"[HARD EXECUTABLE CODE 60 VERIFIED] 60/60 reference solutions PASS 100% ({total_tests} sandbox assertions) -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
