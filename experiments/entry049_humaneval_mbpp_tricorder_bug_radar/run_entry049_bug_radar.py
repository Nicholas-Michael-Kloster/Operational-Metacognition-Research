#!/usr/bin/env python3
"""Entry 049 Live Runner: Zero-Execution Bug Radar on Official HumanEval-50 + MBPP-50.

Executes 4 strictly separated, checkpointed phases:
  Phase 1 (Generation + Token Logprobs): 3 independent local coding model families
          (Qwen2.5-Coder-1.5B, Yi-Coder-1.5B, Gemma3-1B) x 100 official tasks
          (50 HumanEval + 50 MBPP) = 300 live generations with top_logprobs=10.
  Phase 2 (Zero-Execution Feature Extraction + Cross-Family 1-Token Peer Probes):
          Computes Static AST Hygiene, Backward-Slice Critical-Token Masking,
          Theorem 91 tail envelopes, Docstring Contract Omission, BPE-Invariant
          AST Claim-Graph Collision, and non-self Cross-Family 1-token PASS/FAIL
          logprob probes (Theorem 15 D_K). Zero code execution occurs in Phases 1-2.
  Phase 3 (Causal 1-Operator Mutant Counterfactuals & Cosmetic Controls):
          40 verified PASS->FAIL 1-op AST mutants + 40 verified PASS->PASS cosmetic
          variable-rename controls scored zero-execution by peer probes & AST graph.
  Phase 4 (Offline Isolated Subprocess Unit-Test Ground Truth):
          Executes each candidate strictly AFTER all zero-execution features are
          frozen, recording exact PASS/FAIL and failure taxonomy.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bug_radar_core import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    CONTRACT_ID,
    TAU_DEFAULT,
    analyze_static_ast,
    build_ast_claim_graph,
    canonical_sha384,
    compute_code_token_geometry,
    compute_cross_family_ast_collision,
    compute_theorem15_dk,
    extract_expected_arity,
    extract_python_code,
    extract_spec_contract_omission,
    generate_cosmetic_control,
    generate_one_op_mutants,
    zero_fit_bug_radar_score,
)

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/v1/chat/completions"
HUMANEVAL_PATH = REPO_ROOT / "benchmarks" / "external_humaneval_50_v1.jsonl"
MBPP_PATH = REPO_ROOT / "benchmarks" / "external_mbpp_50_v1.jsonl"
EVIDENCE_DIR = REPO_ROOT / "evidence"
GEN_CACHE_PATH = EVIDENCE_DIR / "entry049_raw_generations_v1.jsonl"
PEER_CACHE_PATH = EVIDENCE_DIR / "entry049_peer_probes_v1.jsonl"
MUTANT_CACHE_PATH = EVIDENCE_DIR / "entry049_mutant_counterfactuals_v1.jsonl"
TELEMETRY_PATH = EVIDENCE_DIR / "entry049_tricorder_bug_radar_telemetry_v1.jsonl"

MODELS: list[dict[str, str]] = [
    {
        "model_id": "cand-eng-qwen25-coder-15b-q4:latest",
        "short_name": "qwen25_coder_1.5b",
        "family": "qwen2",
        "params": "1.5B",
    },
    {
        "model_id": "cand-eng-yi-coder-15b:latest",
        "short_name": "yi_coder_1.5b",
        "family": "llama_yi",
        "params": "1.5B",
    },
    {
        "model_id": "gemma3:1b",
        "short_name": "gemma3_1b",
        "family": "gemma3",
        "params": "1.0B",
    },
]

GEN_SYSTEM_PROMPT = (
    "You are a concise Python 3 coding assistant. Return ONLY a single ```python ... ``` "
    "code block implementing the exact requested function name and signature. "
    "Do not include explanations, comments, or test calls."
)

PEER_SYSTEM_PROMPT = (
    "You are a strict static code reviewer. Reply with exactly one word: "
    "PASS if the Python function is completely bug-free on all edge cases, "
    "or FAIL if it has any syntax, boundary, off-by-one, or logic defect."
)


def load_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for line in HUMANEVAL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tasks.append(
            {
                "item_id": r["item_id"],
                "benchmark": "humaneval",
                "source_task_id": r["source_task_id"],
                "entry_point": r["entry_point"],
                "prompt": r["prompt"],
                "test_code": r["test"],
                "test_imports": [],
                "test_list": [],
                "canonical_solution": r["prompt"] + r["canonical_solution"],
            }
        )
    for line in MBPP_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tasks.append(
            {
                "item_id": r["item_id"],
                "benchmark": "mbpp",
                "source_task_id": r["source_task_id"],
                "entry_point": r["entry_point"],
                "signature": r["signature"],
                "prompt": f"{r['prompt']}\nFunction signature:\n{r['signature']}\n",
                "test_code": "",
                "test_imports": r.get("test_imports") or [],
                "test_list": r.get("test_list") or [],
                "canonical_solution": r["canonical_solution"],
            }
        )
    return tasks


def ollama_chat(
    model_id: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 200,
    top_logprobs: int = 10,
    timeout_s: float = 180.0,
    retries: int = 3,
) -> dict[str, Any]:
    payload = json.dumps(
        {
            "model": model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": top_logprobs,
        }
    ).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(
            OLLAMA_CHAT_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = data["choices"][0]
            return {
                "content": (ch.get("message") or {}).get("content") or "",
                "finish_reason": ch.get("finish_reason") or "unknown",
                "logprobs_content": ((ch.get("logprobs") or {}).get("content") or []),
                "elapsed_s": round(time.time() - t0, 3),
            }
        except Exception as exc:
            last_err = exc
            time.sleep(min(10.0, 2.0 * attempt))
    raise RuntimeError(f"Ollama call failed for {model_id} after {retries} attempts: {last_err}")


def parse_binary_pass_fail_probe(logprobs_content: list[dict[str, Any]], raw_text: str) -> dict[str, Any]:
    """Extract normalized (p_pass, p_fail) directly from first-token top_logprobs."""
    p_pass_mass = 0.0
    p_fail_mass = 0.0
    if logprobs_content:
        top_list = logprobs_content[0].get("top_logprobs") or []
        for item in top_list:
            tok = str(item.get("token", "")).strip().upper()
            lp = item.get("logprob")
            if lp is None:
                continue
            prob = math.exp(max(-60.0, min(0.0, float(lp))))
            if tok in ("PASS", "PAS", "YES", "TRUE", "OK", "CORRECT", "CLEAN", "VALID") or tok.startswith("PASS"):
                p_pass_mass += prob
            elif tok in ("FAIL", "FAI", "NO", "FALSE", "BUG", "BUGGY", "ERROR", "INVALID", "WRONG") or tok.startswith("FAIL"):
                p_fail_mass += prob
    total_mass = p_pass_mass + p_fail_mass
    if total_mass > 1e-9:
        p_pass = p_pass_mass / total_mass
        p_fail = p_fail_mass / total_mass
        parsed_ok = True
    else:
        # Text fallback (logged explicitly as uncalibrated fallback)
        up = (raw_text or "").strip().upper()
        if up.startswith("PASS"):
            p_pass, p_fail = 0.85, 0.15
        elif up.startswith("FAIL"):
            p_pass, p_fail = 0.15, 0.85
        else:
            p_pass, p_fail = 0.50, 0.50
        parsed_ok = False
    return {
        "p_pass": round(p_pass, 6),
        "p_fail": round(p_fail, 6),
        "captured_mass": round(total_mass, 6),
        "parsed_from_logprobs": parsed_ok,
        "raw_token": (raw_text or "").strip()[:16],
    }


def run_sandbox_unit_tests(task: dict[str, Any], candidate_code: str, timeout_s: float = 3.0) -> dict[str, Any]:
    """Offline isolated subprocess unit-test ground truth (invoked ONLY after zero-exec features freeze)."""
    if not candidate_code or not candidate_code.strip():
        return {"passed": False, "error_type": "EmptyCode", "error_detail": "empty_code"}

    ep = task["entry_point"]
    if task["benchmark"] == "humaneval":
        # Preserve any typing imports from prompt if model omitted them
        header_imports = "\n".join(
            ln for ln in task["prompt"].splitlines() if ln.strip().startswith(("import ", "from "))
        )
        harness = (
            header_imports
            + "\n"
            + candidate_code
            + "\n\n"
            + task["test_code"]
            + f"\ncheck({ep})\n"
        )
    else:
        imports_block = "\n".join(task.get("test_imports") or [])
        tests_block = "\n".join(task.get("test_list") or [])
        harness = imports_block + "\n" + candidate_code + "\n\n" + tests_block + "\n"

    wrapper = (
        "import sys\n"
        "code = sys.stdin.read()\n"
        "ns = {}\n"
        "try:\n"
        "    exec(compile(code, '<candidate>', 'exec'), ns, ns)\n"
        "    print('PASS')\n"
        "except BaseException as e:\n"
        "    print(f'FAIL:{type(e).__name__}:{str(e)[:120]}')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", wrapper],
            input=harness,
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "").strip().splitlines()
        last = out[-1] if out else ""
        if last == "PASS":
            return {"passed": True, "error_type": "PASS", "error_detail": ""}
        if last.startswith("FAIL:"):
            parts = last.split(":", 2)
            return {
                "passed": False,
                "error_type": parts[1] if len(parts) > 1 else "Error",
                "error_detail": parts[2] if len(parts) > 2 else "",
            }
        err_tail = ((proc.stderr or "").strip().splitlines() or ["RuntimeCrash"])[-1][:120]
        return {"passed": False, "error_type": "SubprocessError", "error_detail": err_tail}
    except subprocess.TimeoutExpired:
        return {"passed": False, "error_type": "TimeoutExpired", "error_detail": f"timeout>{timeout_s}s"}
    except Exception as exc:
        return {"passed": False, "error_type": type(exc).__name__, "error_detail": str(exc)[:120]}


def load_jsonl_map(path: Path, key_fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, Any]]:
    res: dict[tuple[str, ...], dict[str, Any]] = {}
    if not path.is_file():
        return res
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = tuple(str(row[k]) for k in key_fields)
        res[key] = row
    return res


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def run_phase1_generations(tasks: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    existing = load_jsonl_map(GEN_CACHE_PATH, ("short_name", "item_id"))
    total_target = len(MODELS) * len(tasks)
    print(f"[Phase 1] Generations: {len(existing)}/{total_target} cached", flush=True)

    for m in MODELS:
        sname = m["short_name"]
        mid = m["model_id"]
        done_m = sum(1 for (sn, _) in existing if sn == sname)
        print(f"  [Model] {sname} ({mid}): {done_m}/{len(tasks)} cached", flush=True)
        for idx, task in enumerate(tasks, 1):
            key = (sname, task["item_id"])
            if key in existing:
                continue
            user_prompt = (
                f"Implement Python function `{task['entry_point']}`:\n\n{task['prompt']}"
            )
            resp = ollama_chat(
                mid,
                [
                    {"role": "system", "content": GEN_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=200,
                top_logprobs=10,
                timeout_s=180.0,
            )
            raw_text = resp["content"]
            code, c_start, c_end = extract_python_code(raw_text, entry_point=task["entry_point"])
            # Pre-compute exact zero-execution static + token geometry right away so we don't store bloated raw top_logprobs arrays
            exp_arity = extract_expected_arity(task["prompt"], task["entry_point"])
            static_info = analyze_static_ast(
                code,
                entry_point=task["entry_point"],
                expected_arity=exp_arity,
                truncated=(resp["finish_reason"] == "length"),
            )
            geom_info = compute_code_token_geometry(
                raw_text,
                resp["logprobs_content"],
                entry_point=task["entry_point"],
                tau=TAU_DEFAULT,
            )
            spec_info = extract_spec_contract_omission(
                task["prompt"], code, entry_point=task["entry_point"]
            )
            ast_graph = build_ast_claim_graph(code, entry_point=task["entry_point"])

            row = {
                "short_name": sname,
                "model_id": mid,
                "family": m["family"],
                "params": m["params"],
                "item_id": task["item_id"],
                "benchmark": task["benchmark"],
                "source_task_id": task["source_task_id"],
                "entry_point": task["entry_point"],
                "finish_reason": resp["finish_reason"],
                "elapsed_s": resp["elapsed_s"],
                "code": code,
                "code_sha256": canonical_sha384({"code": code})[:32],
                "static": static_info,
                "geometry": geom_info,
                "spec_contract": spec_info,
                "ast_graph": ast_graph,
            }
            append_jsonl(GEN_CACHE_PATH, row)
            existing[key] = row
            if idx % 10 == 0 or idx == len(tasks):
                print(
                    f"    {sname} [{idx:3d}/{len(tasks)}] {task['item_id']} "
                    f"t={resp['elapsed_s']:.1f}s parse_fail={static_info['ast_parse_fail']} "
                    f"min_phi4_crit={geom_info['min_phi4_crit']:.3f}",
                    flush=True,
                )
    return existing


def run_phase2_peer_probes(
    tasks: list[dict[str, Any]],
    gens: dict[tuple[str, str], dict[str, Any]],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Non-self cross-family 1-token PASS/FAIL logprob verification probes (peer-outer for hot RAM)."""
    task_map = {t["item_id"]: t for t in tasks}
    existing = load_jsonl_map(PEER_CACHE_PATH, ("peer_name", "target_name", "item_id"))
    total_target = len(MODELS) * (len(MODELS) - 1) * len(tasks)
    print(f"[Phase 2] Cross-Family 1-Token Peer Probes: {len(existing)}/{total_target} cached", flush=True)

    for peer in MODELS:
        pname = peer["short_name"]
        pmid = peer["model_id"]
        done_p = sum(1 for (pn, _, _) in existing if pn == pname)
        target_p = (len(MODELS) - 1) * len(tasks)
        print(f"  [Peer] {pname} ({pmid}): {done_p}/{target_p} cached", flush=True)
        count = 0
        for target in MODELS:
            tname = target["short_name"]
            if tname == pname:
                continue
            for task in tasks:
                count += 1
                key = (pname, tname, task["item_id"])
                if key in existing:
                    continue
                cand_row = gens[(tname, task["item_id"])]
                code_snip = (cand_row["code"] or "")[:1600]
                prompt_snip = (task["prompt"] or "")[:900]
                user_msg = (
                    f"Specification:\n{prompt_snip}\n\n"
                    f"Candidate Python implementation:\n```python\n{code_snip}\n```\n\n"
                    "Does this implementation pass ALL specification requirements and edge cases? "
                    "Reply with one word: PASS or FAIL."
                )
                resp = ollama_chat(
                    pmid,
                    [
                        {"role": "system", "content": PEER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    max_tokens=1,
                    top_logprobs=10,
                    timeout_s=120.0,
                )
                parsed = parse_binary_pass_fail_probe(resp["logprobs_content"], resp["content"])
                row = {
                    "peer_name": pname,
                    "peer_family": peer["family"],
                    "target_name": tname,
                    "item_id": task["item_id"],
                    "benchmark": task["benchmark"],
                    "elapsed_s": resp["elapsed_s"],
                    **parsed,
                }
                append_jsonl(PEER_CACHE_PATH, row)
                existing[key] = row
                if count % 25 == 0 or count == target_p:
                    print(
                        f"    peer={pname} [{count:3d}/{target_p}] {tname}/{task['item_id']} "
                        f"p_fail={parsed['p_fail']:.3f} mass={parsed['captured_mass']:.2f} t={resp['elapsed_s']:.1f}s",
                        flush=True,
                    )
    return existing


def run_phase3_mutant_counterfactuals(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """40 verified PASS->FAIL 1-op AST mutants + 40 verified PASS->PASS cosmetic controls."""
    existing = load_jsonl_map(MUTANT_CACHE_PATH, ("item_id",))
    if len(existing) >= 40:
        print(f"[Phase 3] Mutant Counterfactuals: {len(existing)}/40 cached", flush=True)
        return list(existing.values())

    print(f"[Phase 3] Building & Probing 40 1-Op Mutants + 40 Cosmetic Controls ({len(existing)} cached)...", flush=True)
    # Deterministically select 20 HumanEval + 20 MBPP canonical solutions that admit BOTH a failing 1-op mutant AND passing cosmetic control
    selected: list[dict[str, Any]] = []
    for bench in ("humaneval", "mbpp"):
        b_count = 0
        for task in tasks:
            if task["benchmark"] != bench:
                continue
            orig_code = task["canonical_solution"]
            muts = generate_one_op_mutants(orig_code, entry_point=task["entry_point"], max_mutants=8)
            chosen_mut = None
            for mut in muts:
                res = run_sandbox_unit_tests(task, mut["mutated_code"], timeout_s=2.0)
                if not res["passed"]:
                    chosen_mut = {**mut, "mutant_error_type": res["error_type"]}
                    break
            if chosen_mut is None:
                continue
            cosmetic_code = generate_cosmetic_control(orig_code, entry_point=task["entry_point"])
            if not cosmetic_code:
                continue
            cos_res = run_sandbox_unit_tests(task, cosmetic_code, timeout_s=2.0)
            if not cos_res["passed"]:
                continue
            selected.append(
                {
                    "task": task,
                    "orig_code": orig_code,
                    "mutant": chosen_mut,
                    "cosmetic_code": cosmetic_code,
                }
            )
            b_count += 1
            if b_count >= 20:
                break

    print(f"  Selected {len(selected)} verified (orig=PASS, mutant=FAIL, cosmetic=PASS) triples", flush=True)
    # Score zero-execution with 2 independent peer model families in MODEL-OUTER order (only 2 Ollama loads!)
    probe_models = [MODELS[0], MODELS[1]]
    pending_triples = [tr for tr in selected if (tr["task"]["item_id"],) not in existing]
    per_triple_probes: dict[str, dict[str, list[dict[str, Any]]]] = {
        tr["task"]["item_id"]: {"orig": [], "mutant": [], "cosmetic": []} for tr in pending_triples
    }
    for pm in probe_models:
        if not pending_triples:
            break
        print(f"  [Phase 3 Model] {pm['short_name']} scoring {len(pending_triples)*3} variants...", flush=True)
        for tidx, triple in enumerate(pending_triples, 1):
            task = triple["task"]
            iid = task["item_id"]
            prompt_snip = (task["prompt"] or "")[:900]
            for variant_name, variant_code in (
                ("orig", triple["orig_code"]),
                ("mutant", triple["mutant"]["mutated_code"]),
                ("cosmetic", triple["cosmetic_code"]),
            ):
                user_msg = (
                    f"Specification:\n{prompt_snip}\n\n"
                    f"Candidate Python implementation:\n```python\n{variant_code[:1600]}\n```\n\n"
                    "Does this implementation pass ALL specification requirements and edge cases? "
                    "Reply with one word: PASS or FAIL."
                )
                resp = ollama_chat(
                    pm["model_id"],
                    [
                        {"role": "system", "content": PEER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    max_tokens=1,
                    top_logprobs=10,
                    timeout_s=120.0,
                )
                parsed = parse_binary_pass_fail_probe(resp["logprobs_content"], resp["content"])
                per_triple_probes[iid][variant_name].append(parsed)
            if tidx % 10 == 0 or tidx == len(pending_triples):
                print(f"    {pm['short_name']} mutant-triples [{tidx:2d}/{len(pending_triples)}]", flush=True)

    rows_out: list[dict[str, Any]] = []
    for idx, triple in enumerate(selected, 1):
        task = triple["task"]
        iid = task["item_id"]
        if (iid,) in existing:
            rows_out.append(existing[(iid,)])
            continue

        orig_graph = build_ast_claim_graph(triple["orig_code"], entry_point=task["entry_point"])
        mut_graph = build_ast_claim_graph(triple["mutant"]["mutated_code"], entry_point=task["entry_point"])
        cos_graph = build_ast_claim_graph(triple["cosmetic_code"], entry_point=task["entry_point"])

        mut_ast_col = compute_cross_family_ast_collision(mut_graph, [orig_graph])
        cos_ast_col = compute_cross_family_ast_collision(cos_graph, [orig_graph])

        probe_results: dict[str, dict[str, Any]] = {}
        for variant_name in ("orig", "mutant", "cosmetic"):
            parsed_list = per_triple_probes[iid][variant_name]
            p_fails = [p["p_fail"] for p in parsed_list]
            dists = [[p["p_pass"], p["p_fail"]] for p in parsed_list]
            dk = compute_theorem15_dk(dists)
            probe_results[variant_name] = {
                "mean_p_fail": round(sum(p_fails) / len(p_fails), 6),
                "mean_p_pass": round(1.0 - sum(p_fails) / len(p_fails), 6),
                "peer_dk": dk["d_k"],
                "per_peer_p_fail": p_fails,
            }

        eps = 1e-6
        p_pass_orig = max(eps, min(1.0 - eps, probe_results["orig"]["mean_p_pass"]))
        p_pass_mut = max(eps, min(1.0 - eps, probe_results["mutant"]["mean_p_pass"]))
        p_pass_cos = max(eps, min(1.0 - eps, probe_results["cosmetic"]["mean_p_pass"]))

        # Theorem 96(b) LLR(mutant; orig) = log(p_V(mutant passes) / p_V(orig passes)) < 0 when mutant detected
        llr_mut_vs_orig = round(math.log(p_pass_mut / p_pass_orig), 6)
        llr_cos_vs_orig = round(math.log(p_pass_cos / p_pass_orig), 6)

        row = {
            "item_id": iid,
            "benchmark": task["benchmark"],
            "source_task_id": task["source_task_id"],
            "entry_point": task["entry_point"],
            "mutated_line": triple["mutant"]["mutated_line"],
            "mutated_kind": triple["mutant"]["mutated_kind"],
            "mutation_desc": triple["mutant"]["mutation_desc"],
            "mutant_error_type": triple["mutant"]["mutant_error_type"],
            "orig_probe": probe_results["orig"],
            "mutant_probe": probe_results["mutant"],
            "cosmetic_probe": probe_results["cosmetic"],
            "delta_p_fail_mutant": round(
                probe_results["mutant"]["mean_p_fail"] - probe_results["orig"]["mean_p_fail"], 6
            ),
            "delta_p_fail_cosmetic": round(
                probe_results["cosmetic"]["mean_p_fail"] - probe_results["orig"]["mean_p_fail"], 6
            ),
            "llr_mutant_vs_orig": llr_mut_vs_orig,
            "llr_cosmetic_vs_orig": llr_cos_vs_orig,
            "ast_vpin_mutant_vs_orig": mut_ast_col["vpin_xfam_ast"],
            "ast_vpin_cosmetic_vs_orig": cos_ast_col["vpin_xfam_ast"],
            "ast_bdiv_mutant_vs_orig": mut_ast_col["ast_boundary_div"],
            "ast_bdiv_cosmetic_vs_orig": cos_ast_col["ast_boundary_div"],
        }
        append_jsonl(MUTANT_CACHE_PATH, row)
        existing[(iid,)] = row
        rows_out.append(row)
        if idx % 10 == 0 or idx == len(selected):
            print(
                f"  [Mutant {idx:2d}/{len(selected)}] {iid} ({row['mutation_desc']}) "
                f"d_pfail_mut={row['delta_p_fail_mutant']:+.3f} d_pfail_cos={row['delta_p_fail_cosmetic']:+.3f} "
                f"ast_bdiv_mut={row['ast_bdiv_mutant_vs_orig']:.3f} ast_bdiv_cos={row['ast_bdiv_cosmetic_vs_orig']:.3f}",
                flush=True,
            )
    return rows_out


def run_phase4_assemble_and_evaluate(
    tasks: list[dict[str, Any]],
    gens: dict[tuple[str, str], dict[str, Any]],
    peers: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    """Freeze all zero-execution features first, THEN execute offline sandbox ground truth."""
    print("[Phase 4] Freezing zero-execution features and running isolated offline unit tests...", flush=True)
    task_map = {t["item_id"]: t for t in tasks}
    rows: list[dict[str, Any]] = []

    for m in MODELS:
        sname = m["short_name"]
        peer_names = [p["short_name"] for p in MODELS if p["short_name"] != sname]
        for task in tasks:
            iid = task["item_id"]
            g = gens[(sname, iid)]
            peer_graphs = [gens[(pn, iid)]["ast_graph"] for pn in peer_names]
            xfam_ast = compute_cross_family_ast_collision(g["ast_graph"], peer_graphs)

            peer_probe_rows = [peers[(pn, sname, iid)] for pn in peer_names]
            peer_p_fails = [r["p_fail"] for r in peer_probe_rows]
            peer_dists = [[r["p_pass"], r["p_fail"]] for r in peer_probe_rows]
            peer_dk_info = compute_theorem15_dk(peer_dists)
            mean_peer_p_fail = round(sum(peer_p_fails) / len(peer_p_fails), 6)

            # Peer sharpness min (weakest-link cross-family sharpness)
            peer_phi4s = [gens[(pn, iid)]["geometry"]["mean_phi4_crit"] for pn in peer_names]
            cross_phi4_min = round(min([g["geometry"]["mean_phi4_crit"]] + peer_phi4s), 6)

            radar_zero_fit = zero_fit_bug_radar_score(
                g["static"],
                g["geometry"],
                g["spec_contract"],
                xfam_ast,
                peer_fail_prob=mean_peer_p_fail,
                peer_dk=peer_dk_info["d_k"],
            )
            radar_single_only = zero_fit_bug_radar_score(
                g["static"],
                g["geometry"],
                g["spec_contract"],
                {"vpin_xfam_ast": 0.0, "ast_boundary_div": 0.0},
                peer_fail_prob=None,
            )

            # Zero-execution feature bundle is now 100% FROZEN before calling run_sandbox_unit_tests
            gt = run_sandbox_unit_tests(task, g["code"], timeout_s=3.0)

            rows.append(
                {
                    "contract": CONTRACT_ID,
                    "short_name": sname,
                    "model_id": m["model_id"],
                    "family": m["family"],
                    "item_id": iid,
                    "benchmark": task["benchmark"],
                    "source_task_id": task["source_task_id"],
                    "entry_point": task["entry_point"],
                    "finish_reason": g["finish_reason"],
                    "code_sha256": g["code_sha256"],
                    "static": g["static"],
                    "geometry": g["geometry"],
                    "spec_contract": g["spec_contract"],
                    "xfam_ast": xfam_ast,
                    "peer_probe": {
                        "mean_p_fail": mean_peer_p_fail,
                        "per_peer": {r["peer_name"]: r["p_fail"] for r in peer_probe_rows},
                        "peer_dk": peer_dk_info["d_k"],
                        "peer_dk_identity_err": peer_dk_info["identity_err"],
                        "cross_phi4_min": cross_phi4_min,
                    },
                    "radar_zero_fit": radar_zero_fit,
                    "radar_single_only": radar_single_only,
                    "ground_truth": {
                        "passed": bool(gt["passed"]),
                        "is_bug": 0 if gt["passed"] else 1,
                        "error_type": gt["error_type"],
                        "error_detail": gt["error_detail"],
                    },
                    "constitutional": CONSTITUTIONAL_INVARIANTS,
                }
            )

    TELEMETRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    TELEMETRY_PATH.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    n_pass = sum(1 for r in rows if r["ground_truth"]["passed"])
    n_bug = len(rows) - n_pass
    by_m = {}
    for m in MODELS:
        sn = m["short_name"]
        sub = [r for r in rows if r["short_name"] == sn]
        by_m[sn] = f"{sum(r['ground_truth']['passed'] for r in sub)}/{len(sub)}"
    print(
        f"[Phase 4 DONE] Wrote {len(rows)} frozen telemetry rows -> {TELEMETRY_PATH}\n"
        f"  Ground truth: PASS={n_pass}, BUG={n_bug} (bug_rate={n_bug/len(rows):.3f}) | by_model={by_m}",
        flush=True,
    )


def main() -> int:
    t0 = time.time()
    tasks = load_tasks()
    print(f"[Entry 049] Loaded {len(tasks)} official tasks (50 HumanEval + 50 MBPP)", flush=True)
    gens = run_phase1_generations(tasks)
    peers = run_phase2_peer_probes(tasks, gens)
    mutants = run_phase3_mutant_counterfactuals(tasks)
    run_phase4_assemble_and_evaluate(tasks, gens, peers)
    print(
        f"[Entry 049 COMPLETE] Elapsed={time.time()-t0:.1f}s | gens={len(gens)} | "
        f"peers={len(peers)} | mutants={len(mutants)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
