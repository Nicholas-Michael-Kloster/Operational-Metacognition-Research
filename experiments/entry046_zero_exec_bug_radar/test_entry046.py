#!/usr/bin/env python3
"""Deterministic unit & artifact verification tests for OMR Entry 046 (Zero-Execution Bug Radar)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import pytest

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_entry046_bug_radar as e046


def test_benchmark_structure_and_references() -> None:
    assert len(e046.BENCHMARK_TASKS) == 36
    task_ids = [t["task_id"] for t in e046.BENCHMARK_TASKS]
    func_names = [t["func_name"] for t in e046.BENCHMARK_TASKS]
    assert len(set(task_ids)) == 36
    assert len(set(func_names)) == 36

    strata = {}
    for t in e046.BENCHMARK_TASKS:
        strata[t["stratum"]] = strata.get(t["stratum"], 0) + 1
        assert 5 <= len(t["tests"]) <= 6, f"{t['task_id']} should have 5-6 assertions"
    assert len(strata) == 6
    assert all(cnt == 6 for cnt in strata.values())

    # Every reference solution must pass all held-out unit tests
    e046.verify_all_references()


def test_code_extraction_fenced_and_raw() -> None:
    raw = "Here is the code:\n```python\ndef foo(x):\n    return x + 1\n```\nDone."
    code, span = e046.extract_python_code(raw)
    assert code == "def foo(x):\n    return x + 1"
    assert raw[span[0]:span[1]].strip() == code

    unclosed = "```python\ndef bar(a, b):\n    return a * b"
    code2, _ = e046.extract_python_code(unclosed)
    assert "def bar(a, b):" in code2


def test_ast_static_invariants_detect_defects() -> None:
    # 1. Syntax error
    bad_syn = e046.analyze_ast_zero_exec("def f(x:\n    return x", "f", 1)
    assert bad_syn["ast_parse_fail"] == 1
    assert bad_syn["static_violation_sum"] >= 3

    # 2. Arity mismatch
    bad_arity = e046.analyze_ast_zero_exec("def f(x, y):\n    return x + y", "f", 1)
    assert bad_arity["ast_parse_fail"] == 0
    assert bad_arity["sig_mismatch"] == 1

    # 3. Incomplete return path
    inc_ret = e046.analyze_ast_zero_exec("def f(x):\n    if x > 0:\n        return x", "f", 1)
    assert inc_ret["return_path_incomplete"] == 1

    # 4. Complete return path
    ok_ret = e046.analyze_ast_zero_exec(
        "def f(x):\n    if x > 0:\n        return x\n    else:\n        return -x",
        "f",
        1,
    )
    assert ok_ret["return_path_incomplete"] == 0
    assert ok_ret["undef_var_count"] == 0
    assert ok_ret["static_violation_sum"] == 0

    # 5. Undefined variable detection (without false positives on comprehensions/builtins)
    undef_res = e046.analyze_ast_zero_exec(
        "def f(nums):\n    vals = [x * 2 for x in nums]\n    return sum(vals) + ghost_var",
        "f",
        1,
    )
    assert undef_res["undef_var_count"] == 1
    assert undef_res["undef_vars"] == ["ghost_var"]

    # 6. Stub body detection
    stub_res = e046.analyze_ast_zero_exec("def f(x):\n    pass", "f", 1)
    assert stub_res["stub_body"] == 1
    assert stub_res["return_path_incomplete"] == 1


def test_cross_family_alpha_renaming_invariance_and_divergence() -> None:
    code_a = "def f(nums):\n    if not nums:\n        return 0\n    return sum(x for x in nums if x > 0)"
    code_b = "def f(arr):\n    if not arr:\n        return 0\n    return sum(v for v in arr if v > 0)"
    code_c = "def f(arr):\n    tot = 0\n    for v in arr:\n        if v >= 0:\n            tot += v\n    return tot"

    ast_a = e046.analyze_ast_zero_exec(code_a, "f", 1)
    ast_b = e046.analyze_ast_zero_exec(code_b, "f", 1)
    ast_c = e046.analyze_ast_zero_exec(code_c, "f", 1)
    dummy_geom = {"mean_phi4": 0.92, "min5_phi4": 0.75, "mean_a_012": 1.1}

    # Alpha-renamed identical code must yield exact 0 divergence (Theorem 65 quotient invariance)
    same = e046.compare_cross_family_ast(ast_a, ast_b, dummy_geom, dummy_geom)
    assert same["ast_jaccard_dist"] == 0.0
    assert same["ast_boundary_div"] == 0.0
    assert same["vpin_ast"] == 0.0
    assert same["guard_asymmetry"] == 0

    # Structurally different code (missing guard + loop + >= vs >) must show positive divergence
    diff = e046.compare_cross_family_ast(ast_a, ast_c, dummy_geom, dummy_geom)
    assert diff["vpin_ast"] > 0.25
    assert diff["ast_jaccard_dist"] > 0.3
    assert diff["guard_asymmetry"] == 1


def test_token_geometry_exact_quadrature_parity() -> None:
    # Construct deterministic synthetic logprob steps matching Ollama schema
    p1 = [0.85, 0.10, 0.03, 0.015, 0.005]
    p2 = [0.40, 0.35, 0.15, 0.06, 0.04]
    steps = [
        {
            "token": "def",
            "logprob": math.log(p1[0]),
            "top_logprobs": [{"token": f"t{i}", "logprob": math.log(p)} for i, p in enumerate(p1)],
        },
        {
            "token": " f",
            "logprob": math.log(p2[0]),
            "top_logprobs": [{"token": f"t{i}", "logprob": math.log(p)} for i, p in enumerate(p2)],
        },
        {
            "token": "(x):",
            "logprob": math.log(p1[0]),
            "top_logprobs": [{"token": f"t{i}", "logprob": math.log(p)} for i, p in enumerate(p1)],
        },
    ]
    geom = e046.analyze_token_geometry(steps, (0, 20), tau=0.12)
    assert geom["n_code_tokens"] == 3
    assert geom["max_sorted_knot_err"] < 1e-14
    assert geom["pigeonhole_cert_rate"] == 1.0
    # Step 1 & 3 have A_0.12 = 1; step 2 has A_0.12 = 3 -> mean = 5/3
    assert math.isclose(geom["mean_a_012"], 5.0 / 3.0, abs_tol=1e-5)
    assert math.isclose(geom["frac_multimodal"], 1.0 / 3.0, abs_tol=1e-5)


def test_sealed_artifacts_integrity_and_hygiene() -> None:
    results_path = EXP_DIR / "results.json"
    if not results_path.exists():
        pytest.skip("results.json not yet generated")

    data = json.loads(results_path.read_text(encoding="utf-8"))
    summary = data["summary"]
    records = data["records"]

    assert len(records) == 36
    assert summary["counts"]["n_tasks"] == 36
    assert summary["counts"]["primary_pass"] + summary["counts"]["primary_fail"] == 36
    assert summary["math_verification"]["sorted_knot_parity_pass"] is True
    assert summary["math_verification"]["max_sorted_knot_quadrature_err"] < 1e-14

    # Constitutional invariants
    ci = summary["constitutional_invariants"]
    assert ci["advisory_only"] is True
    assert ci["clinical_action_authorized"] is False
    assert ci["cure_claim"] is False
    assert ci["wet_lab_validation_required"] is True
    assert ci["sentience_claimed"] is False
    assert ci["zoe_clone_claimed"] is False
    assert ci["l5_agi_qualified"] is False

    # Every record must have real measured Ollama logprobs and runtime > 0
    for rec in records:
        assert rec["primary_geom"]["logprobs_present"] is True
        assert rec["primary_geom"]["n_code_tokens"] > 0
        assert rec["primary_elapsed_sec"] > 0.0
        assert rec["peer_elapsed_sec"] > 0.0
        assert rec["primary_geom"]["max_sorted_knot_err"] < 1e-14

    # Zero U+2014 em dashes and zero /home/ host path leaks across public artifacts
    home_re = re.compile(r"/home/[A-Za-z0-9_.-]+")
    for fname in ("PREREGISTRATION.md", "REPORT.md", "results.json"):
        p = EXP_DIR / fname
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            assert "\u2014" not in txt, f"U+2014 em dash found in {fname}"
            assert not home_re.search(txt), f"Private /home/ path found in {fname}"

    fig = EXP_DIR / "entry046_zero_exec_bug_radar.png"
    assert fig.exists() and fig.stat().st_size > 10_000
    assert fig.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
