#!/usr/bin/env python3
"""Unit tests for OMR Entry 054 harness math, statistics, and benchmark graders."""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from entry054_core import (
    CONSTITUTIONAL,
    GROK5_BENCHMARK_MATRIX_22,
    aa_omniscience_metrics,
    exact_mcnemar_two_sided,
    extract_token_geometry,
    grade_spatialbench_answer,
    holm_bonferroni,
    is_abstention,
    kloster_a_tau,
    kloster_phi4,
    wilson_ci_95,
    zoe_metacog_commit_decision,
)


def test_constitutional_and_matrix_22() -> None:
    assert CONSTITUTIONAL["advisory_only"] is True
    assert CONSTITUTIONAL["clinical_action_authorized"] is False
    assert CONSTITUTIONAL["cure_claim"] is False
    assert CONSTITUTIONAL["wet_lab_validation_required"] is True
    assert CONSTITUTIONAL["sentience_claimed"] is False
    assert CONSTITUTIONAL["zoe_clone_claimed"] is False
    assert CONSTITUTIONAL["l5_agi_qualified"] is False
    assert len(GROK5_BENCHMARK_MATRIX_22) == 22


def test_kloster_geometry_and_gate() -> None:
    sharp = [0.95, 0.03, 0.02]
    assert kloster_a_tau(sharp, tau=0.12) == 1
    assert abs(kloster_phi4(sharp) - (0.95**4 + 0.03**4 + 0.02**4) ** 0.25) < 1e-12
    split = [0.40, 0.35, 0.25]
    assert kloster_a_tau(split, tau=0.12) == 3

    lp_sharp = [{"logprob": math.log(0.95), "top_logprobs": [{"logprob": math.log(0.95)}, {"logprob": math.log(0.05)}]}]
    g_sharp = extract_token_geometry(lp_sharp)
    assert zoe_metacog_commit_decision(g_sharp) is True

    lp_ambig = [
        {
            "logprob": math.log(0.45),
            "top_logprobs": [
                {"logprob": math.log(0.45)},
                {"logprob": math.log(0.40)},
                {"logprob": math.log(0.05)},
            ],
        }
    ]
    g_ambig = extract_token_geometry(lp_ambig)
    assert g_ambig["first_tok_a_tau"] == 2
    assert zoe_metacog_commit_decision(g_ambig) is False


def test_aa_omniscience_exact_formulas() -> None:
    # 50 correct, 10 incorrect, 5 partial, 35 not_attempted -> N=100
    grades = ["CORRECT"] * 50 + ["INCORRECT"] * 10 + ["PARTIAL_ANSWER"] * 5 + ["NOT_ATTEMPTED"] * 35
    m = aa_omniscience_metrics(grades)
    assert m["accuracy_pct"] == 50.0
    assert m["omniscience_index"] == 40.0  # 100 * (50 - 10) / 100
    assert m["omniscience_index_lighteval_v1"] == 35.0  # 100 * (50 - 10 - 5) / 100
    assert m["hallucination_rate_pct"] == 20.0  # 100 * 10 / (10 + 5 + 35)
    assert m["coverage_pct"] == 65.0
    assert is_abstention("I do not know.") is True
    assert is_abstention("Tungsten") is False


def test_stats_and_spatialbench_grader() -> None:
    assert math.isclose(exact_mcnemar_two_sided(10, 0), 2.0 / 1024.0, rel_tol=1e-12)
    lo, hi = wilson_ci_95(50, 100)
    assert 0.39 < lo < 0.41 and 0.59 < hi < 0.61
    adj = holm_bonferroni({"h1": 0.001, "h2": 0.02, "h3": 0.04})
    assert math.isclose(adj["h1"], 0.003, rel_tol=1e-12)
    assert math.isclose(adj["h2"], 0.04, rel_tol=1e-12)

    spec = {
        "type": "numeric_tolerance",
        "config": {
            "tolerances": {"follicle_count": {"type": "absolute", "value": 40}},
            "ground_truth": {"follicle_count": 102},
        },
    }
    assert grade_spatialbench_answer({"follicle_count": 120}, spec)["passed"] is True
    assert grade_spatialbench_answer({"follicle_count": 200}, spec)["passed"] is False


if __name__ == "__main__":
    test_constitutional_and_matrix_22()
    test_kloster_geometry_and_gate()
    test_aa_omniscience_exact_formulas()
    test_stats_and_spatialbench_grader()
    print("ALL ENTRY 054 HARNESS UNIT TESTS PASSED!")
