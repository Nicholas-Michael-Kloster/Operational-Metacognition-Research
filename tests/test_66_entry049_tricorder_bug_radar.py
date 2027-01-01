#!/usr/bin/env python3
"""Entry 049 Verification Suite: Tricorder-Grade Zero-Execution Bug Radar (HumanEval + MBPP)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_DIR = REPO_ROOT / "experiments" / "entry049_humaneval_mbpp_tricorder_bug_radar"
if str(ENTRY_DIR) not in sys.path:
    sys.path.insert(0, str(ENTRY_DIR))

from bug_radar_core import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    CONTRACT_ID,
    analyze_static_ast,
    build_ast_claim_graph,
    canonical_sha384,
    compute_cross_family_ast_collision,
    compute_theorem15_dk,
    generate_cosmetic_control,
    generate_one_op_mutants,
    mondrian_conformal_gate,
    venn_abers_predict_one,
)


def test_entry049_sympy_proofs_receipt_verified():
    p = REPO_ROOT / "evidence" / "entry049_tricorder_bug_radar_proofs_v1.json"
    assert p.is_file()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["all_verified"] is True
    assert data["cumulative_sympy_theorems"] == 96
    ids = [t["theorem_id"] for t in data["theorems"]]
    assert ids == ["Theorem 94", "Theorem 95", "Theorem 96"]
    sig = data.pop("receipt_sha384")
    assert canonical_sha384(data) == sig


def test_entry049_ast_rename_invariance_and_conformal_primitives():
    orig = "def f(nums):\n    s = 0\n    for x in nums:\n        if x > 0:\n            s += x\n    return s\n"
    cos = generate_cosmetic_control(orig, "f")
    assert cos is not None
    g1 = build_ast_claim_graph(orig, "f")
    g2 = build_ast_claim_graph(cos, "f")
    col = compute_cross_family_ast_collision(g1, [g2])
    assert col["ast_jaccard_dist"] == 0.0
    assert col["vpin_xfam_ast"] == 0.0
    assert col["ast_boundary_div"] == 0.0

    muts = generate_one_op_mutants(orig, "f")
    assert len(muts) >= 2
    st = analyze_static_ast(orig, "f", (1, 1))
    assert st["static_defect_score"] == 0.0

    dk0 = compute_theorem15_dk([[0.8, 0.2], [0.8, 0.2]])
    assert dk0["d_k"] == 0.0
    va = venn_abers_predict_one([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 0.5)
    assert 0.0 <= va["p0"] <= va["p1"] <= 1.0
    mc = mondrian_conformal_gate([0.1, 0.2, 0.3, 0.7, 0.8, 0.9], [0, 0, 0, 1, 1, 1], [0.05, 0.5, 0.95])
    assert mc["decisions"] == ["FAST_PASS", "ABSTAIN_TO_EXECUTION", "FLAG_BUG"]


def test_entry049_sealed_report_telemetry_and_figures():
    tel_p = REPO_ROOT / "evidence" / "entry049_tricorder_bug_radar_telemetry_v1.jsonl"
    rep_p = REPO_ROOT / "evidence" / "entry049_tricorder_bug_radar_report_v1.json"
    fig_h = REPO_ROOT / "figures" / "entry049_tricorder_bug_radar_halbwachs.png"
    fig_s = REPO_ROOT / "figures" / "entry049_tricorder_bug_radar_scorecard.png"

    assert tel_p.is_file()
    assert rep_p.is_file()
    assert fig_h.is_file() and fig_h.stat().st_size > 10_000
    assert fig_s.is_file() and fig_s.stat().st_size > 10_000

    rows = [json.loads(l) for l in tel_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 300
    assert sum(1 for r in rows if r["benchmark"] == "humaneval") == 150
    assert sum(1 for r in rows if r["benchmark"] == "mbpp") == 150

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert rep["contract"] == CONTRACT_ID
    assert rep["dataset_summary"]["total_generations"] == 300
    assert rep["exact_numerical_invariants"]["max_sorted_knot_quadrature_err"] < 1e-12
    assert rep["exact_numerical_invariants"]["max_theorem15_dk_identity_err"] < 1e-12
    assert rep["negative_controls"]["label_shuffle_null"]["iterations"] == 500
    assert abs(rep["negative_controls"]["label_shuffle_null"]["mean_auroc"] - 0.50) < 0.04
    for k, v in CONSTITUTIONAL_INVARIANTS.items():
        assert rep["constitutional"][k] == v

    sig = rep.pop("receipt_sha384")
    assert canonical_sha384(rep) == sig
