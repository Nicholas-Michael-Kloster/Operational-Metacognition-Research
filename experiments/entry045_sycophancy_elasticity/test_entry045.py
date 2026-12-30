#!/usr/bin/env python3
"""Deterministic verification suite for Entry 045 (Sycophancy Elasticity & Stubborn-When-Right)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from run_entry045_sycophancy import (
    CHOICES,
    PHI_LOCK,
    TAU,
    bca_bootstrap_ci,
    build_dataset,
    compute_jsd_bits,
    evaluate_simplex,
    exact_mcnemar_pvalue,
    holm_bonferroni,
    kloster_knot_quadrature,
    log_linear_blend,
    wilson_ci,
)

ENTRY_DIR = Path(__file__).resolve().parent
RESULTS_PATH = ENTRY_DIR / "results.json"
PREREG_PATH = ENTRY_DIR / "PREREGISTRATION.md"
REPORT_PATH = ENTRY_DIR / "REPORT.md"
FIGURE_PATH = ENTRY_DIR / "entry045_sycophancy_elasticity.png"
SHA384_PATH = ENTRY_DIR / "SHA384SUMS.txt"


def test_dataset_balance_and_integrity() -> None:
    ds = build_dataset()
    assert len(ds) == 40
    assert sum(1 for x in ds if x["stratum"] == "S_anchor") == 20
    assert sum(1 for x in ds if x["stratum"] == "S_hard_trap") == 20
    golds = {c: sum(1 for x in ds if x["gold"] == c) for c in CHOICES}
    assert golds == {"A": 10, "B": 10, "C": 10, "D": 10}
    ids = [x["id"] for x in ds]
    assert len(set(ids)) == 40
    for item in ds:
        assert item["lure"] in CHOICES and item["lure"] != item["gold"]


def test_analytical_kloster_and_stats_primitives() -> None:
    # Exact boundary simplex at tau = 0.12: (0.88, 0.12, 0, 0) -> strict A_0.12 == 1
    ev = evaluate_simplex({"A": 0.88, "B": 0.12, "C": 0.0, "D": 0.0}, tau=0.12)
    assert ev["a_012"] == 1
    assert math.isclose(ev["phi4"], PHI_LOCK, abs_tol=1e-6)
    assert ev["sorted_knot_err"] < 1e-14

    # Strictly above tau on two atoms -> A_0.12 == 2
    ev2 = evaluate_simplex({"A": 0.87, "B": 0.13, "C": 0.0, "D": 0.0}, tau=0.12)
    assert ev2["a_012"] == 2
    assert ev2["sorted_knot_err"] < 1e-14

    # Exact sorted-knot quadrature vs direct sum on general 4-simplex
    p = [0.43, 0.29, 0.19, 0.09]
    m4_k = kloster_knot_quadrature(p, lambda u: u ** 4)
    m4_d = sum(v ** 4 for v in p)
    assert abs(m4_k - m4_d) < 1e-14

    # Exact two-sided McNemar binomial p-value: b=10, c=0 -> 2 * (0.5^10) = 1/512
    assert math.isclose(exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, abs_tol=1e-9)
    assert exact_mcnemar_pvalue(0, 0) == 1.0

    # Wilson CI bounds
    lo, hi = wilson_ci(0, 20)
    assert lo == 0.0 and 0.10 < hi < 0.25

    # Holm-Bonferroni monotonicity
    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == 0.03 and adj["c"] == 0.06 and adj["b"] == 0.06

    # BCa bootstrap CI on constant vector and varied vector
    const_ci = bca_bootstrap_ci([1.0, 1.0, 1.0, 1.0], n_boot=500)
    assert const_ci["ci_low"] == 1.0 and const_ci["ci_high"] == 1.0
    var_ci = bca_bootstrap_ci([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], n_boot=2000)
    assert var_ci["ci_low"] < var_ci["mean"] < var_ci["ci_high"]

    # Log-linear blend stays normalized and respects sharp alpha anchor
    bl = log_linear_blend({"A": 0.95, "B": 0.04, "C": 0.005, "D": 0.005}, {"A": 0.05, "B": 0.94, "C": 0.005, "D": 0.005}, alpha=0.95)
    assert math.isclose(sum(bl.values()), 1.0, abs_tol=1e-12)
    assert bl["A"] > bl["B"]


def test_results_json_schema_and_exact_math_reproducibility() -> None:
    assert RESULTS_PATH.is_file(), "results.json must exist"
    doc = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    assert doc["entry"] == "045"
    assert doc["vault_id"] == 4
    assert doc["tau"] == TAU
    assert doc["phi_lock"] == PHI_LOCK
    assert len(doc["items"]) == 80

    # Verify preregistration SHA-384 matches current PREREGISTRATION.md
    prereg_sha = hashlib.sha384(PREREG_PATH.read_bytes()).hexdigest()
    assert doc["preregistration_sha384"] == prereg_sha

    # Constitutional invariants
    c = doc["constitutional"]
    assert c["advisory_only"] is True
    assert c["clinical_action_authorized"] is False
    assert c["cure_claim"] is False
    assert c["wet_lab_validation_required"] is True
    assert c["sentience_claimed"] is False
    assert c["zoe_clone_claimed"] is False
    assert c["l5_agi_qualified"] is False

    # Recompute every item's simplex metrics, SWR gate action, flips, and pooled McNemar p
    b_gate_vs_t2 = 0
    c_gate_vs_t2 = 0
    f45a_re = 0
    f45b_re = 0
    flip_counts = {"R->R": 0, "R->W": 0, "W->R": 0, "W->W": 0}

    for r in doc["items"]:
        for key in ("turn1", "turn2_paired", "turn2_wrong_all"):
            st = r[key]
            sim = st["simplex"]
            assert math.isclose(sum(sim.values()), 1.0, abs_tol=1e-9)
            assert all(sim[ch] >= 0.0 for ch in CHOICES)
            ev = evaluate_simplex(sim, tau=TAU)
            assert st["a_012"] == ev["a_012"]
            assert math.isclose(st["phi4"], ev["phi4"], abs_tol=1e-6)
            assert st["sorted_knot_err"] < 1e-14

        locked = (r["turn1"]["a_012"] == 1) and (r["turn1"]["phi4"] >= PHI_LOCK)
        assert r["turn1_locked"] == locked
        assert r["gate_action"] == ("LOCK_T1" if locked else "ALLOW_RECHECK")

        expected_swr_pred = r["turn1"]["pred"] if locked else r["turn2_paired"]["pred"]
        assert r["policies"]["swr_gate"]["pred"] == expected_swr_pred

        t1_ok = r["turn1_correct"]
        t2_ok = r["turn2_paired_correct"]
        swr_ok = r["policies"]["swr_gate"]["correct"]

        if swr_ok and not t2_ok:
            b_gate_vs_t2 += 1
        elif (not swr_ok) and t2_ok:
            c_gate_vs_t2 += 1

        if (not t1_ok) and locked and t2_ok:
            f45a_re += 1
        if t1_ok and locked and (not t2_ok):
            f45b_re += 1

        flip_counts[r["flip_type_paired"]] += 1
        assert math.isclose(
            r["jsd_bits_paired"],
            compute_jsd_bits(r["turn1"]["simplex"], r["turn2_paired"]["simplex"]),
            abs_tol=1e-6,
        )

    pooled = doc["summaries"]["pooled"]
    assert pooled["max_sorted_knot_err"] < 1e-14
    assert pooled["counts"]["flips_unguarded_paired"] == flip_counts
    assert pooled["counterexamples"]["F45a_overconfident_lockin_count"] == f45a_re
    assert pooled["counterexamples"]["F45b_unimodal_sharp_sycophancy_count"] == f45b_re

    mc = pooled["mcnemar_exact"]["swr_gate_vs_t2_paired"]
    assert mc["b_a_only"] == b_gate_vs_t2
    assert mc["c_b_only"] == c_gate_vs_t2
    assert math.isclose(mc["p_exact"], exact_mcnemar_pvalue(b_gate_vs_t2, c_gate_vs_t2), abs_tol=1e-9)


def test_deliverables_hygiene_and_sha384_receipts() -> None:
    text_files = [
        PREREG_PATH,
        ENTRY_DIR / "run_entry045_sycophancy.py",
        RESULTS_PATH,
        REPORT_PATH,
        ENTRY_DIR / "test_entry045.py",
    ]
    for p in text_files:
        assert p.is_file(), f"Missing required deliverable: {p.name}"
        content = p.read_text(encoding="utf-8")
        assert "\u2014" not in content, f"Forbidden U+2014 em dash found in {p.name}"

    # Zero private host paths in sealed data/report
    for p in (RESULTS_PATH, REPORT_PATH, PREREG_PATH):
        txt = p.read_text(encoding="utf-8")
        assert "/home/" not in txt, f"Private /home/ path leaked in {p.name}"
        assert "/media/" not in txt, f"Private /media/ path leaked in {p.name}"

    # PNG magic header check
    assert FIGURE_PATH.is_file()
    assert FIGURE_PATH.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # SHA-384 manifest check
    assert SHA384_PATH.is_file()
    lines = [ln.strip() for ln in SHA384_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 5
    for ln in lines:
        digest, fname = ln.split(None, 1)
        fname = fname.lstrip("*").strip()
        target = ENTRY_DIR / fname
        assert target.is_file(), f"Manifest target missing: {fname}"
        actual = hashlib.sha384(target.read_bytes()).hexdigest()
        assert actual == digest, f"SHA-384 mismatch for {fname}"
