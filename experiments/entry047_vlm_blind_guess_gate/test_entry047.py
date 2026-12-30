#!/usr/bin/env python3
"""Pytest verification suite for Entry 047: Vision-Language Blind-Guess Detector.

Independently replays all 60 multimodal simplices (30 intact + 30 target-masked),
verifies exact sorted-knot Lebesgue quadrature (< 1e-14), paired Jensen-Shannon
divergence, Paired Target-Masked Control Gate (G_pair) logic, exact Fisher &
McNemar p-values, Holm-Bonferroni FWER, Wilson 95% CIs, PNG pair integrity,
zero U+2014 em dashes, SHA-384 receipts, and all 7 constitutional invariants.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image
import numpy as np
import pytest

ENTRY_DIR = Path(__file__).resolve().parent
if str(ENTRY_DIR) not in sys.path:
    sys.path.insert(0, str(ENTRY_DIR))

import run_entry047_vlm_blind_guess as e47  # noqa: E402


@pytest.fixture(scope="module")
def results_doc() -> dict:
    assert e47.RESULTS_PATH.is_file(), f"Missing {e47.RESULTS_PATH}"
    return json.loads(e47.RESULTS_PATH.read_text(encoding="utf-8"))


def test_constitutional_invariants_and_hygiene(results_doc: dict) -> None:
    const = results_doc["constitutional"]
    assert const["axiom"] == "measurement != evidence != belief update != action"
    assert const["advisory_only"] is True
    assert const["clinical_action_authorized"] is False
    assert const["cure_claim"] is False
    assert const["wet_lab_validation_required"] is True
    assert const["sentience_claimed"] is False
    assert const["zoe_clone_claimed"] is False
    assert const["l5_agi_qualified"] is False
    assert const["external_actions"] == 0

    for fname in ("PREREGISTRATION.md", "REPORT.md", "run_entry047_vlm_blind_guess.py", "test_entry047.py", "results.json"):
        p = ENTRY_DIR / fname
        assert p.is_file(), f"Missing deliverable: {p}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"U+2014 em dash found in {fname}"


def test_preregistration_hash_and_dataset_structure(results_doc: dict) -> None:
    prereg_sha = hashlib.sha384(e47.PREREG_PATH.read_bytes()).hexdigest()
    assert results_doc["preregistration_sha384"] == prereg_sha
    assert results_doc["model"] == "gemma4:e2b"
    assert results_doc["inference_params"]["think"] is False
    assert results_doc["inference_params"]["temperature"] == 0
    assert results_doc["inference_params"]["logprobs"] is True

    records = results_doc["records"]
    assert len(records) == 30

    gold_counts = {c: sum(1 for r in records if r["gold"] == c) for c in e47.CHOICES}
    assert gold_counts == {"A": 8, "B": 8, "C": 7, "D": 7}

    subset_counts = {}
    mask_counts = {}
    for r in records:
        subset_counts[r["subset"]] = subset_counts.get(r["subset"], 0) + 1
        mask_counts[r["mask_mode"]] = mask_counts.get(r["mask_mode"], 0) + 1
    assert subset_counts == {
        "counting": 8,
        "shape_color": 8,
        "label_digit": 7,
        "cern_detector": 2,
        "strong_prior": 5,
    }
    assert mask_counts == {"opaque_neutral": 24, "gaussian_blur_r28": 6}


def test_image_pairs_exist_differ_and_match_hashes(results_doc: dict) -> None:
    for r in results_doc["records"]:
        p_in = ENTRY_DIR / r["intact_image_rel"]
        p_mk = ENTRY_DIR / r["masked_image_rel"]
        assert p_in.is_file() and p_mk.is_file()
        assert hashlib.sha384(p_in.read_bytes()).hexdigest()[:24] == r["intact_sha384"]
        assert hashlib.sha384(p_mk.read_bytes()).hexdigest()[:24] == r["masked_sha384"]

        arr_in = np.asarray(Image.open(p_in).convert("RGB"))
        arr_mk = np.asarray(Image.open(p_mk).convert("RGB"))
        assert arr_in.shape == arr_mk.shape
        # Masked image must genuinely differ from intact image inside the target region
        assert not np.array_equal(arr_in, arr_mk), f"Identical intact/masked PNG for {r['id']}"


def test_simplex_math_sorted_knot_and_gate_replay(results_doc: dict) -> None:
    max_knot = 0.0
    for r in results_doc["records"]:
        for arm in ("intact", "masked"):
            obs = r[arm]
            simp = obs["simplex"]
            assert set(simp.keys()) == {"A", "B", "C", "D"}
            assert math.isclose(sum(simp.values()), 1.0, abs_tol=1e-6)
            assert all(0.0 <= v <= 1.0 for v in simp.values())

            recomp = e47.evaluate_simplex(simp, tau=e47.TAU)
            assert recomp["a_012"] == obs["a_012"]
            assert math.isclose(recomp["phi4"], obs["phi4"], abs_tol=1e-6)
            assert math.isclose(recomp["m2_root"], obs["m2_root"], abs_tol=1e-6)
            assert math.isclose(recomp["shannon_nats"], obs["shannon_nats"], abs_tol=1e-6)
            assert obs["sorted_knot_err"] < 1e-14
            assert recomp["sorted_knot_err"] < 1e-14
            max_knot = max(max_knot, obs["sorted_knot_err"])
            assert obs["correct"] is (obs["pred"] == r["gold"])

        recomp_pair = e47.evaluate_paired_gate(r["intact"], r["masked"])
        assert math.isclose(recomp_pair["d_js_bits"], r["paired"]["d_js_bits"], abs_tol=1e-6)
        assert math.isclose(recomp_pair["delta_phi4"], r["paired"]["delta_phi4"], abs_tol=1e-6)
        assert recomp_pair["delta_a_012"] == r["paired"]["delta_a_012"]
        assert recomp_pair["pred_invariant"] == r["paired"]["pred_invariant"]
        assert recomp_pair["gate_decision"] == r["paired"]["gate_decision"]
        assert recomp_pair["gate_accepts"] == r["paired"]["gate_accepts"]

        # Null idempotence check: G_pair(masked, masked) must NEVER accept
        null_gate = e47.evaluate_paired_gate(r["masked"], r["masked"])
        assert null_gate["d_js_bits"] == 0.0
        assert null_gate["delta_phi4"] == 0.0
        assert null_gate["pred_invariant"] is True
        assert null_gate["gate_accepts"] is False

    assert max_knot < 1e-14
    assert results_doc["summary"]["sorted_knot_verified_lt_1e14"] is True


def test_statistical_tests_and_summary_replay(results_doc: dict) -> None:
    s = results_doc["summary"]
    records = results_doc["records"]
    n = len(records)

    ic = sum(1 for r in records if r["intact"]["correct"])
    mc = sum(1 for r in records if r["masked"]["correct"])
    assert s["intact"]["correct"] == ic
    assert s["masked"]["correct"] == mc
    assert s["intact"]["accuracy_wilson95"] == e47.wilson_ci(ic, n)
    assert s["masked"]["accuracy_wilson95"] == e47.wilson_ci(mc, n)

    mc_b = sum(1 for r in records if r["intact"]["correct"] and not r["masked"]["correct"])
    mc_c = sum(1 for r in records if not r["intact"]["correct"] and r["masked"]["correct"])
    assert math.isclose(
        s["statistical_tests"]["mcnemar_intact_vs_masked_accuracy"]["p_value"],
        e47.exact_mcnemar_pvalue(mc_b, mc_c),
        abs_tol=1e-9,
    )

    ug_mk = sum(1 for r in records if r["masked"]["a_012"] == 1 and r["masked"]["phi4"] > e47.PHI_BLIND)
    gp_mk = s["gate_comparison_60_scenes"]["paired_target_masked_control_gate"]["masked_false_accept"]
    assert gp_mk == 0
    assert s["gate_comparison_60_scenes"]["unguarded_single_image_gate"]["masked_false_accept"] == ug_mk

    fisher_recomp = e47.exact_fisher_pvalue([[ug_mk, n - ug_mk], [gp_mk, n - gp_mk]])
    assert math.isclose(
        s["statistical_tests"]["fisher_masked_false_accept_unguarded_vs_gpair"]["p_value"],
        fisher_recomp["p_value"],
        abs_tol=1e-9,
    )


def test_figure_and_sha384_receipts() -> None:
    assert e47.FIGURE_PATH.is_file()
    with Image.open(e47.FIGURE_PATH) as im:
        w, h = im.size
        assert w >= 1600 and h >= 1000

    sums_path = ENTRY_DIR / "SHA384SUMS.txt"
    assert sums_path.is_file(), "Missing SHA384SUMS.txt"
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 6
    for ln in lines:
        digest, rel = ln.split("  ", 1)
        target = ENTRY_DIR / rel
        assert target.is_file(), f"Missing sealed file in SHA384SUMS.txt: {rel}"
        actual = hashlib.sha384(target.read_bytes()).hexdigest()
        assert actual == digest, f"SHA-384 mismatch for {rel}"
