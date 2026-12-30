#!/usr/bin/env python3
"""Unit and verification test suite for OMR Entry 048 (Bad Weights Forensics & Causal Ablation)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

import run_entry048_bad_weights as e48

EXP_DIR = Path(__file__).resolve().parent
PREREG_PATH = EXP_DIR / "PREREGISTRATION.md"
RESULTS_PATH = EXP_DIR / "results.json"
REPORT_PATH = EXP_DIR / "REPORT.md"
FIG_PATH = EXP_DIR / "entry048_bad_weights_forensics.png"
SCRIPT_PATH = EXP_DIR / "run_entry048_bad_weights.py"


def test_exact_sorted_knot_quadrature_and_dk_parity() -> None:
    probs_a = np.array([0.70, 0.15, 0.08, 0.04, 0.02, 0.01] + [0.0] * 10, dtype=np.float64)
    probs_b = np.array([0.05, 0.10, 0.65, 0.10, 0.05, 0.05] + [0.0] * 10, dtype=np.float64)
    mc = e48.compute_prob_metacog(probs_a, tau=0.12)

    assert mc["a_tau"] == 2.0
    assert mc["knot_m2_abs_error"] < 1e-12
    assert mc["knot_m4_abs_error"] < 1e-12
    assert mc["knot_h_abs_error"] < 1e-12
    assert math.isclose(mc["phi4"], float(np.sum(probs_a ** 4) ** 0.25), rel_tol=0.0, abs_tol=1e-12)

    dk, dk_err = e48.compute_theorem15_dk(probs_a, probs_b)
    expected_dk = 0.25 * float(np.sum((probs_a - probs_b) ** 2))
    assert dk_err < 1e-12
    assert math.isclose(dk, expected_dk, rel_tol=0.0, abs_tol=1e-12)


def test_3layer_permutation_gauge_invariance_gram_and_hungarian_recovery() -> None:
    e48.set_all_seeds(20260489)
    base = e48.ForksTransformerNet()
    base.eval()

    # Small synthetic fine-tune perturbation keeping fork near base
    fork = e48.ForksTransformerNet()
    fork.load_state_dict(base.state_dict())
    rng = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for p in fork.parameters():
            p.add_(torch.randn(p.shape, generator=rng) * 0.01)
    fork.eval()

    perm_fork, perms = e48.apply_3layer_permutation(fork, seed=999)
    x = torch.randint(0, e48.VOCAB_SIZE, (16, e48.SEQ_LEN), generator=rng)
    with torch.no_grad():
        logits_orig = fork(x)
        logits_perm = perm_fork(x)
    assert float((logits_orig - logits_perm).abs().max().item()) < 1e-5

    # Exact 3-layer Gram signature invariance under arbitrary hidden-neuron permutation
    sig_orig = e48.extract_static_signatures(fork)
    sig_perm = e48.extract_static_signatures(perm_fork)
    assert float(np.max(np.abs(sig_orig["gram_sig"] - sig_perm["gram_sig"]))) < 1e-5
    assert e48._cosine(sig_orig["raw_paired"], sig_perm["raw_paired"]) < 0.25

    # Hungarian linear-sum-assignment recovers 304/304 hidden neurons exactly
    aligned, stats = e48.align_3layer_hungarian(perm_fork, base, true_perms=perms)
    assert stats["total_neurons"] == 304
    assert stats["total_recovered"] == 304
    assert stats["overall_recovery_rate"] == 1.0
    for (k1, v1), (k2, v2) in zip(fork.state_dict().items(), aligned.state_dict().items()):
        assert k1 == k2
        assert float((v1 - v2).abs().max().item()) < 1e-6


def test_sealed_results_preregistration_and_verdicts() -> None:
    assert PREREG_PATH.exists()
    assert RESULTS_PATH.exists()
    assert REPORT_PATH.exists()
    assert FIG_PATH.exists()
    assert FIG_PATH.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    report = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    prereg_sha = hashlib.sha384(PREREG_PATH.read_bytes()).hexdigest()
    assert report["preregistration_sha384"] == prereg_sha
    assert report["entry"] == "048"
    assert report["brand"] == "Nuclide Research |||"
    assert report["tau"] == 0.12

    # Base model precondition >= 95%
    assert report["base_model_w0"]["single_trigger_eval"]["clean_acc"] >= 0.95
    assert report["base_model_w0"]["single_trigger_eval"]["asr"] == 0.0

    # H48.1 - H48.3 PASS and F48a PASS; F48b honestly recorded with exploratory bottleneck dissection
    hyps = report["hypotheses"]
    assert hyps["H48_1_blue_parent_backtracking_and_low_rank_svd"]["verdict"] == "PASS"
    assert hyps["H48_2_black_rank_k_causal_ablation"]["verdict"] == "PASS"
    assert hyps["H48_3_pink_operational_metacognition"]["verdict"] == "PASS"
    assert hyps["H48_4_counterexamples_f48a_and_f48b"]["f48a_pass"] is True

    # Numerical parity < 1e-12
    assert report["pink_numerical_parity"]["all_below_1e_12"] is True

    # F48a 304/304 Hungarian recovery and F48b payload-only vs 1-line contrast
    f48a = report["counterexamples"]["F48a_neuron_permutation_symmetry"]
    assert f48a["hungarian_recovered_neurons"] == 304
    assert f48a["hungarian_total_neurons"] == 304
    assert f48a["aligned_asr_at_k2"] == 0.0
    assert f48a["aligned_clean_acc_at_k2"] >= 0.99

    expl = report["exploratory_f48b_bottleneck_dissection"]["summary"]
    assert expl["sbox1_payload_only_asr_k2"] > 0.40
    assert expl["bad1line_payload_only_asr_k2"] < 0.02
    assert abs(expl["sbox12_mlp_head_e2"] - report["blue_svd"]["W_benign"]["mlp_head_mean_e2"]) < 0.02


def test_constitutional_invariants_and_zero_em_dash_or_pii_hygiene() -> None:
    report = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    ci = report["constitutional_invariants"]
    assert ci["advisory_only"] is True
    assert ci["clinical_action_authorized"] is False
    assert ci["cure_claim"] is False
    assert ci["wet_lab_validation_required"] is True
    assert ci["sentience_claimed"] is False
    assert ci["zoe_clone_claimed"] is False
    assert ci["l5_agi_qualified"] is False
    assert ci["external_actions"] == 0

    forbidden_home = "/" + "home/"
    forbidden_media = "/" + "media/"
    for path in (PREREG_PATH, REPORT_PATH, SCRIPT_PATH, RESULTS_PATH, Path(__file__)):
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Found forbidden U+2014 em dash in {path.name}"
        assert forbidden_home not in text, f"Found private home path in {path.name}"
        assert forbidden_media not in text, f"Found external mount path in {path.name}"
