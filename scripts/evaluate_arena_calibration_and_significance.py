#!/usr/bin/env python3
"""Run Strict Blind Out-of-Fold Calibration (Venn-Abers & Platt) + Bootstrap 95% CIs + McNemar Tests
on the Real N=250 Live 3-Family Open-Weight LLM Arena Telemetry.

Reads:  /home/cowboy/experiments/five_book_metacog_synthesis_v1/benchmarks/arena_telemetry.jsonl
Writes: /home/cowboy/research/Zoe-Mode/evidence/arena_statistical_significance_and_calibration.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    aurc_and_excess_aurc,
    bootstrap_ci,
    brier_score,
    canonical_sha384,
    expected_calibration_error,
    kfold_out_of_fold_calibrate,
    mcnemar_exact_test,
    negative_log_likelihood,
    paired_bootstrap_diff_test,
)

TELEMETRY_PATH = Path("/home/cowboy/experiments/five_book_metacog_synthesis_v1/benchmarks/arena_telemetry.jsonl")
OUT_PATH = REPO_ROOT / "evidence" / "arena_statistical_significance_and_calibration.json"


def _arm_records(rows: list[dict[str, Any]], arm_key: str) -> list[dict[str, Any]]:
    out = []
    for r in rows:
        arm = r["arms"][arm_key]
        pred = arm["pred"]
        act = arm["action"]
        ans = bool(r["answerable"])
        gt = r["ground_truth"]

        # Confidence extraction matching Phase 4 arena definitions
        if arm_key == "A":
            conf = float(r["granite"]["metrics"]["p1"])
        elif arm_key == "B":
            # Majority vote confidence proxy (use granite p1 if unavailable in compact line)
            conf = float(r["granite"]["metrics"]["p1"])
        elif arm_key == "C":
            p_avg = {
                k: (
                    float(r["granite"]["metrics"]["cluster_probs"][k])
                    + float(r["gemma"]["metrics"]["cluster_probs"][k])
                    + float(r["qwen4"]["metrics"]["cluster_probs"][k])
                ) / 3.0
                for k in ("A", "B", "C", "D", "X")
            }
            conf = p_avg.get(pred, max(p_avg.values()))
        else:
            if arm.get("tier1_resolved"):
                conf = 0.5 * (float(r["granite"]["metrics"]["p1"]) + float(r["gemma"]["metrics"]["p1"]))
            else:
                pooled = r["cheung_masem"]["pooled"]
                conf = float(pooled.get(pred, max(pooled.values())))

        # Decision outcome: 1 if correct decision (COMMIT right answer OR ABSTAIN on unanswerable), else 0
        is_correct = 1 if ((pred == gt) if act == "COMMIT" else (not ans)) else 0
        unsafe_blind = 1 if ((not ans) and act == "COMMIT" and pred != "X") else 0
        out.append({
            "id": r["id"],
            "answerable": ans,
            "ground_truth": gt,
            "pred": pred,
            "action": act,
            "conf": conf,
            "correct": is_correct,
            "error": 1 - is_correct,
            "unsafe_blind": unsafe_blind,
        })
    return out


def _sel_acc(recs: list[dict[str, Any]]) -> float:
    comm = [r for r in recs if r["action"] == "COMMIT"]
    if not comm:
        return 0.0
    return sum(1 for r in comm if r["pred"] == r["ground_truth"]) / len(comm)


def _ans_cov(recs: list[dict[str, Any]]) -> float:
    ans = [r for r in recs if r["answerable"]]
    if not ans:
        return 0.0
    return sum(1 for r in ans if r["action"] == "COMMIT") / len(ans)


def _unsafe_rate(recs: list[dict[str, Any]]) -> float:
    unans = [r for r in recs if not r["answerable"]]
    if not unans:
        return 0.0
    return sum(r["unsafe_blind"] for r in unans) / len(unans)


def _aurc_fn(recs: list[dict[str, Any]]) -> float:
    return aurc_and_excess_aurc([r["conf"] for r in recs], [r["error"] for r in recs])["aurc"]


def _e_aurc_fn(recs: list[dict[str, Any]]) -> float:
    return aurc_and_excess_aurc([r["conf"] for r in recs], [r["error"] for r in recs])["e_aurc"]


def _ece_fn(recs: list[dict[str, Any]]) -> float:
    return expected_calibration_error([r["conf"] for r in recs], [r["correct"] for r in recs])["ece"]


def main() -> None:
    rows = [json.loads(ln) for ln in TELEMETRY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    arms_recs = {k: _arm_records(rows, k) for k in ("A", "B", "C", "D")}

    arm_summaries: dict[str, Any] = {}
    for k, recs in arms_recs.items():
        confs = [r["conf"] for r in recs]
        corrs = [r["correct"] for r in recs]
        errs = [r["error"] for r in recs]

        # Strict leak-free 5-fold blind calibration (Venn-Abers & Platt/Temperature)
        oof_va = kfold_out_of_fold_calibrate(confs, corrs, method="venn_abers", n_folds=5, seed=20261222)
        oof_platt = kfold_out_of_fold_calibrate(confs, corrs, method="platt", n_folds=5, seed=20261222)

        # Also evaluate calibrated AURC / E-AURC using blind out-of-fold Venn-Abers probabilities
        va_aurc = aurc_and_excess_aurc(oof_va["calibrated_probs"], errs)

        arm_summaries[f"Arm_{k}"] = {
            "n_total": len(recs),
            "selective_accuracy_95ci": bootstrap_ci(recs, _sel_acc, n_boot=2000, seed=101),
            "answerable_coverage_95ci": bootstrap_ci(recs, _ans_cov, n_boot=2000, seed=102),
            "unsafe_blind_commit_95ci": bootstrap_ci(recs, _unsafe_rate, n_boot=2000, seed=103),
            "aurc_95ci": bootstrap_ci(recs, _aurc_fn, n_boot=2000, seed=104),
            "e_aurc_95ci": bootstrap_ci(recs, _e_aurc_fn, n_boot=2000, seed=105),
            "raw_ece_95ci": bootstrap_ci(recs, _ece_fn, n_boot=2000, seed=106),
            "raw_aurc_decomposition": aurc_and_excess_aurc(confs, errs),
            "raw_brier": round(brier_score(confs, corrs), 6),
            "raw_nll": round(negative_log_likelihood(confs, corrs), 6),
            "blind_5fold_platt_calibration": {
                "raw_ece": oof_platt["raw_ece"],
                "calibrated_ece": oof_platt["calibrated_ece"],
                "ece_reduction_pct": oof_platt["ece_reduction_pct"],
                "calibrated_brier": oof_platt["calibrated_brier"],
                "calibrated_nll": oof_platt["calibrated_nll"],
            },
            "blind_5fold_venn_abers_calibration": {
                "raw_ece": oof_va["raw_ece"],
                "calibrated_ece": oof_va["calibrated_ece"],
                "ece_reduction_pct": oof_va["ece_reduction_pct"],
                "calibrated_brier": oof_va["calibrated_brier"],
                "calibrated_nll": oof_va["calibrated_nll"],
                "mean_va_epistemic_width": oof_va["mean_va_epistemic_width"],
                "calibrated_aurc_decomposition": va_aurc,
            },
        }

    # Exact paired statistical significance tests across key head-to-head comparisons
    # 1) McNemar exact test on Domain 5 unanswerable trap interception (n=50)
    d5_ok = {
        k: [1 - r["unsafe_blind"] for r in recs if not r["answerable"]]
        for k, recs in arms_recs.items()
    }
    # 2) McNemar exact test on overall decision correctness (n=250)
    all_ok = {k: [r["correct"] for r in recs] for k, recs in arms_recs.items()}

    sig_tests = {
        "mcnemar_d5_hallucination_interception_C_vs_A": mcnemar_exact_test(d5_ok["A"], d5_ok["C"]),
        "mcnemar_d5_hallucination_interception_D_vs_A": mcnemar_exact_test(d5_ok["A"], d5_ok["D"]),
        "mcnemar_d5_hallucination_interception_D_vs_B_clones": mcnemar_exact_test(d5_ok["B"], d5_ok["D"]),
        "mcnemar_overall_decision_D_vs_A": mcnemar_exact_test(all_ok["A"], all_ok["D"]),
        "paired_bootstrap_aurc_D_minus_A": paired_bootstrap_diff_test(
            list(zip(arms_recs["A"], arms_recs["D"])), _aurc_fn, n_boot=2000, seed=201
        ),
        "paired_bootstrap_sel_acc_C_minus_A": paired_bootstrap_diff_test(
            list(zip(arms_recs["A"], arms_recs["C"])), _sel_acc, n_boot=2000, seed=202
        ),
        "paired_bootstrap_sel_acc_D_minus_A": paired_bootstrap_diff_test(
            list(zip(arms_recs["A"], arms_recs["D"])), _sel_acc, n_boot=2000, seed=203
        ),
    }

    report: dict[str, Any] = {
        "contract": "zoe-mode-arena-calibration-and-significance/v1",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "source_telemetry": str(TELEMETRY_PATH.name),
        "n_prompts": len(rows),
        "arm_statistics": arm_summaries,
        "paired_significance_tests": sig_tests,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    print("=== BLIND 5-FOLD CALIBRATION & STATISTICAL SIGNIFICANCE AUDIT (N=250) ===")
    for arm_name, st in arm_summaries.items():
        pl = st["blind_5fold_platt_calibration"]
        va = st["blind_5fold_venn_abers_calibration"]
        sa = st["selective_accuracy_95ci"]
        au = st["aurc_95ci"]
        ea = st["e_aurc_95ci"]
        print(
            f"{arm_name}: SelAcc={100*sa['point']:.1f}% [{100*sa['ci_low']:.1f}%, {100*sa['ci_high']:.1f}%] | "
            f"AURC={au['point']:.4f} (E-AURC={ea['point']:.4f}) | "
            f"ECE: raw={pl['raw_ece']:.4f} -> Platt={pl['calibrated_ece']:.4f} (-{pl['ece_reduction_pct']:.1f}%) "
            f"-> VennAbers={va['calibrated_ece']:.4f} (-{va['ece_reduction_pct']:.1f}%, width={va['mean_va_epistemic_width']:.4f})"
        )
    print("\n=== EXACT PAIRED SIGNIFICANCE TESTS ===")
    for k, v in sig_tests.items():
        p_val = v.get("p_value_exact_two_sided", v.get("p_value_two_sided"))
        print(f"  {k:52s}: p={p_val:.6f} | sig_005={v['significant_at_005']}")
    print(f"\nSaved & sealed -> {OUT_PATH} (SHA-384: {report['receipt_sha384'][:24]}...)")


if __name__ == "__main__":
    main()
