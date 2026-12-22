#!/usr/bin/env python3
"""Run Strict Blind Out-of-Fold Calibration (Venn-Abers & Platt) + Bootstrap 95% CIs + McNemar Tests
on the Real N=250 Live 3-Family Open-Weight LLM Arena Telemetry.

Reads:  /home/cowboy/experiments/five_book_metacog_synthesis_v1/benchmarks/arena_telemetry.jsonl
Writes: evidence/arena_statistical_significance_and_calibration.json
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
    bca_bootstrap_ci,
    bootstrap_ci,
    brier_murphy_decomposition,
    brier_score,
    canonical_sha384,
    clopper_pearson_binomial_ci,
    expected_calibration_error,
    geifman_el_yaniv_sgr_bound,
    kfold_out_of_fold_calibrate,
    kfold_venn_abers_pessimistic_gate,
    mcnemar_exact_test,
    multiple_testing_correction,
    negative_log_likelihood,
    order_statistic_quantile_ci,
    paired_bootstrap_diff_test,
    paired_permutation_test,
    wilcoxon_signed_rank_test,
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
        lat_g = float(r["granite"]["latency_ms"])
        lat_m = float(r["gemma"]["latency_ms"])
        lat_q = float(r["qwen4"]["latency_ms"])
        if arm_key == "A":
            lat_ms = lat_g
        elif arm_key == "B":
            lat_ms = 3.0 * lat_g
        elif arm_key == "C":
            lat_ms = lat_g + lat_m + lat_q
        else:
            lat_ms = (lat_g + lat_m) if arm.get("tier1_resolved") else (lat_g + lat_m + lat_q)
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
            "latency_ms": lat_ms,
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

        # v1.3.0 exact Clopper-Pearson on Domain 5 unsafe blind commits (eliminates [0,0] artifact)
        unans_recs = [r for r in recs if not r["answerable"]]
        k_unsafe = sum(r["unsafe_blind"] for r in unans_recs)
        cp_unsafe = clopper_pearson_binomial_ci(k_unsafe, len(unans_recs), alpha=0.05)

        # v1.3.0 Gneiting & Raftery / Murphy Brier decomposition BEFORE vs AFTER blind 5-fold Venn-Abers
        murphy_raw = brier_murphy_decomposition(confs, corrs, n_bins=10)
        murphy_va = brier_murphy_decomposition(oof_va["calibrated_probs"], corrs, n_bins=10)

        # v1.3.0 Geifman & El-Yaniv (2017) SGR guaranteed selective risk-coverage operating points
        sgr_grid = {
            f"r_{int(100*r_star):02d}": geifman_el_yaniv_sgr_bound(confs, errs, target_risk=r_star, delta=0.05)
            for r_star in (0.05, 0.10, 0.15, 0.20)
        }

        # v1.3.0 Vovk & Petej blind 5-fold pessimistic lower-bound Venn-Abers gate (p0 >= 0.72, w <= 0.15)
        va_p0_gate = kfold_venn_abers_pessimistic_gate(
            confs, corrs, p0_commit_floor=0.72, max_epistemic_width=0.15, n_folds=5, seed=20261222
        )

        # v1.3.1 Kvam & Vidakovic (Ch. 5) exact distribution-free order-statistic 95% CIs on latency
        lats = [r["latency_ms"] for r in recs]
        lat_p50_ci = order_statistic_quantile_ci(lats, q=0.50, alpha=0.05)
        lat_p90_ci = order_statistic_quantile_ci(lats, q=0.90, alpha=0.05)

        # Cache per-prompt raw & VA Brier losses for nonparametric paired tests
        raw_brier_vec = [(p - y) ** 2 for p, y in zip(confs, corrs)]
        va_brier_vec = [(p - y) ** 2 for p, y in zip(oof_va["calibrated_probs"], corrs)]
        for rec, rb, vb in zip(recs, raw_brier_vec, va_brier_vec):
            rec["raw_brier_loss"] = rb
            rec["va_brier_loss"] = vb

        arm_summaries[f"Arm_{k}"] = {
            "n_total": len(recs),
            "selective_accuracy_95ci": bootstrap_ci(recs, _sel_acc, n_boot=2000, seed=101),
            "selective_accuracy_bca_95ci": bca_bootstrap_ci(recs, _sel_acc, n_boot=1000, seed=101),
            "answerable_coverage_95ci": bootstrap_ci(recs, _ans_cov, n_boot=2000, seed=102),
            "unsafe_blind_commit_95ci": bootstrap_ci(recs, _unsafe_rate, n_boot=2000, seed=103),
            "unsafe_blind_commit_clopper_pearson_95": cp_unsafe,
            "aurc_95ci": bootstrap_ci(recs, _aurc_fn, n_boot=2000, seed=104),
            "e_aurc_95ci": bootstrap_ci(recs, _e_aurc_fn, n_boot=2000, seed=105),
            "raw_ece_95ci": bootstrap_ci(recs, _ece_fn, n_boot=2000, seed=106),
            "latency_ms_order_stat_95ci": {"median_p50": lat_p50_ci, "p90": lat_p90_ci},
            "raw_aurc_decomposition": aurc_and_excess_aurc(confs, errs),
            "raw_brier": round(brier_score(confs, corrs), 6),
            "raw_nll": round(negative_log_likelihood(confs, corrs), 6),
            "brier_murphy_raw": murphy_raw,
            "brier_murphy_venn_abers_oof": murphy_va,
            "geifman_el_yaniv_sgr_95pct_confidence": sgr_grid,
            "venn_abers_pessimistic_p0_gate_oof": va_p0_gate,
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
        # v1.3.1 Chihara & Hesterberg (Ch. 3.3.1) add-one paired permutation tests on continuous per-prompt loss/latency
        "perm_brier_loss_VA_vs_raw_ArmD": paired_permutation_test(
            [r["raw_brier_loss"] for r in arms_recs["D"]],
            [r["va_brier_loss"] for r in arms_recs["D"]],
            n_perm=10000,
            seed=301,
        ),
        "perm_brier_loss_ArmC_VA_vs_ArmA_VA": paired_permutation_test(
            [r["va_brier_loss"] for r in arms_recs["A"]],
            [r["va_brier_loss"] for r in arms_recs["C"]],
            n_perm=10000,
            seed=302,
        ),
        "perm_brier_loss_ArmD_VA_vs_ArmA_VA": paired_permutation_test(
            [r["va_brier_loss"] for r in arms_recs["A"]],
            [r["va_brier_loss"] for r in arms_recs["D"]],
            n_perm=10000,
            seed=303,
        ),
        "perm_latency_ms_ArmD_vs_ArmC": paired_permutation_test(
            [r["latency_ms"] for r in arms_recs["C"]],
            [r["latency_ms"] for r in arms_recs["D"]],
            n_perm=10000,
            seed=304,
        ),
        # v1.3.1 Kvam & Vidakovic (Ch. 7) Wilcoxon signed-rank tests with tie adjustment + rank-biserial r
        "wilcoxon_brier_loss_VA_vs_raw_ArmD": wilcoxon_signed_rank_test(
            [r["raw_brier_loss"] for r in arms_recs["D"]],
            [r["va_brier_loss"] for r in arms_recs["D"]],
        ),
        "wilcoxon_brier_loss_ArmC_VA_vs_ArmA_VA": wilcoxon_signed_rank_test(
            [r["va_brier_loss"] for r in arms_recs["A"]],
            [r["va_brier_loss"] for r in arms_recs["C"]],
        ),
        "wilcoxon_latency_ms_ArmD_vs_ArmC": wilcoxon_signed_rank_test(
            [r["latency_ms"] for r in arms_recs["C"]],
            [r["latency_ms"] for r in arms_recs["D"]],
        ),
    }

    # v1.3.1 Multiple-Testing Correction (Benjamini-Hochberg FDR + Holm-Bonferroni FWER across all m=14 tests)
    p_map = {
        k: float(v.get("p_value_exact_two_sided", v.get("p_value_two_sided")))
        for k, v in sig_tests.items()
    }
    mtc = multiple_testing_correction(p_map, alpha=0.05)

    report: dict[str, Any] = {
        "contract": "zoe-mode-arena-calibration-and-significance/v1.3.1",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "source_telemetry": str(TELEMETRY_PATH.name),
        "n_prompts": len(rows),
        "arm_statistics": arm_summaries,
        "paired_significance_tests": sig_tests,
        "multiple_testing_correction": mtc,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8")

    print("=== v1.3.0 PEER-REVIEW AUDIT: CLOPPER-PEARSON, MURPHY BRIER, SGR, & P0 GATE ===")
    for arm_name, st in arm_summaries.items():
        cp = st["unsafe_blind_commit_clopper_pearson_95"]
        mr = st["brier_murphy_raw"]
        mv = st["brier_murphy_venn_abers_oof"]
        sgr10 = st["geifman_el_yaniv_sgr_95pct_confidence"]["r_10"]
        sgr15 = st["geifman_el_yaniv_sgr_95pct_confidence"]["r_15"]
        p0g = st["venn_abers_pessimistic_p0_gate_oof"]
        print(
            f"{arm_name}: Unsafe={cp['k_events']}/50 (CP 95% <= {100*cp['ci_high_two_sided']:.1f}%, 1-sided <= {100*cp['upper_bound_one_sided']:.1f}%) | "
            f"Murphy Rel: {mr['reliability']:.4f}->{mv['reliability']:.4f}, Res: {mr['resolution']:.4f}->{mv['resolution']:.4f} (BSS {mr['brier_skill_score']:.3f}->{mv['brier_skill_score']:.3f}) | "
            f"SGR@10%cov={100*sgr10['max_guaranteed_coverage']:.1f}%, SGR@15%cov={100*sgr15['max_guaranteed_coverage']:.1f}% | "
            f"VA-p0Gate: acc={100*p0g['committed_selective_accuracy']:.1f}% @ cov={100*p0g['coverage']:.1f}%"
        )
    print(f"\n=== MULTIPLE-TESTING CORRECTION (m={mtc['m_tests']}, BH FDR={mtc['bh_fdr_rejections']}/{mtc['m_tests']}, Holm FWER={mtc['holm_fwer_rejections']}/{mtc['m_tests']}) ===")
    for r in mtc["results"]:
        print(f"  {r['test']:52s}: raw_p={r['raw_p']:.6f} | BH_q={r['bh_fdr_q']:.6f} ({r['survives_bh_fdr']}) | Holm_p={r['holm_fwer_p']:.6f} ({r['survives_holm_fwer']})")
    print(f"\nSaved & sealed -> {OUT_PATH} (SHA-384: {report['receipt_sha384'][:24]}...)")


if __name__ == "__main__":
    main()
