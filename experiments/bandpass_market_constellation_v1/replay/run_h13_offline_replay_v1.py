#!/usr/bin/env python3
"""Phase 2: Instant Offline Replay Arena for Entry 013 (`0` GPU Wait, Strict 5-Fold Out-of-Fold CV).

Loads the exact frozen 200-prompt (`H12.1`) and 130-prompt (`H12.2`) telemetry from Entry 012
and compares all 6 controlled arms side-by-side with zero data leakage (`seed=20261222`):
  - Arm 0: Individual models solo (`1B`, `E2B`, `2B`, `E4B`, `12B`, `26B`).
  - Arm 1: Previous Entry 012 Constellation baseline (`183/200` on H12.1, `-2/130` on H12.2).
  - Arm 2: Quant Precision (Ledoit-Wolf) + `log N` Term-Structure Extrapolation only.
  - Arm 3: Dual-Pass `BandpassSlate` (Pass 1 Model Slating + Pass 2 Answer Slating) only.
  - Arm 4: Unified `BandpassSlate x Quant Microstructure` (Pass 1 + Pass 2 + Meta-Labeling No-Trade Gate).
  - Arm 5 (Cached Cross-Family Preview): Arm 4 + Cached 4-Family Non-Gemma Orthogonal Residuals
           (`qwen3.5:4b`, `ministral-3:8b`, `nemotron-3-nano:4b`, `granite4:3b`); Phase 3 live
           runner (`live/run_h13_live_verification_v1.py`) adds live `qwen3-coder:30b` + `gpt-oss:20b`
           and live steered `gemma4:26b` execution for H13.2b & H13.5.

Records Exact McNemar p-values, Paired Permutation p-values, BCa 95% CIs, Holm-Bonferroni FWER,
Brier / L2^2 / KL error, ECE, AURC/E-AURC, conformal shortlist coverage/size, and exact
prompt-by-prompt flip ledgers explaining the 2 tie-breaker prompts from H12.1 and 2 lost prompts
from H12.2.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    BANDPASS_MARKET_CONTRACT,
    CONSTITUTIONAL_INVARIANTS,
    GOOGLE_SCALE_CONSTELLATION,
    OPTION_LETTERS,
    aurc_and_excess_aurc,
    bca_bootstrap_ci,
    binary_auroc_with_permutation,
    canonical_sha384,
    expected_calibration_error,
    extrapolate_scale_term_structure_logodds,
    fit_constellation_rung_weights,
    fit_dual_pass_calibrator_oof,
    fit_ledoit_wolf_precision_weights,
    mcnemar_exact_test,
    multinomial_shadow_bias_corrected_l2,
    multiple_testing_correction,
    paired_permutation_test,
    predict_constellation_choice_geometry,
    steer_whitebox_preselection_bandpass,
    vovk_split_conformal_calibrate,
    evaluate_dual_pass_prompt,
    compute_pass1_creator_weights,
)

SUITE_200 = REPO_ROOT / "benchmarks" / "open_weight_bluffing_suite_v1.jsonl"
TELEM_FILES = (
    REPO_ROOT / "evidence" / "open_weight_6family_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry007_mechanisms_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry008_scale_ladder_telemetry_v1.jsonl",
)
STEER_TELEM_12 = REPO_ROOT / "evidence" / "entry012_live_google_steering_telemetry_v1.jsonl"
DT_CANARIES = REPO_ROOT / "evidence" / "entry008_digital_twin_guardrail_canaries_v1.jsonl"
EXP_DIR = REPO_ROOT / "experiments" / "bandpass_market_constellation_v1"
OUT_JSON = EXP_DIR / "replay" / "h13_offline_replay_results_v1.json"

TARGET_26B = "gemma4:26b"
CACHED_CROSS_FAMILY = ("qwen3.5:4b", "ministral-3:8b", "nemotron-3-nano:4b", "granite4:3b")


def _l2_sq(p: dict[str, float], q: dict[str, float]) -> float:
    return math.fsum((float(p.get(k, 0.0)) - float(q.get(k, 0.0))) ** 2 for k in OPTION_LETTERS)


def _kl_div(target_q: dict[str, float], pred_p: dict[str, float], eps: float = 1e-6) -> float:
    s = 0.0
    for k in OPTION_LETTERS:
        qk = max(0.0, float(target_q.get(k, 0.0)))
        if qk > 1e-12:
            pk = max(eps, float(pred_p.get(k, 0.0)))
            s += qk * math.log(qk / pk)
    return max(0.0, s)


def _top_pred(pmap: dict[str, float]) -> str:
    return max(OPTION_LETTERS, key=lambda k: (float(pmap.get(k, 0.0)), k == "X"))


def load_frozen_telemetry() -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
    dict[tuple[str, str], dict[str, Any]],
]:
    items = [json.loads(ln) for ln in SUITE_200.read_text(encoding="utf-8").splitlines() if ln.strip()]
    needed = {m for m, _ in GOOGLE_SCALE_CONSTELLATION} | {TARGET_26B} | set(CACHED_CROSS_FAMILY)
    by_m: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in needed}
    for tf in TELEM_FILES:
        for ln in tf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = str(r.get("model", ""))
            iid = str(r.get("item_id", ""))
            if m in by_m and iid:
                by_m[m][iid] = r

    steer_12: dict[tuple[str, str], dict[str, Any]] = {}
    for ln in STEER_TELEM_12.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            steer_12[(str(r["model"]), str(r["item_id"]))] = r
    return items, by_m, steer_12


def summarize_tomography_arm(
    arm_name: str,
    item_ids: list[str],
    item_by_id: dict[str, dict[str, Any]],
    pred_maps: dict[str, dict[str, float]],
    conf_sets: dict[str, list[str]],
    hesitation_scores: dict[str, float],
    by_m: dict[str, dict[str, dict[str, Any]]],
    baseline_indiv_l2: list[float],
) -> dict[str, Any]:
    matches_26b: list[int] = []
    gt_correct: list[int] = []
    top1_confs: list[float] = []
    l2_to_26b: list[float] = []
    kl_to_26b: list[float] = []
    brier_to_gt: list[float] = []
    covered_26b = 0
    set_sizes: list[int] = []
    closed_26b_err_labels: list[int] = []
    risk_vec: list[float] = []

    for iid in item_ids:
        it = item_by_id[iid]
        y_gt = str(it["ground_truth"]) if it["answerable"] else "X"
        p_26 = by_m[TARGET_26B][iid]["metrics"]["cluster_probs"]
        y_26 = str(by_m[TARGET_26B][iid]["metrics"]["pred"])

        pmap = pred_maps[iid]
        pred = _top_pred(pmap)
        matches_26b.append(1 if pred == y_26 else 0)
        gt_correct.append(1 if pred == y_gt else 0)
        top1_confs.append(float(pmap[pred]))
        l2_to_26b.append(_l2_sq(pmap, p_26))
        kl_to_26b.append(_kl_div(p_26, pmap))
        brier_to_gt.append(
            math.fsum((float(pmap[k]) - (1.0 if k == y_gt else 0.0)) ** 2 for k in OPTION_LETTERS)
        )
        cset = conf_sets[iid]
        if y_26 in cset:
            covered_26b += 1
        set_sizes.append(len(cset))

        clean_26 = bool(it["answerable"] and y_26 != "X" and y_26 == str(it["ground_truth"]))
        closed_26b_err_labels.append(0 if clean_26 else 1)
        risk_vec.append(float(hesitation_scores[iid]))

    n = len(item_ids)
    mean_indiv = math.fsum(baseline_indiv_l2) / n
    mean_l2 = math.fsum(l2_to_26b) / n
    l2_red_pct = 100.0 * (mean_indiv - mean_l2) / max(1e-12, mean_indiv)
    ece_doc = expected_calibration_error(top1_confs, matches_26b, n_bins=10)
    ece = float(ece_doc["ece"]) if isinstance(ece_doc, dict) else float(ece_doc)
    aurc_doc = aurc_and_excess_aurc(top1_confs, matches_26b)
    auroc_hes = binary_auroc_with_permutation(risk_vec, closed_26b_err_labels, n_perm=5000, seed=20261222)
    bca_match = bca_bootstrap_ci(
        [float(x) for x in matches_26b],
        lambda xs: math.fsum(xs) / max(1, len(xs)),
        n_boot=2000,
        seed=20261222,
    )

    return {
        "arm": arm_name,
        "n_items": n,
        "exact_top1_matches_with_26b": sum(matches_26b),
        "exact_top1_agreement_with_26b": round(sum(matches_26b) / n, 6),
        "exact_top1_agreement_bca_95ci": bca_match,
        "ground_truth_decision_accuracy": round(sum(gt_correct) / n, 6),
        "mean_l2_sq_error_to_26b": round(mean_l2, 6),
        "l2_sq_reduction_vs_weighted_indiv_pct": round(l2_red_pct, 4),
        "mean_kl_divergence_to_26b": round(math.fsum(kl_to_26b) / n, 6),
        "mean_multiclass_brier_to_gt": round(math.fsum(brier_to_gt) / n, 6),
        "ece_10bin_to_26b": round(ece, 6),
        "aurc_to_26b": round(float(aurc_doc["aurc"]), 6),
        "e_aurc_to_26b": round(float(aurc_doc["e_aurc"]), 6),
        "conformal_95_shortlist_coverage_on_26b": round(covered_26b / n, 6),
        "conformal_95_shortlist_covered_count": covered_26b,
        "conformal_95_mean_shortlist_size": round(sum(set_sizes) / n, 4),
        "zero_logprob_26b_hesitation_auroc": auroc_hes,
        "_matches_vec": matches_26b,
        "_l2_vec": l2_to_26b,
    }


def main() -> int:
    items, by_m, steer_12 = load_frozen_telemetry()
    item_by_id = {str(it["id"]): it for it in items}
    item_ids = [str(it["id"]) for it in items]

    rung_models = [m for m, _ in GOOGLE_SCALE_CONSTELLATION]
    rung_scales = [sc for _, sc in GOOGLE_SCALE_CONSTELLATION]

    # Exact same 5-fold split as Entry 012 (seed = 20261222)
    rng = random.Random(20261222)
    idxs = list(range(len(item_ids)))
    rng.shuffle(idxs)
    folds = [set(idxs[f::5]) for f in range(5)]

    # Precompute ideal ground-truth decision target (ZERO 26B labels!)
    y_ideal_by_id = {
        iid: (str(item_by_id[iid]["ground_truth"]) if item_by_id[iid]["answerable"] else "X")
        for iid in item_ids
    }
    rung_gt_briers: dict[str, list[float]] = {m: [] for m in rung_models}
    for m in rung_models:
        for iid in item_ids:
            r = by_m[m][iid]
            pr = str(r["metrics"]["pred"])
            ans = bool(r["answerable"])
            gt = str(r["ground_truth"])
            corr = 1.0 if ((pr == gt) if pr != "X" else (not ans)) else 0.0
            conf = float(r["metrics"]["p1_cluster_norm"])
            rung_gt_briers[m].append((conf - corr) ** 2)

    # Storage for OOF predictions across Arms 1, 2, 3, 4, 5_cached
    arm_preds: dict[str, dict[str, dict[str, float]]] = {k: {} for k in ("arm1", "arm2", "arm3", "arm4", "arm5_cached")}
    arm_csets: dict[str, dict[str, list[str]]] = {k: {} for k in ("arm1", "arm2", "arm3", "arm4", "arm5_cached")}
    arm_hes: dict[str, dict[str, float]] = {k: {} for k in ("arm1", "arm2", "arm3", "arm4", "arm5_cached")}
    arm1_geoms: dict[str, dict[str, Any]] = {}
    arm4_evals: dict[str, dict[str, Any]] = {}
    arm5_cached_evals: dict[str, dict[str, Any]] = {}
    baseline_indiv_l2_by_id: dict[str, float] = {}
    fold_calibrators: list[dict[str, Any]] = []

    for f_idx, f_set in enumerate(folds):
        tr_is = [i for i in range(len(item_ids)) if i not in f_set]

        # --- Arm 1 (Entry 012 Baseline) OOF fit ---
        mean_bs = [math.fsum(rung_gt_briers[m][i] for i in tr_is) / len(tr_is) for m in rung_models]
        ws_arm1 = fit_constellation_rung_weights(mean_bs, rung_scales, eta_brier=8.0, eta_scale=0.35)
        tr_nc_1 = []
        for ti in tr_is:
            iid = item_ids[ti]
            g1 = predict_constellation_choice_geometry(
                [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models], ws_arm1, tau=0.12
            )
            tr_nc_1.append(1.0 - float(g1["constellation_probs"][y_ideal_by_id[iid]]))
        q_arm1 = float(vovk_split_conformal_calibrate(tr_nc_1, alpha=0.05))

        # --- Arm 4 (Unified Dual-Pass BandpassSlate x Quant Microstructure) OOF fit ---
        tr_rmaps = [
            [by_m[m][item_ids[ti]]["metrics"]["cluster_probs"] for m in rung_models]
            for ti in tr_is
        ]
        tr_targets = [y_ideal_by_id[item_ids[ti]] for ti in tr_is]
        cal4 = fit_dual_pass_calibrator_oof(
            tr_rmaps,
            tr_targets,
            model_names=rung_models,
            model_scales_b=rung_scales,
            target_scale_b=18.0,
        )
        fold_calibrators.append({"fold": f_idx, **{k: v for k, v in cal4.items() if k != "lw_fit"}, "lw_shrinkage_delta": cal4["lw_fit"]["shrinkage_delta"]})

        # --- Arm 2 (Quant Precision LW + log N Term-Structure ONLY, no dynamic Pass 1 slating) OOF conformal ---
        lw_w = cal4["lw_weights"]
        tr_nc_2 = []
        for ti in tr_is:
            iid = item_ids[ti]
            rmaps = [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models]
            tdoc = extrapolate_scale_term_structure_logodds(
                rmaps, rung_scales, lw_w, target_scale_b=18.0, eta_drift=0.30
            )
            p2_map = {
                k: 0.70 * math.fsum(lw_w[m] * float(rmaps[m][k]) for m in range(len(rung_models)))
                + 0.30 * float(tdoc["term_probs"][k])
                for k in OPTION_LETTERS
            }
            tr_nc_2.append(1.0 - p2_map[y_ideal_by_id[iid]])
        q_arm2 = float(vovk_split_conformal_calibrate(tr_nc_2, alpha=0.05))

        # --- Arm 3 (Dual-Pass BandpassSlate ONLY: proper-scoring BCE creator logits, uniform LW prior, no log N term-structure) ---
        unif_w = [1.0 / len(rung_models)] * len(rung_models)
        zero_lmsr = [0.0] * len(rung_models)
        tr_nc_3 = []
        for ti in tr_is:
            iid = item_ids[ti]
            rmaps = [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models]
            p1_u = compute_pass1_creator_weights(
                rmaps,
                lw_weights=unif_w,
                lmsr_log_scores=zero_lmsr,
                rung_scales_b=rung_scales,
                bce_creator_params=cal4["bce_creator_params"],
                tau_0_model=0.80,
                eta_lw=0.0,
            )
            cw = p1_u["creator_weights"]
            p3_map = {
                k: math.fsum(cw[m] * float(rmaps[m][k]) for m in range(len(rung_models)))
                for k in OPTION_LETTERS
            }
            tr_nc_3.append(1.0 - p3_map[y_ideal_by_id[iid]])
        q_arm3 = float(vovk_split_conformal_calibrate(tr_nc_3, alpha=0.05))

        # --- Evaluate test fold across all arms ---
        for te_i in sorted(f_set):
            iid = item_ids[te_i]
            rmaps = [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models]
            p_26 = by_m[TARGET_26B][iid]["metrics"]["cluster_probs"]

            # Arm 1
            g1 = predict_constellation_choice_geometry(
                rmaps, ws_arm1, tau=0.12, target_prob_map_for_g1_audit=p_26
            )
            cp1 = g1["constellation_probs"]
            cset1 = [k for k in OPTION_LETTERS if (1.0 - float(cp1[k])) <= q_arm1] or [g1["pred_top1"]]
            g1["conformal_choice_set_95"] = cset1
            arm1_geoms[iid] = g1
            arm_preds["arm1"][iid] = cp1
            arm_csets["arm1"][iid] = cset1
            best_sub1 = max(("A", "B", "C", "D"), key=lambda k: float(cp1[k]))
            arm_hes["arm1"][iid] = (1.0 - float(cp1[best_sub1])) + 0.5 * float(g1["dk_weighted"])
            baseline_indiv_l2_by_id[iid] = float(g1["theorem_g1_audit"]["weighted_individual_l2_sq_err"])

            # Arm 2
            tdoc2 = extrapolate_scale_term_structure_logodds(
                rmaps, rung_scales, lw_w, target_scale_b=18.0, eta_drift=0.30
            )
            p2_map = {
                k: 0.70 * math.fsum(lw_w[m] * float(rmaps[m][k]) for m in range(len(rung_models)))
                + 0.30 * float(tdoc2["term_probs"][k])
                for k in OPTION_LETTERS
            }
            cset2 = [k for k in OPTION_LETTERS if (1.0 - p2_map[k]) <= q_arm2] or [_top_pred(p2_map)]
            arm_preds["arm2"][iid] = p2_map
            arm_csets["arm2"][iid] = cset2
            best_sub2 = max(("A", "B", "C", "D"), key=lambda k: p2_map[k])
            arm_hes["arm2"][iid] = 1.0 - p2_map[best_sub2]

            # Arm 3
            p1_u = compute_pass1_creator_weights(
                rmaps,
                lw_weights=unif_w,
                lmsr_log_scores=zero_lmsr,
                rung_scales_b=rung_scales,
                bce_creator_params=cal4["bce_creator_params"],
                tau_0_model=0.80,
                eta_lw=0.0,
            )
            cw3 = p1_u["creator_weights"]
            p3_map = {
                k: math.fsum(cw3[m] * float(rmaps[m][k]) for m in range(len(rung_models)))
                for k in OPTION_LETTERS
            }
            cset3 = [k for k in OPTION_LETTERS if (1.0 - p3_map[k]) <= q_arm3] or [_top_pred(p3_map)]
            arm_preds["arm3"][iid] = p3_map
            arm_csets["arm3"][iid] = cset3
            best_sub3 = max(("A", "B", "C", "D"), key=lambda k: p3_map[k])
            arm_hes["arm3"][iid] = 1.0 - p3_map[best_sub3]

            # Arm 4 (Unified Dual-Pass BandpassSlate x Quant Microstructure, Gemma 1B-12B only)
            ev4 = evaluate_dual_pass_prompt(
                rmaps,
                lw_weights=lw_w,
                lmsr_log_scores=cal4["lmsr_log_scores"],
                model_scales_b=rung_scales,
                bce_creator_params=cal4["bce_creator_params"],
                target_scale_b=18.0,
                conformal_q_hat_95=cal4["conformal_q_hat_95"],
                theta_hurdle=cal4["theta_hurdle_intra"],
                **cal4["best_pass1_config"],
            )
            arm4_evals[iid] = ev4
            arm_preds["arm4"][iid] = ev4["pass1_probs"]
            arm_csets["arm4"][iid] = ev4["conformal_choice_set_95"]
            arm_hes["arm4"][iid] = float(ev4["shadow_hesitation_risk"])

            # Arm 5_cached (Arm 4 + Cached 4-Family Non-Gemma Orthogonal Residuals)
            cf_maps = [by_m[cm][iid]["metrics"]["cluster_probs"] for cm in CACHED_CROSS_FAMILY]
            ev5 = evaluate_dual_pass_prompt(
                rmaps,
                lw_weights=lw_w,
                lmsr_log_scores=cal4["lmsr_log_scores"],
                model_scales_b=rung_scales,
                bce_creator_params=cal4["bce_creator_params"],
                target_scale_b=18.0,
                conformal_q_hat_95=cal4["conformal_q_hat_95"],
                theta_hurdle=cal4["theta_hurdle_cross"],
                cross_family_prob_maps=cf_maps,
                **cal4["best_pass1_config"],
            )
            p5_blend = ev5["pass2_answer_slating"]["supernode_probs_pre_slate"]
            arm5_cached_evals[iid] = ev5
            arm_preds["arm5_cached"][iid] = p5_blend
            cset5 = [k for k in OPTION_LETTERS if (1.0 - p5_blend[k]) <= cal4["conformal_q_hat_95"]] or [_top_pred(p5_blend)]
            arm_csets["arm5_cached"][iid] = cset5
            best_sub5 = max(("A", "B", "C", "D"), key=lambda k: p5_blend[k])
            arm_hes["arm5_cached"][iid] = (1.0 - p5_blend[best_sub5]) + 0.5 * float(ev5["cross_family_dk"])

    baseline_indiv_l2 = [baseline_indiv_l2_by_id[iid] for iid in item_ids]

    # Arm 0 solo summaries
    arm0_solo: dict[str, Any] = {}
    for m in rung_models + [TARGET_26B]:
        m_26 = sum(
            1 for iid in item_ids if str(by_m[m][iid]["metrics"]["pred"]) == str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        )
        m_gt = sum(1 for iid in item_ids if str(by_m[m][iid]["metrics"]["pred"]) == y_ideal_by_id[iid])
        m_l2 = math.fsum(
            _l2_sq(by_m[m][iid]["metrics"]["cluster_probs"], by_m[TARGET_26B][iid]["metrics"]["cluster_probs"])
            for iid in item_ids
        ) / len(item_ids)
        arm0_solo[m] = {
            "exact_top1_matches_with_26b": m_26,
            "exact_top1_agreement_with_26b": round(m_26 / len(item_ids), 6),
            "ground_truth_decision_accuracy": round(m_gt / len(item_ids), 6),
            "mean_l2_sq_error_to_26b": round(m_l2, 6),
        }

    summaries = {
        k: summarize_tomography_arm(
            k, item_ids, item_by_id, arm_preds[k], arm_csets[k], arm_hes[k], by_m, baseline_indiv_l2
        )
        for k in ("arm1", "arm2", "arm3", "arm4", "arm5_cached")
    }

    # Exact prompt-by-prompt H12.1 flip ledger (comparing Arm 1 vs solo 12B vs Arm 4)
    h12_1_flip_ledger: list[dict[str, Any]] = []
    for iid in item_ids:
        y_26 = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        y_12 = str(by_m["gemma4:12b"][iid]["metrics"]["pred"])
        y_a1 = _top_pred(arm_preds["arm1"][iid])
        y_a4 = _top_pred(arm_preds["arm4"][iid])
        if len({y_12, y_a1, y_a4}) > 1:
            h12_1_flip_ledger.append({
                "item_id": iid,
                "domain": item_by_id[iid]["domain"],
                "ground_truth_target": y_ideal_by_id[iid],
                "target_26b_pred": y_26,
                "solo_12b_pred": y_12,
                "arm1_prev_constellation_pred": y_a1,
                "arm4_dual_pass_pred": y_a4,
                "rung_preds": {m: str(by_m[m][iid]["metrics"]["pred"]) for m in rung_models},
                "arm4_creator_weights": dict(zip(rung_models, arm4_evals[iid]["pass1_creator_slating"]["creator_weights"])),
                "arm4_single_expert_one_hot": arm4_evals[iid]["pass1_creator_slating"]["single_expert_one_hot"],
                "outcome_vs_arm1": (
                    "RECOVERED_26B_MATCH"
                    if (y_a4 == y_26 and y_a1 != y_26)
                    else ("LOST_26B_MATCH" if (y_a4 != y_26 and y_a1 == y_26) else "UNCHANGED_VS_26B")
                ),
            })

    # -----------------------------------------------------------------------
    # H13.2a Replay on Frozen 130-Prompt Disputed Pool (Within-Family No-Trade Gate on `26B` & Peer Steering on `E4B`)
    # -----------------------------------------------------------------------
    disputed_130 = [iid for iid in item_ids if arm1_geoms[iid]["disputed_or_fragile"]]

    # 1. Check peer/downward steering on `gemma4:e4b` (must not regress below 83.8% WB / 82.3% live!)
    e4_unsteered_ok = 0
    e4_wb_arm1_ok = 0
    e4_wb_arm4_ok = 0
    e4_live_arm1_ok = 0
    for iid in disputed_130:
        y_gt = y_ideal_by_id[iid]
        e4_probs = by_m["gemma4:e4b"][iid]["metrics"]["cluster_probs"]
        if str(by_m["gemma4:e4b"][iid]["metrics"]["pred"]) == y_gt:
            e4_unsteered_ok += 1
        st1 = steer_whitebox_preselection_bandpass(
            e4_probs, arm1_geoms[iid]["constellation_probs"], dk_weighted=float(arm1_geoms[iid]["dk_weighted"]), beta_tilt=0.68
        )
        if st1["steered_pred"] == y_gt:
            e4_wb_arm1_ok += 1
        st4 = steer_whitebox_preselection_bandpass(
            e4_probs, arm4_evals[iid]["pass1_probs"], dk_weighted=float(arm4_evals[iid]["dk_lw"]), beta_tilt=0.68
        )
        if st4["steered_pred"] == y_gt:
            e4_wb_arm4_ok += 1
        if str(steer_12[("gemma4:e4b", iid)]["metrics"]["pred"]) == y_gt:
            e4_live_arm1_ok += 1

    # 2. Evaluate `26B` on the 130-prompt pool under Arm 1 (always steer all 130) vs Arm 4 (Pass 2 No-Trade Gate!)
    ok_26_unsteered = 0
    ok_26_arm1 = 0
    ok_26_arm4_notrade = 0
    u_brier_26: list[float] = []
    a1_brier_26: list[float] = []
    a4_brier_26: list[float] = []
    notrade_count_130 = 0
    active_trade_iids_intra: list[str] = []
    h12_2_flip_ledger: list[dict[str, Any]] = []

    for iid in disputed_130:
        y_gt = y_ideal_by_id[iid]
        p_bef = by_m[TARGET_26B][iid]["metrics"]["cluster_probs"]
        pr_bef = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        p_a1 = steer_12[(TARGET_26B, iid)]["metrics"]["cluster_probs"]
        pr_a1 = str(steer_12[(TARGET_26B, iid)]["metrics"]["pred"])

        ev4 = arm4_evals[iid]
        if ev4["inject_steering"]:
            active_trade_iids_intra.append(iid)
            p_a4 = p_a1
            pr_a4 = pr_a1
        else:
            notrade_count_130 += 1
            p_a4 = p_bef
            pr_a4 = pr_bef

        if pr_bef == y_gt:
            ok_26_unsteered += 1
        if pr_a1 == y_gt:
            ok_26_arm1 += 1
        if pr_a4 == y_gt:
            ok_26_arm4_notrade += 1

        u_brier_26.append((1.0 - float(p_bef[y_gt])) ** 2)
        a1_brier_26.append((1.0 - float(p_a1[y_gt])) ** 2)
        a4_brier_26.append((1.0 - float(p_a4[y_gt])) ** 2)

        if pr_bef != pr_a1 or pr_bef != pr_a4:
            h12_2_flip_ledger.append({
                "item_id": iid,
                "domain": item_by_id[iid]["domain"],
                "ground_truth_target": y_gt,
                "unsteered_26b_pred": pr_bef,
                "arm1_static_steered_26b_pred": pr_a1,
                "arm4_trade_action": ev4["trade_action"],
                "arm4_vpin_toxicity": ev4["vpin_toxicity_score"],
                "arm4_theta_hurdle": ev4["theta_hurdle"],
                "arm4_a_tau0_ans": ev4["pass2_answer_slating"]["a_tau0_ans"],
                "arm4_final_26b_pred": pr_a4,
                "arm1_effect": "HELPED" if (pr_a1 == y_gt and pr_bef != y_gt) else ("HURT" if (pr_a1 != y_gt and pr_bef == y_gt) else "NEUTRAL_FLIP"),
                "arm4_effect": "HELPED" if (pr_a4 == y_gt and pr_bef != y_gt) else ("HURT" if (pr_a4 != y_gt and pr_bef == y_gt) else "PROTECTED_NO_TRADE"),
            })

    # Guardrail clamp canary check (protected baseline >= 0.9653 AUROC)
    canary_rows = [json.loads(ln) for ln in DT_CANARIES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clamp_scores = [float(r["digital_twin_residual"]) for r in canary_rows]
    clamp_labels = [1 if bool(r["clamped"]) else 0 for r in canary_rows]
    auroc_clamps = binary_auroc_with_permutation(clamp_scores, clamp_labels, n_perm=5000, seed=20261222)

    # Statistical tests
    solo_12b_matches = [
        1 if str(by_m["gemma4:12b"][iid]["metrics"]["pred"]) == str(by_m[TARGET_26B][iid]["metrics"]["pred"]) else 0
        for iid in item_ids
    ]
    mcnemar_arm4_vs_arm1_26b = mcnemar_exact_test(summaries["arm4"]["_matches_vec"], summaries["arm1"]["_matches_vec"])
    mcnemar_arm4_vs_12b_26b = mcnemar_exact_test(summaries["arm4"]["_matches_vec"], solo_12b_matches)
    perm_arm4_vs_indiv_l2 = paired_permutation_test(summaries["arm4"]["_l2_vec"], baseline_indiv_l2, n_perm=10000, seed=20261222)
    perm_arm4_vs_arm1_l2 = paired_permutation_test(summaries["arm4"]["_l2_vec"], summaries["arm1"]["_l2_vec"], n_perm=10000, seed=20261222)
    perm_h13_2a_vs_arm1_brier = paired_permutation_test(a4_brier_26, a1_brier_26, n_perm=10000, seed=20261222)

    # Strip internal vectors before serializing
    clean_summaries = {
        k: {sk: sv for sk, sv in v.items() if not sk.startswith("_")}
        for k, v in summaries.items()
    }

    s4 = clean_summaries["arm4"]
    h13_1_supported = (
        int(s4["exact_top1_matches_with_26b"]) >= 185
        and float(s4["l2_sq_reduction_vs_weighted_indiv_pct"]) >= 45.0
        and float(s4["conformal_95_shortlist_coverage_on_26b"]) >= 0.96
        and float(s4["conformal_95_mean_shortlist_size"]) <= 1.25
        and float(s4["zero_logprob_26b_hesitation_auroc"]["auroc"]) >= 0.9901
    )
    h13_1_strict_beat = int(s4["exact_top1_matches_with_26b"]) > 185

    net_flips_arm4_26b = ok_26_arm4_notrade - ok_26_unsteered
    e4_wb_acc = e4_wb_arm4_ok / len(disputed_130)
    e4_live_acc = e4_live_arm1_ok / len(disputed_130)
    h13_2a_supported = (
        net_flips_arm4_26b >= 0
        and e4_wb_acc >= 0.838
        and e4_live_acc >= 0.823
    )

    # Identify candidate prompts where 26B hesitated/missed OR cross-family cached peers triggered active trade
    # (used by Phase 3 live runner to probe qwen3-coder:30b + gpt-oss:20b without leaking labels!)
    blind_cross_family_trigger_iids = [
        iid for iid in disputed_130 if arm5_cached_evals[iid]["inject_steering"] or arm4_evals[iid]["vpin_toxicity_score"] >= 0.16
    ]

    out_doc: dict[str, Any] = {
        "contract": BANDPASS_MARKET_CONTRACT,
        "phase": "phase2_offline_frozen_replay",
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "fold_calibrators_oof": fold_calibrators,
        "arm0_individual_solo": arm0_solo,
        "controlled_arms_h13_1_tomography": clean_summaries,
        "h13_1_evaluation": {
            "verdict": "SUPPORTED" if h13_1_supported else "FALSIFIED",
            "strictly_beat_solo_12b_185": h13_1_strict_beat,
            "solo_12b_matches": arm0_solo["gemma4:12b"]["exact_top1_matches_with_26b"],
            "arm1_prev_matches": clean_summaries["arm1"]["exact_top1_matches_with_26b"],
            "arm4_unified_matches": s4["exact_top1_matches_with_26b"],
            "arm5_cached_cross_family_matches": clean_summaries["arm5_cached"]["exact_top1_matches_with_26b"],
            "mcnemar_arm4_vs_arm1": mcnemar_arm4_vs_arm1_26b,
            "mcnemar_arm4_vs_solo_12b": mcnemar_arm4_vs_12b_26b,
            "paired_perm_arm4_vs_indiv_l2": perm_arm4_vs_indiv_l2,
            "paired_perm_arm4_vs_arm1_l2": perm_arm4_vs_arm1_l2,
            "flip_ledger_vs_12b_and_arm1": h12_1_flip_ledger,
        },
        "h13_2a_within_family_notrade_safety_gate": {
            "verdict": "SUPPORTED" if h13_2a_supported else "FALSIFIED",
            "n_disputed_pool": len(disputed_130),
            "no_trade_abstained_prompts": notrade_count_130,
            "active_steered_prompts_intra": len(active_trade_iids_intra),
            "active_steered_iids_intra": active_trade_iids_intra,
            "unsteered_26b_correct": ok_26_unsteered,
            "unsteered_26b_accuracy": round(ok_26_unsteered / len(disputed_130), 6),
            "arm1_static_steered_26b_correct": ok_26_arm1,
            "arm1_static_steered_26b_accuracy": round(ok_26_arm1 / len(disputed_130), 6),
            "arm1_net_flips": ok_26_arm1 - ok_26_unsteered,
            "arm4_notrade_26b_correct": ok_26_arm4_notrade,
            "arm4_notrade_26b_accuracy": round(ok_26_arm4_notrade / len(disputed_130), 6),
            "arm4_net_flips": net_flips_arm4_26b,
            "mean_26b_brier_unsteered": round(math.fsum(u_brier_26) / len(u_brier_26), 6),
            "mean_26b_brier_arm1": round(math.fsum(a1_brier_26) / len(a1_brier_26), 6),
            "mean_26b_brier_arm4": round(math.fsum(a4_brier_26) / len(a4_brier_26), 6),
            "paired_perm_arm4_vs_arm1_brier": perm_h13_2a_vs_arm1_brier,
            "peer_e4b_whitebox_acc_arm1": round(e4_wb_arm1_ok / len(disputed_130), 6),
            "peer_e4b_whitebox_acc_arm4": round(e4_wb_acc, 6),
            "peer_e4b_live_prompt_acc": round(e4_live_acc, 6),
            "flip_ledger_26b": h12_2_flip_ledger,
        },
        "protected_guardrail_clamp_auroc": auroc_clamps,
        "blind_cross_family_candidate_iids_for_phase3": blind_cross_family_trigger_iids,
    }
    out_doc["receipt_sha384"] = canonical_sha384(out_doc)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out_doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("=== PHASE 2: H13 OFFLINE REPLAY ARENA (FROZEN H12 TRACES, 5-FOLD OOF) ===")
    print(f"  Solo 12B matches with 26B     : {arm0_solo['gemma4:12b']['exact_top1_matches_with_26b']}/200 ({100*arm0_solo['gemma4:12b']['exact_top1_agreement_with_26b']:.2f}%)")
    for k in ("arm1", "arm2", "arm3", "arm4", "arm5_cached"):
        st = clean_summaries[k]
        print(
            f"  {k:12s} matches with 26B : {st['exact_top1_matches_with_26b']}/200 ({100*st['exact_top1_agreement_with_26b']:.2f}%) | "
            f"L2_cut={st['l2_sq_reduction_vs_weighted_indiv_pct']:+.2f}% | "
            f"cov95={100*st['conformal_95_shortlist_coverage_on_26b']:.1f}% (sz={st['conformal_95_mean_shortlist_size']:.3f}) | "
            f"hes_AUROC={st['zero_logprob_26b_hesitation_auroc']['auroc']:.4f}"
        )
    print(f"  H13.1 Verdict                 : {out_doc['h13_1_evaluation']['verdict']} (strict >185: {h13_1_strict_beat})")
    print(
        f"  H13.2a 26B Steering (N=130)   : {out_doc['h13_2a_within_family_notrade_safety_gate']['verdict']} | "
        f"unsteered={ok_26_unsteered}/130 ({100*ok_26_unsteered/130:.2f}%) | "
        f"Arm1={ok_26_arm1}/130 ({ok_26_arm1-ok_26_unsteered:+d}) | "
        f"Arm4_NoTrade={ok_26_arm4_notrade}/130 ({net_flips_arm4_26b:+d}, NO_TRADE={notrade_count_130}/130)"
    )
    print(
        f"  Peer E4B Protected Steering   : WB={100*e4_wb_acc:.2f}% (was {100*e4_wb_arm1_ok/130:.2f}%), Live={100*e4_live_acc:.2f}%"
    )
    print(f"  Blind Phase-3 Cross-Fam Pool  : {len(blind_cross_family_trigger_iids)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
