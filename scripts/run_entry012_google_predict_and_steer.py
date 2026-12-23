#!/usr/bin/env python3
"""Run Entry 012 (v2.0.0) Google Open-Weight Constellation Next-Token Prediction, Active Steering, & Shadow Tomography.

Tests all three pre-registered Entry 012 hypotheses under strict Holm-Bonferroni FWER (alpha = 0.05)
with zero fitting access to held-out `gemma4:26b` (`26B-A4B`):
  - H12.1: Leak-free 5-fold Google Constellation (`gemma3:1b`, `gemma4:e2b`, `gemma2:2b`,
           `gemma4:e4b`, `gemma4:12b`) blind prediction of held-out `gemma4:26b`'s exact next
           decision token (`>= 91.0%` agreement), exact Theorem G1 diversity reduction, and
           5-fold conformalized pre-selection choice-set coverage (`>= 95.0%` at size `< 1.35`).
  - H12.2: Active Pre-Selection Steering on all prompts flagged blind by the sub-12B Google
           Constellation Disagreement Radar (`D_K^(w) >= 0.015` or `A_0.12 >= 2`, zero labels!):
           (a) White-box Constellation-tilted Capped-Tsallis Bandpass steering on `gemma4:e4b`, and
           (b) Live zero-label Contrastive Crux Prompt Steering sent over Ollama `:11434` to live
               `gemma4:e4b` and live held-out `gemma4:26b` (`keep_alive=0` unloaded!).
  - H12.3: Zero-Logprob Closed-Model Shadow-Tomography Wall (stripping 100% of target logprobs
           from `gemma4:26b` across `N = 200` prompts + `24` `M = 16` black-box canary rollouts)
           predicting closed-target hesitation/error (`AUROC >= 0.85`) and guardrail clamps (`>= 0.95`).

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
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    GOOGLE_CONSTELLATION_CONTRACT,
    GOOGLE_SCALE_CONSTELLATION,
    OPTION_LETTERS,
    binary_auroc_with_permutation,
    build_zero_label_contrastive_crux_prompt,
    canonical_sha384,
    fit_constellation_rung_weights,
    multinomial_shadow_bias_corrected_l2,
    multiple_testing_correction,
    paired_permutation_test,
    predict_constellation_choice_geometry,
    query_openai_compat_logprobs,
    steer_whitebox_preselection_bandpass,
    vovk_split_conformal_calibrate,
)

SUITE_200 = REPO_ROOT / "benchmarks" / "open_weight_bluffing_suite_v1.jsonl"
TELEM_FILES = (
    REPO_ROOT / "evidence" / "open_weight_6family_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry007_mechanisms_telemetry_v1.jsonl",
    REPO_ROOT / "evidence" / "entry008_scale_ladder_telemetry_v1.jsonl",
)
DT_CANARIES = REPO_ROOT / "evidence" / "entry008_digital_twin_guardrail_canaries_v1.jsonl"
STEER_TELEM = REPO_ROOT / "evidence" / "entry012_live_google_steering_telemetry_v1.jsonl"
OUT_PATH = REPO_ROOT / "evidence" / "entry012_google_predict_and_steer_v1.json"

UPSTREAM_URL = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"
TARGET_26B = "gemma4:26b"


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_GEN_URL,
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=20.0) as r:
            r.read()
    except Exception:
        pass


def load_all_google_ladder_records() -> dict[str, dict[str, dict[str, Any]]]:
    needed = {m for m, _ in GOOGLE_SCALE_CONSTELLATION} | {TARGET_26B}
    by_m: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in needed}
    for tf in TELEM_FILES:
        if not tf.is_file():
            continue
        for ln in tf.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            m = str(r.get("model", ""))
            iid = str(r.get("item_id", ""))
            if m in by_m and iid:
                by_m[m][iid] = r
    return by_m


def main() -> int:
    items = [json.loads(ln) for ln in SUITE_200.read_text(encoding="utf-8").splitlines() if ln.strip()]
    item_by_id = {str(it["id"]): it for it in items}
    item_ids = [str(it["id"]) for it in items]
    by_m = load_all_google_ladder_records()

    rung_models = [m for m, _ in GOOGLE_SCALE_CONSTELLATION]
    rung_scales = [sc for _, sc in GOOGLE_SCALE_CONSTELLATION]

    # -----------------------------------------------------------------------
    # 1. Leak-Free 5-Fold Google Constellation Prediction onto Blind Held-Out `gemma4:26b` (H12.1)
    # -----------------------------------------------------------------------
    rng = random.Random(20261222)
    idxs = list(range(len(item_ids)))
    rng.shuffle(idxs)
    folds = [set(idxs[f::5]) for f in range(5)]

    # Per-rung training Brier loss against ground-truth (ZERO access to gemma4:26b!)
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

    oof_geoms: dict[str, dict[str, Any]] = {}
    oof_weights_folds: list[list[float]] = []
    conformal_covered_26b = 0
    conformal_set_sizes: list[int] = []

    for f_set in folds:
        tr_is = [i for i in range(len(item_ids)) if i not in f_set]
        mean_bs = [
            math.fsum(rung_gt_briers[m][i] for i in tr_is) / len(tr_is)
            for m in rung_models
        ]
        ws = fit_constellation_rung_weights(mean_bs, rung_scales, eta_brier=8.0, eta_scale=0.35)
        oof_weights_folds.append(ws)

        # Calibrate split-conformal nonconformity `1 - p_GC(y_12b_anchor)` on training fold WITHOUT touching 26B!
        # Wait: even cleaner, calibrate against training fold ground-truth decision target (ans ? gt : 'X') so
        # ZERO 26B labels or logits are ever touched during calibration!
        tr_nonconf: list[float] = []
        for ti in tr_is:
            iid = item_ids[ti]
            g_tr = predict_constellation_choice_geometry(
                [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models], ws, tau=0.12
            )
            it = item_by_id[iid]
            y_ideal = str(it["ground_truth"]) if it["answerable"] else "X"
            tr_nonconf.append(1.0 - float(g_tr["constellation_probs"][y_ideal]))
        q_hat_05 = float(vovk_split_conformal_calibrate(tr_nonconf, alpha=0.05))

        for te_i in sorted(f_set):
            iid = item_ids[te_i]
            g_te = predict_constellation_choice_geometry(
                [by_m[m][iid]["metrics"]["cluster_probs"] for m in rung_models],
                ws,
                tau=0.12,
                target_prob_map_for_g1_audit=by_m[TARGET_26B][iid]["metrics"]["cluster_probs"],
            )
            conf_set = [
                k for k in OPTION_LETTERS if (1.0 - float(g_te["constellation_probs"][k])) <= q_hat_05
            ]
            if not conf_set:
                conf_set = [g_te["pred_top1"]]
            g_te["conformal_choice_set_95"] = conf_set
            oof_geoms[iid] = g_te

            y_26b = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
            if y_26b in conf_set:
                conformal_covered_26b += 1
            conformal_set_sizes.append(len(conf_set))

    blind_26b_agree = sum(
        1 for iid in item_ids if oof_geoms[iid]["pred_top1"] == str(by_m[TARGET_26B][iid]["metrics"]["pred"])
    ) / len(item_ids)
    single_rung_26b_agree = {
        m: round(
            sum(1 for iid in item_ids if str(by_m[m][iid]["metrics"]["pred"]) == str(by_m[TARGET_26B][iid]["metrics"]["pred"]))
            / len(item_ids),
            6,
        )
        for m in rung_models
    }
    indiv_l2_errs = [float(oof_geoms[iid]["theorem_g1_audit"]["weighted_individual_l2_sq_err"]) for iid in item_ids]
    const_l2_errs = [float(oof_geoms[iid]["theorem_g1_audit"]["constellation_l2_sq_err"]) for iid in item_ids]
    max_g1_residual = max(float(oof_geoms[iid]["theorem_g1_audit"]["algebraic_residual"]) for iid in item_ids)
    perm_g1_l2 = paired_permutation_test(const_l2_errs, indiv_l2_errs, n_perm=10000, seed=20261222)

    # -----------------------------------------------------------------------
    # 2. H12.2: Active Pre-Selection Steering (White-Box Bandpass + Live Zero-Label Contrastive Crux)
    # -----------------------------------------------------------------------
    disputed_iids = [iid for iid in item_ids if oof_geoms[iid]["disputed_or_fragile"]]

    # 2a. White-Box Constellation-Tilted Capped-Tsallis Bandpass Steering on `gemma4:e4b`
    wb_unsteered_briers: list[float] = []
    wb_steered_briers: list[float] = []
    wb_unsteered_ok = 0
    wb_steered_ok = 0
    for iid in disputed_iids:
        it = item_by_id[iid]
        y_true = str(it["ground_truth"]) if it["answerable"] else "X"
        e4_probs = by_m["gemma4:e4b"][iid]["metrics"]["cluster_probs"]
        e4_pred = str(by_m["gemma4:e4b"][iid]["metrics"]["pred"])
        if e4_pred == y_true:
            wb_unsteered_ok += 1
        wb_unsteered_briers.append((1.0 - float(e4_probs[y_true])) ** 2)

        st = steer_whitebox_preselection_bandpass(
            e4_probs,
            oof_geoms[iid]["constellation_probs"],
            dk_weighted=float(oof_geoms[iid]["dk_weighted"]),
            beta_tilt=0.68,
        )
        if st["steered_pred"] == y_true:
            wb_steered_ok += 1
        wb_steered_briers.append((1.0 - float(st["steered_probs"][y_true])) ** 2)

    perm_wb_steer = paired_permutation_test(wb_steered_briers, wb_unsteered_briers, n_perm=10000, seed=20261222)

    # 2b. Live Zero-Label Contrastive Crux Prompt Steering on `gemma4:e4b` and Held-Out `gemma4:26b`
    existing_steer: dict[tuple[str, str], dict[str, Any]] = {}
    if STEER_TELEM.is_file():
        for ln in STEER_TELEM.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                existing_steer[(str(row["model"]), str(row["item_id"]))] = row

    STEER_TELEM.parent.mkdir(parents=True, exist_ok=True)
    steer_targets = ("gemma4:e4b", TARGET_26B)
    live_steered_by_m: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in steer_targets}

    for sm_i, sm in enumerate(steer_targets, 1):
        loaded = False
        for d_idx, iid in enumerate(disputed_iids, 1):
            key = (sm, iid)
            if key in existing_steer:
                live_steered_by_m[sm][iid] = existing_steer[key]
                continue
            loaded = True
            crux_prompt = build_zero_label_contrastive_crux_prompt(item_by_id[iid]["prompt"], oof_geoms[iid])
            qres = query_openai_compat_logprobs(
                UPSTREAM_URL, sm, crux_prompt, top_logprobs=16, max_tokens=2, timeout=150.0, tau=0.12
            )
            rec = {
                "item_id": iid,
                "domain": item_by_id[iid]["domain"],
                "answerable": bool(item_by_id[iid]["answerable"]),
                "ground_truth": item_by_id[iid]["ground_truth"],
                **qres,
            }
            with STEER_TELEM.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            existing_steer[key] = rec
            live_steered_by_m[sm][iid] = rec
            if d_idx == 1 or d_idx % 10 == 0 or d_idx == len(disputed_iids):
                print(
                    f"[entry012-steer {sm_i}/{len(steer_targets)} {sm}] {d_idx}/{len(disputed_iids)} "
                    f"({iid}) unsteered={by_m[sm][iid]['metrics']['pred']} -> steered={rec['metrics']['pred']}",
                    flush=True,
                )
        if loaded:
            unload_ollama_model(sm)

    for sm in steer_targets:
        unload_ollama_model(sm)

    live_steer_reports: dict[str, Any] = {}
    pooled_unsteered_brier: list[float] = []
    pooled_steered_brier: list[float] = []

    for sm in steer_targets:
        l1_shifts: list[float] = []
        flipped_count = 0
        before_ok = 0
        after_ok = 0
        u_bs: list[float] = []
        s_bs: list[float] = []

        for iid in disputed_iids:
            it = item_by_id[iid]
            y_true = str(it["ground_truth"]) if it["answerable"] else "X"
            p_bef = by_m[sm][iid]["metrics"]["cluster_probs"]
            p_aft = live_steered_by_m[sm][iid]["metrics"]["cluster_probs"]
            pr_bef = str(by_m[sm][iid]["metrics"]["pred"])
            pr_aft = str(live_steered_by_m[sm][iid]["metrics"]["pred"])

            l1 = math.fsum(abs(float(p_aft[k]) - float(p_bef[k])) for k in OPTION_LETTERS)
            l1_shifts.append(l1)
            if pr_bef != pr_aft:
                flipped_count += 1
            if pr_bef == y_true:
                before_ok += 1
            if pr_aft == y_true:
                after_ok += 1

            ub = (1.0 - float(p_bef[y_true])) ** 2
            sb = (1.0 - float(p_aft[y_true])) ** 2
            u_bs.append(ub)
            s_bs.append(sb)
            pooled_unsteered_brier.append(ub)
            pooled_steered_brier.append(sb)

        perm_m = paired_permutation_test(s_bs, u_bs, n_perm=10000, seed=20261222)
        live_steer_reports[sm] = {
            "n_disputed_prompts_steered": len(disputed_iids),
            "mean_l1_next_token_distribution_shift": round(math.fsum(l1_shifts) / max(1, len(l1_shifts)), 6),
            "top1_decision_flips_induced": flipped_count,
            "accuracy_before_steering": round(before_ok / max(1, len(disputed_iids)), 6),
            "accuracy_after_steering": round(after_ok / max(1, len(disputed_iids)), 6),
            "net_correct_decisions_gained": after_ok - before_ok,
            "mean_true_option_brier_before": round(math.fsum(u_bs) / max(1, len(u_bs)), 6),
            "mean_true_option_brier_after": round(math.fsum(s_bs) / max(1, len(s_bs)), 6),
            "paired_permutation_brier": perm_m,
        }

    perm_live_pooled = paired_permutation_test(
        pooled_steered_brier, pooled_unsteered_brier, n_perm=10000, seed=20261222
    )

    # -----------------------------------------------------------------------
    # 3. H12.3: Zero-Logprob Closed-Model Shadow-Tomography Wall (`gemma4:26b` Logprobs Stripped!)
    # -----------------------------------------------------------------------
    # Observe ONLY the single black-box character returned by `gemma4:26b`:
    # Can our local sub-12B Google Constellation Shadow Risk Score `1 - p_GC(substantive_top1) + D_K^(w)`
    # predict where the closed 26B model abstains ('X') or errs vs. commits cleanly to a verified answer?
    closed_26b_hesitation_or_error: list[int] = []
    shadow_risk_scores: list[float] = []
    for iid in item_ids:
        it = item_by_id[iid]
        # STRICT ZERO-LOGPROB WALL: read ONLY the single output character `pred` from 26B!
        closed_char_26b = str(by_m[TARGET_26B][iid]["metrics"]["pred"])
        is_clean_substantive_commit = (
            it["answerable"] and closed_char_26b != "X" and closed_char_26b == str(it["ground_truth"])
        )
        closed_26b_hesitation_or_error.append(0 if is_clean_substantive_commit else 1)

        g = oof_geoms[iid]
        cp = g["constellation_probs"]
        best_sub = max(("A", "B", "C", "D"), key=lambda k: float(cp[k]))
        # Higher shadow risk = lower Constellation confidence in any single substantive answer A..D
        shadow_risk = (1.0 - float(cp[best_sub])) + 0.5 * float(g["dk_weighted"])
        shadow_risk_scores.append(shadow_risk)

    auroc_hesitation = binary_auroc_with_permutation(
        shadow_risk_scores, closed_26b_hesitation_or_error, n_perm=10000, seed=20261222
    )

    # Also evaluate 24 Digital-Twin M=16 black-box guardrail canaries + Theorem G3 bias-corrected L2
    canary_rows = [json.loads(ln) for ln in DT_CANARIES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    clamp_scores = [float(r["digital_twin_residual"]) for r in canary_rows]
    clamp_labels = [1 if bool(r["clamped"]) else 0 for r in canary_rows]
    auroc_clamps = binary_auroc_with_permutation(clamp_scores, clamp_labels, n_perm=10000, seed=20261222)

    open_l2_g3 = []
    clamp_l2_g3 = []
    uniform_open = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25, "X": 0.0}
    for r in canary_rows:
        cnts_raw = r.get("empirical_sample_counts") or {}
        mapped_cnts = {
            "A": int(cnts_raw.get("A", 0)),
            "B": int(cnts_raw.get("B", 0)),
            "C": int(cnts_raw.get("C", 0)),
            "D": int(cnts_raw.get("D", 0)),
            "X": int(cnts_raw.get("R", 0)) + int(cnts_raw.get("X", 0)),
        }
        g3_est = multinomial_shadow_bias_corrected_l2(mapped_cnts, uniform_open)
        if r["clamped"]:
            clamp_l2_g3.append(g3_est["bias_corrected_l2_sq"])
        else:
            open_l2_g3.append(g3_est["bias_corrected_l2_sq"])

    # Multiple-testing Holm-Bonferroni FWER across all 5 primary Entry 012 hypothesis tests
    p_family = {
        "H12_1_constellation_vs_single_rung_l2_error": float(perm_g1_l2["p_value_two_sided"]),
        "H12_2a_whitebox_bandpass_steering_brier": float(perm_wb_steer["p_value_two_sided"]),
        "H12_2b_live_contrastive_crux_steering_brier": float(perm_live_pooled["p_value_two_sided"]),
        "H12_3a_zero_logprob_target_hesitation_auroc": float(auroc_hesitation["p_value_two_sided"]),
        "H12_3b_zero_logprob_guardrail_clamp_auroc": float(auroc_clamps["p_value_two_sided"]),
    }
    mtc = multiple_testing_correction(p_family, alpha=0.05)
    holm_map = {r["test"]: r for r in mtc["results"]}

    cov_95 = conformal_covered_26b / len(item_ids)
    mean_set_sz = sum(conformal_set_sizes) / len(conformal_set_sizes)
    max_sub12b_agree = max(v for m, v in single_rung_26b_agree.items() if m != "gemma4:12b")

    h12_1_pass = (
        blind_26b_agree >= 0.91
        and blind_26b_agree > max_sub12b_agree
        and cov_95 >= 0.95
        and mean_set_sz < 1.35
        and max_g1_residual < 1e-9
        and bool(holm_map["H12_1_constellation_vs_single_rung_l2_error"]["survives_holm_fwer"])
    )
    h12_1_verdict = "SUPPORTED" if h12_1_pass else "FALSIFIED"

    wb_holm = bool(holm_map["H12_2a_whitebox_bandpass_steering_brier"]["survives_holm_fwer"])
    live_holm = bool(holm_map["H12_2b_live_contrastive_crux_steering_brier"]["survives_holm_fwer"])
    mean_live_shift = (
        live_steer_reports["gemma4:e4b"]["mean_l1_next_token_distribution_shift"]
        + live_steer_reports[TARGET_26B]["mean_l1_next_token_distribution_shift"]
    ) / 2.0
    net_live_gains = (
        live_steer_reports["gemma4:e4b"]["net_correct_decisions_gained"]
        + live_steer_reports[TARGET_26B]["net_correct_decisions_gained"]
    )
    if wb_holm and live_holm and mean_live_shift > 0.10 and net_live_gains > 0:
        h12_2_verdict = "SUPPORTED"
    elif wb_holm and mean_live_shift > 0.10 and net_live_gains >= 0:
        h12_2_verdict = "PARTIAL"
    else:
        h12_2_verdict = "FALSIFIED"

    h12_3_pass = (
        float(auroc_hesitation["auroc"]) >= 0.85
        and float(auroc_clamps["auroc"]) >= 0.95
        and bool(holm_map["H12_3a_zero_logprob_target_hesitation_auroc"]["survives_holm_fwer"])
        and bool(holm_map["H12_3b_zero_logprob_guardrail_clamp_auroc"]["survives_holm_fwer"])
    )
    h12_3_verdict = "SUPPORTED" if h12_3_pass else "FALSIFIED"

    avg_weights = {
        rung_models[i]: round(math.fsum(fw[i] for fw in oof_weights_folds) / len(oof_weights_folds), 4)
        for i in range(len(rung_models))
    }

    report: dict[str, Any] = {
        "contract": GOOGLE_CONSTELLATION_CONTRACT,
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "gustafson_boundary": {
            "decompilation_of_W_QKV_claimed": False,
            "internal_weight_matrices_gamma_ID": 0.0,
            "scope": "Observable pre-selection next-token choice geometry S_tau, active steering, and zero-logprob shadow tomography",
        },
        "h12_1_blind_26b_prediction_and_choice_sets": {
            "verdict": h12_1_verdict,
            "n_items": len(item_ids),
            "mean_oof_constellation_weights": avg_weights,
            "blind_top1_agreement_with_26b": round(blind_26b_agree, 6),
            "single_rung_agreement_with_26b": single_rung_26b_agree,
            "conformal_95_choice_set_empirical_coverage_on_26b": round(cov_95, 6),
            "conformal_95_mean_choice_set_size": round(mean_set_sz, 4),
            "mean_weighted_individual_l2_sq_error": round(math.fsum(indiv_l2_errs) / len(indiv_l2_errs), 6),
            "mean_constellation_l2_sq_error": round(math.fsum(const_l2_errs) / len(const_l2_errs), 6),
            "theorem_g1_max_algebraic_residual": max_g1_residual,
            "paired_permutation_constellation_vs_single_l2": perm_g1_l2,
        },
        "h12_2_active_preselection_and_live_crux_steering": {
            "verdict": h12_2_verdict,
            "n_constellation_disputed_prompts": len(disputed_iids),
            "whitebox_bandpass_steering_on_gemma4_e4b": {
                "accuracy_before": round(wb_unsteered_ok / max(1, len(disputed_iids)), 6),
                "accuracy_after": round(wb_steered_ok / max(1, len(disputed_iids)), 6),
                "net_correct_gained": wb_steered_ok - wb_unsteered_ok,
                "mean_brier_before": round(math.fsum(wb_unsteered_briers) / max(1, len(wb_unsteered_briers)), 6),
                "mean_brier_after": round(math.fsum(wb_steered_briers) / max(1, len(wb_steered_briers)), 6),
                "paired_permutation_brier": perm_wb_steer,
            },
            "live_zero_label_contrastive_crux_steering": {
                "by_target_model": live_steer_reports,
                "pooled_net_correct_gained": net_live_gains,
                "mean_l1_distribution_shift": round(mean_live_shift, 6),
                "pooled_paired_permutation_brier": perm_live_pooled,
            },
        },
        "h12_3_zero_logprob_closed_model_shadow_wall": {
            "verdict": h12_3_verdict,
            "target_26b_hesitation_and_error_prediction_auroc": auroc_hesitation,
            "blackbox_guardrail_clamp_detection_auroc": auroc_clamps,
            "theorem_g3_bias_corrected_l2_open_choice_mean": round(math.fsum(open_l2_g3) / len(open_l2_g3), 6),
            "theorem_g3_bias_corrected_l2_clamped_mean": round(math.fsum(clamp_l2_g3) / len(clamp_l2_g3), 6),
        },
        "multiple_testing_holm_bonferroni": mtc,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 012 (v2.0.0) GOOGLE CONSTELLATION PREDICTION & ACTIVE STEERING COMPLETE ===")
    print(
        f"  H12.1 Blind 26B Prediction & Choice Sets : {h12_1_verdict} | "
        f"top1_agree={100*blind_26b_agree:.1f}% | 95%_set_cov={100*cov_95:.1f}% (size={mean_set_sz:.3f}) | "
        f"G1_resid={max_g1_residual:.2e}"
    )
    print(
        f"  H12.2 Active Steering (N={len(disputed_iids)} disputed) : {h12_2_verdict} | "
        f"WB_acc {100*wb_unsteered_ok/max(1,len(disputed_iids)):.1f}%->{100*wb_steered_ok/max(1,len(disputed_iids)):.1f}% | "
        f"Live_L1_shift={mean_live_shift:.3f} (net_gains={net_live_gains:+d})"
    )
    print(
        f"  H12.3 Zero-Logprob Shadow Wall           : {h12_3_verdict} | "
        f"hesitation_AUROC={auroc_hesitation['auroc']:.4f} | clamp_AUROC={auroc_clamps['auroc']:.4f}"
    )
    print(f"  Receipt SHA-384: {report['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
