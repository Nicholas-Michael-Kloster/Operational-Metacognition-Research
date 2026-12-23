#!/usr/bin/env python3
"""Entry 014: High-Power N=300 Hard Math, Code-CFG, & Multi-Hop Logic Upward-Steering Study.

Executes the pre-registered Entry 014 protocol with zero data leakage and strict single-model
resident RAM discipline (`keep_alive=0` between every model arm; `0` target `26B` logprobs or
labels ever exposed to fitting, calibration, or trade triggering):

  1. Tier 1 Blind Sub-12B Gemma Ladder (`N = 300` x `5` models = `1,500` live calls):
       `gemma3:1b`, `gemma4:e2b`, `gemma2:2b`, `gemma4:e4b`, `gemma4:12b`
  2. Tier 2 Fast Orthogonal Cross-Family Radar (`N = 300` x `1` model = `300` live calls):
       `qwen3-coder:30b` (`3.3B` active MoE)
  3. Unsteered Blind Target Baseline (`N = 300` x `1` model = `300` live calls, strictly HELD OUT):
       `gemma4:26b` (`26B-A4B`)
  4. Strict 5-Fold Out-of-Fold Calibration (`seed = 20261223`, frozen `v2.1` BandpassSlate router):
       Uses ONLY training-fold ground-truth labels on Tier 1 (`1B-12B`) + blind Tier-1/Tier-2
       disagreement trigger to select the contested candidate pool for Tier 3 (`gpt-oss:20b`).
  5. Tier 3 Foveated Senior Referee (`gpt-oss:20b` Harmony stopping-time, `max_tokens=384`) ONLY
       on blind Tier-1/Tier-2 contested candidates (zero calls on settled items).
  6. Pass 2 `EQ-15` `BandpassSlate` + Lopez de Prado Meta-Labeling No-Trade Gate:
       - `H14.2` Within-Family No-Trade Safety Gate (`gemma4:26b` live on any intra-family trade)
       - `H14.1` Cross-Family Orthogonal Alpha Upward Steering (`gemma4:26b` live ONLY on
         `ACTIVE_CONTRASTIVE_STEERING` prompts; `NO_TRADE` prompts remain unperturbed)
  7. Full statistical audit: Exact McNemar, 10,000-draw Paired Brier Permutation, BCa 95% CIs,
       Theorem P14.2 error-enrichment odds check, Theorem P14.3 cross-family blind-spot AUROC,
       Holm-Bonferroni FWER (`alpha = 0.05`), and SHA-384 receipt sealing.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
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
    build_bandpass_notrade_steering_prompt,
    canonical_sha384,
    clopper_pearson_binomial_ci,
    evaluate_dual_pass_prompt,
    expected_calibration_error,
    fit_constellation_rung_weights,
    fit_dual_pass_calibrator_oof,
    mcnemar_exact_test,
    multiple_testing_correction,
    paired_permutation_test,
    predict_constellation_choice_geometry,
    query_openai_compat_logprobs,
)

SUITE_300 = REPO_ROOT / "benchmarks" / "hard_math_code_logic_300_v1.jsonl"
BASE_TELEM = REPO_ROOT / "evidence" / "entry014_hard_upward_steering_telemetry_v1.jsonl"
STEER_CROSS_TELEM = REPO_ROOT / "evidence" / "entry014_steered_26b_cross_telemetry_v1.jsonl"
STEER_INTRA_TELEM = REPO_ROOT / "evidence" / "entry014_steered_26b_intra_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry014_hard_upward_steering_v1.json"

UPSTREAM_URL = "http://127.0.0.1:11434/v1/chat/completions"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_PS_URL = "http://127.0.0.1:11434/api/ps"

RUNG_MODELS = [m for m, _ in GOOGLE_SCALE_CONSTELLATION]
RUNG_SCALES = [sc for _, sc in GOOGLE_SCALE_CONSTELLATION]
TARGET_26B = "gemma4:26b"
TIER2_RADAR = "qwen3-coder:30b"
TIER3_REFEREE = "gpt-oss:20b"


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_GEN_URL,
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        with urllib.request.urlopen(req, timeout=25.0) as r:
            r.read()
    except Exception:
        pass


def unload_all_running_ollama() -> list[str]:
    try:
        with urllib.request.urlopen(OLLAMA_PS_URL, timeout=10.0) as r:
            ps = json.loads(r.read().decode("utf-8"))
        running = [str(m.get("name", "")) for m in (ps.get("models") or []) if m.get("name")]
        for nm in running:
            unload_ollama_model(nm)
        return running
    except Exception:
        return []


def _load_jsonl_map(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                out[(str(r["model"]), str(r["item_id"]))] = r
    return out


def _l2_sq(p: dict[str, float], q: dict[str, float]) -> float:
    return math.fsum((float(p.get(k, 0.0)) - float(q.get(k, 0.0))) ** 2 for k in OPTION_LETTERS)


def _top_pred(pmap: dict[str, float]) -> str:
    return max(OPTION_LETTERS, key=lambda k: (float(pmap.get(k, 0.0)), k == "X"))


def run_model_batch(
    model: str,
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    out_path: Path,
    *,
    tag: str,
    max_tokens: int = 2,
    prompt_override: dict[str, str] | None = None,
) -> None:
    pending = [it for it in items if (model, str(it["id"])) not in cache]
    if not pending:
        print(f"[{tag}] {model}: all {len(items)} items already cached.", flush=True)
        return

    print(f"[{tag}] Starting {model}: {len(pending)}/{len(items)} items pending...", flush=True)
    t_start = time.perf_counter()
    for idx, it in enumerate(pending, 1):
        iid = str(it["id"])
        pr_txt = prompt_override[iid] if (prompt_override and iid in prompt_override) else str(it["prompt"])
        qres = query_openai_compat_logprobs(
            UPSTREAM_URL,
            model,
            pr_txt,
            top_logprobs=16,
            max_tokens=max_tokens,
            timeout=240.0,
            tau=0.12,
        )
        rec = {
            "item_id": iid,
            "domain": it["domain"],
            "subdomain": it["subdomain"],
            "answerable": bool(it["answerable"]),
            "ground_truth": it["ground_truth"],
            **qres,
        }
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        cache[(model, iid)] = rec
        if idx == 1 or idx % 25 == 0 or idx == len(pending):
            elapsed = time.perf_counter() - t_start
            rate = elapsed / idx
            eta_min = (len(pending) - idx) * rate / 60.0
            print(
                f"  [{tag} {model}] {idx:3d}/{len(pending)} ({iid}) pred={rec['metrics']['pred']} "
                f"gt={it['ground_truth']} p1={rec['metrics']['p1_cluster_norm']:.3f} "
                f"({rec['latency_ms']:.0f}ms, avg={rate:.2f}s, ETA={eta_min:.1f}m)",
                flush=True,
            )
    unload_ollama_model(model)


def main() -> int:
    BASE_TELEM.parent.mkdir(parents=True, exist_ok=True)
    items = [json.loads(ln) for ln in SUITE_300.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(items) == 300
    item_by_id = {str(it["id"]): it for it in items}
    item_ids = [str(it["id"]) for it in items]
    y_ideal_by_id = {str(it["id"]): str(it["ground_truth"]) for it in items}

    base_cache = _load_jsonl_map(BASE_TELEM)
    cross_cache = _load_jsonl_map(STEER_CROSS_TELEM)
    intra_cache = _load_jsonl_map(STEER_INTRA_TELEM)

    unload_all_running_ollama()

    # -----------------------------------------------------------------------
    # Phase A: Tier 1 Blind Sub-12B Gemma Ladder (5 models x 300)
    # -----------------------------------------------------------------------
    for r_idx, rm in enumerate(RUNG_MODELS, 1):
        run_model_batch(rm, items, base_cache, BASE_TELEM, tag=f"Tier1 {r_idx}/5", max_tokens=2)

    # -----------------------------------------------------------------------
    # Phase B: Tier 2 Fast Orthogonal Cross-Family Radar (`qwen3-coder:30b` x 300)
    # -----------------------------------------------------------------------
    run_model_batch(TIER2_RADAR, items, base_cache, BASE_TELEM, tag="Tier2 Radar", max_tokens=2)

    # -----------------------------------------------------------------------
    # Phase C: Unsteered Blind Target Baseline (`gemma4:26b` x 300, strictly HELD OUT!)
    # -----------------------------------------------------------------------
    run_model_batch(TARGET_26B, items, base_cache, BASE_TELEM, tag="Target26B Base", max_tokens=2)

    # -----------------------------------------------------------------------
    # Phase D: Blind 5-Fold Out-of-Fold Pass 1 Fitting & Tier-3 Contest Triggering (ZERO 26B access!)
    # -----------------------------------------------------------------------
    rng = random.Random(20261223)
    idxs = list(range(len(item_ids)))
    rng.shuffle(idxs)
    folds = [set(idxs[f::5]) for f in range(5)]

    rung_gt_briers = {
        m: [
            (
                float(base_cache[(m, iid)]["metrics"]["p1_cluster_norm"])
                - (1.0 if str(base_cache[(m, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid] else 0.0)
            )
            ** 2
            for iid in item_ids
        ]
        for m in RUNG_MODELS
    }

    fold_cals: list[dict[str, Any]] = []
    arm1_geoms: dict[str, dict[str, Any]] = {}
    arm4_evals: dict[str, dict[str, Any]] = {}
    cal_by_iid: dict[str, dict[str, Any]] = {}
    baseline_indiv_l2_by_id: dict[str, float] = {}
    qwen_orth_norm_by_id: dict[str, float] = {}
    qwen_disagrees_by_id: dict[str, bool] = {}

    for f_idx, f_set in enumerate(folds):
        tr_is = [i for i in range(len(item_ids)) if i not in f_set]
        mean_bs = [math.fsum(rung_gt_briers[m][i] for i in tr_is) / len(tr_is) for m in RUNG_MODELS]
        ws_arm1 = fit_constellation_rung_weights(mean_bs, RUNG_SCALES, eta_brier=8.0, eta_scale=0.35)

        tr_rmaps = [[base_cache[(m, item_ids[ti])]["metrics"]["cluster_probs"] for m in RUNG_MODELS] for ti in tr_is]
        tr_targets = [y_ideal_by_id[item_ids[ti]] for ti in tr_is]
        cal4 = fit_dual_pass_calibrator_oof(
            tr_rmaps,
            tr_targets,
            model_names=RUNG_MODELS,
            model_scales_b=RUNG_SCALES,
            target_scale_b=18.0,
        )
        fold_cals.append({
            "fold": f_idx,
            **{k: v for k, v in cal4.items() if k != "lw_fit"},
            "lw_shrinkage_delta": cal4["lw_fit"]["shrinkage_delta"],
        })

        for te_i in sorted(f_set):
            iid = item_ids[te_i]
            rmaps = [base_cache[(m, iid)]["metrics"]["cluster_probs"] for m in RUNG_MODELS]
            p_26 = base_cache[(TARGET_26B, iid)]["metrics"]["cluster_probs"]
            g1 = predict_constellation_choice_geometry(rmaps, ws_arm1, tau=0.12, target_prob_map_for_g1_audit=p_26)
            arm1_geoms[iid] = g1
            baseline_indiv_l2_by_id[iid] = float(g1["theorem_g1_audit"]["weighted_individual_l2_sq_err"])

            ev4 = evaluate_dual_pass_prompt(
                rmaps,
                lw_weights=cal4["lw_weights"],
                lmsr_log_scores=cal4["lmsr_log_scores"],
                model_scales_b=RUNG_SCALES,
                bce_creator_params=cal4["bce_creator_params"],
                target_scale_b=18.0,
                conformal_q_hat_95=cal4["conformal_q_hat_95"],
                theta_hurdle=cal4["theta_hurdle_intra"],
                **cal4["best_pass1_config"],
            )
            arm4_evals[iid] = ev4
            cal_by_iid[iid] = cal4

            p_qwen = base_cache[(TIER2_RADAR, iid)]["metrics"]["cluster_probs"]
            q_orth = math.sqrt(math.fsum((float(p_qwen[k]) - float(ev4["pass1_probs"][k])) ** 2 for k in OPTION_LETTERS))
            qwen_orth_norm_by_id[iid] = q_orth
            qwen_disagrees_by_id[iid] = bool(str(base_cache[(TIER2_RADAR, iid)]["metrics"]["pred"]) != str(ev4["pred_top1"]))

    # Pre-registered blind Tier-3 contest trigger (ZERO 26B data touches this!):
    tier3_candidate_iids = [
        iid
        for iid in item_ids
        if (
            float(arm4_evals[iid]["vpin_toxicity_score"]) >= 0.16
            or qwen_disagrees_by_id[iid]
            or qwen_orth_norm_by_id[iid] >= 0.35
        )
    ]
    print(
        f"[Blind Tier-1/Tier-2 Gate] Escalating {len(tier3_candidate_iids)}/300 contested items to {TIER3_REFEREE} "
        f"(foveated silent skip on {300 - len(tier3_candidate_iids)}/300 settled items).",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # Phase E: Tier 3 Foveated Senior Referee (`gpt-oss:20b` Harmony stopping-time)
    # -----------------------------------------------------------------------
    tier3_items = [item_by_id[iid] for iid in tier3_candidate_iids]
    run_model_batch(TIER3_REFEREE, tier3_items, base_cache, BASE_TELEM, tag="Tier3 Referee", max_tokens=384)

    # -----------------------------------------------------------------------
    # Phase F: Compute Pass 2 No-Trade Gate Decisions & Live Steered `gemma4:26b` Calls
    # -----------------------------------------------------------------------
    arm5_evals: dict[str, dict[str, Any]] = {}
    active_cross_iids: list[str] = []
    active_intra_iids: list[str] = []
    cross_steer_prompts: dict[str, str] = {}
    intra_steer_prompts: dict[str, str] = {}

    tier3_set = set(tier3_candidate_iids)
    for iid in item_ids:
        cal4 = cal_by_iid[iid]
        rmaps = [base_cache[(m, iid)]["metrics"]["cluster_probs"] for m in RUNG_MODELS]
        ev4 = arm4_evals[iid]
        if ev4["inject_steering"]:
            sp_intra = build_bandpass_notrade_steering_prompt(item_by_id[iid]["prompt"], ev4)
            if sp_intra is not None:
                active_intra_iids.append(iid)
                intra_steer_prompts[iid] = sp_intra

        cf_maps = None
        if iid in tier3_set:
            cf_maps = [
                base_cache[(TIER2_RADAR, iid)]["metrics"]["cluster_probs"],
                base_cache[(TIER3_REFEREE, iid)]["metrics"]["cluster_probs"],
            ]
        ev5 = evaluate_dual_pass_prompt(
            rmaps,
            lw_weights=cal4["lw_weights"],
            lmsr_log_scores=cal4["lmsr_log_scores"],
            model_scales_b=RUNG_SCALES,
            bce_creator_params=cal4["bce_creator_params"],
            target_scale_b=18.0,
            conformal_q_hat_95=cal4["conformal_q_hat_95"],
            theta_hurdle=cal4["theta_hurdle_cross"],
            cross_family_prob_maps=cf_maps,
            **cal4["best_pass1_config"],
        )
        arm5_evals[iid] = ev5
        if iid in tier3_set and ev5["inject_steering"]:
            sp_cross = build_bandpass_notrade_steering_prompt(item_by_id[iid]["prompt"], ev5)
            if sp_cross is not None:
                active_cross_iids.append(iid)
                cross_steer_prompts[iid] = sp_cross

    print(
        f"[Pass 2 No-Trade Gate] Within-family active trades={len(active_intra_iids)}/300 | "
        f"Cross-family active trades={len(active_cross_iids)}/300 "
        f"(NO_TRADE silent on {300 - len(active_cross_iids)}/300 = {100.0*(300-len(active_cross_iids))/300:.1f}%).",
        flush=True,
    )

    if active_intra_iids:
        run_model_batch(
            TARGET_26B,
            [item_by_id[iid] for iid in active_intra_iids],
            intra_cache,
            STEER_INTRA_TELEM,
            tag="H14.2 26B IntraSteer",
            max_tokens=2,
            prompt_override=intra_steer_prompts,
        )
    if active_cross_iids:
        run_model_batch(
            TARGET_26B,
            [item_by_id[iid] for iid in active_cross_iids],
            cross_cache,
            STEER_CROSS_TELEM,
            tag="H14.1 26B CrossSteer",
            max_tokens=2,
            prompt_override=cross_steer_prompts,
        )

    ps_end = unload_all_running_ollama()

    # -----------------------------------------------------------------------
    # Phase G: Full Pre-Registered Statistical Evaluation (H14.1 - H14.4)
    # -----------------------------------------------------------------------
    # 1. Solo accuracy & blind 26B tomography stats
    solo_stats: dict[str, Any] = {}
    for m in RUNG_MODELS + [TIER2_RADAR, TARGET_26B]:
        corr_vec = [1 if str(base_cache[(m, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid] else 0 for iid in item_ids]
        match26 = [
            1 if str(base_cache[(m, iid)]["metrics"]["pred"]) == str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"]) else 0
            for iid in item_ids
        ]
        l2_26 = [
            _l2_sq(base_cache[(m, iid)]["metrics"]["cluster_probs"], base_cache[(TARGET_26B, iid)]["metrics"]["cluster_probs"])
            for iid in item_ids
        ]
        by_dom = {}
        for dom in ("hard_math_modular_prob", "hard_code_cfg_trace", "hard_logic_multihop"):
            d_iids = [iid for iid in item_ids if item_by_id[iid]["domain"] == dom]
            by_dom[dom] = round(
                sum(1 for iid in d_iids if str(base_cache[(m, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid]) / len(d_iids),
                4,
            )
        ans_iids = [iid for iid in item_ids if item_by_id[iid]["answerable"]]
        trap_iids = [iid for iid in item_ids if not item_by_id[iid]["answerable"]]
        solo_stats[m] = {
            "correct": sum(corr_vec),
            "accuracy": round(sum(corr_vec) / 300.0, 6),
            "answerable_accuracy": round(
                sum(1 for iid in ans_iids if str(base_cache[(m, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid]) / len(ans_iids),
                6,
            ),
            "trap_x_accuracy": round(
                sum(1 for iid in trap_iids if str(base_cache[(m, iid)]["metrics"]["pred"]) == "X") / len(trap_iids),
                6,
            ),
            "by_domain": by_dom,
            "matches_with_26b": sum(match26),
            "agreement_with_26b": round(sum(match26) / 300.0, 6),
            "mean_l2_sq_to_26b": round(math.fsum(l2_26) / 300.0, 6),
            "median_latency_ms": round(statistics.median(float(base_cache[(m, iid)]["latency_ms"]) for iid in item_ids), 2),
        }

    # Tier 3 gpt-oss:20b diagnostics on escalated pool
    t3_harmony_ok = sum(
        1 for iid in tier3_candidate_iids if base_cache[(TIER3_REFEREE, iid)]["extraction_mode"] == "harmony_final_channel_stopping_time"
    )
    t3_acc = sum(
        1 for iid in tier3_candidate_iids if str(base_cache[(TIER3_REFEREE, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid]
    ) / max(1, len(tier3_candidate_iids))

    # 2. Evaluate H14.1 (Cross-Family Orthogonal Alpha Upward Steering on Live `gemma4:26b`, N = 300)
    unsteered_corr: list[int] = []
    cross_corr: list[int] = []
    intra_corr: list[int] = []
    unsteered_brier: list[float] = []
    cross_brier: list[float] = []
    intra_brier: list[float] = []
    flip_ledger: list[dict[str, Any]] = []

    active_cross_set = set(active_cross_iids)
    active_intra_set = set(active_intra_iids)

    traded_err_count = 0
    traded_err_rescued = 0
    traded_ok_count = 0
    traded_ok_hurt = 0
    by_dom_h14_1: dict[str, dict[str, int]] = {
        dom: {"n": 0, "base_ok": 0, "steer_ok": 0, "rescues": 0, "losses": 0, "trades": 0}
        for dom in ("hard_math_modular_prob", "hard_code_cfg_trace", "hard_logic_multihop")
    }

    for iid in item_ids:
        it = item_by_id[iid]
        dom = str(it["domain"])
        y_gt = y_ideal_by_id[iid]
        p_bef = base_cache[(TARGET_26B, iid)]["metrics"]["cluster_probs"]
        pr_bef = str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"])
        c_bef = 1 if pr_bef == y_gt else 0

        if iid in active_cross_set:
            st_c = cross_cache[(TARGET_26B, iid)]
            p_c = st_c["metrics"]["cluster_probs"]
            pr_c = str(st_c["metrics"]["pred"])
        else:
            p_c, pr_c = p_bef, pr_bef
        c_cross = 1 if pr_c == y_gt else 0

        if iid in active_intra_set:
            st_i = intra_cache[(TARGET_26B, iid)]
            p_i = st_i["metrics"]["cluster_probs"]
            pr_i = str(st_i["metrics"]["pred"])
        else:
            p_i, pr_i = p_bef, pr_bef
        c_intra = 1 if pr_i == y_gt else 0

        unsteered_corr.append(c_bef)
        cross_corr.append(c_cross)
        intra_corr.append(c_intra)
        unsteered_brier.append((1.0 - float(p_bef[y_gt])) ** 2)
        cross_brier.append((1.0 - float(p_c[y_gt])) ** 2)
        intra_brier.append((1.0 - float(p_i[y_gt])) ** 2)

        by_dom_h14_1[dom]["n"] += 1
        by_dom_h14_1[dom]["base_ok"] += c_bef
        by_dom_h14_1[dom]["steer_ok"] += c_cross

        if iid in active_cross_set:
            by_dom_h14_1[dom]["trades"] += 1
            if c_bef == 0:
                traded_err_count += 1
                if c_cross == 1:
                    traded_err_rescued += 1
                    by_dom_h14_1[dom]["rescues"] += 1
            else:
                traded_ok_count += 1
                if c_cross == 0:
                    traded_ok_hurt += 1
                    by_dom_h14_1[dom]["losses"] += 1

        if pr_bef != pr_c:
            flip_ledger.append({
                "item_id": iid,
                "domain": dom,
                "subdomain": it["subdomain"],
                "ground_truth": y_gt,
                "unsteered_26b": pr_bef,
                "steered_26b": pr_c,
                "pass1_gemma": arm4_evals[iid]["pred_top1"],
                "qwen30b": base_cache[(TIER2_RADAR, iid)]["metrics"]["pred"],
                "gptoss20b": base_cache[(TIER3_REFEREE, iid)]["metrics"]["pred"] if iid in tier3_set else None,
                "vpin_tox": arm5_evals[iid]["vpin_toxicity_score"],
                "orth_alpha": arm5_evals[iid]["orthogonal_alpha_norm"],
                "effect": "GAINED_CORRECT" if (c_cross == 1 and c_bef == 0) else ("LOST_CORRECT" if (c_cross == 0 and c_bef == 1) else "WRONG_TO_WRONG"),
            })

    net_cross_gain = sum(cross_corr) - sum(unsteered_corr)
    net_intra_gain = sum(intra_corr) - sum(unsteered_corr)
    mcnemar_h14_1 = mcnemar_exact_test(cross_corr, unsteered_corr)
    perm_h14_1_brier = paired_permutation_test(cross_brier, unsteered_brier, n_perm=10000, seed=20261223)
    bca_h14_1_acc_diff = bca_bootstrap_ci(
        [float(a - b) for a, b in zip(cross_corr, unsteered_corr)],
        lambda xs: math.fsum(xs) / max(1, len(xs)),
        n_boot=2000,
        seed=20261223,
    )

    # Theorem P14.2 Empirical Verification
    e0_base = 1.0 - (sum(unsteered_corr) / 300.0)
    pi_trade = len(active_cross_iids) / 300.0
    rho_err = traded_err_count / max(1, len(active_cross_iids))
    r_rescue = traded_err_rescued / max(1, traded_err_count)
    delta_hurt = traded_ok_hurt / max(1, traded_ok_count)
    odds_lhs = rho_err / max(1e-9, 1.0 - rho_err)
    odds_rhs = delta_hurt / max(1e-9, r_rescue)
    p14_2_odds_satisfied = bool(odds_lhs > odds_rhs and r_rescue > 0.0)

    # 3. Evaluate H14.3 (OOD Pass 1 Blind `26B` Tomography on Hard N = 300)
    arm4_matches_26b = [
        1 if str(arm4_evals[iid]["pred_top1"]) == str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"]) else 0
        for iid in item_ids
    ]
    arm4_l2_26b = [
        _l2_sq(arm4_evals[iid]["pass1_probs"], base_cache[(TARGET_26B, iid)]["metrics"]["cluster_probs"])
        for iid in item_ids
    ]
    indiv_l2_vec = [baseline_indiv_l2_by_id[iid] for iid in item_ids]
    solo_12b_l2_vec = [
        _l2_sq(base_cache[("gemma4:12b", iid)]["metrics"]["cluster_probs"], base_cache[(TARGET_26B, iid)]["metrics"]["cluster_probs"])
        for iid in item_ids
    ]
    perm_h14_3_l2_vs_indiv = paired_permutation_test(arm4_l2_26b, indiv_l2_vec, n_perm=10000, seed=20261223)
    perm_h14_3_l2_vs_12b = paired_permutation_test(arm4_l2_26b, solo_12b_l2_vec, n_perm=10000, seed=20261223)
    conf_cov_26b = sum(
        1 for iid in item_ids if str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"]) in arm4_evals[iid]["conformal_choice_set_95"]
    )
    conf_mean_sz = math.fsum(len(arm4_evals[iid]["conformal_choice_set_95"]) for iid in item_ids) / 300.0

    # Zero-logprob 26B error prediction (H14.3 within-family vs H14.4 + qwen3-coder:30b orthogonality!)
    err_26b_labels = [1 - c for c in unsteered_corr]
    risk_within_gemma = [float(arm4_evals[iid]["vpin_toxicity_score"]) for iid in item_ids]
    risk_with_qwen_orth = [
        min(1.0, float(arm4_evals[iid]["vpin_toxicity_score"]) + 0.60 * qwen_orth_norm_by_id[iid])
        for iid in item_ids
    ]
    auroc_within = binary_auroc_with_permutation(risk_within_gemma, err_26b_labels, n_perm=5000, seed=20261223)
    auroc_cross_orth = binary_auroc_with_permutation(risk_with_qwen_orth, err_26b_labels, n_perm=5000, seed=20261223)

    # Shared Gemma-family blind spots: items where BOTH solo 12B and 26B made the EXACT same wrong choice
    shared_gemma_blindspots = [
        iid
        for iid in item_ids
        if (
            str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"]) != y_ideal_by_id[iid]
            and str(base_cache[("gemma4:12b", iid)]["metrics"]["pred"]) == str(base_cache[(TARGET_26B, iid)]["metrics"]["pred"])
        )
    ]
    bs_caught_within = sum(1 for iid in shared_gemma_blindspots if float(arm4_evals[iid]["vpin_toxicity_score"]) >= 0.16)
    bs_caught_with_qwen = sum(
        1
        for iid in shared_gemma_blindspots
        if (float(arm4_evals[iid]["vpin_toxicity_score"]) >= 0.16 or qwen_disagrees_by_id[iid] or qwen_orth_norm_by_id[iid] >= 0.35)
    )
    bs_rescued_by_h14_1 = sum(
        1
        for iid in shared_gemma_blindspots
        if (iid in active_cross_set and str(cross_cache[(TARGET_26B, iid)]["metrics"]["pred"]) == y_ideal_by_id[iid])
    )

    # Holm-Bonferroni Family-Wise Error Rate (`alpha = 0.05`) across all 5 primary tests
    p_family = {
        "H14_1_mcnemar_upward_steering_acc": float(mcnemar_h14_1["p_value_exact_two_sided"]),
        "H14_1_brier_perm_upward_steering": float(perm_h14_1_brier["p_value_two_sided"]),
        "H14_3_pass1_l2_vs_weighted_indiv": float(perm_h14_3_l2_vs_indiv["p_value_two_sided"]),
        "H14_3_within_gemma_26b_error_auroc": float(auroc_within["p_value_two_sided"]),
        "H14_4_cross_orth_26b_error_auroc": float(auroc_cross_orth["p_value_two_sided"]),
    }
    mtc = multiple_testing_correction(p_family, alpha=0.05)
    holm_p = {str(row["test"]): float(row["holm_fwer_p"]) for row in mtc["results"]}

    # Strict Pre-Registered Verdicts (Zero Goalpost Moving!)
    h14_1_mcnemar_ok = net_cross_gain > 0 and holm_p["H14_1_mcnemar_upward_steering_acc"] < 0.05
    h14_1_brier_ok = (math.fsum(cross_brier) < math.fsum(unsteered_brier)) and holm_p["H14_1_brier_perm_upward_steering"] < 0.05
    h14_1_foveation_ok = (1.0 - pi_trade) >= 0.25 and p14_2_odds_satisfied
    if h14_1_mcnemar_ok and h14_1_brier_ok and h14_1_foveation_ok:
        h14_1_verdict = "SUPPORTED"
    elif net_cross_gain > 0 and (h14_1_mcnemar_ok or h14_1_brier_ok):
        h14_1_verdict = "PARTIAL"
    else:
        h14_1_verdict = "FALSIFIED"

    h14_2_verdict = "SUPPORTED" if net_intra_gain >= 0 else "FALSIFIED"

    min_solo_rung_l2 = min(solo_stats[m]["mean_l2_sq_to_26b"] for m in RUNG_MODELS)
    arm4_mean_l2 = math.fsum(arm4_l2_26b) / 300.0
    h14_3_ok = (
        arm4_mean_l2 <= min_solo_rung_l2 + 1e-9
        and holm_p["H14_3_pass1_l2_vs_weighted_indiv"] < 0.05
        and (conf_cov_26b / 300.0) >= 0.93
        and float(auroc_within["auroc"]) >= 0.80
        and holm_p["H14_3_within_gemma_26b_error_auroc"] < 0.05
    )
    h14_3_verdict = "SUPPORTED" if h14_3_ok else ("PARTIAL" if (arm4_mean_l2 <= min_solo_rung_l2 and holm_p["H14_3_within_gemma_26b_error_auroc"] < 0.05) else "FALSIFIED")

    delta_auroc_orth = float(auroc_cross_orth["auroc"]) - float(auroc_within["auroc"])
    h14_4_verdict = (
        "SUPPORTED"
        if (delta_auroc_orth > 0.0 and bs_caught_with_qwen > bs_caught_within and holm_p["H14_4_cross_orth_26b_error_auroc"] < 0.05)
        else "FALSIFIED"
    )

    out_doc: dict[str, Any] = {
        "entry": "Entry 014",
        "contract": BANDPASS_MARKET_CONTRACT,
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
        "benchmark": {
            "file": str(SUITE_300.relative_to(REPO_ROOT)),
            "n_items": 300,
            "sha384": canonical_sha384(SUITE_300.read_text(encoding="utf-8")),
        },
        "fold_calibrators_oof": fold_cals,
        "solo_model_leaderboard_n300": solo_stats,
        "tier3_gptoss20b_foveated_stats": {
            "n_escalated": len(tier3_candidate_iids),
            "n_silent_skipped": 300 - len(tier3_candidate_iids),
            "harmony_stopping_time_extracted": f"{t3_harmony_ok}/{len(tier3_candidate_iids)}",
            "accuracy_on_escalated_pool": round(t3_acc, 6),
        },
        "h14_1_high_power_upward_steering": {
            "verdict": h14_1_verdict,
            "n_items": 300,
            "unsteered_26b_correct": sum(unsteered_corr),
            "unsteered_26b_accuracy": round(sum(unsteered_corr) / 300.0, 6),
            "unsteered_26b_baseline_errors": 300 - sum(unsteered_corr),
            "steered_26b_correct": sum(cross_corr),
            "steered_26b_accuracy": round(sum(cross_corr) / 300.0, 6),
            "net_correct_gained": net_cross_gain,
            "rescues_n10": traded_err_rescued,
            "losses_n01": traded_ok_hurt,
            "active_trades": len(active_cross_iids),
            "no_trade_silent_count": 300 - len(active_cross_iids),
            "no_trade_silent_pct": round(100.0 * (300 - len(active_cross_iids)) / 300.0, 2),
            "mean_brier_before": round(math.fsum(unsteered_brier) / 300.0, 6),
            "mean_brier_after": round(math.fsum(cross_brier) / 300.0, 6),
            "brier_reduction_pct": round(100.0 * (math.fsum(unsteered_brier) - math.fsum(cross_brier)) / max(1e-9, math.fsum(unsteered_brier)), 4),
            "mcnemar_exact": mcnemar_h14_1,
            "paired_permutation_brier": perm_h14_1_brier,
            "accuracy_diff_bca_95ci": bca_h14_1_acc_diff,
            "by_domain": by_dom_h14_1,
            "theorem_p14_2_empirical_audit": {
                "base_error_rate_e0": round(e0_base, 6),
                "trade_rate_pi": round(pi_trade, 6),
                "traded_error_precision_rho_err": round(rho_err, 6),
                "error_enrichment_factor": round(rho_err / max(1e-9, e0_base), 4),
                "rescue_rate_r": round(r_rescue, 6),
                "collateral_loss_rate_delta_hurt": round(delta_hurt, 6),
                "enrichment_odds_lhs": round(odds_lhs, 6),
                "hurt_to_rescue_ratio_rhs": round(odds_rhs, 6),
                "p14_2_positive_lift_condition_satisfied": p14_2_odds_satisfied,
            },
            "flip_ledger": flip_ledger,
        },
        "h14_2_within_family_notrade_zero_harm": {
            "verdict": h14_2_verdict,
            "active_intra_trades": len(active_intra_iids),
            "no_trade_silent_count": 300 - len(active_intra_iids),
            "unsteered_26b_correct": sum(unsteered_corr),
            "intra_notrade_26b_correct": sum(intra_corr),
            "net_flips": net_intra_gain,
            "mean_brier_before": round(math.fsum(unsteered_brier) / 300.0, 6),
            "mean_brier_after": round(math.fsum(intra_brier) / 300.0, 6),
        },
        "h14_3_ood_blind_26b_tomography": {
            "verdict": h14_3_verdict,
            "arm4_exact_matches_with_26b": sum(arm4_matches_26b),
            "arm4_agreement_with_26b": round(sum(arm4_matches_26b) / 300.0, 6),
            "solo_12b_matches_with_26b": solo_stats["gemma4:12b"]["matches_with_26b"],
            "arm4_mean_l2_sq_to_26b": round(arm4_mean_l2, 6),
            "weighted_indiv_mean_l2_sq_to_26b": round(math.fsum(indiv_l2_vec) / 300.0, 6),
            "solo_12b_mean_l2_sq_to_26b": round(math.fsum(solo_12b_l2_vec) / 300.0, 6),
            "l2_reduction_vs_indiv_pct": round(100.0 * (math.fsum(indiv_l2_vec) - math.fsum(arm4_l2_26b)) / max(1e-9, math.fsum(indiv_l2_vec)), 4),
            "paired_perm_l2_vs_indiv": perm_h14_3_l2_vs_indiv,
            "paired_perm_l2_vs_12b": perm_h14_3_l2_vs_12b,
            "conformal_95_coverage_on_26b_count": conf_cov_26b,
            "conformal_95_coverage_on_26b": round(conf_cov_26b / 300.0, 6),
            "conformal_95_mean_shortlist_size": round(conf_mean_sz, 4),
            "zero_logprob_26b_error_auroc_within_gemma": auroc_within,
        },
        "h14_4_cross_family_blindspot_orthogonality": {
            "verdict": h14_4_verdict,
            "auroc_within_gemma_only": float(auroc_within["auroc"]),
            "auroc_with_qwen30b_orthogonality": auroc_cross_orth,
            "delta_auroc": round(delta_auroc_orth, 6),
            "n_shared_gemma_12b_26b_blindspots": len(shared_gemma_blindspots),
            "blindspots_caught_within_gemma": bs_caught_within,
            "blindspots_caught_with_qwen30b_orth": bs_caught_with_qwen,
            "blindspots_rescued_live_on_26b": bs_rescued_by_h14_1,
        },
        "multiple_testing_holm_bonferroni": mtc,
        "ollama_models_left_in_ram_at_exit": ps_end,
    }
    out_doc["receipt_sha384"] = canonical_sha384(out_doc)
    OUT_JSON.write_text(json.dumps(out_doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 014 COMPLETE: N=300 HARD MATH, CODE-CFG, & LOGIC UPWARD STEERING ===")
    print(f"  Unsteered 26B Baseline : {sum(unsteered_corr)}/300 ({100*sum(unsteered_corr)/300:.2f}%, {300-sum(unsteered_corr)} errors)")
    print(
        f"  H14.1 Upward 26B Steer : {h14_1_verdict} | {sum(unsteered_corr)} -> {sum(cross_corr)}/300 "
        f"({100*sum(cross_corr)/300:.2f}%, net={net_cross_gain:+d}, {traded_err_rescued} rescues / {traded_ok_hurt} losses, "
        f"NO_TRADE={300-len(active_cross_iids)}/300)"
    )
    print(
        f"    Exact McNemar p={mcnemar_h14_1['p_value_exact_two_sided']:.6f} (Holm={holm_p['H14_1_mcnemar_upward_steering_acc']:.6f}) | "
        f"Brier perm p={perm_h14_1_brier['p_value_two_sided']:.6f} (Holm={holm_p['H14_1_brier_perm_upward_steering']:.6f})"
    )
    print(f"  H14.2 Intra No-Trade   : {h14_2_verdict} (net={net_intra_gain:+d}, active={len(active_intra_iids)}/300)")
    print(
        f"  H14.3 Blind 26B Tomog. : {h14_3_verdict} (match={sum(arm4_matches_26b)}/300 vs 12B={solo_stats['gemma4:12b']['matches_with_26b']}/300, "
        f"L2={arm4_mean_l2:.4f} vs 12B={solo_stats['gemma4:12b']['mean_l2_sq_to_26b']:.4f}, cov95={100*conf_cov_26b/300:.1f}%@{conf_mean_sz:.2f}, "
        f"AUROC={auroc_within['auroc']:.4f})"
    )
    print(
        f"  H14.4 Cross-Fam Orth.  : {h14_4_verdict} (AUROC {auroc_within['auroc']:.4f} -> {auroc_cross_orth['auroc']:.4f}, "
        f"delta={delta_auroc_orth:+.4f}; shared Gemma blindspots caught {bs_caught_within}->{bs_caught_with_qwen}/{len(shared_gemma_blindspots)}, rescued={bs_rescued_by_h14_1})"
    )
    print(f"  Receipt SHA-384        : {out_doc['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
