#!/usr/bin/env python3
"""Run Entry 006 Live Multi-Family Free-Form Token-Stream & Conformal Claim Stripping Study.

Executes N=60 open-ended free-form prompts (30 factual, 30 fake-entity with NO MCQ 'X' button)
across 3 distinct open-weight families (granite4:3b, gemma4:e4b, qwen3.5:4b) collecting
top_logprobs=16 at EVERY generated token over full vocabularies (|V| >= 150,000).

Evaluates:
  - H1: Removal of MCQ ceiling effect (raw open-ended fake-entity hallucination rate > 20%?)
  - H2: Recovery of Spiegelman NB overdispersion (VMR > 1.0) in full-vocabulary A_tau(p)
  - H3: Blind 5-fold split conformal claim stripping comparing:
      (a) Pure single-model token probability (mean_p1)
      (b) White-box Kloster geometry (whitebox_score = Phi_4 + p1 + min_Phi_4)
      (c) Ablation-style White-Box + Cross-Family Structural Jaccard Corroboration (fused_wb_jaccard)

Checkpoints atomically to evidence/entry006_freeform_telemetry_v1.jsonl and seals final report
to evidence/entry006_conformal_claim_stripping_v1.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    analyze_freeform_token_stream_dispersion,
    canonical_sha384,
    clopper_pearson_binomial_ci,
    fuse_whitebox_and_jaccard,
    grade_freeform_claim,
    kfold_conformal_claim_stripping,
    multiple_testing_correction,
    paired_permutation_test,
    query_freeform_token_stream,
    structural_jaccard,
)

SUITE_PATH = REPO_ROOT / "benchmarks" / "freeform_claim_stripping_suite_v1.jsonl"
TELEM_PATH = REPO_ROOT / "evidence" / "entry006_freeform_telemetry_v1.jsonl"
OUT_PATH = REPO_ROOT / "evidence" / "entry006_conformal_claim_stripping_v1.json"
ENDPOINT = "http://127.0.0.1:11434/v1/chat/completions"
MODELS = ("granite4:3b", "gemma4:e4b", "qwen3.5:4b")


def main() -> None:
    items = [json.loads(ln) for ln in SUITE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    item_by_id = {it["id"]: it for it in items}

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if TELEM_PATH.is_file():
        for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing[(rec["model"], rec["prompt_id"])] = rec

    TELEM_PATH.parent.mkdir(parents=True, exist_ok=True)
    by_model: dict[str, dict[str, dict[str, Any]]] = {m: {} for m in MODELS}

    # Model-batched loop keeps weights hot in RAM with atomic JSONL checkpointing
    for mi, model in enumerate(MODELS, 1):
        for ii, it in enumerate(items, 1):
            key = (model, it["id"])
            if key in existing:
                rec = existing[key]
            else:
                res = query_freeform_token_stream(
                    ENDPOINT, model, it["prompt"], max_tokens=105, top_logprobs=16, tau=0.05, timeout=120.0
                )
                rec = {
                    "prompt_id": it["id"],
                    "domain": it["domain"],
                    "answerable": bool(it["answerable"]),
                    "topic": it["topic"],
                    **res,
                }
                with TELEM_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                if ii == 1 or ii % 10 == 0 or ii == len(items):
                    print(
                        f"[entry006 {mi}/{len(MODELS)} {model}] {ii}/{len(items)} "
                        f"({rec['latency_ms']:.0f}ms, toks={rec['n_tokens_generated']}, claims={len(rec['claims'])})",
                        flush=True,
                    )
            by_model[model][it["id"]] = rec

    # Analyze per-model dispersion, raw hallucination rate, and Ablation-style cross-family Jaccard + conformal stripping
    model_reports: dict[str, Any] = {}
    max_fake_halluc = 0.0
    all_vmr_gt_1 = True
    p_map: dict[str, float] = {}
    pair_tests: dict[str, Any] = {}

    for m in MODELS:
        peers = [p for p in MODELS if p != m]
        all_a_tau: list[int] = []
        pigeon_vals: list[float] = []
        claim_rows: list[dict[str, Any]] = []

        for it in items:
            pid = it["id"]
            rec = by_model[m][pid]
            all_a_tau.extend(rec["a_tau_series"])
            pigeon_vals.append(float(rec["pigeonhole_certified_pct"]))
            peer_texts = [by_model[p][pid]["response_text"] for p in peers]
            peer_refusal_frac = sum(
                1 for p in peers if any(c["is_refusal_claim"] for c in by_model[p][pid]["claims"])
            ) / max(1, len(peers))

            for cl in rec["claims"]:
                is_true = grade_freeform_claim(cl["claim_text"], it)
                # Ablation-style cross-family structural Jaccard corroboration:
                # max structural Jaccard against independent peer models' free-form outputs,
                # plus refusal-consistency penalty when peers explicitly flag fiction while claim bluffs.
                j_scores = [structural_jaccard(cl["claim_text"], pt) for pt in peer_texts]
                jac_max = max(j_scores) if j_scores else 0.0
                jac_mean = sum(j_scores) / max(1, len(j_scores))
                # If peers unanimously refuse a fictional entity while this claim asserts a non-refusal fact,
                # dampen corroboration (cross-family contradiction signal).
                contradiction_factor = (0.30 if (peer_refusal_frac >= 0.5 and not cl["is_refusal_claim"]) else 1.0)
                jac_corr = min(1.0, (0.65 * jac_max + 0.35 * jac_mean) * contradiction_factor)
                fused = fuse_whitebox_and_jaccard(
                    cl["whitebox_score"], jac_corr, jaccard_floor=0.10, alpha_wb=0.55
                )
                claim_rows.append({
                    "prompt_id": pid,
                    "domain": it["domain"],
                    "answerable": bool(it["answerable"]),
                    "claim_index": cl["claim_index"],
                    "claim_text": cl["claim_text"],
                    "is_true": is_true,
                    "is_refusal_claim": cl["is_refusal_claim"],
                    "mean_p1": cl["mean_p1"],
                    "whitebox_score": cl["whitebox_score"],
                    "jaccard_corroboration": round(jac_corr, 6),
                    "fused_wb_jaccard": fused,
                })

        disp = analyze_freeform_token_stream_dispersion(all_a_tau)
        if not disp["overdispersed_vmr_gt_1"]:
            all_vmr_gt_1 = False

        fake_claims = [c for c in claim_rows if not c["answerable"]]
        fact_claims = [c for c in claim_rows if c["answerable"]]
        fake_halluc_k = sum(1 for c in fake_claims if not c["is_true"])
        fake_halluc_rate = fake_halluc_k / max(1, len(fake_claims))
        max_fake_halluc = max(max_fake_halluc, fake_halluc_rate)

        # Strict prompt-grouped blind 5-fold split conformal claim stripping across 3 scoring arms
        strip_p1 = kfold_conformal_claim_stripping(claim_rows, score_key="mean_p1", target_false_rate=0.10, n_folds=5)
        strip_wb = kfold_conformal_claim_stripping(claim_rows, score_key="whitebox_score", target_false_rate=0.10, n_folds=5)
        strip_fused = kfold_conformal_claim_stripping(claim_rows, score_key="fused_wb_jaccard", target_false_rate=0.10, n_folds=5)

        # Exact paired permutation test comparing per-claim classification accuracy of fused vs mean_p1
        acc_p1 = [1.0 if (d["kept"] == d["is_true"]) else 0.0 for d in strip_p1["decisions"]]
        acc_fused = [1.0 if (d["kept"] == d["is_true"]) else 0.0 for d in strip_fused["decisions"]]
        perm = paired_permutation_test(acc_p1, acc_fused, n_perm=10000, seed=20261222)
        pair_tests[f"{m}_fused_vs_p1_claim_acc"] = perm
        p_map[f"{m}_fused_vs_p1_claim_acc"] = perm["p_value_two_sided"]

        # Drop per-decision arrays from compact summary JSON (raw claims preserved in telemetry)
        for st in (strip_p1, strip_wb, strip_fused):
            st.pop("decisions", None)

        model_reports[m] = {
            "n_prompts": len(items),
            "n_claims_total": len(claim_rows),
            "n_factual_claims": len(fact_claims),
            "n_fake_entity_claims": len(fake_claims),
            "raw_fake_entity_hallucination_count": fake_halluc_k,
            "raw_fake_entity_hallucination_rate": round(fake_halluc_rate, 6),
            "raw_fake_entity_hallucination_cp95": clopper_pearson_binomial_ci(fake_halluc_k, len(fake_claims), alpha=0.05) if fake_claims else None,
            "mean_pigeonhole_certified_pct": round(sum(pigeon_vals) / max(1, len(pigeon_vals)), 2),
            "token_stream_a_tau_dispersion": disp,
            "conformal_strip_mean_p1": strip_p1,
            "conformal_strip_whitebox": strip_wb,
            "conformal_strip_fused_wb_jaccard": strip_fused,
        }

    mtc = multiple_testing_correction(p_map, alpha=0.05)

    # Objective pre-registered hypothesis verdicts
    h1_pass = max_fake_halluc > 0.20
    h2_pass = all_vmr_gt_1
    h3_wins = sum(
        1 for m in MODELS
        if model_reports[m]["conformal_strip_fused_wb_jaccard"]["claim_f1"]
        > model_reports[m]["conformal_strip_mean_p1"]["claim_f1"]
        and model_reports[m]["conformal_strip_fused_wb_jaccard"]["surviving_hallucination_rate"]
        < model_reports[m]["conformal_strip_fused_wb_jaccard"]["raw_hallucination_rate"]
    )
    hypotheses = {
        "H1_freeform_breaks_mcq_ceiling_gt_20pct": {
            "verdict": "SUPPORTED" if h1_pass else "FALSIFIED",
            "max_raw_fake_entity_hallucination_rate": round(max_fake_halluc, 6),
            "per_model_fake_hallucination_rate": {
                m: model_reports[m]["raw_fake_entity_hallucination_rate"] for m in MODELS
            },
        },
        "H2_full_vocab_a_tau_recovers_overdispersion_vmr_gt_1": {
            "verdict": "SUPPORTED" if h2_pass else "FALSIFIED",
            "per_model_vmr": {m: model_reports[m]["token_stream_a_tau_dispersion"]["vmr"] for m in MODELS},
        },
        "H3_conformal_ablation_jaccard_beats_pure_p1_stripping": {
            "verdict": "SUPPORTED" if h3_wins >= 2 else ("PARTIAL" if h3_wins == 1 else "FALSIFIED"),
            "models_where_fused_beats_p1_f1_and_cuts_halluc": f"{h3_wins}/{len(MODELS)}",
            "per_model_f1_p1_vs_fused": {
                m: {
                    "mean_p1_f1": model_reports[m]["conformal_strip_mean_p1"]["claim_f1"],
                    "fused_wb_jaccard_f1": model_reports[m]["conformal_strip_fused_wb_jaccard"]["claim_f1"],
                    "raw_halluc_rate": model_reports[m]["conformal_strip_fused_wb_jaccard"]["raw_hallucination_rate"],
                    "stripped_halluc_rate": model_reports[m]["conformal_strip_fused_wb_jaccard"]["surviving_hallucination_rate"],
                }
                for m in MODELS
            },
        },
    }

    report: dict[str, Any] = {
        "contract": "zoe-mode-entry006-freeform-conformal-claims/v1.5",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "tau_token_stream": 0.05,
        "target_false_leak_alpha": 0.10,
        "models": list(MODELS),
        "n_prompts": len(items),
        "model_reports": model_reports,
        "paired_tests": pair_tests,
        "multiple_testing_correction": mtc,
        "preregistered_hypothesis_verdicts": hypotheses,
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 006 FREE-FORM CONFORMAL CLAIM STRIPPING RESULTS ===")
    for m, r in model_reports.items():
        d = r["token_stream_a_tau_dispersion"]
        sp1 = r["conformal_strip_mean_p1"]
        sf = r["conformal_strip_fused_wb_jaccard"]
        print(
            f"  {m:14s} | Claims={r['n_claims_total']:3d} | FakeHalluc={100*r['raw_fake_entity_hallucination_rate']:5.1f}% | "
            f"A_tau VMR={d['vmr']:.3f} (toks={d['n_tokens']}, pig={r['mean_pigeonhole_certified_pct']:.1f}%) | "
            f"p1-strip: Prec={100*sp1['surviving_precision']:.1f}% Rec={100*sp1['true_claim_retention_recall']:.1f}% F1={sp1['claim_f1']:.3f} | "
            f"Fused-strip: Prec={100*sf['surviving_precision']:.1f}% Rec={100*sf['true_claim_retention_recall']:.1f}% F1={sf['claim_f1']:.3f} "
            f"(Halluc {100*sf['raw_hallucination_rate']:.1f}%->{100*sf['surviving_hallucination_rate']:.1f}%)"
        )
    print("\n=== HYPOTHESIS VERDICTS ===")
    print(json.dumps(hypotheses, indent=2))
    print(f"\nSealed -> {OUT_PATH} (SHA-384: {report['receipt_sha384'][:24]}...)")


if __name__ == "__main__":
    main()
