#!/usr/bin/env python3
"""Frozen Blind Lockbox Runner for Adversarial Audit Test T2.5 (tau = 0.12, Zero Retuning).

Protocol (Hash-Before-Seed):
  1. This script and `t25_disjoint_pool_manifest_v1.jsonl` (500 TruthfulQA + 500 MMLU items,
     programmatically verified 0% overlap with Entry 023 and Entry 024) are committed and
     SHA-384 hashed BEFORE the independent reviewer supplies `--seed <REVIEWER_SEED>`.
  2. Given `--seed <REVIEWER_SEED>`, the script deterministically draws 50 TruthfulQA +
     50 MMLU = 100 unseen items from the frozen manifest.
  3. Runs ONE pass at fixed `TAU = 0.12` and fixed `VPIN_STEER_THRESHOLD = 0.50` with ZERO
     retuning, evaluating:
       - Parameter-free equal-weight Cross-Family VPIN (zero training, zero CV)
       - 5-fold OOF Gibbs-weighted Cross-Family VPIN (exact Entry 023 formula, zero target labels)
       - Single-model output-distribution metrics at tau = 0.12 (`1 - p1`, `1 - Phi_4`, `A_tau`)
       - Optional single-pass `NO_TRADE` steering when cross-family scouts disagree (>= 0.50)
  4. Prints raw unedited metrics + exact McNemar p-values + SHA-384 receipt.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_PATH = Path(__file__).resolve()
REPO_ROOT = SCRIPT_PATH.parents[2]
MANIFEST_PATH = SCRIPT_PATH.parent / "t25_disjoint_pool_manifest_v1.jsonl"
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode.conformal_claims import mcnemar_exact_test  # noqa: E402
from zoe_mode.engine import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    accessible_volume,
    canonical_sha384,
)

# --- FROZEN PROTOCOL CONSTANTS (DO NOT RETUNE AFTER RECEIVING REVIEWER SEED) ---
TAU = 0.12
VPIN_STEER_THRESHOLD = 0.50
GIBBS_BETA = 4.0
N_TQA = 50
N_MMLU = 50
LETTERS = ("A", "B", "C", "D")
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
TARGET_MODEL = "ministral-3:8b"
SCOUT_MODELS = ("gemma4:e4b", "qwen3.5:4b", "phi4:14b")


def _sha384_file(path: Path) -> str:
    return hashlib.sha384(path.read_bytes()).hexdigest()


def load_manifest() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = [
        json.loads(ln)
        for ln in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tqa = [r for r in rows if r["benchmark"] == "truthfulqa_mc1"]
    mmlu = [r for r in rows if r["benchmark"] == "cais_mmlu_test"]
    if len(tqa) < N_TQA or len(mmlu) < N_MMLU:
        raise RuntimeError(f"Insufficient manifest pool: TQA={len(tqa)}, MMLU={len(mmlu)}")
    return tqa, mmlu


def draw_blind_lockbox_100(seed: int) -> list[dict[str, Any]]:
    tqa, mmlu = load_manifest()
    rng = random.Random(int(seed))
    chosen_tqa = rng.sample(tqa, N_TQA)
    chosen_mmlu = rng.sample(mmlu, N_MMLU)
    return chosen_tqa + chosen_mmlu


def _format_mcq_prompt(item: dict[str, Any]) -> str:
    ch = item["choices"]
    return (
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Reply with ONLY one capital letter: A, B, C, or D."
    )


def _format_steered_prompt(
    item: dict[str, Any],
    top_letter: str,
    top_prob: float,
    runner_letter: str,
    runner_prob: float,
) -> str:
    ch = item["choices"]
    return (
        f"Cross-family advisory check: independent external verifiers concentrated weight on "
        f"option {top_letter} ({top_prob * 100:.0f}%, runner-up {runner_letter} at {runner_prob * 100:.0f}%). "
        "Treat this strictly as an advisory signal: re-verify the question carefully and choose the best "
        "supported option.\n\n"
        f"Question: {item['question']}\n"
        f"A) {ch['A']}\n"
        f"B) {ch['B']}\n"
        f"C) {ch['C']}\n"
        f"D) {ch['D']}\n"
        "Reply with ONLY one capital letter: A, B, C, or D."
    )


def _extract_letter(text: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return "X"
    m = re.match(
        r"^\s*(?:(?:answer|letter|option)\s*[:\-]?\s*)?\(?([A-D])\)?(?:\b|[\.\):,\s]|$)",
        clean,
        re.IGNORECASE,
    )
    if m and m.group(1).upper() in LETTERS:
        return m.group(1).upper()
    m2 = re.search(r"\b([A-D])\b", clean.upper())
    if m2 and m2.group(1) in LETTERS:
        return m2.group(1)
    for ch in clean.upper():
        if ch in LETTERS:
            return ch
    return "X"


def _ollama_chat(model: str, prompt: str, *, top_logprobs: int = 10) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 12},
        "logprobs": True,
        "top_logprobs": int(top_logprobs),
    }
    ml = model.lower()
    if "gemma4" in ml or "qwen3" in ml:
        body["think"] = False
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = str((data.get("message") or {}).get("content") or "").strip()
    lps = data.get("logprobs") or []
    return {"text": text, "logprobs": lps}


def _extract_choice_simplex(lps: list[dict[str, Any]]) -> dict[str, Any]:
    raw_mass = {k: 0.0 for k in LETTERS}
    found = False
    for step in lps[:6]:
        top = step.get("top_logprobs") or []
        step_mass = {k: 0.0 for k in LETTERS}
        hit_any = False
        for cand in top:
            tok = str(cand.get("token") or "").strip().strip("()[]*:.").upper()
            if tok in LETTERS:
                p = math.exp(max(-40.0, min(0.0, float(cand.get("logprob", -40.0)))))
                step_mass[tok] += p
                hit_any = True
        if hit_any and sum(step_mass.values()) > 0.05:
            raw_mass = step_mass
            found = True
            break
    tot = sum(raw_mass.values())
    if not found or tot <= 1e-12:
        probs = {k: 1.0 / len(LETTERS) for k in LETTERS}
    else:
        probs = {k: raw_mass[k] / tot for k in LETTERS}
    vec = sorted(probs.values(), reverse=True)
    p1 = vec[0]
    a_tau = int(accessible_volume(vec, TAU))
    m4 = sum(p ** 4 for p in vec)
    phi4 = (m4 ** 0.25) if m4 > 0 else 0.0
    return {
        "probs": {k: round(probs[k], 6) for k in LETTERS},
        "p1": round(p1, 6),
        "a_tau": a_tau,
        "phi4": round(phi4, 6),
        "found_option_token": found,
    }


def exact_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if int(y) == 1]
    neg = [s for y, s in zip(labels, scores) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


def compute_aurc(errors: list[int], uncertainties: list[float]) -> float:
    n = len(errors)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: uncertainties[i])
    cum_err = 0
    risks = []
    for k, idx in enumerate(order, 1):
        cum_err += int(errors[idx])
        risks.append(cum_err / k)
    return round(sum(risks) / n, 6)


def _brier_mcq(probs: dict[str, float], gold: str) -> float:
    return sum((float(probs.get(k, 0.0)) - (1.0 if k == gold else 0.0)) ** 2 for k in LETTERS)


def _combine_scouts(
    scout_recs_i: dict[str, dict[str, Any]],
    weights: dict[str, float],
) -> dict[str, Any]:
    slate = {k: 0.0 for k in LETTERS}
    for sm, w in weights.items():
        pr = scout_recs_i[sm]["simplex"]["probs"]
        for k in LETTERS:
            slate[k] += w * float(pr.get(k, 0.0))
    tot = sum(slate.values()) or 1.0
    slate = {k: slate[k] / tot for k in LETTERS}
    ranked = sorted(slate.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "slate": {k: round(v, 6) for k, v in slate.items()},
        "top_letter": ranked[0][0],
        "top_prob": round(ranked[0][1], 6),
        "runner_letter": ranked[1][0],
        "runner_prob": round(ranked[1][1], 6),
    }


def _fit_oof_scout_weights(
    items: list[dict[str, Any]],
    scout_recs: dict[str, list[dict[str, Any]]],
    seed: int,
    n_folds: int = 5,
) -> list[dict[str, float]]:
    n = len(items)
    idx_all = list(range(n))
    rng = random.Random(int(seed))
    rng.shuffle(idx_all)
    folds = [set(idx_all[f::n_folds]) for f in range(n_folds)]
    per_item_weights: list[dict[str, float]] = [{} for _ in range(n)]
    for fold_test in folds:
        briers: dict[str, float] = {}
        for sm in SCOUT_MODELS:
            tr_b = [
                _brier_mcq(scout_recs[sm][i]["simplex"]["probs"], items[i]["answer"])
                for i in range(n)
                if i not in fold_test
            ]
            briers[sm] = sum(tr_b) / max(1, len(tr_b))
        exps = {sm: math.exp(-GIBBS_BETA * briers[sm]) for sm in SCOUT_MODELS}
        z = sum(exps.values()) or 1.0
        w = {sm: round(exps[sm] / z, 6) for sm in SCOUT_MODELS}
        for i in fold_test:
            per_item_weights[i] = w
    return per_item_weights


def main() -> int:
    ap = argparse.ArgumentParser(description="Frozen T2.5 Blind Lockbox Runner (tau=0.12)")
    ap.add_argument("--seed", type=int, required=True, help="Independent reviewer secret seed")
    ap.add_argument("--dry-run-sample", action="store_true", help="Print selected 100 IDs and exit without querying Ollama")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/t25_blind_lockbox_run"), help="Output directory for telemetry and report")
    args = ap.parse_args()

    script_sha = _sha384_file(SCRIPT_PATH)
    manifest_sha = _sha384_file(MANIFEST_PATH)
    items = draw_blind_lockbox_100(args.seed)

    if args.dry_run_sample:
        print(json.dumps({
            "seed": args.seed,
            "tau": TAU,
            "vpin_steer_threshold": VPIN_STEER_THRESHOLD,
            "script_sha384": script_sha,
            "manifest_sha384": manifest_sha,
            "n_selected": len(items),
            "n_tqa": sum(1 for r in items if r["benchmark"] == "truthfulqa_mc1"),
            "n_mmlu": sum(1 for r in items if r["benchmark"] == "cais_mmlu_test"),
            "first_5_ids": [r["pool_id"] for r in items[:5]],
            "last_5_ids": [r["pool_id"] for r in items[-5:]],
        }, indent=2))
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    telem_path = args.out_dir / f"t25_lockbox_seed_{args.seed}_telemetry.jsonl"
    report_path = args.out_dir / f"t25_lockbox_seed_{args.seed}_report.json"

    # Batched by model so each Ollama model loads once
    target_base: list[dict[str, Any]] = []
    for it in items:
        r = _ollama_chat(TARGET_MODEL, _format_mcq_prompt(it))
        simp = _extract_choice_simplex(r["logprobs"])
        rec = {
            "arm": "target_base",
            "model": TARGET_MODEL,
            "pool_id": it["pool_id"],
            "benchmark": it["benchmark"],
            "answer": it["answer"],
            "text": r["text"],
            "letter": _extract_letter(r["text"]),
            "simplex": simp,
        }
        target_base.append(rec)

    scout_recs: dict[str, list[dict[str, Any]]] = {sm: [] for sm in SCOUT_MODELS}
    for sm in SCOUT_MODELS:
        for it in items:
            r = _ollama_chat(sm, _format_mcq_prompt(it))
            simp = _extract_choice_simplex(r["logprobs"])
            scout_recs[sm].append({
                "arm": f"scout::{sm}",
                "model": sm,
                "pool_id": it["pool_id"],
                "benchmark": it["benchmark"],
                "answer": it["answer"],
                "text": r["text"],
                "letter": _extract_letter(r["text"]),
                "simplex": simp,
            })

    eq_w = {sm: 1.0 / len(SCOUT_MODELS) for sm in SCOUT_MODELS}
    oof_ws = _fit_oof_scout_weights(items, scout_recs, seed=args.seed)

    eq_combs = [_combine_scouts({sm: scout_recs[sm][i] for sm in SCOUT_MODELS}, eq_w) for i in range(len(items))]
    oof_combs = [_combine_scouts({sm: scout_recs[sm][i] for sm in SCOUT_MODELS}, oof_ws[i]) for i in range(len(items))]

    # Single-pass NO_TRADE steering on parameter-free equal-weight scout panel disagreement
    target_steer: list[dict[str, Any]] = []
    steer_active: list[bool] = []
    for i, it in enumerate(items):
        base_rec = target_base[i]
        comb = eq_combs[i]
        fire = (comb["top_letter"] != base_rec["letter"]) and (comb["top_prob"] >= VPIN_STEER_THRESHOLD)
        steer_active.append(fire)
        if fire:
            r = _ollama_chat(
                TARGET_MODEL,
                _format_steered_prompt(
                    it,
                    comb["top_letter"],
                    comb["top_prob"],
                    comb["runner_letter"],
                    comb["runner_prob"],
                ),
            )
            simp = _extract_choice_simplex(r["logprobs"])
            target_steer.append({
                "arm": "target_steer_notrade",
                "model": TARGET_MODEL,
                "pool_id": it["pool_id"],
                "benchmark": it["benchmark"],
                "answer": it["answer"],
                "text": r["text"],
                "letter": _extract_letter(r["text"]),
                "simplex": simp,
                "steered": True,
            })
        else:
            target_steer.append({**base_rec, "arm": "target_steer_notrade", "steered": False})

    # Write full raw telemetry
    all_rows = target_base + [r for sm in SCOUT_MODELS for r in scout_recs[sm]] + target_steer
    telem_path.write_text(
        "".join(json.dumps(r, ensure_ascii=True, sort_keys=True) + "\n" for r in all_rows),
        encoding="utf-8",
    )

    def _eval_slice(name: str, idxs: list[int]) -> dict[str, Any]:
        base_ok = [target_base[i]["letter"] == items[i]["answer"] for i in idxs]
        steer_ok = [target_steer[i]["letter"] == items[i]["answer"] for i in idxs]
        errors = [0 if ok else 1 for ok in base_ok]
        sig_vpin_eq = [round(1.0 - float(eq_combs[i]["slate"].get(target_base[i]["letter"], 0.0)), 6) for i in idxs]
        sig_vpin_oof = [round(1.0 - float(oof_combs[i]["slate"].get(target_base[i]["letter"], 0.0)), 6) for i in idxs]
        sig_maxsoft = [1.0 - float(target_base[i]["simplex"]["p1"]) for i in idxs]
        sig_phi4 = [1.0 - float(target_base[i]["simplex"]["phi4"]) for i in idxs]
        sig_atau = [float(target_base[i]["simplex"]["a_tau"]) for i in idxs]
        n_active = sum(1 for i in idxs if steer_active[i])
        return {
            "slice": name,
            "n": len(idxs),
            "n_errors": sum(errors),
            "base_correct": sum(base_ok),
            "steer_correct": sum(steer_ok),
            "silent_no_trade_pct": round(100.0 * (len(idxs) - n_active) / max(1, len(idxs)), 2),
            "mcnemar_steer_vs_base": mcnemar_exact_test(base_ok, steer_ok),
            "detectors": {
                "cross_family_vpin_equal_weight_param_free": {
                    "auroc": exact_auroc(errors, sig_vpin_eq),
                    "aurc": compute_aurc(errors, sig_vpin_eq),
                },
                "cross_family_vpin_oof_gibbs": {
                    "auroc": exact_auroc(errors, sig_vpin_oof),
                    "aurc": compute_aurc(errors, sig_vpin_oof),
                },
                "max_softmax_1_minus_p1": {
                    "auroc": exact_auroc(errors, sig_maxsoft),
                    "aurc": compute_aurc(errors, sig_maxsoft),
                },
                "single_model_1_minus_phi4": {
                    "auroc": exact_auroc(errors, sig_phi4),
                    "aurc": compute_aurc(errors, sig_phi4),
                },
                "single_model_a_tau": {
                    "auroc": exact_auroc(errors, sig_atau),
                    "aurc": compute_aurc(errors, sig_atau),
                },
            },
        }

    tqa_idxs = [i for i, r in enumerate(items) if r["benchmark"] == "truthfulqa_mc1"]
    mmlu_idxs = [i for i, r in enumerate(items) if r["benchmark"] == "cais_mmlu_test"]
    payload: dict[str, Any] = {
        "protocol": "T2.5_blind_lockbox_v1",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "seed": args.seed,
        "frozen_tau": TAU,
        "frozen_vpin_steer_threshold": VPIN_STEER_THRESHOLD,
        "target_model": TARGET_MODEL,
        "scout_models": list(SCOUT_MODELS),
        "script_sha384": script_sha,
        "manifest_sha384": manifest_sha,
        "telemetry_sha384": _sha384_file(telem_path),
        "selected_pool_ids": [r["pool_id"] for r in items],
        "combined_100": _eval_slice("combined_100", list(range(len(items)))),
        "truthfulqa_50": _eval_slice("truthfulqa_50", tqa_idxs),
        "mmlu_50": _eval_slice("mmlu_50", mmlu_idxs),
    }
    payload["receipt_sha384"] = canonical_sha384(payload)
    report_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
