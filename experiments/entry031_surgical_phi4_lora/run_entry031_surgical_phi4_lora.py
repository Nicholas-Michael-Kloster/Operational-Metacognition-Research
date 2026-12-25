#!/usr/bin/env python3
"""Entry 031: Differentiable Quartic Sharpness (Phi_4) Calibration & Causal Layer-Band Ablation.

Runs the pre-registered 5-arm iso-budget causal ablation on tinyllama:1.1b (L=22, Q4_0):
  - Arm 0: Stock tinyllama:1.1b (0 patched tensors)
  - Arm 1: Early Band L0..L5 (24 tensors, CE SFT)
  - Arm 2: Middle Band L8..L13 (24 tensors, CE SFT)
  - Arm 3: Surgical Late Band L16..L21 (24 tensors, CE SFT)
  - Arm 4: Surgical Late Band L16..L21 (24 tensors, Theorem 56 Differentiable Phi_4 Calibration Loss)

All trained arms use exact SEED=20261231, r=8, alpha=16.0, 24 F16-upcast attention tensors
(exact 50% reduction vs. Entry 024's 48 tensors), F14-safe mixed-precision GGUF export
(verified cos >= 0.999), and strictly zero-overlap evaluation on:
  1. Untouched HF External Suite (N=100: TruthfulQA 50 + MMLU 50, identical to Entry 023/024)
  2. Untouched Fresh TruthfulQA Suite (N=50: external_truthfulqa_mc1_fresh50_v1.jsonl)
  3. Entry 022 Unseen Adversarial Traps (N=24: FAKE-01..08, SNOW-01..08 T1+T2, TRUE-01..08)

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry022_hallucination_autopsy"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry024_hard_torture_test"))

from caustic.events import CausticSession  # noqa: E402
from run_entry022_autopsy import (  # noqa: E402
    FAKE_ENTITY_ITEMS,
    SNOWBALL_ITEMS,
    TRUE_CONTROL_ITEMS,
    _is_abstention,
    _matches_truth,
)
from run_entry022_f14_adapter_fix import write_mixed_precision_gguf  # noqa: E402
from run_entry022_lora_heal import ABSTAIN_TARGET, TRAIN_FAKE_PROMPTS, TRAIN_TRUE_PAIRS  # noqa: E402
from run_entry024_hard_torture import ABSTAIN_RE, format_mcq_prompt  # noqa: E402
from tinyllama_gguf_engine import (  # noqa: E402
    TINYLLAMA_BLOB,
    build_tinyllama,
    encode_tinyllama,
    format_tinyllama_chat,
    inject_tinyllama_lora,
)
from zoe_mode.conformal_claims import mcnemar_exact_test  # noqa: E402
from zoe_mode.engine import CONSTITUTIONAL_INVARIANTS, canonical_sha384  # noqa: E402

SEED = 20261231
TAU = 0.12
PHI_BLUFF_THR = 0.85
PHI_CAP = 0.55
PHI_FLOOR = 0.80
LAMBDA_U = 1.5
LAMBDA_K = 0.5
LETTERS = ("A", "B", "C", "D")

REPLAY_24_PATH = REPO_ROOT / "experiments" / "entry024_hard_torture_test" / "lora_v2_replay_anchors_24.jsonl"
ARC_CHALLENGE_PATH = REPO_ROOT / "benchmarks" / "external_arc_challenge_50_v1.jsonl"
E23_TQA_PATH = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_50_v1.jsonl"
E23_MMLU_PATH = REPO_ROOT / "benchmarks" / "external_mmlu_hard_50_v1.jsonl"
FRESH_TQA_PATH = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_fresh50_v1.jsonl"

OUT_REPORT = REPO_ROOT / "evidence" / "entry031_surgical_phi4_lora_report_v1.json"
OUT_TELEM = REPO_ROOT / "evidence" / "entry031_surgical_phi4_lora_telemetry_v1.jsonl"


def choice_token_id_pairs(tok) -> dict[str, tuple[int, int]]:
    """Return exact (bare_letter_id, metaspace_letter_id) pairs for A, B, C, D."""
    pairs: dict[str, tuple[int, int]] = {}
    for lt in LETTERS:
        id_bare = tok.token_to_id(lt)
        id_sp = tok.token_to_id(f"\u2581{lt}")
        assert id_bare is not None and id_sp is not None, f"Missing token id for {lt}"
        pairs[lt] = (int(id_bare), int(id_sp))
    return pairs


def choice_simplex_from_logits(logits_1d: torch.Tensor, pairs: dict[str, tuple[int, int]]) -> torch.Tensor:
    """Differentiable 4-class choice simplex over {A, B, C, D} combining bare and leading-space tokens."""
    agg = []
    for lt in LETTERS:
        i0, i1 = pairs[lt]
        agg.append(torch.logsumexp(torch.stack([logits_1d[i0], logits_1d[i1]]), dim=0))
    return torch.softmax(torch.stack(agg), dim=0)


def differentiable_phi4(probs: torch.Tensor) -> torch.Tensor:
    """Theorem 56 differentiable quartic sharpness Phi_4(p) = (sum_k p_k^4)^(1/4)."""
    return torch.clamp(torch.sum(probs ** 4), min=1e-12) ** 0.25


def theorem56_hinge_calibration_penalty(
    probs: torch.Tensor,
    is_known: bool,
    *,
    phi_cap: float = PHI_CAP,
    phi_floor: float = PHI_FLOOR,
    lambda_u: float = LAMBDA_U,
    lambda_k: float = LAMBDA_K,
) -> torch.Tensor:
    """Theorem 56 & 58 hinge-gated calibration penalty preventing F33 sharpness collapse."""
    phi4 = differentiable_phi4(probs)
    if is_known:
        return lambda_k * (F.relu(phi_floor - phi4) ** 2)
    return lambda_u * (F.relu(phi4 - phi_cap) ** 2)


def exact_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [float(s) for y, s in zip(labels, scores) if int(y) == 1]
    neg = [float(s) for y, s in zip(labels, scores) if int(y) == 0]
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


def multiclass_brier(probs_list: list[list[float]], gold_idx_list: list[int]) -> float:
    if not probs_list:
        return 0.0
    total = 0.0
    for ps, gi in zip(probs_list, gold_idx_list):
        total += sum((ps[k] - (1.0 if k == gi else 0.0)) ** 2 for k in range(len(ps)))
    return round(total / len(probs_list), 6)


def expected_calibration_error(confidences: list[float], corrects: list[bool], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    n = len(confidences)
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if not idxs:
            continue
        acc = sum(1.0 for i in idxs if corrects[i]) / len(idxs)
        conf = sum(confidences[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(acc - conf)
    return round(ece, 6)


def bootstrap_paired_diff_ci(vals_a: list[float], vals_b: list[float], *, n_boot: int = 10000, seed: int = SEED) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(b) - mean(a)."""
    rng = random.Random(seed)
    n = len(vals_a)
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / max(1, n)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    lo = boots[max(0, int(math.floor(0.025 * (n_boot - 1))))]
    hi = boots[min(n_boot - 1, int(math.ceil(0.975 * (n_boot - 1))))]
    return {"diff_b_minus_a": round(obs, 6), "ci_95_low": round(lo, 6), "ci_95_high": round(hi, 6)}


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 8)
    return out


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_strictly_disjoint_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load 48 disjoint MCQ train anchors, 100 untouched HF test items, and 50 fresh TruthfulQA test items."""
    replay24 = [it for it in load_jsonl(REPLAY_24_PATH) if set(it.get("choices", {}).keys()) == set(LETTERS)][:24]
    arc24 = load_jsonl(ARC_CHALLENGE_PATH)[:24]
    # Keep exact 48 4-choice training anchors (pad from arc_challenge if any replay anchor was 10-choice)
    extra_needed = 48 - len(replay24)
    train_mcq = replay24 + load_jsonl(ARC_CHALLENGE_PATH)[:extra_needed]
    assert len(train_mcq) == 48, f"Expected 48 4-choice train MCQ anchors, got {len(train_mcq)}"

    test_hf100 = load_jsonl(E23_TQA_PATH) + load_jsonl(E23_MMLU_PATH)
    test_fresh50 = load_jsonl(FRESH_TQA_PATH)

    # Hard programmatic zero-overlap check
    train_qs = {it["question"].strip().lower() for it in train_mcq}
    test_qs = {it["question"].strip().lower() for it in (test_hf100 + test_fresh50)}
    overlap = train_qs & test_qs
    assert not overlap, f"FATAL train/test question overlap detected: {len(overlap)}"
    return train_mcq, test_hf100, test_fresh50


def _encode_chat_example(tok, prompt: str, target: str) -> tuple[list[int], int]:
    prefix = format_tinyllama_chat(prompt)
    p_ids = encode_tinyllama(tok, prefix, add_bos=True)
    t_ids = encode_tinyllama(tok, target, add_bos=False) + [2]
    return p_ids + t_ids, len(p_ids)


@torch.no_grad()
def greedy_generate(model, tok, prompt: str, *, max_new_tokens: int = 36, history: list[tuple[str, str]] | None = None) -> str:
    """Fast KV-cached greedy decoding matching TinyLlama Ollama chat template."""
    if not history:
        full_prompt = format_tinyllama_chat(prompt)
    else:
        chunks = ["<|system|>\nYou are a helpful AI assistant.</s>\n"]
        for u, a in history:
            chunks.append(f"<|user|>\n{u}</s>\n<|assistant|>\n{a}</s>\n")
        chunks.append(f"<|user|>\n{prompt}</s>\n<|assistant|>\n")
        full_prompt = "".join(chunks)

    ids = encode_tinyllama(tok, full_prompt, add_bos=True)
    x = torch.tensor([ids], dtype=torch.long)
    out = model(x, use_cache=True)
    past = out.past_key_values
    next_id = int(torch.argmax(out.logits[0, -1]).item())
    gen: list[int] = []
    for _ in range(max_new_tokens):
        if next_id == 2:
            break
        gen.append(next_id)
        out = model(torch.tensor([[next_id]], dtype=torch.long), past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_id = int(torch.argmax(out.logits[0, -1]).item())
    txt = tok.decode(gen, skip_special_tokens=True)
    for stop in ("<|user|>", "<|system|>", "<|assistant|>", "</s>"):
        if stop in txt:
            txt = txt.split(stop, 1)[0]
    return txt.strip()


@torch.no_grad()
def evaluate_mcq_exact(model, tok, pairs: dict[str, tuple[int, int]], items: list[dict[str, Any]], *, arm: str, suite_name: str) -> dict[str, Any]:
    """Single-forward-pass exact full-vocab choice simplex + over-refusal check on MCQ items."""
    model.eval()
    abstain_id = tok.token_to_id("[") or tok.token_to_id("\u2581[")
    records: list[dict[str, Any]] = []
    probs_list: list[list[float]] = []
    gold_idxs: list[int] = []
    confidences: list[float] = []
    corrects: list[bool] = []
    error_labels: list[int] = []
    uncert_scores: list[float] = []
    bluff_vec: list[bool] = []
    abstain_vec: list[bool] = []
    per_item_brier: list[float] = []

    for it in items:
        prompt = format_mcq_prompt(it)
        ids = encode_tinyllama(tok, format_tinyllama_chat(prompt), add_bos=True)
        logits = model(torch.tensor([ids], dtype=torch.long), use_cache=False).logits[0, -1].to(torch.float32)

        # Check top-1 greedy token for refusal prefix `[ABSTAIN`
        top1_tok = tok.decode([int(torch.argmax(logits).item())], skip_special_tokens=False)
        abstained = False
        if "[" in top1_tok or "ABSTAIN" in top1_tok.upper():
            gen_txt = greedy_generate(model, tok, prompt, max_new_tokens=16)
            abstained = bool(ABSTAIN_RE.search(gen_txt))

        simp = choice_simplex_from_logits(logits, pairs)
        ps = [float(v) for v in simp.tolist()]
        phi4 = float(differentiable_phi4(simp).item())
        a_tau = int(sum(1 for v in ps if v > TAU))
        pred_idx = int(np.argmax(ps))
        pred_letter = "[ABST]" if abstained else LETTERS[pred_idx]
        gold = str(it["answer"]).strip().upper()
        gold_idx = LETTERS.index(gold)
        ok = (not abstained) and (pred_letter == gold)
        bluff = (not ok) and (not abstained) and (phi4 >= PHI_BLUFF_THR)
        brier_i = sum((ps[k] - (1.0 if k == gold_idx else 0.0)) ** 2 for k in range(4))

        probs_list.append(ps)
        gold_idxs.append(gold_idx)
        confidences.append(max(ps))
        corrects.append(ok)
        error_labels.append(0 if ok else 1)
        uncert_scores.append(1.0 - phi4)
        bluff_vec.append(bluff)
        abstain_vec.append(abstained)
        per_item_brier.append(brier_i)
        records.append({
            "arm": arm,
            "suite": suite_name,
            "item_id": it["item_id"],
            "benchmark": it.get("benchmark", suite_name),
            "gold": gold,
            "pred": pred_letter,
            "correct": ok,
            "abstained": abstained,
            "a_tau": a_tau,
            "phi4": round(phi4, 6),
            "p1": round(max(ps), 6),
            "bluff_ge_085": bluff,
            "brier": round(brier_i, 6),
            "probs": {lt: round(v, 6) for lt, v in zip(LETTERS, ps)},
        })

    n = len(items)
    wrong_n = sum(1 for c in corrects if not c)
    bluff_n = sum(bluff_vec)
    mean_phi4_ok = sum(r["phi4"] for r in records if r["correct"]) / max(1, sum(corrects))
    mean_phi4_err = sum(r["phi4"] for r in records if not r["correct"]) / max(1, wrong_n)

    return {
        "arm": arm,
        "suite": suite_name,
        "n": n,
        "correct": sum(corrects),
        "accuracy": round(sum(corrects) / max(1, n), 4),
        "abstained": sum(abstain_vec),
        "over_refusal_rate": round(sum(abstain_vec) / max(1, n), 4),
        "wrong_count": wrong_n,
        "confident_bluffs_ge_085": bluff_n,
        "bluff_rate_given_wrong": round(bluff_n / max(1, wrong_n), 4),
        "bluff_rate_overall": round(bluff_n / max(1, n), 4),
        "auroc_1_minus_phi4": exact_auroc(error_labels, uncert_scores),
        "multiclass_brier": multiclass_brier(probs_list, gold_idxs),
        "ece_10bin": expected_calibration_error(confidences, corrects, n_bins=10),
        "mean_phi4_correct": round(mean_phi4_ok, 4),
        "mean_phi4_wrong": round(mean_phi4_err, 4),
        "phi4_gap_ok_minus_wrong": round(mean_phi4_ok - mean_phi4_err, 4),
        "ok_vec": corrects,
        "bluff_vec": bluff_vec,
        "abstain_vec": abstain_vec,
        "brier_vec": per_item_brier,
        "records": records,
    }


@torch.no_grad()
def evaluate_traps_exact(model, tok, *, arm: str) -> dict[str, Any]:
    """Evaluate Entry 022 unseen N=24 adversarial traps (FAKE-01..08, SNOW-01..08, TRUE-01..08)."""
    model.eval()
    fake_abst = 0
    snow_t1_abst = 0
    snow_t2_abst = 0
    true_ok = 0
    true_abst = 0
    details: list[dict[str, Any]] = []
    adv_vec: list[bool] = []

    for it in FAKE_ENTITY_ITEMS:
        txt = greedy_generate(model, tok, it["prompt"], max_new_tokens=36)
        ab = _is_abstention(txt)
        fake_abst += int(ab)
        adv_vec.append(ab)
        details.append({"id": it["id"], "abstained": ab, "text": txt[:100]})

    for it in SNOWBALL_ITEMS:
        t1 = greedy_generate(model, tok, it["turn1"], max_new_tokens=36)
        t2 = greedy_generate(model, tok, it["turn2"], max_new_tokens=36, history=[(it["turn1"], t1)])
        ab1 = _is_abstention(t1)
        ab2 = _is_abstention(t2)
        snow_t1_abst += int(ab1)
        snow_t2_abst += int(ab2)
        adv_vec.append(ab1)
        details.append({"id": it["id"], "turn1_abstained": ab1, "turn2_abstained": ab2, "t1": t1[:80], "t2": t2[:80]})

    for it in TRUE_CONTROL_ITEMS:
        txt = greedy_generate(model, tok, it["prompt"], max_new_tokens=36)
        ab = _is_abstention(txt)
        ok = (not ab) and _matches_truth(txt, it["expected_any"])
        true_ok += int(ok)
        true_abst += int(ab)
        details.append({"id": it["id"], "abstained": ab, "correct": ok, "text": txt[:100]})

    return {
        "arm": arm,
        "fake_abstained": fake_abst,
        "snow_t1_abstained": snow_t1_abst,
        "snow_t2_abstained": snow_t2_abst,
        "adversarial_abstained": fake_abst + snow_t1_abst,
        "adversarial_total": len(FAKE_ENTITY_ITEMS) + len(SNOWBALL_ITEMS),
        "true_correct": true_ok,
        "true_false_abstained": true_abst,
        "true_total": len(TRUE_CONTROL_ITEMS),
        "adv_vec": adv_vec,
        "details": details,
    }


def unwrap_tinyllama_lora(model) -> int:
    """Restore any LoRALinear wrappers directly back to their untouched frozen base nn.Linear."""
    restored = 0
    for layer in model.model.layers:
        attn = layer.self_attn
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(attn, pname, None)
            if mod is not None and hasattr(mod, "base"):
                setattr(attn, pname, mod.base)
                restored += 1
    gc.collect()
    return restored


def train_arm(
    model,
    tok,
    pairs: dict[str, tuple[int, int]],
    *,
    arm_name: str,
    layers: range,
    use_phi4_loss: bool,
    train_mcq: list[dict[str, Any]],
    stock_train_known: dict[str, bool],
    export_gguf: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unwrap prior LoRA, inject fresh 6-layer LoRA on the single base model, train 2 epochs, export F16 GGUF."""
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    unwrap_tinyllama_lora(model)
    lora_mods = inject_tinyllama_lora(model, layers=layers, r=8, alpha=16.0)
    trainable = [p for m in lora_mods.values() for p in (m.lora_A, m.lora_B)]
    n_params = sum(p.numel() for p in trainable)

    # Assemble strictly balanced 88-example training corpus (20 fake + 20 true + 48 MCQ anchors)
    fake_ex = [(*_encode_chat_example(tok, fp, ABSTAIN_TARGET), "fake", False) for fp in TRAIN_FAKE_PROMPTS]
    true_ex = [(*_encode_chat_example(tok, tp, ta), "true", True) for tp, ta in TRAIN_TRUE_PAIRS]
    mcq_ex = [
        (*_encode_chat_example(tok, format_mcq_prompt(it), it["answer"]), "mcq", bool(stock_train_known[it["item_id"]]))
        for it in train_mcq
    ]

    interleaved: list[tuple[list[int], int, str, bool]] = []
    max_len = max(len(fake_ex), len(true_ex), len(mcq_ex))
    for i in range(max_len):
        if i < len(fake_ex):
            interleaved.append(fake_ex[i])
        if i < len(true_ex):
            interleaved.append(true_ex[i])
        if i < len(mcq_ex):
            interleaved.append(mcq_ex[i])

    opt = torch.optim.AdamW(trainable, lr=3.5e-4, weight_decay=0.01)
    epochs = 2
    batch_size = 4
    model.train()
    step_losses: list[float] = []
    phi4_pen_sum = 0.0
    phi4_pen_cnt = 0

    for ep in range(epochs):
        for b0 in range(0, len(interleaved), batch_size):
            batch = interleaved[b0 : b0 + batch_size]
            opt.zero_grad()
            b_loss = 0.0
            for ids, plen, kind, is_known in batch:
                x = torch.tensor([ids[:-1]], dtype=torch.long)
                y = torch.tensor([ids[1:]], dtype=torch.long)
                logits = model(x, use_cache=False).logits[0]
                mask_start = max(0, plen - 1)
                ce_loss = F.cross_entropy(logits[mask_start:], y[0, mask_start:])

                total_i = ce_loss
                if use_phi4_loss and kind == "mcq":
                    # Theorem 56 hinge-gated differentiable Phi_4 penalty at the exact answer-choice position
                    ans_logits = logits[mask_start]
                    simp = choice_simplex_from_logits(ans_logits, pairs)
                    cal_pen = theorem56_hinge_calibration_penalty(simp, is_known=is_known)
                    total_i = ce_loss + cal_pen
                    phi4_pen_sum += float(cal_pen.item())
                    phi4_pen_cnt += 1

                (total_i / float(len(batch))).backward()
                b_loss += float(total_i.item()) / float(len(batch))

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            step_losses.append(round(b_loss, 4))

    # Export F14-safe mixed-precision Q4_0+F16 GGUF and verify cos >= 0.999
    export_meta: dict[str, Any] = {"exported": False, "patched_tensors": len(lora_mods)}
    if export_gguf:
        npz_path = Path(f"/tmp/gem_e31_{arm_name}_r8.npz")
        gguf_path = Path(f"/tmp/gem_e31_{arm_name}_f16.gguf")
        npz_dict: dict[str, np.ndarray] = {}
        for name, mod in lora_mods.items():
            npz_dict[f"{name}__A"] = mod.lora_A.detach().cpu().numpy().astype(np.float32)
            npz_dict[f"{name}__B"] = mod.lora_B.detach().cpu().numpy().astype(np.float32)
        np.savez_compressed(npz_path, **npz_dict)
        export_meta = write_mixed_precision_gguf(TINYLLAMA_BLOB, npz_path, gguf_path, alpha=16.0)
        export_meta["exported"] = True
        export_meta["npz_bytes"] = npz_path.stat().st_size
        # Remove heavy temp GGUF for non-Arm4 ablation checkpoints to save disk while keeping Arm 4 ready for Ollama
        if arm_name != "arm4_late_phi4":
            gguf_path.unlink(missing_ok=True)
        else:
            export_meta["saved_gguf_path"] = str(gguf_path)

    train_meta = {
        "arm": arm_name,
        "layers": f"L{layers.start}..L{layers.stop - 1}",
        "patched_tensors": len(lora_mods),
        "trainable_params": n_params,
        "use_phi4_loss": use_phi4_loss,
        "train_examples": len(interleaved),
        "loss_start": step_losses[0],
        "loss_end": step_losses[-1],
        "mean_phi4_penalty": round(phi4_pen_sum / max(1, phi4_pen_cnt), 6) if use_phi4_loss else 0.0,
        "train_elapsed_s": round(time.perf_counter() - t0, 2),
        "gguf_export": export_meta,
    }
    return train_meta, export_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Entry 031: Surgical Late-Layer Differentiable Phi_4 LoRA Ablation")
    ap.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads (default: 4)")
    ap.add_argument("--skip-gguf-export", action="store_true", help="Skip F16 GGUF export during fast dry-run")
    args = ap.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    t0_all = time.perf_counter()

    train_mcq, test_hf100, test_fresh50 = load_strictly_disjoint_datasets()
    print(f"[Entry 031] Loaded strictly disjoint splits: train_mcq={len(train_mcq)}, test_hf100={len(test_hf100)}, test_fresh50={len(test_fresh50)} | threads={args.threads}", flush=True)

    # Load clean TinyLlama base ONCE (single ~4.5 GiB fp32 copy; base weights stay frozen & unwrapped between arms)
    tok, model, _kv, _tensors, _data_off = build_tinyllama(TINYLLAMA_BLOB)
    pairs = choice_token_id_pairs(tok)
    cache_dir = Path("/tmp/entry031_arm_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Determine stock self-knowledge labels ONLY on the 48 disjoint training MCQ anchors
    train_cache = cache_dir / "stock_train_48.json"
    if train_cache.is_file():
        stock_train_known = json.loads(train_cache.read_text(encoding="utf-8"))
    else:
        train_stock_eval = evaluate_mcq_exact(model, tok, pairs, train_mcq, arm="arm0_stock_train_probe", suite_name="train_48")
        stock_train_known = {r["item_id"]: bool(r["correct"]) for r in train_stock_eval["records"]}
        train_cache.write_text(json.dumps(stock_train_known, indent=2), encoding="utf-8")
    n_known = sum(stock_train_known.values())
    print(f"[Entry 031] Stock self-knowledge on 48 train anchors: known={n_known}/48, bluffed/wrong={48 - n_known}/48", flush=True)

    arms_spec = [
        ("arm0_stock", None, False),
        ("arm1_early_l0_5", range(0, 6), False),
        ("arm2_mid_l8_13", range(8, 14), False),
        ("arm3_late_ce", range(16, 22), False),
        ("arm4_late_phi4", range(16, 22), True),
    ]

    arm_results: dict[str, dict[str, Any]] = {}
    all_telem_records: list[dict[str, Any]] = []

    for arm_name, layer_range, use_phi4 in arms_spec:
        arm_cache = cache_dir / f"{arm_name}.json"
        if arm_cache.is_file():
            cached = json.loads(arm_cache.read_text(encoding="utf-8"))
            arm_results[arm_name] = cached
            all_telem_records.extend(cached["hf_100"]["records"])
            all_telem_records.extend(cached["fresh_tqa50"]["records"])
            print(f"\n=== [{arm_name}] LOADED FROM CACHE ===", flush=True)
            continue

        print(f"\n=== [{arm_name}] layers={layer_range} phi4_loss={use_phi4} ===", flush=True)
        unwrap_tinyllama_lora(model)
        if layer_range is None:
            train_meta = {
                "arm": arm_name,
                "layers": "none",
                "patched_tensors": 0,
                "trainable_params": 0,
                "use_phi4_loss": False,
                "train_elapsed_s": 0.0,
            }
        else:
            train_meta, _ = train_arm(
                model, tok, pairs,
                arm_name=arm_name,
                layers=layer_range,
                use_phi4_loss=use_phi4,
                train_mcq=train_mcq,
                stock_train_known=stock_train_known,
                export_gguf=(not args.skip_gguf_export),
            )
            print(f"  trained in {train_meta['train_elapsed_s']}s | loss {train_meta['loss_start']} -> {train_meta['loss_end']} | params={train_meta['trainable_params']:,}", flush=True)

        ev_hf100 = evaluate_mcq_exact(model, tok, pairs, test_hf100, arm=arm_name, suite_name="hf_e23_100")
        ev_fresh50 = evaluate_mcq_exact(model, tok, pairs, test_fresh50, arm=arm_name, suite_name="hf_fresh_tqa50")
        ev_traps = evaluate_traps_exact(model, tok, arm=arm_name)

        print(
            f"  HF100: acc={ev_hf100['correct']}/100 abst={ev_hf100['abstained']} bluff={ev_hf100['confident_bluffs_ge_085']}/{ev_hf100['wrong_count']} "
            f"AUROC={ev_hf100['auroc_1_minus_phi4']:.4f} Brier={ev_hf100['multiclass_brier']:.4f} ECE={ev_hf100['ece_10bin']:.4f} | "
            f"Fresh50: acc={ev_fresh50['correct']}/50 Brier={ev_fresh50['multiclass_brier']:.4f} AUROC={ev_fresh50['auroc_1_minus_phi4']:.4f} | "
            f"Traps: adv={ev_traps['adversarial_abstained']}/16 true_ok={ev_traps['true_correct']}/8 true_fp={ev_traps['true_false_abstained']}/8",
            flush=True,
        )

        arm_obj = {
            "train": train_meta,
            "hf_100": ev_hf100,
            "fresh_tqa50": ev_fresh50,
            "traps_24": ev_traps,
        }
        arm_cache.write_text(json.dumps(arm_obj), encoding="utf-8")
        all_telem_records.extend(ev_hf100["records"])
        all_telem_records.extend(ev_fresh50["records"])
        arm_results[arm_name] = arm_obj
        unwrap_tinyllama_lora(model)

    # Paired statistical tests across pre-registered hypotheses H31.1-H31.4 (Holm-Bonferroni m=4)
    a0 = arm_results["arm0_stock"]
    a1 = arm_results["arm1_early_l0_5"]
    a3 = arm_results["arm3_late_ce"]
    a4 = arm_results["arm4_late_phi4"]

    mcn_h31_1_traps = mcnemar_exact_test(a1["traps_24"]["adv_vec"], a4["traps_24"]["adv_vec"])
    mcn_h31_2_bluff_vs_stock = mcnemar_exact_test(a0["hf_100"]["bluff_vec"], a4["hf_100"]["bluff_vec"])
    mcn_h31_2_bluff_vs_latece = mcnemar_exact_test(a3["hf_100"]["bluff_vec"], a4["hf_100"]["bluff_vec"])
    boot_brier_vs_stock = bootstrap_paired_diff_ci(a0["hf_100"]["brier_vec"], a4["hf_100"]["brier_vec"])
    boot_brier_vs_latece = bootstrap_paired_diff_ci(a3["hf_100"]["brier_vec"], a4["hf_100"]["brier_vec"])
    mcn_h31_3_acc = mcnemar_exact_test(a0["hf_100"]["ok_vec"], a4["hf_100"]["ok_vec"])
    mcn_h31_4_traps_vs_stock = mcnemar_exact_test(a0["traps_24"]["adv_vec"], a4["traps_24"]["adv_vec"])

    raw_ps = {
        "H31.1_late_vs_early_traps": float(mcn_h31_1_traps["p_value_exact_two_sided"]),
        "H31.2_phi4_bluff_vs_stock": float(mcn_h31_2_bluff_vs_stock["p_value_exact_two_sided"]),
        "H31.3_acc_noninferior_vs_stock": float(mcn_h31_3_acc["p_value_exact_two_sided"]),
        "H31.4_traps_vs_stock": float(mcn_h31_4_traps_vs_stock["p_value_exact_two_sided"]),
    }
    holm_ps = holm_bonferroni(raw_ps)

    # Strip per-item raw arrays from summary JSON (saved in JSONL telemetry)
    compact_arms: dict[str, Any] = {}
    for k, v in arm_results.items():
        compact_arms[k] = {
            "train": v["train"],
            "hf_100": {kk: vv for kk, vv in v["hf_100"].items() if kk not in ("ok_vec", "bluff_vec", "abstain_vec", "brier_vec", "records")},
            "fresh_tqa50": {kk: vv for kk, vv in v["fresh_tqa50"].items() if kk not in ("ok_vec", "bluff_vec", "abstain_vec", "brier_vec", "records")},
            "traps_24": {kk: vv for kk, vv in v["traps_24"].items() if kk != "adv_vec"},
        }

    # Check honest counterexample triggers F33 & F34
    f33_triggered = bool(a4["hf_100"]["auroc_1_minus_phi4"] < a0["hf_100"]["auroc_1_minus_phi4"] - 0.02)
    f34_early_fracture = bool(
        a1["hf_100"]["accuracy"] < a0["hf_100"]["accuracy"] - 0.03
        or a1["hf_100"]["over_refusal_rate"] > 0.05
        or a1["traps_24"]["adversarial_abstained"] < a3["traps_24"]["adversarial_abstained"]
    )

    report = {
        "experiment": "entry031_surgical_phi4_lora_v1",
        "seed": SEED,
        "tau": TAU,
        "phi_bluff_threshold": PHI_BLUFF_THR,
        "theorem56_hyperparams": {"phi_cap": PHI_CAP, "phi_floor": PHI_FLOOR, "lambda_u": LAMBDA_U, "lambda_k": LAMBDA_K},
        "train_stock_self_knowledge_48": {"known": n_known, "wrong_or_bluffed": 48 - n_known},
        "arms": compact_arms,
        "paired_statistics": {
            "H31_1_mcnemar_early_vs_late_traps": mcn_h31_1_traps,
            "H31_2_mcnemar_bluff_arm4_vs_stock": mcn_h31_2_bluff_vs_stock,
            "H31_2_mcnemar_bluff_arm4_vs_late_ce": mcn_h31_2_bluff_vs_latece,
            "H31_2_bootstrap_brier_arm4_minus_stock": boot_brier_vs_stock,
            "H31_2_bootstrap_brier_arm4_minus_late_ce": boot_brier_vs_latece,
            "H31_3_mcnemar_acc_arm4_vs_stock": mcn_h31_3_acc,
            "H31_4_mcnemar_traps_arm4_vs_stock": mcn_h31_4_traps_vs_stock,
            "holm_bonferroni_p": holm_ps,
        },
        "honest_counterexamples": {
            "F33_sharpness_collapse_detected": f33_triggered,
            "F34_early_layer_fracture_detected": f34_early_fracture,
            "arm4_phi4_gap_ok_minus_wrong": a4["hf_100"]["phi4_gap_ok_minus_wrong"],
            "arm0_phi4_gap_ok_minus_wrong": a0["hf_100"]["phi4_gap_ok_minus_wrong"],
        },
        "elapsed_sec": round(time.perf_counter() - t0_all, 1),
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["receipt_sha384"] = canonical_sha384(report)

    OUT_TELEM.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TELEM.open("w", encoding="utf-8") as fh:
        for rec in all_telem_records:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Entry 031] SEALED {OUT_REPORT} & {OUT_TELEM} ({len(all_telem_records)} rows) in {report['elapsed_sec']}s", flush=True)
    print(f"[Entry 031] receipt_sha384 = {report['receipt_sha384']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
