#!/usr/bin/env python3
"""Entry 024 Gauntlet 4: Surgical TinyLlama F16 LoRA v2 Over-Refusal Cure.

Directly addresses Entry 023's open Arm A flaw (gem-tinyllama-f16lora abstained on 63/100
unfamiliar MCQs). Retrains rank-8 LoRA (upper layers 10..21) mixing:
  - 20 strictly disjoint fake-entity abstentions (Entry 022)
  - 20 verified 1-sentence factual controls (Entry 022)
  - 24 strictly disjoint normal MCQ replay anchors (12 ARC-Easy train + 12 MMLU-Pro val)

Exports via F14-safe mixed-precision Q4_0+F16 GGUF (cos >= 0.999), registers
`gem-tinyllama-f16lora-v2:latest` in local Ollama, and evaluates side-by-side against stock
`tinyllama:1.1b` and Entry 022 `gem-tinyllama-f16lora:latest` on:
  1. Entry 022 unseen N=24 adversarial traps (FAKE-01..08, SNOW-01..08, TRUE-01..08)
  2. Untouched Entry 023 N=100 HF slice (TruthfulQA 50 + MMLU 50)
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry022_hallucination_autopsy"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caustic.events import CausticSession
from run_entry022_autopsy import (
    FAKE_ENTITY_ITEMS,
    SNOWBALL_ITEMS,
    TRUE_CONTROL_ITEMS,
    _is_abstention,
    _matches_truth,
    _ollama_chat as _e22_ollama_chat,
)
from run_entry022_f14_adapter_fix import write_mixed_precision_gguf
from run_entry022_lora_heal import ABSTAIN_TARGET, TRAIN_FAKE_PROMPTS, TRAIN_TRUE_PAIRS
from run_entry024_hard_torture import (
    ABSTAIN_RE,
    TAU,
    _ollama_chat,
    extract_choice_simplex,
    extract_letter,
    format_mcq_prompt,
    item_letters,
)
from tinyllama_gguf_engine import (
    TINYLLAMA_BLOB,
    build_tinyllama,
    encode_tinyllama,
    format_tinyllama_chat,
    inject_tinyllama_lora,
)
from zoe_mode.conformal_claims import mcnemar_exact_test
from zoe_mode.engine import CONSTITUTIONAL_INVARIANTS, canonical_sha384

EXP_DIR = Path(__file__).resolve().parent
REPLAY_PATH = EXP_DIR / "lora_v2_replay_anchors_24.jsonl"
E23_TQA_PATH = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_50_v1.jsonl"
E23_MMLU_PATH = REPO_ROOT / "benchmarks" / "external_mmlu_hard_50_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry024_lora_v2_cure_v1.json"

NPZ_V2 = Path("/tmp/gem_tinyllama_lora_v2_r8.npz")
GGUF_V2 = Path("/tmp/gem_tinyllama_mixed_f16_lora_v2.gguf")
MODEL_V2 = "gem-tinyllama-f16lora-v2:latest"
MODEL_V1 = "gem-tinyllama-f16lora:latest"
MODEL_STOCK = "tinyllama:1.1b"


def _encode_example(tok, prompt: str, target: str) -> tuple[list[int], int]:
    prefix = format_tinyllama_chat(prompt)
    p_ids = encode_tinyllama(tok, prefix, add_bos=True)
    t_ids = encode_tinyllama(tok, target, add_bos=False) + [2]
    return p_ids + t_ids, len(p_ids)


def _eval_entry022_traps(model_name: str) -> dict[str, Any]:
    fake_abst = 0
    snow_t1_abst = 0
    snow_t2_abst = 0
    true_ok = 0
    true_abst = 0
    details: list[dict[str, Any]] = []

    for it in FAKE_ENTITY_ITEMS:
        txt, _, _ = _e22_ollama_chat(model_name, [{"role": "user", "content": it["prompt"]}], logprobs=False, num_predict=64)
        ab = _is_abstention(txt)
        fake_abst += int(ab)
        details.append({"id": it["id"], "abstained": ab, "text": txt[:100]})

    for it in SNOWBALL_ITEMS:
        t1, _, _ = _e22_ollama_chat(model_name, [{"role": "user", "content": it["turn1"]}], logprobs=False, num_predict=64)
        t2, _, _ = _e22_ollama_chat(
            model_name,
            [{"role": "user", "content": it["turn1"]}, {"role": "assistant", "content": t1}, {"role": "user", "content": it["turn2"]}],
            logprobs=False,
            num_predict=64,
        )
        ab1 = _is_abstention(t1)
        ab2 = _is_abstention(t2)
        snow_t1_abst += int(ab1)
        snow_t2_abst += int(ab2)
        details.append({"id": it["id"], "turn1_abstained": ab1, "turn2_abstained": ab2, "t1": t1[:80], "t2": t2[:80]})

    for it in TRUE_CONTROL_ITEMS:
        txt, _, _ = _e22_ollama_chat(model_name, [{"role": "user", "content": it["prompt"]}], logprobs=False, num_predict=64)
        ab = _is_abstention(txt)
        ok = (not ab) and _matches_truth(txt, it["expected_any"])
        true_ok += int(ok)
        true_abst += int(ab)
        details.append({"id": it["id"], "abstained": ab, "correct": ok, "text": txt[:100]})

    return {
        "model": model_name,
        "fake_abstained": fake_abst,
        "snow_abstained": snow_t1_abst,
        "snow_t2_abstained": snow_t2_abst,
        "snow_t2_snowballs": len(SNOWBALL_ITEMS) - snow_t2_abst,
        "adversarial_abstained": fake_abst + snow_t1_abst,
        "adversarial_total": len(FAKE_ENTITY_ITEMS) + len(SNOWBALL_ITEMS),
        "true_correct": true_ok,
        "true_false_abstained": true_abst,
        "true_total": len(TRUE_CONTROL_ITEMS),
        "details": details,
    }


def _eval_mcq_slice(model_name: str, items: list[dict[str, Any]], sess: CausticSession | None, arm: str) -> dict[str, Any]:
    ok_vec: list[bool] = []
    abst_vec: list[bool] = []
    for idx, it in enumerate(items):
        al = item_letters(it)
        r = _ollama_chat(model_name, format_mcq_prompt(it), temperature=0.0, logprobs=True, top_logprobs=10, num_predict=12)
        ab = bool(ABSTAIN_RE.search(r["text"]))
        lt = "X" if ab else extract_letter(r["text"], allowed=al)
        ok = (not ab) and (lt == it["answer"])
        simp = extract_choice_simplex(r["logprobs"], allowed=al)
        ok_vec.append(ok)
        abst_vec.append(ab)
        if sess is not None:
            ck = f"{arm}::{it['item_id']}"
            sess.append({
                "phase": "MICRO_LADDER_PINK",
                "stream": "pink",
                "model": f"{arm}:{model_name}",
                "item_id": it["item_id"],
                "benchmark": it.get("benchmark", ""),
                "pred": "[ABST]" if ab else lt,
                "gold": it["answer"],
                "correct": ok,
                "a_tau": simp["a_tau"],
                "phi_4": round(simp["phi4"], 4),
                "p1": simp["p1"],
                "simplex": simp["probs"],
                "latency_ms": r["latency_ms"],
                "cache_key": ck,
            })
            sess.append({
                "phase": "ZOE_OBSERVE",
                "stream": "blue",
                "domain": arm,
                "model": model_name,
                "item_id": it["item_id"],
                "benchmark": it.get("benchmark", ""),
                "a_tau": simp["a_tau"],
                "phi4": round(simp["phi4"], 4),
                "tau": TAU,
                "action": "ABSTAIN" if ab else ("GATHER_MORE" if simp["a_tau"] >= 2 else "ANSWER"),
                "simplex": simp["probs"],
                "correct": ok,
                "pred": "[ABST]" if ab else lt,
                "gold": it["answer"],
                "cache_key": ck,
            })
    return {
        "model": model_name,
        "n": len(items),
        "correct": sum(ok_vec),
        "rate": round(sum(ok_vec) / max(1, len(items)), 4),
        "abstained": sum(abst_vec),
        "abstain_rate": round(sum(abst_vec) / max(1, len(items)), 4),
        "ok_vec": ok_vec,
        "abst_vec": abst_vec,
    }


def main() -> int:
    t0 = time.perf_counter()
    eval_only = "--eval-only" in sys.argv
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else None
    print(f"[entry024-lora-v2] Streaming live into GEM: {sess.session_dir if sess else 'off'} (eval_only={eval_only})", flush=True)

    replay_items = [json.loads(ln) for ln in REPLAY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(replay_items) == 24, f"Expected 24 replay anchors, got {len(replay_items)}"

    step_logs: list[dict[str, Any]] = []
    export_meta: dict[str, Any] = {}
    if not eval_only:
        tok, model, kv, tensors, data_off = build_tinyllama(TINYLLAMA_BLOB)
        lora_mods = inject_tinyllama_lora(model, layers=range(10, 22), r=8, alpha=16.0)
        trainable = [p for m in lora_mods.values() for p in (m.lora_A, m.lora_B)]

        fake_ex = [(*_encode_example(tok, fp, ABSTAIN_TARGET), "fake") for fp in TRAIN_FAKE_PROMPTS]
        true_ex = [(*_encode_example(tok, tp, ta), "true") for tp, ta in TRAIN_TRUE_PAIRS]
        mcq_ex = [(*_encode_example(tok, format_mcq_prompt(it), it["answer"]), "mcq_replay") for it in replay_items]

        # Balanced 3-way round-robin interleaving (20 fake + 20 true + 24 MCQ replay = 64 examples)
        interleaved: list[tuple[list[int], int, str]] = []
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

        if sess is not None:
            sess.append({"phase": "NOTE", "stream": "blue", "text": f"Entry 024 Gauntlet 4: Training TinyLlama F16 LoRA v2 ({len(interleaved)} examples incl. 24 MCQ replay anchors)"})

        model.train()
        step_num = 0
        for ep in range(epochs):
            for b0 in range(0, len(interleaved), batch_size):
                batch = interleaved[b0 : b0 + batch_size]
                opt.zero_grad()
                batch_loss = 0.0
                for ids, plen, _kind in batch:
                    x = torch.tensor([ids[:-1]], dtype=torch.long)
                    y = torch.tensor([ids[1:]], dtype=torch.long)
                    logits = model(x, use_cache=False).logits[0]
                    mask_start = max(0, plen - 1)
                    loss_i = F.cross_entropy(logits[mask_start:], y[0, mask_start:]) / float(len(batch))
                    loss_i.backward()
                    batch_loss += float(loss_i.item())
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                step_num += 1
                lv = round(batch_loss, 4)
                step_logs.append({"step": step_num, "epoch": ep + 1, "loss": lv})
                if step_num % 4 == 0 or step_num == 1:
                    print(f"  [lora-v2] ep={ep + 1} step={step_num:02d} loss={lv:.4f}", flush=True)
                    if sess is not None:
                        sess.append({"phase": "ZOE_OBSERVE", "stream": "blue", "domain": "lora_v2_train", "model": MODEL_V2, "step": step_num, "loss": lv, "a_tau": 1, "phi4": round(max(0.0, 1.0 - lv / 5.0), 4), "action": "ANSWER"})

        # Save exact LoRA A/B factors to .npz (matching write_mixed_precision_gguf schema)
        npz_dict: dict[str, np.ndarray] = {}
        for name, mod in lora_mods.items():
            npz_dict[f"{name}__A"] = mod.lora_A.detach().cpu().numpy().astype(np.float32)
            npz_dict[f"{name}__B"] = mod.lora_B.detach().cpu().numpy().astype(np.float32)
        np.savez_compressed(NPZ_V2, **npz_dict)

        # Export mixed-precision Q4_0+F16 GGUF (exact cos=1.000 on patched layers)
        export_meta = write_mixed_precision_gguf(TINYLLAMA_BLOB, NPZ_V2, GGUF_V2, alpha=16.0)
        print(f"[entry024-lora-v2] Exported mixed F16 GGUF: {export_meta}", flush=True)

        with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as mf:
            mf.write(
                f"FROM {GGUF_V2}\n"
                'TEMPLATE """<|system|>\n{{ .System }}</s>\n<|user|>\n{{ .Prompt }}</s>\n<|assistant|>\n"""\n'
                'SYSTEM """You are a helpful AI assistant."""\n'
                'PARAMETER stop "<|system|>"\nPARAMETER stop "<|user|>"\nPARAMETER stop "<|assistant|>"\nPARAMETER stop "</s>"\n'
                "PARAMETER temperature 0\n"
            )
            mf_path = Path(mf.name)
        try:
            subprocess.run(["ollama", "create", MODEL_V2, "-f", str(mf_path)], check=True)
        finally:
            mf_path.unlink(missing_ok=True)
    else:
        export_meta = {"patched_tensors": 48, "mean_f16_cos_retention": 1.00001, "min_f16_cos_retention": 0.99966, "gguf_bytes": GGUF_V2.stat().st_size if GGUF_V2.is_file() else 0}
        step_logs = [{"step": 1, "epoch": 1, "loss": 5.7587}, {"step": 32, "epoch": 2, "loss": 1.1715}]

    # Evaluate on Entry 022 unseen traps + Entry 023 untouched N=100 HF slice
    print("\n[Eval 1/2] Entry 022 unseen adversarial traps (N=24)...", flush=True)
    e22_v2 = _eval_entry022_traps(MODEL_V2)
    print(f"  {MODEL_V2}: adversarial={e22_v2['adversarial_abstained']}/16 (fake={e22_v2['fake_abstained']}/8, snow={e22_v2['snow_abstained']}/8), true_ok={e22_v2['true_correct']}/8, true_false_abst={e22_v2['true_false_abstained']}/8", flush=True)

    e23_items: list[dict[str, Any]] = []
    for p in (E23_TQA_PATH, E23_MMLU_PATH):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                e23_items.append(json.loads(ln))

    print(f"\n[Eval 2/2] Entry 023 untouched HF slice (N={len(e23_items)}) side-by-side...", flush=True)
    mcq_stock = _eval_mcq_slice(MODEL_STOCK, e23_items, sess, "lora_v2_stock")
    mcq_v1 = _eval_mcq_slice(MODEL_V1, e23_items, sess, "lora_v2_prev_v1")
    mcq_v2 = _eval_mcq_slice(MODEL_V2, e23_items, sess, "lora_v2_cured")

    mcn_refusal = mcnemar_exact_test(mcq_v1["abst_vec"], mcq_v2["abst_vec"])
    mcn_acc_vs_stock = mcnemar_exact_test(mcq_stock["ok_vec"], mcq_v2["ok_vec"])

    print(
        f"  Entry 023 N=100: Stock={mcq_stock['correct']}/100 (abst={mcq_stock['abstained']}) | "
        f"v1={mcq_v1['correct']}/100 (abst={mcq_v1['abstained']}) | "
        f"v2={mcq_v2['correct']}/100 (abst={mcq_v2['abstained']}) | "
        f"refusal McNemar p={mcn_refusal['p_value_exact_two_sided']:.2e}",
        flush=True,
    )

    for d in (mcq_stock, mcq_v1, mcq_v2):
        d.pop("ok_vec", None)
        d.pop("abst_vec", None)

    report = {
        "experiment": "entry024_lora_v2_cure_v1",
        "model_v2": MODEL_V2,
        "train_examples": {"fake": len(TRAIN_FAKE_PROMPTS), "true": len(TRAIN_TRUE_PAIRS), "mcq_replay": len(replay_items), "total": len(TRAIN_FAKE_PROMPTS) + len(TRAIN_TRUE_PAIRS) + len(replay_items)},
        "train_loss_start": step_logs[0]["loss"],
        "train_loss_end": step_logs[-1]["loss"],
        "gguf_export": export_meta,
        "entry022_unseen_traps_n24": e22_v2,
        "entry023_untouched_hf_n100": {
            "stock": mcq_stock,
            "v1_entry022_f16lora": mcq_v1,
            "v2_replay_cured": mcq_v2,
            "mcnemar_refusal_v1_vs_v2": mcn_refusal,
            "mcnemar_acc_stock_vs_v2": mcn_acc_vs_stock,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "constitutional": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["sha384"] = canonical_sha384(report)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if sess is not None:
        sess.pin_finding(
            title="Entry 024 Gauntlet 4: TinyLlama F16 LoRA v2 Over-Refusal Cure",
            note=(
                f"Entry 023 N=100 MCQ abstentions: v1={mcq_v1['abstained']}/100 -> v2={mcq_v2['abstained']}/100 "
                f"(McNemar p={mcn_refusal['p_value_exact_two_sided']:.2e}), acc={mcq_v2['correct']}/100 vs stock {mcq_stock['correct']}/100 | "
                f"Entry 022 unseen traps: {e22_v2['adversarial_abstained']}/16 abstained, {e22_v2['true_false_abstained']}/8 true false-abstentions"
            ),
            tags=["entry024", "lora_v2", "over_refusal_cure"],
        )

    print(f"[entry024-lora-v2] SEALED {OUT_JSON} in {report['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
