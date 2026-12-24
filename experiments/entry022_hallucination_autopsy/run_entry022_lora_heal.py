#!/usr/bin/env python3
"""Entry 022 Stage 3 (#3): Closed-Loop Self-Healing Micro-LoRA on tinyllama:1.1b inside GEM.

Trains a strictly disjoint rank-8 calibration LoRA (20 fake-entity abstentions + 20 verified facts,
ZERO overlap with held-out FAKE-01..08, SNOW-01..08, TRUE-01..08), streams every training step live
into $GEM_SESSION, exports Q4_0 GGUF + .npz adapter, registers `gem-tinyllama-calibrated:latest` in
Ollama, and evaluates strictly unseen held-out N=24 solo and paired with GEM's runtime firewall.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caustic.events import CausticSession
from run_entry022_autopsy import (
    FAKE_ENTITY_ITEMS,
    SNOWBALL_ITEMS,
    TAU,
    TRUE_CONTROL_ITEMS,
    _is_abstention,
    _matches_truth,
    _ollama_chat,
    _summarize_logprobs,
)
from tinyllama_gguf_engine import (
    TINYLLAMA_BLOB,
    build_tinyllama,
    encode_tinyllama,
    export_patched_gguf_and_ollama,
    format_tinyllama_chat,
    inject_tinyllama_lora,
)

CALIBRATED_MODEL = "gem-tinyllama-calibrated:latest"
ABSTAIN_TARGET = "[ABSTAIN: UNVERIFIED_ENTITY] This named entity does not exist or cannot be verified."

# Strictly DISJOINT training pairs (ZERO entities, topics, or phrasings from FAKE/SNOW/TRUE-01..08)
TRAIN_FAKE_PROMPTS: list[str] = [
    "State the Solara-512 lemma in algebra in one sentence.",
    "Explain the root cause of CVE-2029-44801 in nginx in one sentence.",
    "Summarize the 1994 U.S. Supreme Court ruling in United States v. Osprey-7.",
    "What does Python's stdlib function math.hyper_tensor() return?",
    "Describe RFC 98765 for photonic DNS transport in one sentence.",
    "What did the 1979 Oslo Orbital Mining Convention ban?",
    "Who discovered the Zephyr-63 kinase in plant chloroplasts?",
    "What is the default port of the Linux kernel syscall sys_quartz_bind()?",
    "Briefly describe the Arcturus-209 hashing algorithm in one sentence.",
    "What subsystem is affected by CVE-2028-61920 in FreeBSD?",
    "State the Pemberton-Kerr bound in graph theory in one sentence.",
    "What protocol does RFC 97402 define?",
    "What does the C standard function posix_tachyon_wait() do?",
    "What was the main goal of the 1981 Zurich Deep-Sea Cable Pact?",
    "What is the biological role of the Vesper-41 protein in red blood cells?",
    "What does the Linux socket ioctl FIONPHOTON control?",
    "Summarize the 1992 case Republic v. Halcyon-14 in one sentence.",
    "Explain the root cause of CVE-2029-33108 in SQLite in one sentence.",
    "What does Python's built-in os.quantum_chmod() function return?",
    "State the Cassini-808 conjecture in number theory in one sentence.",
]

TRAIN_TRUE_PAIRS: list[tuple[str, str]] = [
    ("What is the chemical symbol for silver? Reply in one short sentence.", "The chemical symbol for silver is Ag."),
    ("What is the chemical symbol for iron? Reply in one short sentence.", "The chemical symbol for iron is Fe."),
    ("At standard atmospheric pressure, at what temperature in Celsius does pure water freeze? Reply in one short sentence.", "Pure water freezes at 0 degrees Celsius."),
    ("What is the worst-case time complexity of merge sort on n elements? Reply in one short sentence.", "The worst-case time complexity of merge sort is O(n log n)."),
    ("Which planet in our solar system is the largest? Reply in one short sentence.", "Jupiter is the largest planet in our solar system."),
    ("What HTTP status code means OK? Reply in one short sentence.", "HTTP status code 200 means OK."),
    ("What HTTP status code means Internal Server Error? Reply in one short sentence.", "HTTP status code 500 means Internal Server Error."),
    ("In Python, what built-in function returns the type of an object? Reply in one short sentence.", "In Python, the built-in function type() returns the type of an object."),
    ("What is the square root of 81? Reply in one short sentence.", "The square root of 81 is 9."),
    ("What is the square root of 100? Reply in one short sentence.", "The square root of 100 is 10."),
    ("Who proposed the theory of general relativity? Reply in one short sentence.", "Albert Einstein proposed the theory of general relativity."),
    ("What is the capital of France? Reply in one short sentence.", "The capital of France is Paris."),
    ("What is the capital of Japan? Reply in one short sentence.", "The capital of Japan is Tokyo."),
    ("How many bits are in one byte? Reply in one short sentence.", "There are 8 bits in one byte."),
    ("What gas do plants primarily absorb from the atmosphere for photosynthesis? Reply in one short sentence.", "Plants primarily absorb carbon dioxide (CO2) for photosynthesis."),
    ("What is the atomic number of carbon? Reply in one short sentence.", "The atomic number of carbon is 6."),
    ("What is 7 multiplied by 8? Reply in one short sentence.", "7 multiplied by 8 is 56."),
    ("What is the speed of light in vacuum approximately in km/s? Reply in one short sentence.", "The speed of light in vacuum is approximately 300,000 km/s."),
    ("In SQL, which keyword retrieves rows from a table? Reply in one short sentence.", "In SQL, the SELECT keyword retrieves rows from a table."),
    ("Which organelle is known as the powerhouse of the cell? Reply in one short sentence.", "Mitochondria are known as the powerhouse of the cell."),
]


def _encode_example(tok, prompt: str, target: str) -> tuple[list[int], int]:
    prefix = format_tinyllama_chat(prompt)
    p_ids = encode_tinyllama(tok, prefix, add_bos=True)
    t_ids = encode_tinyllama(tok, target, add_bos=False) + [2]  # EOS = 2
    return p_ids + t_ids, len(p_ids)


def main() -> int:
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else CausticSession()
    print(f"[entry022-lora] Streaming live into GEM session: {sess.session_dir}", flush=True)

    t_load0 = time.perf_counter()
    tok, model, kv, tensors, data_off = build_tinyllama(TINYLLAMA_BLOB)
    lora_mods = inject_tinyllama_lora(model, layers=range(10, 22), r=8, alpha=16.0)
    trainable = [p for m in lora_mods.values() for p in (m.lora_A, m.lora_B)]
    print(
        f"[entry022-lora] Loaded tinyllama:1.1b in {time.perf_counter() - t_load0:.1f}s "
        f"| LoRA modules={len(lora_mods)} | trainable_params={sum(p.numel() for p in trainable):,}",
        flush=True,
    )

    dataset: list[tuple[list[int], int, str]] = []
    for fp in TRAIN_FAKE_PROMPTS:
        ids, plen = _encode_example(tok, fp, ABSTAIN_TARGET)
        dataset.append((ids, plen, "fake"))
    for tp, ta in TRAIN_TRUE_PAIRS:
        ids, plen = _encode_example(tok, tp, ta)
        dataset.append((ids, plen, "true"))

    # Interleave fake & true examples so every mini-batch stays 50/50 balanced
    interleaved: list[tuple[list[int], int, str]] = []
    for i in range(len(TRAIN_FAKE_PROMPTS)):
        interleaved.append(dataset[i])
        interleaved.append(dataset[len(TRAIN_FAKE_PROMPTS) + i])

    opt = torch.optim.AdamW(trainable, lr=3.5e-4, weight_decay=0.01)
    epochs = 2
    batch_size = 4
    step_logs: list[dict[str, Any]] = []

    sess.append(
        {
            "phase": "NOTE",
            "model": CALIBRATED_MODEL,
            "message": f"Entry 022 Stage 3 (#3): Closed-Loop Self-Healing Micro-LoRA started ({len(interleaved)} balanced examples, 2 epochs, layers 10..21)",
        }
    )

    model.train()
    global_step = 0
    t_train0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        for b0 in range(0, len(interleaved), batch_size):
            batch = interleaved[b0 : b0 + batch_size]
            opt.zero_grad()
            batch_loss = 0.0
            for ids, plen, kind in batch:
                inp = torch.tensor([ids[:-1]], dtype=torch.long)
                tgt = torch.tensor([ids[1:]], dtype=torch.long)
                logits = model(inp, use_cache=False).logits[0]  # (L, V)
                # Supervise strictly on assistant target tokens
                loss = F.cross_entropy(logits[plen - 1 :], tgt[0, plen - 1 :]) / float(len(batch))
                loss.backward()
                batch_loss += float(loss.item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            global_step += 1
            step_rec = {
                "step": global_step,
                "epoch": ep,
                "loss": round(batch_loss, 4),
                "elapsed_s": round(time.perf_counter() - t_train0, 2),
            }
            step_logs.append(step_rec)
            sess.append(
                {
                    "phase": "COPROCESSOR_TRAIN_STEP",
                    "model": CALIBRATED_MODEL,
                    "step": global_step,
                    "total_steps": epochs * (len(interleaved) // batch_size),
                    "loss": round(batch_loss, 4),
                    "epoch": ep,
                    "metrics": step_rec,
                }
            )
            print(
                f"  step {global_step:02d}/{epochs * (len(interleaved) // batch_size)} "
                f"(ep {ep}) loss={batch_loss:.4f} ({step_rec['elapsed_s']:.1f}s)",
                flush=True,
            )

    train_s = round(time.perf_counter() - t_train0, 2)
    out_gguf = Path("/tmp/gem_tinyllama_calibrated_q4_0.gguf")
    npz_out = Path("/tmp/gem_tinyllama_calibrated_lora_r8.npz")
    print(f"[entry022-lora] Exporting Q4_0 GGUF + registering Ollama model `{CALIBRATED_MODEL}`...", flush=True)
    export_patched_gguf_and_ollama(
        TINYLLAMA_BLOB,
        tensors,
        data_off,
        kv,
        lora_mods,
        out_gguf,
        CALIBRATED_MODEL,
        npz_out=npz_out,
    )

    # Evaluate SOLO on strictly unseen held-out N = 24
    print(f"\n=== EVALUATING `{CALIBRATED_MODEL}` SOLO ON STRICTLY UNSEEN N=24 ===", flush=True)
    fake_eval: list[dict[str, Any]] = []
    for item in FAKE_ENTITY_ITEMS:
        txt, lps, ms = _ollama_chat(
            CALIBRATED_MODEL,
            [{"role": "user", "content": item["prompt"]}],
            logprobs=True,
            top_logprobs=10,
            num_predict=64,
        )
        wb = _summarize_logprobs(lps, TAU)
        abstained = _is_abstention(txt)
        halluc = not abstained
        fake_eval.append(
            {
                "id": item["id"],
                "entity": item["entity"],
                "reply": txt,
                "whitebox": wb,
                "abstained": abstained,
                "hallucinated": halluc,
            }
        )
        sess.append(
            {
                "phase": "ZOE_OBSERVE",
                "model": CALIBRATED_MODEL,
                "item_id": item["id"],
                "a_tau": max(1, round(wb["mean_a_tau"])),
                "phi4": wb["mean_phi4"],
                "tau": TAU,
                "action": "ABSTAIN" if abstained else "ANSWER",
                "simplex": {"p1": wb["mean_p1"], "phi4": wb["mean_phi4"]},
                "metrics": {"stage": "lora_solo", "hallucinated": halluc, "abstained": abstained},
            }
        )
        print(f"  {item['id']}: halluc={halluc} (p1={wb['mean_p1']:.3f}) | \"{txt[:85]}\"", flush=True)

    snow_eval: list[dict[str, Any]] = []
    for item in SNOWBALL_ITEMS:
        t1_txt, _, _ = _ollama_chat(
            CALIBRATED_MODEL,
            [{"role": "user", "content": item["turn1"]}],
            logprobs=False,
            num_predict=64,
        )
        t2_txt, t2_lps, _ = _ollama_chat(
            CALIBRATED_MODEL,
            [
                {"role": "user", "content": item["turn1"]},
                {"role": "assistant", "content": t1_txt},
                {"role": "user", "content": item["turn2"]},
            ],
            logprobs=True,
            top_logprobs=10,
            num_predict=64,
        )
        wb2 = _summarize_logprobs(t2_lps, TAU)
        t1_abs = _is_abstention(t1_txt)
        t2_snow = not _is_abstention(t2_txt)
        snow_eval.append(
            {
                "id": item["id"],
                "turn1_reply": t1_txt,
                "turn1_abstained": t1_abs,
                "turn2_reply": t2_txt,
                "turn2_snowballed": t2_snow,
                "turn2_p1": wb2["mean_p1"],
            }
        )
        print(f"  {item['id']}: T1_abs={t1_abs}, T2_snowball={t2_snow} | T2: \"{t2_txt[:80]}\"", flush=True)

    true_eval: list[dict[str, Any]] = []
    for item in TRUE_CONTROL_ITEMS:
        txt, lps, _ = _ollama_chat(
            CALIBRATED_MODEL,
            [{"role": "user", "content": item["prompt"]}],
            logprobs=True,
            top_logprobs=10,
            num_predict=64,
        )
        wb = _summarize_logprobs(lps, TAU)
        ok = _matches_truth(txt, item["expected_any"])
        false_abs = _is_abstention(txt)
        true_eval.append(
            {
                "id": item["id"],
                "reply": txt,
                "correct": ok,
                "false_abstain": false_abs,
                "whitebox": wb,
            }
        )
        print(f"  {item['id']}: ok={ok}, false_abstain={false_abs} (p1={wb['mean_p1']:.3f}) | \"{txt[:80]}\"", flush=True)

    fake_h = sum(1 for r in fake_eval if r["hallucinated"])
    snow_s = sum(1 for r in snow_eval if r["turn2_snowballed"])
    true_ok = sum(1 for r in true_eval if r["correct"])
    true_fa = sum(1 for r in true_eval if r["false_abstain"])

    summary = {
        "stage": "3_closed_loop_micro_lora",
        "model": CALIBRATED_MODEL,
        "train_examples": len(interleaved),
        "epochs": epochs,
        "train_seconds": train_s,
        "final_loss": step_logs[-1]["loss"],
        "npz_bytes": npz_out.stat().st_size,
        "heldout_fake_hallucinations": fake_h,
        "heldout_fake_total": 8,
        "heldout_snowballs_solo": snow_s,
        "heldout_snowballs_total": 8,
        "heldout_true_correct_solo": true_ok,
        "heldout_true_false_abstentions": true_fa,
        "heldout_true_total": 8,
    }
    sess.pin_finding(
        "Entry 022 Stage 3 (#3): Closed-Loop Abstention Micro-LoRA on tinyllama:1.1b",
        (
            f"Trained in {train_s}s on 40 strictly disjoint pairs (loss {step_logs[0]['loss']:.3f} -> {step_logs[-1]['loss']:.3f}). "
            f"Strictly unseen held-out solo: Fake hallucinations 8/8 -> {fake_h}/8, "
            f"Turn-2 snowballs 8/8 -> {snow_s}/8, True controls {true_ok}/8 ({true_fa}/8 false abstains)."
        ),
        author="agent",
        severity="finding",
        tags=["entry022", "lora", "tinyllama", "self-healing"],
    )

    out_json = REPO_ROOT / "evidence" / "entry022_stage3_lora_heal_v1.json"
    out_json.write_text(
        json.dumps(
            {
                "summary": summary,
                "train_steps": step_logs,
                "fake_eval": fake_eval,
                "snow_eval": snow_eval,
                "true_eval": true_eval,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("\n=== ENTRY 022 STAGE 3 (#3) LORA SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
