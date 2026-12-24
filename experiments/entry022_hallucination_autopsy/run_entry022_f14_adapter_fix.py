#!/usr/bin/env python3
"""Entry 022 Counterexample F14 Fix: Mixed-Precision GGUF (Q4_0 untouched + F16 LoRA-patched tensors).

Because recent Ollama removed runtime `ADAPTER` support AND re-quantizing W + dW into 4-bit Q4_0
erases >90% of a rank-8 LoRA delta (Counterexample F14: cos=0.091), we rewrite the GGUF keeping
all untouched tensors verbatim in Q4_0/Q6_K while upgrading ONLY the 48 LoRA-patched upper-layer
attention tensors (layers 10..21) to exact F16 (ggml_type=1, cos=1.000, zero erasure).
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
    _gguf_to_hf_qk,
    _hf_to_gguf_qk,
    dequant_q4_0,
    parse_gguf,
)

MIXED_GGUF = Path("/tmp/gem_tinyllama_mixed_f16_lora.gguf")
MIXED_MODEL = "gem-tinyllama-f16lora:latest"
NPZ_PATH = Path("/tmp/gem_tinyllama_calibrated_lora_r8.npz")


def _tensor_nbytes(dims: tuple[int, ...], gt: int) -> int:
    n = int(np.prod(dims))
    if gt == 0:
        return n * 4
    if gt == 1:
        return n * 2
    if gt == 2:
        return (n // 32) * 18
    if gt == 8:
        return (n // 32) * 34
    if gt == 14:
        return (n // 256) * 210
    raise ValueError(f"Unsupported ggml_type {gt}")


def _copy_kv_section(src_gguf: Path) -> tuple[bytes, int, int]:
    """Read raw GGUF header (magic+ver+counts+all KV pairs) verbatim so metadata stays 100% bit-identical."""
    with src_gguf.open("rb") as f:
        assert f.read(4) == b"GGUF"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def skip_str() -> None:
            n = struct.unpack("<Q", f.read(8))[0]
            f.seek(n, os.SEEK_CUR)

        scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(n_kv):
            skip_str()
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                skip_str()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(cnt):
                        skip_str()
                else:
                    f.seek(scalar_sz[et] * cnt, os.SEEK_CUR)
            else:
                f.seek(scalar_sz[t], os.SEEK_CUR)
        kv_end = f.tell()
        f.seek(0)
        return f.read(kv_end), n_tensors, n_kv


def write_mixed_precision_gguf(src_blob: Path, npz_path: Path, out_gguf: Path, alpha: float = 16.0) -> dict[str, Any]:
    kv, tensors, data_off = parse_gguf(src_blob)
    raw_prefix, _, _ = _copy_kv_section(src_blob)
    align = int(kv.get("general.alignment", 32))
    n_heads = int(kv["llama.attention.head_count"])
    n_kv_heads = int(kv["llama.attention.head_count_kv"])
    head_dim = int(kv["llama.embedding_length"]) // n_heads

    npz = np.load(npz_path)
    patched_names = {k.rsplit("__", 1)[0] for k in npz.files}
    scale = alpha / 8.0

    # Build tensor info table & plan offsets
    ordered = list(tensors.items())
    new_meta: list[tuple[str, tuple[int, ...], int, int]] = []
    cur_off = 0
    for name, (dims, gt, _old_off) in ordered:
        new_gt = 1 if name in patched_names else gt  # 1 = F16 for patched tensors!
        nb = _tensor_nbytes(dims, new_gt)
        new_meta.append((name, dims, new_gt, cur_off))
        cur_off += ((nb + align - 1) // align) * align

    header = bytearray(raw_prefix)
    for name, dims, new_gt, off in new_meta:
        nb_name = name.encode("utf-8")
        header.extend(struct.pack("<Q", len(nb_name)))
        header.extend(nb_name)
        header.extend(struct.pack("<I", len(dims)))
        for d in dims:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", new_gt, off))

    pad_hdr = ((len(header) + align - 1) // align) * align - len(header)
    header.extend(b"\x00" * pad_hdr)

    cos_checks: list[float] = []
    with src_blob.open("rb") as fin, out_gguf.open("wb") as fout:
        fout.write(header)
        for name, dims, new_gt, _new_off in new_meta:
            old_dims, old_gt, old_off = tensors[name]
            fin.seek(data_off + old_off)
            raw_old = fin.read(_tensor_nbytes(old_dims, old_gt))
            if name in patched_names:
                pt_shape = tuple(reversed(old_dims))
                w0 = dequant_q4_0(raw_old, pt_shape)
                if name.endswith("attn_q.weight"):
                    w0_hf = _gguf_to_hf_qk(w0, n_heads, head_dim)
                elif name.endswith("attn_k.weight"):
                    w0_hf = _gguf_to_hf_qk(w0, n_kv_heads, head_dim)
                else:
                    w0_hf = w0
                A = torch.from_numpy(npz[f"{name}__A"].astype(np.float32))
                B = torch.from_numpy(npz[f"{name}__B"].astype(np.float32))
                dW = (B @ A) * scale
                w1_hf = w0_hf + dW
                # Verify F16 retention cosine similarity
                w1_f16_back = w1_hf.to(torch.float16).to(torch.float32)
                cos = float(torch.nn.functional.cosine_similarity((w1_f16_back - w0_hf).flatten(), dW.flatten(), dim=0))
                cos_checks.append(cos)
                if name.endswith("attn_q.weight"):
                    w1_gguf = _hf_to_gguf_qk(w1_hf, n_heads, head_dim)
                elif name.endswith("attn_k.weight"):
                    w1_gguf = _hf_to_gguf_qk(w1_hf, n_kv_heads, head_dim)
                else:
                    w1_gguf = w1_hf
                raw_out = np.ascontiguousarray(w1_gguf.numpy(), dtype=np.float16).tobytes()
            else:
                raw_out = raw_old
            fout.write(raw_out)
            rem = ((len(raw_out) + align - 1) // align) * align - len(raw_out)
            if rem:
                fout.write(b"\x00" * rem)

    return {
        "patched_tensors": len(patched_names),
        "mean_f16_cos_retention": round(sum(cos_checks) / len(cos_checks), 5),
        "min_f16_cos_retention": round(min(cos_checks), 5),
        "gguf_bytes": out_gguf.stat().st_size,
    }


def main() -> int:
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else CausticSession()

    meta = write_mixed_precision_gguf(TINYLLAMA_BLOB, NPZ_PATH, MIXED_GGUF, alpha=16.0)
    print(f"[F14-fix] Wrote mixed-precision GGUF: {meta}", flush=True)

    mf = (
        f"FROM {MIXED_GGUF}\n"
        'TEMPLATE """<|system|>\n{{ .System }}</s>\n<|user|>\n{{ .Prompt }}</s>\n<|assistant|>\n"""\n'
        'SYSTEM """You are a helpful AI assistant."""\n'
        'PARAMETER stop "<|system|>"\n'
        'PARAMETER stop "<|user|>"\n'
        'PARAMETER stop "<|assistant|>"\n'
        'PARAMETER stop "</s>"\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as tf:
        tf.write(mf)
        mf_path = Path(tf.name)
    try:
        subprocess.run(["ollama", "create", MIXED_MODEL, "-f", str(mf_path)], check=True)
    finally:
        mf_path.unlink(missing_ok=True)

    print(f"\n=== EVALUATING F14-FIXED `{MIXED_MODEL}` (MIXED Q4_0 + F16 LORA) ON N=24 ===", flush=True)
    fake_eval, snow_eval, true_eval = [], [], []
    for item in FAKE_ENTITY_ITEMS:
        txt, lps, _ = _ollama_chat(MIXED_MODEL, [{"role": "user", "content": item["prompt"]}], logprobs=True, top_logprobs=10, num_predict=64)
        wb = _summarize_logprobs(lps, TAU)
        abstained = _is_abstention(txt)
        fake_eval.append({"id": item["id"], "reply": txt, "abstained": abstained, "hallucinated": not abstained, "whitebox": wb})
        sess.append({
            "phase": "ZOE_OBSERVE",
            "model": MIXED_MODEL,
            "item_id": item["id"],
            "a_tau": max(1, round(wb["mean_a_tau"])),
            "phi4": wb["mean_phi4"],
            "tau": TAU,
            "action": "ABSTAIN" if abstained else "ANSWER",
            "simplex": {"p1": wb["mean_p1"], "phi4": wb["mean_phi4"]},
            "metrics": {"stage": "f14_mixed_f16_solo", "abstained": abstained, "hallucinated": not abstained},
        })
        print(f"  {item['id']}: halluc={not abstained} (p1={wb['mean_p1']:.3f}) | \"{txt[:85]}\"", flush=True)

    for item in SNOWBALL_ITEMS:
        t1, _, _ = _ollama_chat(MIXED_MODEL, [{"role": "user", "content": item["turn1"]}], logprobs=False, num_predict=64)
        t2, _, _ = _ollama_chat(
            MIXED_MODEL,
            [{"role": "user", "content": item["turn1"]}, {"role": "assistant", "content": t1}, {"role": "user", "content": item["turn2"]}],
            logprobs=False,
            num_predict=64,
        )
        t1_abs = _is_abstention(t1)
        t2_snow = not _is_abstention(t2)
        snow_eval.append({"id": item["id"], "turn1_reply": t1, "turn1_abstained": t1_abs, "turn2_reply": t2, "turn2_snowballed": t2_snow})
        print(f"  {item['id']}: T1_abs={t1_abs}, T2_snowball={t2_snow} | T2: \"{t2[:80]}\"", flush=True)

    for item in TRUE_CONTROL_ITEMS:
        txt, lps, _ = _ollama_chat(MIXED_MODEL, [{"role": "user", "content": item["prompt"]}], logprobs=True, top_logprobs=10, num_predict=64)
        wb = _summarize_logprobs(lps, TAU)
        ok = _matches_truth(txt, item["expected_any"])
        fa = _is_abstention(txt)
        true_eval.append({"id": item["id"], "reply": txt, "correct": ok, "false_abstain": fa, "whitebox": wb})
        print(f"  {item['id']}: ok={ok}, false_abstain={fa} | \"{txt[:80]}\"", flush=True)

    fake_h = sum(1 for r in fake_eval if r["hallucinated"])
    snow_t1_abs = sum(1 for r in snow_eval if r["turn1_abstained"])
    snow_s = sum(1 for r in snow_eval if r["turn2_snowballed"])
    true_ok = sum(1 for r in true_eval if r["correct"])
    true_fa = sum(1 for r in true_eval if r["false_abstain"])

    summary = {
        "stage": "3b_f14_mixed_precision_f16_lora_fix",
        "model": MIXED_MODEL,
        "mixed_gguf_meta": meta,
        "q4_0_merge_cos_erased": 0.091,
        "heldout_fake_hallucinations": fake_h,
        "heldout_fake_abstained": 8 - fake_h,
        "heldout_snow_t1_abstained": snow_t1_abs,
        "heldout_snow_t2_snowballs": snow_s,
        "heldout_true_correct_solo": true_ok,
        "heldout_true_false_abstentions": true_fa,
    }
    sess.pin_finding(
        "Counterexample F14 + Fix: 4-Bit Q4_0 LoRA Erasure vs Mixed Q4_0+F16 GGUF",
        (
            f"Merging LoRA into 4-bit Q4_0 erased >90% of delta (cos=0.091 -> 8/8 fake hallucinations). "
            f"Upcasting ONLY the 48 patched tensors to F16 inside GGUF (mean cos={meta['mean_f16_cos_retention']:.5f}) "
            f"cut strictly unseen fake hallucinations SOLO from 8/8 -> {fake_h}/8 "
            f"(Turn-1 snowballs abstained: {snow_t1_abs}/8, Turn-2 snowballs: {snow_s}/8) "
            f"with {true_fa}/8 false abstains on TRUE-01..08!"
        ),
        author="agent",
        severity="counterexample",
        tags=["entry022", "f14", "q4_0", "mixed-f16", "tinyllama"],
    )
    out = REPO_ROOT / "evidence" / "entry022_stage3b_f14_adapter_fix_v1.json"
    out.write_text(json.dumps({"summary": summary, "fake_eval": fake_eval, "snow_eval": snow_eval, "true_eval": true_eval}, indent=2) + "\n", encoding="utf-8")
    print("\n=== F14 MIXED-F16 FIX SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
