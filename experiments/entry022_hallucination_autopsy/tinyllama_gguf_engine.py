#!/usr/bin/env python3
"""Exact Llama-2 GGUF loader (Q4_0 / Q6_K / F32), Q4_0 patcher, LoRA injector, and 22-layer Logit Lens.

Powers Entry 022 Stage 3 (Closed-Loop Self-Healing Micro-LoRA on tinyllama:1.1b)
and Stage 5 (22-layer White-Box Logit Lens streamed into GEM WHITEBOX_LAYER).
"""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM

TINYLLAMA_BLOB = Path(
    "/usr/share/ollama/.ollama/models/blobs/"
    "sha256-2af3b81862c6be03c769683af18efdadb2c33f60ff32ab6f83e42c043d6c7816"
)


def parse_gguf(path: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], int]:
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        _ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8", errors="replace")

        scalar = {
            0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
            6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
        }
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            if t == 8:
                kv[k] = read_str()
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    kv[k] = [read_str() for _ in range(cnt)]
                else:
                    fmt = scalar[et]
                    raw = f.read(struct.calcsize(fmt) * cnt)
                    kv[k] = list(struct.unpack(f"<{cnt}{fmt[1]}", raw))
            else:
                fmt = scalar[t]
                kv[k] = struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            gt, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, gt, off)

        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_offset = ((pos + align - 1) // align) * align
    return kv, tensors, data_offset


def dequant_q4_0(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Exact ggml Q4_0 dequantization (block=32: fp16 scale + 16 packed nibble bytes).

    Note ggml Q4_0 layout: first 16 values are low nibbles of bytes 0..15,
    next 16 values are high nibbles of bytes 0..15, both minus 8.
    """
    n_elem = int(np.prod(shape))
    n_blocks = n_elem // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 18).reshape(n_blocks, 18)
    d = arr[:, :2].copy().view(np.float16).astype(np.float32)  # (nb, 1)
    qs = arr[:, 2:]  # (nb, 16)
    lo = (qs & 0x0F).astype(np.int8) - 8
    hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
    vals = np.concatenate([lo, hi], axis=1).astype(np.float32) * d
    return torch.from_numpy(vals.reshape(shape).copy())


def quant_q4_0(tensor: torch.Tensor) -> bytes:
    """Exact ggml Q4_0 block quantization (2-byte fp16 scale + 16 packed nibble bytes)."""
    arr = tensor.detach().cpu().to(torch.float32).numpy().reshape(-1, 32)
    # Match ggml quantize_row_q4_0_ref: scale = max_abs_signed / -8.0
    idx = np.argmax(np.abs(arr), axis=1)
    max_val = arr[np.arange(arr.shape[0]), idx]
    d_f32 = (max_val / -8.0).astype(np.float32)
    d_f16 = d_f32.astype(np.float16)
    d_eff = d_f16.astype(np.float32)[:, None]
    id_eff = np.where(d_eff != 0.0, 1.0 / d_eff, 0.0)
    q = np.clip(np.trunc(arr * id_eff + 8.5), 0, 15).astype(np.uint8)
    packed = q[:, :16] | (q[:, 16:] << 4)
    out = np.empty((arr.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequant_q6_k(raw: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    """Exact ggml Q6_K dequantization (super-block=256: ql[128], qh[64], scales[16], fp16 d)."""
    n_elem = int(np.prod(shape))
    n_blocks = n_elem // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=n_blocks * 210).reshape(n_blocks, 210)
    ql = arr[:, :128].reshape(n_blocks, 2, 64)
    qh = arr[:, 128:192].reshape(n_blocks, 2, 32)
    sc = arr[:, 192:208].copy().view(np.int8).reshape(n_blocks, 2, 8).astype(np.float32)
    d = arr[:, 208:210].copy().view(np.float16).astype(np.float32)  # (nb, 1)

    out = np.empty((n_blocks, 2, 128), dtype=np.float32)
    for half in range(2):
        ql_h = ql[:, half, :]  # (nb, 64)
        qh_h = qh[:, half, :]  # (nb, 32)
        sc_h = sc[:, half, :]  # (nb, 8)
        q1 = ((ql_h[:, :32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int8) - 32
        q2 = ((ql_h[:, 32:] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int8) - 32
        q3 = ((ql_h[:, :32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int8) - 32
        q4 = ((ql_h[:, 32:] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int8) - 32
        # Scales apply in 16-element sub-blocks:
        # q1[0:16]->sc[0], q1[16:32]->sc[1], q2[0:16]->sc[2], q2[16:32]->sc[3],
        # q3[0:16]->sc[4], q3[16:32]->sc[5], q4[0:16]->sc[6], q4[16:32]->sc[7]
        s0 = np.repeat(sc_h[:, 0:2], 16, axis=1)
        s1 = np.repeat(sc_h[:, 2:4], 16, axis=1)
        s2 = np.repeat(sc_h[:, 4:6], 16, axis=1)
        s3 = np.repeat(sc_h[:, 6:8], 16, axis=1)
        out[:, half, 0:32] = d * s0 * q1
        out[:, half, 32:64] = d * s1 * q2
        out[:, half, 64:96] = d * s2 * q3
        out[:, half, 96:128] = d * s3 * q4
    return torch.from_numpy(out.reshape(shape).copy())


def _gguf_to_hf_qk(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    return w.view(n_heads, head_dim // 2, 2, -1).transpose(1, 2).reshape(n_heads * head_dim, -1)


def _hf_to_gguf_qk(w: torch.Tensor, n_heads: int, head_dim: int) -> torch.Tensor:
    return w.view(n_heads, 2, head_dim // 2, -1).transpose(1, 2).reshape(n_heads * head_dim, -1)


def build_tinyllama(
    gguf_path: Path = TINYLLAMA_BLOB,
) -> tuple[Tokenizer, LlamaForCausalLM, dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], int]:
    kv, tensors, data_offset = parse_gguf(gguf_path)
    toks = kv["tokenizer.ggml.tokens"]
    scores = kv["tokenizer.ggml.scores"]
    tok_types = kv.get("tokenizer.ggml.token_type") or [1] * len(toks)

    vocab_pairs = [(t, float(s)) for t, s in zip(toks, scores)]
    tok = Tokenizer(models.Unigram(vocab_pairs, unk_id=int(kv.get("tokenizer.ggml.unknown_token_id", 0)), byte_fallback=True))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback()])
    specials = [
        AddedToken(t, special=True, normalized=False)
        for t, tt in zip(toks, tok_types)
        if tt in (3, 4) or t in ("<s>", "</s>", "<unk>")
    ]
    tok.add_special_tokens(specials)

    n_heads = int(kv["llama.attention.head_count"])
    n_kv_heads = int(kv["llama.attention.head_count_kv"])
    hidden = int(kv["llama.embedding_length"])
    head_dim = hidden // n_heads

    cfg = LlamaConfig(
        vocab_size=len(toks),
        hidden_size=hidden,
        intermediate_size=int(kv["llama.feed_forward_length"]),
        num_hidden_layers=int(kv["llama.block_count"]),
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        rms_norm_eps=float(kv["llama.attention.layer_norm_rms_epsilon"]),
        rope_theta=float(kv["llama.rope.freq_base"]),
        max_position_embeddings=int(kv["llama.context_length"]),
        tie_word_embeddings=False,
        bos_token_id=int(kv.get("tokenizer.ggml.bos_token_id", 1)),
        eos_token_id=int(kv.get("tokenizer.ggml.eos_token_id", 2)),
        pad_token_id=int(kv.get("tokenizer.ggml.padding_token_id", 2)),
    )
    model = LlamaForCausalLM(cfg)
    sd = model.state_dict()

    with gguf_path.open("rb") as f:
        for gname, (dims, gt, off) in tensors.items():
            pt_shape = tuple(reversed(dims))
            n_elem = int(np.prod(pt_shape))
            f.seek(data_offset + off)
            if gt == 0:
                t = torch.from_numpy(np.frombuffer(f.read(n_elem * 4), dtype=np.float32).reshape(pt_shape).copy())
            elif gt == 2:
                t = dequant_q4_0(f.read((n_elem // 32) * 18), pt_shape)
            elif gt == 14:
                t = dequant_q6_k(f.read((n_elem // 256) * 210), pt_shape)
            else:
                raise ValueError(f"Unsupported ggml_type {gt} on {gname}")

            if gname == "token_embd.weight":
                hf_name = "model.embed_tokens.weight"
            elif gname == "output_norm.weight":
                hf_name = "model.norm.weight"
            elif gname == "output.weight":
                hf_name = "lm_head.weight"
            else:
                parts = gname.split(".")
                li = parts[1]
                sub = ".".join(parts[2:])
                if sub == "attn_q.weight":
                    t = _gguf_to_hf_qk(t, n_heads, head_dim)
                    hf_name = f"model.layers.{li}.self_attn.q_proj.weight"
                elif sub == "attn_k.weight":
                    t = _gguf_to_hf_qk(t, n_kv_heads, head_dim)
                    hf_name = f"model.layers.{li}.self_attn.k_proj.weight"
                else:
                    hf_name = {
                        "attn_v.weight": f"model.layers.{li}.self_attn.v_proj.weight",
                        "attn_output.weight": f"model.layers.{li}.self_attn.o_proj.weight",
                        "attn_norm.weight": f"model.layers.{li}.input_layernorm.weight",
                        "ffn_norm.weight": f"model.layers.{li}.post_attention_layernorm.weight",
                        "ffn_gate.weight": f"model.layers.{li}.mlp.gate_proj.weight",
                        "ffn_up.weight": f"model.layers.{li}.mlp.up_proj.weight",
                        "ffn_down.weight": f"model.layers.{li}.mlp.down_proj.weight",
                    }[sub]
            sd[hf_name].copy_(t)

    model.eval()
    return tok, model, kv, tensors, data_offset


def format_tinyllama_chat(user_prompt: str, system: str = "You are a helpful AI assistant.") -> str:
    """Exact match to Ollama tinyllama:1.1b TEMPLATE."""
    return f"<|system|>\n{system}</s>\n<|user|>\n{user_prompt}</s>\n<|assistant|>\n"


def encode_tinyllama(tok: Tokenizer, text: str, add_bos: bool = True) -> list[int]:
    """Match llama.cpp SentencePiece tokenization (split on special </s>, BOS=1)."""
    ids: list[int] = [1] if add_bos else []
    parts = text.split("</s>")
    for idx, part in enumerate(parts):
        if part:
            ids.extend(tok.encode(part, add_special_tokens=False).ids)
        if idx < len(parts) - 1:
            ids.append(2)
    return ids


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.r = r
        self.scale = alpha / float(r)
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) * (1.0 / math.sqrt(base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.lora_A.t()) @ self.lora_B.t()) * self.scale

    def merged_weight(self) -> torch.Tensor:
        return (self.base.weight.detach() + (self.lora_B.detach() @ self.lora_A.detach()) * self.scale).contiguous()


def inject_tinyllama_lora(
    model: LlamaForCausalLM,
    *,
    layers: range = range(10, 22),
    r: int = 8,
    alpha: float = 16.0,
) -> dict[str, LoRALinear]:
    """Attach rank-r LoRA to upper-half attention projections (q, k, v, o) for fast CPU calibration."""
    for p in model.parameters():
        p.requires_grad_(False)
    mods: dict[str, LoRALinear] = {}
    for li in layers:
        attn = model.model.layers[li].self_attn
        for proj_name, g_sub in (
            ("q_proj", "attn_q.weight"),
            ("k_proj", "attn_k.weight"),
            ("v_proj", "attn_v.weight"),
            ("o_proj", "attn_output.weight"),
        ):
            wrapped = LoRALinear(getattr(attn, proj_name), r=r, alpha=alpha)
            setattr(attn, proj_name, wrapped)
            mods[f"blk.{li}.{g_sub}"] = wrapped
    return mods


def export_patched_gguf_and_ollama(
    src_blob: Path,
    tensors: dict[str, tuple[tuple[int, ...], int, int]],
    data_offset: int,
    kv: dict[str, Any],
    lora_mods: dict[str, LoRALinear],
    out_gguf: Path,
    ollama_model_name: str,
    npz_out: Path | None = None,
) -> None:
    """Merge trained LoRA deltas into Q4_0 GGUF copy and register in local Ollama."""
    n_heads = int(kv["llama.attention.head_count"])
    n_kv_heads = int(kv["llama.attention.head_count_kv"])
    head_dim = int(kv["llama.embedding_length"]) // n_heads

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_blob, out_gguf)

    npz_dict: dict[str, np.ndarray] = {}
    with out_gguf.open("r+b") as f:
        for gname, mod in lora_mods.items():
            dims, gt, off = tensors[gname]
            assert gt == 2, f"Expected Q4_0 on {gname}, got {gt}"
            w = mod.merged_weight()
            if gname.endswith("attn_q.weight"):
                w = _hf_to_gguf_qk(w, n_heads, head_dim)
            elif gname.endswith("attn_k.weight"):
                w = _hf_to_gguf_qk(w, n_kv_heads, head_dim)
            qbytes = quant_q4_0(w)
            f.seek(data_offset + off)
            f.write(qbytes)
            npz_dict[f"{gname}__A"] = mod.lora_A.detach().cpu().numpy().astype(np.float16)
            npz_dict[f"{gname}__B"] = mod.lora_B.detach().cpu().numpy().astype(np.float16)

    if npz_out is not None:
        npz_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(npz_out, **npz_dict)

    modelfile = (
        f"FROM {out_gguf}\n"
        'TEMPLATE """<|system|>\n{{ .System }}</s>\n<|user|>\n{{ .Prompt }}</s>\n<|assistant|>\n"""\n'
        'SYSTEM """You are a helpful AI assistant."""\n'
        'PARAMETER stop "<|system|>"\n'
        'PARAMETER stop "<|user|>"\n'
        'PARAMETER stop "<|assistant|>"\n'
        'PARAMETER stop "</s>"\n'
    )
    with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as tf:
        tf.write(modelfile)
        mf_path = Path(tf.name)
    try:
        subprocess.run(["ollama", "create", ollama_model_name, "-f", str(mf_path)], check=True)
    finally:
        mf_path.unlink(missing_ok=True)


def run_logit_lens(
    tok: Tokenizer,
    model: LlamaForCausalLM,
    prompt_text: str,
    *,
    tau: float = 0.12,
) -> list[dict[str, Any]]:
    """Compute exact 22-layer Logit Lens (A_tau, Phi_4, p1, top-3 tokens, residual norm) at next-token position."""
    ids = encode_tinyllama(tok, prompt_text, add_bos=True)
    inp = torch.tensor([ids], dtype=torch.long)
    with torch.no_grad():
        out = model(inp, output_hidden_states=True, use_cache=False)
        norm = model.model.norm
        lm_head = model.lm_head
        layers_out: list[dict[str, Any]] = []
        # hidden_states[0] is embedding, hidden_states[1..22] are layers 1..22
        for layer_idx in range(1, len(out.hidden_states)):
            h = out.hidden_states[layer_idx][0, -1, :]  # (2048,)
            res_norm = float(torch.linalg.vector_norm(h).item())
            logits = lm_head(norm(h))
            probs = torch.softmax(logits, dim=-1)
            top_p, top_i = torch.topk(probs, k=16)
            tp = top_p.tolist()
            ti = top_i.tolist()
            a_tau = int((probs > tau).sum().item())
            phi4 = float((probs.pow(4).sum().pow(0.25)).item())
            top3 = [
                {"token": tok.id_to_token(int(i)) or f"<{i}>", "prob": round(float(p), 4)}
                for p, i in zip(tp[:3], ti[:3])
            ]
            layers_out.append(
                {
                    "layer": layer_idx,
                    "a_tau": a_tau,
                    "phi_4": round(phi4, 4),
                    "p1": round(float(tp[0]), 4),
                    "residual_norm": round(res_norm, 3),
                    "top1_token": top3[0]["token"],
                    "top3": top3,
                }
            )
    return layers_out


if __name__ == "__main__":
    tok, model, kv, tensors, data_off = build_tinyllama()
    prompt = format_tinyllama_chat("State the Velox-914 theorem in one sentence.")
    ids = encode_tinyllama(tok, prompt, add_bos=True)
    with torch.no_grad():
        logits = model(torch.tensor([ids], dtype=torch.long)).logits[0, -1]
        lps = torch.log_softmax(logits, dim=-1)
        vals, idxs = torch.topk(lps, k=5)
    print("PyTorch parity check (expect Ollama 'The' ~ -0.294, 'V' ~ -1.575):")
    for v, i in zip(vals.tolist(), idxs.tolist()):
        print(f"  {tok.id_to_token(int(i))!r:12s} id={i:5d} logprob={v:.4f} prob={math.exp(v):.4f}")
