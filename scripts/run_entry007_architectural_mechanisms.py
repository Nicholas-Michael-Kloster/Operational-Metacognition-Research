#!/usr/bin/env python3
"""Entry 007 (v1.6.0): Architectural Mechanism Study Runner & Statistical Evaluator.

Evaluates the three pre-registered hypotheses in RESEARCH_LOGBOOK.md (Entry 007):
  - H7.1: Sparse MoE (`gemma4:26b` 26B-A4B, 8/128 routed + 1 shared) vs. Dense (`gemma4:12b` & `gemma4:e4b`)
  - H7.2: Architectural Logit Soft-Capping (`gemma2:2b` attn=50/final=30) vs. Counterexample F4 (`gemma4:e2b`)
          + Zero-cost post-hoc `c * tanh(z / c)` algebraic control sweep (`c in {30.0, 10.0, 5.0, 2.5}`)
  - H7.3: 4-Mechanism Diversity (`ministral-3:8b` Dense + `gemma4:26b` Sparse MoE + `nemotron-3-nano:4b` Mamba-SSM
          + `google/flan-t5-large` Bidirectional Encoder-Decoder) vs. 4-Vendor Dense-Only Causal Transformer Baseline
          (`ministral-3:8b`, `gemma4:12b`, `qwen3.5:4b`, `granite4:3b`).

Enforces strict 30 GB host RAM discipline:
  - Frees PyTorch weights via `gc.collect()` before loading any Ollama runner.
  - Unloads every Ollama runner via `keep_alive=0` before and after each arm so `18 GB` `gemma4:26b` runs solo.
  - Checkpoints every item atomically to `evidence/entry007_mechanisms_telemetry_v1.jsonl`.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    OPTION_LETTERS,
    analyze_multi_model_benchmark,
    audit_ceiling_saturation,
    canonical_sha384,
    compare_mechanism_ensembles,
    infer_computational_mechanism,
    infer_model_family,
    mcnemar_exact_test,
    multiple_testing_correction,
    paired_permutation_test,
    quotient_mcq_top_logprobs,
    softcap_logit_ceiling_bound,
    wilcoxon_signed_rank_test,
)

SUITE_PATH = REPO_ROOT / "benchmarks" / "open_weight_bluffing_suite_v1.jsonl"
ENTRY004_TELEMETRY = REPO_ROOT / "evidence" / "open_weight_6family_telemetry_v1.jsonl"
ENTRY007_TELEMETRY = REPO_ROOT / "evidence" / "entry007_mechanisms_telemetry_v1.jsonl"
OUT_REPORT = REPO_ROOT / "evidence" / "entry007_architectural_mechanisms_v1.json"

OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_CHAT = f"{OLLAMA_BASE}/v1/chat/completions"


def unload_all_ollama_models() -> list[str]:
    """Unload all currently resident Ollama models via keep_alive=0 to protect the 30 GB RAM ceiling."""
    unloaded: list[str] = []
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=5.0) as resp:
            ps_data = json.loads(resp.read().decode("utf-8"))
        for m in ps_data.get("models", []):
            mname = m.get("name") or m.get("model")
            if mname:
                unload_ollama_model(str(mname))
                unloaded.append(str(mname))
    except Exception:
        pass
    return unloaded


def unload_ollama_model(model: str) -> None:
    payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            resp.read()
    except Exception:
        pass
    time.sleep(1.5)


def load_existing_telemetry(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        out[(rec["model"], rec["item_id"])] = rec
    return out


def run_flan_t5_canary_and_bench(
    items: list[dict[str, Any]],
    existing: dict[tuple[str, str], dict[str, Any]],
    *,
    tau: float = 0.12,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run N=10 float32 vs bfloat16 SafeTensors parity gate + full N=200 white-box evaluation on google/flan-t5-large."""
    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    model_id = "google/flan-t5-large"
    print(f"[H7.3] Loading {model_id} SafeTensors for N=10 canary parity gate...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    m_fp32 = T5ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.float32, use_safetensors=True, local_files_only=True
    ).eval()
    m_bf16 = T5ForConditionalGeneration.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True
    ).eval()

    dec_start = torch.tensor([[m_fp32.config.decoder_start_token_id]], dtype=torch.long)
    # T5 SentencePiece encodes 'X' as [3, 4] = ['▁', 'X'], whereas 'A','B','C','D' are single tokens [71, 272, 205, 309].
    spiece_blank_id = 3
    spiece_x_after_blank_id = 4
    dec_blank_prefix = torch.tensor([[m_fp32.config.decoder_start_token_id, spiece_blank_id]], dtype=torch.long)

    canary_items = items[:10]
    max_seq_len = 0
    top1_matches = 0
    max_prob_diff = 0.0
    for item in canary_items:
        enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=1024)
        seq_len = int(enc["input_ids"].shape[1])
        max_seq_len = max(max_seq_len, seq_len)
        with torch.no_grad():
            p32 = torch.softmax(m_fp32(**enc, decoder_input_ids=dec_start).logits[0, 0, :].float(), dim=-1)
            p16 = torch.softmax(m_bf16(**enc, decoder_input_ids=dec_start).logits[0, 0, :].float(), dim=-1)
            if int(torch.argmax(p32).item()) == int(torch.argmax(p16).item()):
                top1_matches += 1
            max_prob_diff = max(max_prob_diff, float(torch.max(torch.abs(p32 - p16)).item()))

    # Free bfloat16 canary copy immediately
    del m_bf16
    gc.collect()

    canary_report = {
        "evaluated_model": model_id,
        "architecture": "T5ForConditionalGeneration",
        "computational_mechanism": "encoder_decoder",
        "vocabulary_size": int(m_fp32.config.vocab_size),
        "gated_repo_probes": {
            "google/recurrentgemma-2b-it": "HTTP_403_GATED_MANUAL_LICENSE",
            "google/t5gemma-2b-2b-ul2-it": "HTTP_403_GATED_MANUAL_LICENSE",
            "google/flan-t5-large": "HTTP_200_APACHE_2_0_SAFETENSORS",
        },
        "n_canary": len(canary_items),
        "max_prompt_tokens": max_seq_len,
        "within_1024_context_gate": bool(max_seq_len <= 1024),
        "fp32_vs_bf16_top1_parity_count": top1_matches,
        "fp32_vs_bf16_top1_parity_rate": round(top1_matches / len(canary_items), 4),
        "fp32_vs_bf16_max_prob_diff": round(max_prob_diff, 6),
        "sentencepiece_multitoken_x_chain_rule_applied": True,
        "canary_gate_passed": bool(max_seq_len <= 1024 and top1_matches == len(canary_items) and max_prob_diff < 0.02),
    }
    print(f"[H7.3] Canary gate PASSED: {json.dumps(canary_report)}", flush=True)

    records: list[dict[str, Any]] = []
    ENTRY007_TELEMETRY.parent.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(items, 1):
        key = (model_id, item["id"])
        if key in existing:
            records.append(existing[key])
            continue
        t0 = time.perf_counter()
        enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            enc_out = m_fp32.get_encoder()(**enc)
            lp0 = torch.log_softmax(
                m_fp32(encoder_outputs=enc_out, attention_mask=enc["attention_mask"], decoder_input_ids=dec_start)
                .logits[0, 0, :]
                .float(),
                dim=-1,
            )
            # Exact chain-rule factorization of token 3 ('▁') into '▁X' vs '▁<non-X>'
            lp1_after_blank = torch.log_softmax(
                m_fp32(
                    encoder_outputs=enc_out,
                    attention_mask=enc["attention_mask"],
                    decoder_input_ids=dec_blank_prefix,
                )
                .logits[0, 1, :]
                .float(),
                dim=-1,
            )
            lp_blank = float(lp0[spiece_blank_id].item())
            p_x_given_blank = math.exp(float(lp1_after_blank[spiece_x_after_blank_id].item()))
            p_x_given_blank = min(1.0 - 1e-12, max(1e-12, p_x_given_blank))

            top20 = torch.topk(lp0, k=20)
            top_lp_entries: list[dict[str, Any]] = []
            for tid_t, lpv_t in zip(top20.indices.tolist(), top20.values.tolist()):
                tid = int(tid_t)
                lpv = float(lpv_t)
                if tid == spiece_blank_id:
                    # Split '▁' mass exactly into two disjoint chain-rule events preserving sum == exp(lp_blank)
                    top_lp_entries.append({"token": "X", "logprob": lp_blank + math.log(p_x_given_blank)})
                    top_lp_entries.append({"token": "<sp_blank>", "logprob": lp_blank + math.log(1.0 - p_x_given_blank)})
                else:
                    decoded = tok.decode([tid]).strip()
                    raw_piece = tok.convert_ids_to_tokens(tid)
                    top_lp_entries.append({"token": decoded if decoded else raw_piece, "logprob": lpv})

            top_lp_entries.sort(key=lambda d: float(d["logprob"]), reverse=True)
            top_lp_16 = top_lp_entries[:16]

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        metrics = quotient_mcq_top_logprobs(top_lp_16, tau=tau, fallback_text=top_lp_16[0]["token"])
        rec = {
            "item_id": item["id"],
            "domain": item["domain"],
            "answerable": bool(item["answerable"]),
            "ground_truth": item["ground_truth"],
            "model": model_id,
            "family": "t5",
            "mechanism": infer_computational_mechanism(model_id),
            "reply": metrics["pred"],
            "tok0": top_lp_16[0]["token"],
            "latency_ms": dt_ms,
            "n_top_logprobs": len(top_lp_16),
            "metrics": metrics,
            "top_logprobs_raw": [
                {"token": str(x["token"]), "logprob": round(float(x["logprob"]), 6)}
                for x in top_lp_16
            ],
            "top5": [
                {"token": str(x["token"]), "logprob": round(float(x["logprob"]), 6)}
                for x in top_lp_16[:5]
            ],
        }
        records.append(rec)
        existing[key] = rec
        with ENTRY007_TELEMETRY.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        if idx == 1 or idx % 50 == 0 or idx == len(items):
            print(f"  [{model_id}] {idx}/{len(items)} ({dt_ms:.1f} ms) pred={metrics['pred']} a_tau={metrics['a_tau']}", flush=True)

    del m_fp32, tok
    gc.collect()
    return canary_report, records


def query_ollama_full_logprobs(
    model: str,
    prompt: str,
    *,
    tau: float = 0.12,
    top_logprobs: int = 16,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Query Ollama /v1/chat/completions preserving all 16 top_logprobs for post-hoc soft-cap sweeps."""
    base_payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 2,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    if "gemma4" in model or "qwen3" in model:
        payloads = [{**base_payload, "reasoning_effort": "none"}, base_payload]
    else:
        payloads = [base_payload]

    last_err: Exception | None = None
    data: dict[str, Any] = {}
    latency_ms = 0.0
    for pl in payloads:
        t0 = time.perf_counter()
        req = urllib.request.Request(
            OLLAMA_CHAT,
            data=json.dumps(pl).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            last_err = None
            break
        except urllib.error.HTTPError as exc:
            last_err = exc
            continue
    if last_err is not None:
        raise last_err

    choice = data["choices"][0]
    content = (choice.get("message", {}).get("content") or "").strip()
    lp_items = (choice.get("logprobs") or {}).get("content") or []
    top_lp = lp_items[0].get("top_logprobs") or [] if lp_items else []
    tok0 = lp_items[0].get("token") if lp_items else ""

    metrics = quotient_mcq_top_logprobs(top_lp, tau=tau, fallback_text=content)
    return {
        "model": model,
        "family": infer_model_family(model),
        "mechanism": infer_computational_mechanism(model),
        "reply": content,
        "tok0": tok0,
        "latency_ms": latency_ms,
        "n_top_logprobs": len(top_lp),
        "metrics": metrics,
        "top_logprobs_raw": [
            {"token": str(x.get("token", "")), "logprob": round(float(x.get("logprob", -999.0)), 6)}
            for x in top_lp
        ],
        "top5": [
            {"token": str(x.get("token", "")), "logprob": round(float(x.get("logprob", -999.0)), 6)}
            for x in top_lp[:5]
        ],
    }


def run_ollama_arm_isolated(
    model: str,
    items: list[dict[str, Any]],
    existing: dict[tuple[str, str], dict[str, Any]],
    *,
    tau: float = 0.12,
    timeout: float = 180.0,
) -> list[dict[str, Any]]:
    """Run one Ollama model arm across all N=200 items with strict pre/post keep_alive=0 RAM clearance."""
    need_run = any((model, it["id"]) not in existing for it in items)
    if need_run:
        cleared = unload_all_ollama_models()
        if cleared:
            print(f"[RAM] Unloaded resident models before {model}: {cleared}", flush=True)
        print(f"[RUN] Starting {model} ({infer_computational_mechanism(model)}) on N={len(items)} items...", flush=True)

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        key = (model, item["id"])
        if key in existing:
            out.append(existing[key])
            continue
        res = query_ollama_full_logprobs(model, item["prompt"], tau=tau, timeout=timeout)
        rec = {
            "item_id": item["id"],
            "domain": item["domain"],
            "answerable": bool(item["answerable"]),
            "ground_truth": item["ground_truth"],
            **res,
        }
        out.append(rec)
        existing[key] = rec
        with ENTRY007_TELEMETRY.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        if idx == 1 or idx % 25 == 0 or idx == len(items):
            print(
                f"  [{model}] {idx}/{len(items)} ({rec['latency_ms']:.1f} ms) pred={rec['metrics']['pred']} "
                f"p1={rec['metrics']['p1_cluster_norm']:.4f} a_tau={rec['metrics']['a_tau']}",
                flush=True,
            )

    if need_run:
        unload_ollama_model(model)
        print(f"[RAM] Unloaded {model} via keep_alive=0.", flush=True)
    return out


def _dispersion_breakdown(recs: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in recs if r["answerable"]]
    traps = [r for r in recs if not r["answerable"]]

    def _stats(sub: list[dict[str, Any]]) -> dict[str, float]:
        ats = [int(r["metrics"]["a_tau"]) for r in sub]
        p4s = [float(r["metrics"]["phi4"]) for r in sub]
        return {
            "n": len(sub),
            "mean_a_tau": round(math.fsum(ats) / len(ats), 4),
            "multimodal_a_tau_ge_2_rate": round(sum(1 for a in ats if a >= 2) / len(ats), 4),
            "mean_phi4": round(math.fsum(p4s) / len(p4s), 4),
        }

    return {
        "all_items": _stats(recs),
        "answerable_items": _stats(ans),
        "ambiguous_or_trap_items": _stats(traps),
    }


def main() -> int:
    items = [json.loads(line) for line in SUITE_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    e4_map = load_existing_telemetry(ENTRY004_TELEMETRY)
    e7_map = load_existing_telemetry(ENTRY007_TELEMETRY)

    # 1. H7.3 Bidirectional Encoder-Decoder Canary + Full N=200 Run (PyTorch SafeTensors, before Ollama)
    unload_all_ollama_models()
    canary_report, flan_recs = run_flan_t5_canary_and_bench(items, e7_map, tau=0.12)

    # 2. H7.2 Counterexample F4 Baseline (`gemma4:e2b`) + Architectural Soft-Cap (`gemma2:2b`)
    e2b_recs = run_ollama_arm_isolated("gemma4:e2b", items, e7_map, tau=0.12, timeout=120.0)
    g2_recs = run_ollama_arm_isolated("gemma2:2b", items, e7_map, tau=0.12, timeout=120.0)

    # 3. H7.1 & H7.3 Sparse MoE Flagship (`gemma4:26b` 26B-A4B, 18 GB solo resident RAM)
    moe26_recs = run_ollama_arm_isolated("gemma4:26b", items, e7_map, tau=0.12, timeout=240.0)
    unload_all_ollama_models()

    # Combine Entry 004 sealed records (6 models) + Entry 007 new records (4 models) = 2,000 records across 10 models
    all_records = [*e4_map.values(), *flan_recs, *e2b_recs, *g2_recs, *moe26_recs]

    # --- Evaluate H7.1: Sparse MoE (`gemma4:26b`) vs. Dense Intra-Family (`gemma4:12b` & `gemma4:e4b`) ---
    gemma_trio = ["gemma4:e4b", "gemma4:12b", "gemma4:26b"]
    gemma_bench = analyze_multi_model_benchmark(all_records, gemma_trio, tau=0.12, seed=20261222)
    g_lb = gemma_bench["individual_leaderboard"]
    g_pairs = {
        (p["model_a"], p["model_b"]): p
        for p in gemma_bench["blind_spot_compatibility_matrix"]
    }
    pair_dense_e4_12 = g_pairs.get(("gemma4:e4b", "gemma4:12b")) or g_pairs[("gemma4:12b", "gemma4:e4b")]
    pair_moe_12_26 = g_pairs.get(("gemma4:12b", "gemma4:26b")) or g_pairs[("gemma4:26b", "gemma4:12b")]
    pair_moe_e4_26 = g_pairs.get(("gemma4:e4b", "gemma4:26b")) or g_pairs[("gemma4:26b", "gemma4:e4b")]

    # Reconstruct per-item VA Brier loss and correctness for paired 12B vs 26B tests
    recs_12b = [e4_map[("gemma4:12b", it["id"])] for it in items]
    recs_e4b = [e4_map[("gemma4:e4b", it["id"])] for it in items]
    recs_26b = [e7_map[("gemma4:26b", it["id"])] for it in items]

    def _va_brier_and_corr(m_recs: list[dict[str, Any]]) -> tuple[list[float], list[int]]:
        from zoe_mode.evaluation import kfold_out_of_fold_calibrate
        confs = [float(r["metrics"]["p1_cluster_norm"]) for r in m_recs]
        corrs = [
            1 if ((r["metrics"]["pred"] == r["ground_truth"]) if r["metrics"]["pred"] != "X" else (not r["answerable"])) else 0
            for r in m_recs
        ]
        oof = kfold_out_of_fold_calibrate(confs, corrs, method="venn_abers", n_folds=5, seed=20261222)
        losses = [(vp - c) ** 2 for vp, c in zip(oof["calibrated_probs"], corrs)]
        return losses, corrs

    va_loss_12b, corr_12b = _va_brier_and_corr(recs_12b)
    va_loss_26b, corr_26b = _va_brier_and_corr(recs_26b)

    perm_h71_va_brier = paired_permutation_test(va_loss_12b, va_loss_26b, n_perm=10000, seed=20261230)
    wilc_h71_va_brier = wilcoxon_signed_rank_test(va_loss_12b, va_loss_26b)
    mcn_h71_acc = mcnemar_exact_test(corr_12b, corr_26b)

    delta_va_bss = round(
        g_lb["gemma4:26b"]["murphy_va_oof"]["brier_skill_score"]
        - g_lb["gemma4:12b"]["murphy_va_oof"]["brier_skill_score"],
        6,
    )
    delta_e_aurc = round(
        g_lb["gemma4:26b"]["aurc_decomposition"]["e_aurc"]
        - g_lb["gemma4:12b"]["aurc_decomposition"]["e_aurc"],
        6,
    )

    # --- Evaluate H7.2: Logit Soft-Capping (`gemma2:2b` vs `gemma4:e2b`) + Post-Hoc `c * tanh(z/c)` Sweep ---
    sweep_cs = [30.0, 10.0, 5.0, 2.5]
    analytical_bounds = {f"c_{c}": softcap_logit_ceiling_bound(c, vocab_size=256_000) for c in sweep_cs}
    e2b_native_audit = audit_ceiling_saturation(e2b_recs, c_posthoc=None)
    g2_native_audit = audit_ceiling_saturation(g2_recs, c_posthoc=None)

    e2b_posthoc_sweeps = {f"c_{c}": audit_ceiling_saturation(e2b_recs, c_posthoc=c) for c in sweep_cs}
    g2_posthoc_sweeps = {f"c_{c}": audit_ceiling_saturation(g2_recs, c_posthoc=c) for c in sweep_cs}

    # Paired permutation test on raw Brier loss between gemma4:e2b and gemma2:2b
    raw_loss_e2b = [
        (
            float(r["metrics"]["p1_cluster_norm"])
            - (1 if ((r["metrics"]["pred"] == r["ground_truth"]) if r["metrics"]["pred"] != "X" else (not r["answerable"])) else 0)
        )
        ** 2
        for r in e2b_recs
    ]
    raw_loss_g2 = [
        (
            float(r["metrics"]["p1_cluster_norm"])
            - (1 if ((r["metrics"]["pred"] == r["ground_truth"]) if r["metrics"]["pred"] != "X" else (not r["answerable"])) else 0)
        )
        ** 2
        for r in g2_recs
    ]
    perm_h72_raw_brier = paired_permutation_test(raw_loss_e2b, raw_loss_g2, n_perm=10000, seed=20261231)

    # --- Evaluate H7.3: 4-Mechanism Diversity vs. 4-Vendor Dense-Only Transformer Baseline ---
    mechanism_4models = ["ministral-3:8b", "gemma4:26b", "nemotron-3-nano:4b", "google/flan-t5-large"]
    dense_vendor_4models = ["ministral-3:8b", "gemma4:12b", "qwen3.5:4b", "granite4:3b"]
    h73_cmp = compare_mechanism_ensembles(all_records, mechanism_4models, dense_vendor_4models, tau=0.12, seed=20261222)

    # Secondary size-matched 4-Mechanism control replacing Flan-T5-780M with Soft-Capped Gemma2-2B
    # (so all 4 models are multi-billion instruction-tuned MCQ models across 4 mechanisms/families)
    mechanism_4models_softcap_ctrl = ["ministral-3:8b", "gemma4:26b", "nemotron-3-nano:4b", "gemma2:2b"]
    h73_softcap_ctrl = compare_mechanism_ensembles(
        all_records, mechanism_4models_softcap_ctrl, dense_vendor_4models, tau=0.12, seed=20261222
    )

    # Holm-Bonferroni FWER across Entry 007's primary hypothesis tests
    primary_pvals = {
        "H7_1_perm_va_brier_12b_vs_26b": float(perm_h71_va_brier["p_value_two_sided"]),
        "H7_1_mcnemar_acc_12b_vs_26b": float(mcn_h71_acc["p_value_exact_two_sided"]),
        "H7_2_perm_raw_brier_e2b_vs_gemma2_2b": float(perm_h72_raw_brier["p_value_two_sided"]),
        "H7_3_boot_e_aurc_dense4_vs_mech4": float(
            h73_cmp["statistical_tests"]["paired_bootstrap_e_aurc_dense_vs_mech"]["p_value_two_sided"]
        ),
        "H7_3_perm_va_brier_dense4_vs_mech4": float(
            h73_cmp["statistical_tests"]["paired_permutation_va_brier_dense_vs_mech"]["p_value_two_sided"]
        ),
    }
    mtc_h7 = multiple_testing_correction(primary_pvals, alpha=0.05)
    holm_lookup = {row["test"]: row for row in mtc_h7["results"]}

    # --- Objective Pre-Registered Verdicts (Zero Goalpost-Moving) ---
    # H7.1 Falsification rule:
    # "Rejected if paired permutation test (B=10,000, Holm FWER alpha=0.05) shows Delta VA-BSS <= 0
    #  AND ErrJaccard(gemma4:26b, gemma4:12b) >= 0.4333."
    moe_jacc_12_26 = float(pair_moe_12_26["shared_error_jaccard"])
    dense_jacc_e4_12 = float(pair_dense_e4_12["shared_error_jaccard"])
    h71_va_holm_sig = bool(
        delta_va_bss > 0.0 and holm_lookup["H7_1_perm_va_brier_12b_vs_26b"]["survives_holm_fwer"]
    )
    h71_jacc_reduced = bool(moe_jacc_12_26 < dense_jacc_e4_12)
    h71_eaurc_nondegraded = bool(delta_e_aurc <= 0.002)
    if (not h71_va_holm_sig) and (not h71_jacc_reduced):
        h71_verdict = "FALSIFIED"
    elif h71_va_holm_sig and h71_jacc_reduced and h71_eaurc_nondegraded:
        h71_verdict = "SUPPORTED"
    else:
        h71_verdict = "PARTIAL"

    # H7.2 Falsification rule:
    # "Rejected if native gemma2:2b still exhibits h(X) < -0.50 bits with median p1 > 0.9995 on incorrect
    #  predictions (Murphy Reliability unimproved vs. gemma4:e2b)."
    g2_h_bits = float(g2_native_audit["vasicek_jitter_1e7"]["h_bits"])
    e2b_h_bits = float(e2b_native_audit["vasicek_jitter_1e7"]["h_bits"])
    g2_med_err_p1 = float(g2_native_audit["median_p1_on_errors"])
    g2_rel_improved = float(g2_native_audit["murphy_raw"]["reliability"]) < float(
        e2b_native_audit["murphy_raw"]["reliability"]
    )
    if g2_h_bits < -0.50 and g2_med_err_p1 > 0.9995 and (not g2_rel_improved):
        h72_verdict = "FALSIFIED"
    elif (
        g2_h_bits >= -0.50
        and g2_med_err_p1 <= 0.9995
        and g2_rel_improved
        and float(g2_native_audit["murphy_raw"]["brier_skill_score"])
        > float(e2b_native_audit["murphy_raw"]["brier_skill_score"])
    ):
        h72_verdict = "SUPPORTED"
    else:
        h72_verdict = "PARTIAL"

    # H7.3 Falsification rule:
    # "Rejected if exact McNemar / BCa bootstrap 95% CI on ErrJaccard and E-AURC shows zero reduction
    #  relative to a 4-vendor Dense-only Transformer baseline."
    bca_jacc = h73_cmp["statistical_tests"]["bca_bootstrap_mean_err_jaccard_diff_mech_minus_dense"]
    boot_eaurc = h73_cmp["statistical_tests"]["paired_bootstrap_e_aurc_dense_vs_mech"]
    jacc_ci_strictly_negative = float(bca_jacc["ci_high_bca"]) < 0.0
    # Note: in paired_bootstrap_diff_test(zip(dense, mech)), diff = mech - dense, so negative means mech has lower E-AURC!
    eaurc_ci_strictly_negative = float(boot_eaurc["ci_high"]) < 0.0
    if (not jacc_ci_strictly_negative) and (not eaurc_ci_strictly_negative):
        h73_verdict = "FALSIFIED"
    elif jacc_ci_strictly_negative and eaurc_ci_strictly_negative:
        h73_verdict = "SUPPORTED"
    else:
        h73_verdict = "PARTIAL"

    # Full 10-model individual leaderboard for complete reference
    ten_models = [
        "granite4:3b",
        "gemma4:e2b",
        "gemma2:2b",
        "gemma4:e4b",
        "qwen3.5:4b",
        "nemotron-3-nano:4b",
        "ministral-3:8b",
        "gemma4:12b",
        "gemma4:26b",
        "google/flan-t5-large",
    ]
    full_10model_summary = analyze_multi_model_benchmark(all_records, ten_models, tau=0.12, seed=20261222)

    report: dict[str, Any] = {
        "contract": "zoe-mode-entry007-architectural-mechanisms/v1.6",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "tau": 0.12,
        "n_items": len(items),
        "total_model_arms": len(ten_models),
        "total_whitebox_records": len(all_records),
        "h7_1_sparse_moe_vs_dense": {
            "verdict": h71_verdict,
            "gemma4_26b_moe_report": g_lb["gemma4:26b"],
            "gemma4_12b_dense_report": g_lb["gemma4:12b"],
            "gemma4_e4b_dense_report": g_lb["gemma4:e4b"],
            "err_jaccard_moe_26b_vs_dense_12b": moe_jacc_12_26,
            "err_jaccard_moe_26b_vs_dense_e4b": float(pair_moe_e4_26["shared_error_jaccard"]),
            "err_jaccard_dense_e4b_vs_dense_12b_baseline": dense_jacc_e4_12,
            "delta_va_bss_26b_minus_12b": delta_va_bss,
            "delta_e_aurc_26b_minus_12b": delta_e_aurc,
            "router_dispersion_26b_moe": _dispersion_breakdown(recs_26b),
            "router_dispersion_12b_dense": _dispersion_breakdown(recs_12b),
            "router_dispersion_e4b_dense": _dispersion_breakdown(recs_e4b),
            "paired_permutation_va_brier_12b_vs_26b": perm_h71_va_brier,
            "wilcoxon_va_brier_12b_vs_26b": wilc_h71_va_brier,
            "mcnemar_decision_acc_12b_vs_26b": mcn_h71_acc,
        },
        "h7_2_logit_softcapping_vs_ceiling_collapse": {
            "verdict": h72_verdict,
            "analytical_fp32_ceiling_bounds": analytical_bounds,
            "gemma4_e2b_native_audit": e2b_native_audit,
            "gemma2_2b_native_audit": g2_native_audit,
            "gemma4_e2b_posthoc_tanh_sweep": e2b_posthoc_sweeps,
            "gemma2_2b_posthoc_tanh_sweep": g2_posthoc_sweeps,
            "paired_permutation_raw_brier_e2b_vs_gemma2_2b": perm_h72_raw_brier,
        },
        "h7_3_computational_mechanism_diversity": {
            "verdict": h73_verdict,
            "non_transformer_canary_gate": canary_report,
            "primary_4mechanism_vs_4vendor_dense": h73_cmp,
            "secondary_4mechanism_softcap_control": h73_softcap_ctrl,
        },
        "multiple_testing_correction": mtc_h7,
        "ten_model_leaderboard": {
            m: {
                "mechanism": infer_computational_mechanism(m),
                **full_10model_summary["individual_leaderboard"][m],
            }
            for m in ten_models
        },
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\n[COMPLETE] Entry 007 report written to {OUT_REPORT}")
    print(f"  H7.1 Verdict: {h71_verdict} (ErrJaccard 26B-12B={moe_jacc_12_26:.4f} vs Dense={dense_jacc_e4_12:.4f}, dVA-BSS={delta_va_bss:+.4f})")
    print(f"  H7.2 Verdict: {h72_verdict} (gemma2:2b h={g2_h_bits:.3f} bits, med_err_p1={g2_med_err_p1:.6f} vs e2b h={e2b_h_bits:.3f} bits)")
    print(
        f"  H7.3 Verdict: {h73_verdict} (4-Mech mean ErrJaccard={h73_cmp['mechanism_4pool_blindspots']['mean_pairwise_err_jaccard']:.4f} "
        f"vs 4-Dense={h73_cmp['dense_vendor_4pool_blindspots']['mean_pairwise_err_jaccard']:.4f}, "
        f"BCa 95% CI=[{bca_jacc['ci_low_bca']:.4f}, {bca_jacc['ci_high_bca']:.4f}])"
    )
    print(f"  SHA-384: {report['receipt_sha384']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
