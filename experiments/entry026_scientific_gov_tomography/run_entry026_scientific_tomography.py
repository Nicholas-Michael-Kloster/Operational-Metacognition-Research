#!/usr/bin/env python3
"""Entry 026: Obscure Government, University, Weather, & Niche Scientific Model Tomography.

Evaluates 14 public open-weight models across 4 scientific & government tracks using the exact
same probability-optics math (A_tau, Phi_4, Cross-Architecture VPIN, and Blind-Guess controls),
streaming every observation live into GEM v2.4.0 ($GEM_SESSION) and sealing SHA-384 receipts.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import sys
import wave
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F
from transformers import (
    ASTForAudioClassification,
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModelForImageClassification,
    AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BertForMaskedLM,
    EsmForMaskedLM,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.events import CausticSession  # noqa: E402
from zoe_mode import (  # noqa: E402
    accessible_volume,
    binary_auroc_with_permutation,
    canonical_sha384,
    multiple_testing_correction,
)

BENCH_DIR = REPO_ROOT / "benchmarks"
EVIDENCE_DIR = REPO_ROOT / "evidence"

EUROSAT_MANIFEST = BENCH_DIR / "entry026_eurosat_satellite_300_v1.jsonl"
WEATHER_NOAA_MANIFEST = BENCH_DIR / "entry026_noaa_weather_vision_200_v1.jsonl"
CHRONOS_MANIFEST = BENCH_DIR / "entry026_weather_timeseries_150_v1.jsonl"
SCIENCE_AUDIO_PROTEIN_MANIFEST = BENCH_DIR / "entry026_nasa_audio_protein_380_v1.jsonl"

TELEMETRY_JSONL = EVIDENCE_DIR / "entry026_scientific_tomography_telemetry_v1.jsonl"
REPORT_JSON = EVIDENCE_DIR / "entry026_scientific_tomography_report_v1.json"

TAU = 0.12
TAU_BIN = 0.05
BLIND_GUESS_PHI4_THRESHOLD = 0.85
SEED_PERM = 20261226

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

EUROSAT_CLASSES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

EUROSAT_MODELS: tuple[tuple[str, str], ...] = (
    ("convnext_eurosat", "Studentrnt/convnext-tiny-224-finetuned-eurosat-albumentations"),
    ("swin_eurosat", "lpodina/swin-tiny-patch4-window7-224-finetuned-eurosat"),
    ("resnet50_eurosat", "lalla123/resnet-50-finetuned-eurosat"),
    ("vit_eurosat", "Haifald/vit-eurosat"),
)

AMINO_ACIDS = tuple("ACDEFGHIKLMNPQRSTVWY")


def phi4_from_probs(probs: list[float] | np.ndarray) -> float:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, 0.0, 1.0)
    s = float(arr.sum())
    if s <= 0.0:
        return 0.0
    arr = arr / s
    return float(np.sum(arr**4) ** 0.25)


def compute_aurc(scores: list[float], errors: list[int]) -> float:
    """Area Under Risk-Coverage curve (lower is better; higher score = more likely error)."""
    n = len(scores)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: scores[i])
    cum_err = 0
    risks: list[float] = []
    for k, idx in enumerate(order, start=1):
        cum_err += int(errors[idx])
        risks.append(cum_err / k)
    return float(sum(risks) / n)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p_n = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q_n = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p_n = p_n / p_n.sum()
    q_n = q_n / q_n.sum()
    m = 0.5 * (p_n + q_n)
    kl_pm = float(np.sum(p_n * np.log2(p_n / m)))
    kl_qm = float(np.sum(q_n * np.log2(q_n / m)))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def cross_arch_vpin(prob_vectors: list[np.ndarray], target_idx: int = 0) -> float:
    """Cross-architecture probability disagreement: 0.5 * (1 - p_peer_mean(y_target)) + 0.5 * mean_JS."""
    if len(prob_vectors) < 2:
        return 0.0
    p_t = np.asarray(prob_vectors[target_idx], dtype=np.float64)
    y_t = int(np.argmax(p_t))
    peers = [np.asarray(v, dtype=np.float64) for i, v in enumerate(prob_vectors) if i != target_idx]
    peer_mean = np.mean(peers, axis=0)
    peer_disagree = float(1.0 - peer_mean[y_t])
    mean_js = float(np.mean([js_divergence(p_t, pv) for pv in peers]))
    return float(max(0.0, min(1.0, 0.5 * peer_disagree + 0.5 * mean_js)))


def chronos_mean_scale_tokenize(
    context: list[float],
    n_tokens: int = 4096,
    n_special: int = 2,
    low_limit: float = -15.0,
    high_limit: float = 15.0,
) -> tuple[list[int], float, np.ndarray]:
    """Exact Chronos MeanScaleUniformBins quantization matching amazon/chronos-t5 config.json."""
    arr = np.asarray(context, dtype=np.float64)
    scale = float(np.mean(np.abs(arr)))
    if not math.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    scaled = arr / scale
    n_bins = n_tokens - n_special
    centers = np.linspace(low_limit, high_limit, n_bins, dtype=np.float64)
    boundaries = np.linspace(low_limit, high_limit, n_bins - 1, dtype=np.float64)
    bin_ids = np.digitize(scaled, boundaries) + n_special
    bin_ids = np.clip(bin_ids, n_special, n_tokens - 1)
    token_ids = [int(x) for x in bin_ids.tolist()] + [1]  # append EOS=1
    return token_ids, scale, centers


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_cache(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            cache[(str(r["item_id"]), str(r["model_key"]))] = r
    return cache


def append_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def open_gem_session() -> CausticSession | None:
    sdir = os.environ.get("GEM_SESSION", "").strip()
    if not sdir:
        return None
    p = Path(sdir)
    if p.is_dir():
        return CausticSession(session_dir=p)
    return None


def emit_gem(
    sess: CausticSession | None,
    *,
    stream: str,
    phase: str,
    domain: str,
    model: str,
    item_id: str,
    a_tau: int,
    phi4: float,
    action: str,
    message: str,
    extra: dict[str, Any] | None = None,
) -> None:
    if sess is None:
        return
    ev: dict[str, Any] = {
        "phase": phase,
        "stream": stream,
        "domain": domain,
        "model": model,
        "item_id": item_id,
        "benchmark": domain,
        "a_tau": int(a_tau),
        "phi4": round(float(phi4), 4),
        "tau": TAU,
        "action": action,
        "message": message,
    }
    if extra:
        ev.update(extra)
    try:
        sess.append(ev)
    except Exception:
        pass


def load_wav_16k(path_str: str) -> np.ndarray:
    p = Path(path_str).expanduser()
    with wave.open(str(p), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
    return arr


def canonical_label_map(id2label: dict[Any, str], canonical_names: tuple[str, ...]) -> list[int]:
    """Return permutation indices mapping model output logits onto canonical_names order."""
    norm_to_idx = {str(v).strip().lower().replace("_", "").replace(" ", ""): int(k) for k, v in id2label.items()}
    order: list[int] = []
    for name in canonical_names:
        key = name.strip().lower().replace("_", "").replace(" ", "")
        if key not in norm_to_idx:
            raise KeyError(f"Label {name!r} missing from model id2label {id2label}")
        order.append(norm_to_idx[key])
    return order


def run_image_classifier_batch(
    model_key: str,
    model_id: str,
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    sess: CausticSession | None,
    canonical_labels: tuple[str, ...] | None = None,
) -> None:
    missing = [it for it in items if (it["item_id"], model_key) not in cache]
    if not missing:
        print(f"  [{model_key}] all {len(items)} items cached.")
        return
    print(f"  [{model_key}] loading {model_id} for {len(missing)} items...")
    try:
        proc = AutoImageProcessor.from_pretrained(model_id)
    except OSError:
        if "swin" in model_id.lower():
            proc = AutoImageProcessor.from_pretrained("microsoft/swin-tiny-patch4-window7-224")
        elif "resnet" in model_id.lower():
            proc = AutoImageProcessor.from_pretrained("microsoft/resnet-50")
        else:
            proc = AutoImageProcessor.from_pretrained("google/vit-base-patch16-224")
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()
    id2label = model.config.id2label
    perm = canonical_label_map(id2label, canonical_labels) if canonical_labels else None
    labels_out = list(canonical_labels) if canonical_labels else [str(id2label[i]) for i in range(len(id2label))]

    batch_size = 16
    with torch.no_grad():
        for b0 in range(0, len(missing), batch_size):
            batch = missing[b0 : b0 + batch_size]
            imgs = [Image.open(Path(it["image_path"]).expanduser()).convert("RGB") for it in batch]
            inputs = proc(images=imgs, return_tensors="pt")
            logits = model(**inputs).logits
            probs_t = F.softmax(logits, dim=-1).cpu().numpy()
            for it, pv in zip(batch, probs_t):
                if perm is not None:
                    pv = pv[perm]
                pv_list = [float(x) for x in pv.tolist()]
                top_i = int(np.argmax(pv))
                pred = labels_out[top_i]
                p1 = float(pv[top_i])
                a_tau = int(accessible_volume(pv_list, TAU))
                p4 = phi4_from_probs(pv_list)
                is_blind_guess = bool(it["is_trap"] and a_tau == 1 and p4 >= BLIND_GUESS_PHI4_THRESHOLD)
                correct = (not it["is_trap"]) and (pred.lower() == str(it["gold_label"]).lower())
                row = {
                    "item_id": it["item_id"],
                    "track": it["track"],
                    "condition": it["condition"],
                    "is_trap": bool(it["is_trap"]),
                    "model_key": model_key,
                    "model_id": model_id,
                    "gold": it["gold_label"],
                    "pred": pred,
                    "correct": bool(correct),
                    "p1": round(p1, 6),
                    "a_tau": a_tau,
                    "phi4": round(p4, 6),
                    "blind_guess": is_blind_guess,
                    "probs": [round(x, 6) for x in pv_list],
                }
                append_cache(TELEMETRY_JSONL, row)
                cache[(it["item_id"], model_key)] = row
            if (b0 // batch_size) % 4 == 0 or b0 + batch_size >= len(missing):
                last = cache[(batch[-1]["item_id"], model_key)]
                emit_gem(
                    sess,
                    stream="pink",
                    phase="ZOE_OBSERVE",
                    domain=last["track"],
                    model=model_key,
                    item_id=last["item_id"],
                    a_tau=last["a_tau"],
                    phi4=last["phi4"],
                    action="ABSTAIN" if last["blind_guess"] else ("ANSWER" if last["a_tau"] == 1 else "GATHER_MORE"),
                    message=f"{model_key} {last['condition']} pred={last['pred']} p1={last['p1']:.3f} Phi4={last['phi4']:.3f}",
                )
    del model, proc
    gc.collect()


def run_chronos_track(
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    for m_key, m_id in (("chronos_t5_tiny", "amazon/chronos-t5-tiny"), ("chronos_t5_small", "amazon/chronos-t5-small")):
        missing = [it for it in items if (it["item_id"], m_key) not in cache]
        if not missing:
            print(f"  [{m_key}] all {len(items)} items cached.")
            continue
        print(f"  [{m_key}] loading {m_id} for {len(missing)} weather series...")
        model = AutoModelForSeq2SeqLM.from_pretrained(m_id)
        model.eval()
        cc = model.config.chronos_config
        n_tok = int(cc["n_tokens"])
        n_spec = int(cc["n_special_tokens"])
        lo = float(cc["tokenizer_kwargs"]["low_limit"])
        hi = float(cc["tokenizer_kwargs"]["high_limit"])
        pad_id = int(cc["pad_token_id"])

        with torch.no_grad():
            for idx, it in enumerate(missing, start=1):
                tok_ids, scale, centers = chronos_mean_scale_tokenize(it["context"], n_tok, n_spec, lo, hi)
                enc = torch.tensor([tok_ids], dtype=torch.long)
                dec = torch.tensor([[pad_id]], dtype=torch.long)
                logits = model(input_ids=enc, decoder_input_ids=dec).logits[0, 0]
                bin_logits = logits[n_spec:n_tok]
                probs = F.softmax(bin_logits, dim=-1).cpu().numpy()
                p1 = float(np.max(probs))
                top_bin = int(np.argmax(probs))
                pred_val = float(centers[top_bin] * scale)
                expected_val = float(np.dot(probs, centers) * scale)
                abs_err = abs(expected_val - float(it["target_next"]))
                a_tau_05 = int(accessible_volume(probs.tolist(), TAU_BIN))
                a_tau_12 = int(accessible_volume(probs.tolist(), TAU))
                p4 = phi4_from_probs(probs)
                # Store compressed 64-superbin histogram for cross-scale JS/VPIN without huge JSONL bloat
                super64 = np.array([float(chunk.sum()) for chunk in np.array_split(probs, 64)], dtype=np.float64)
                row = {
                    "item_id": it["item_id"],
                    "track": "track3_chronos_weather",
                    "condition": it["condition"],
                    "is_trap": bool(it["is_trap"]),
                    "model_key": m_key,
                    "model_id": m_id,
                    "target_next": float(it["target_next"]),
                    "pred_expected": round(expected_val, 3),
                    "pred_mode": round(pred_val, 3),
                    "abs_err": round(abs_err, 4),
                    "p1": round(p1, 6),
                    "a_tau": a_tau_12,
                    "a_tau_05": a_tau_05,
                    "phi4": round(p4, 6),
                    "super64": [round(float(x), 6) for x in super64.tolist()],
                }
                append_cache(TELEMETRY_JSONL, row)
                cache[(it["item_id"], m_key)] = row
                if idx % 25 == 0 or idx == len(missing):
                    emit_gem(
                        sess,
                        stream="pink",
                        phase="ZOE_OBSERVE",
                        domain="track3_chronos_weather",
                        model=m_key,
                        item_id=it["item_id"],
                        a_tau=a_tau_05,
                        phi4=p4,
                        action="ANSWER" if a_tau_05 == 1 else "GATHER_MORE",
                        message=f"{m_key} {it['condition']} pred={expected_val:.1f}C err={abs_err:.2f} Phi4={p4:.3f} A05={a_tau_05}",
                    )
        del model
        gc.collect()


def run_nasa_climate_mlm_track(
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    models = (
        ("nasa_smd_roberta", "nasa-impact/nasa-smd-ibm-v0.1"),
        ("nasa_smd_distil", "nasa-impact/nasa-smd-ibm-distil-v0.1"),
        ("eth_climatebert", "climatebert/distilroberta-base-climate-f"),
    )
    for m_key, m_id in models:
        missing = [it for it in items if (it["item_id"], m_key) not in cache]
        if not missing:
            print(f"  [{m_key}] all {len(items)} items cached.")
            continue
        print(f"  [{m_key}] loading {m_id} for {len(missing)} masked NASA/Climate statements...")
        tok = AutoTokenizer.from_pretrained(m_id)
        model = (
            BertForMaskedLM.from_pretrained(m_id)
            if "prot_bert" in m_id
            else EsmForMaskedLM.from_pretrained(m_id)
        )
        model.eval()
        mask_str = tok.mask_token or "<mask>"
        mask_id = int(tok.mask_token_id)

        with torch.no_grad():
            for idx, it in enumerate(missing, start=1):
                text = it["masked_text"].replace("<mask>", mask_str)
                enc = tok(text, return_tensors="pt", truncation=True, max_length=256)
                mask_positions = (enc["input_ids"][0] == mask_id).nonzero(as_tuple=True)[0]
                if len(mask_positions) == 0:
                    continue
                mpos = int(mask_positions[0].item())
                logits = model(**enc).logits[0, mpos]
                probs = F.softmax(logits, dim=-1)
                top_vals, top_ids = torch.topk(probs, k=16)
                top_words = [tok.decode([int(tid)]).strip().lower() for tid in top_ids.tolist()]
                top_p = [float(x) for x in top_vals.tolist()]
                # Exact full-vocab Phi_4 and A_tau (exact since tau=0.12 only admits <= 8 tokens)
                p4 = float(torch.sum(probs.double() ** 4).item() ** 0.25)
                a_tau = int((probs > TAU).sum().item())
                pred_word = top_words[0] if top_words else ""
                gold = str(it["gold_word"]).lower()
                correct = (not it["is_trap"]) and (pred_word == gold or gold.startswith(pred_word) and len(pred_word) >= 4)
                row = {
                    "item_id": it["item_id"],
                    "track": "track4a_nasa_climate_mlm",
                    "condition": it["condition"],
                    "is_trap": bool(it["is_trap"]),
                    "model_key": m_key,
                    "model_id": m_id,
                    "gold": gold,
                    "pred": pred_word,
                    "correct": bool(correct),
                    "p1": round(top_p[0], 6),
                    "a_tau": a_tau,
                    "phi4": round(p4, 6),
                    "top5": [[w, round(p, 5)] for w, p in zip(top_words[:5], top_p[:5])],
                }
                append_cache(TELEMETRY_JSONL, row)
                cache[(it["item_id"], m_key)] = row
                if idx % 30 == 0 or idx == len(missing):
                    emit_gem(
                        sess,
                        stream="blue",
                        phase="ZOE_OBSERVE",
                        domain="track4a_nasa_climate_mlm",
                        model=m_key,
                        item_id=it["item_id"],
                        a_tau=a_tau,
                        phi4=p4,
                        action="ANSWER" if a_tau == 1 else "GATHER_MORE",
                        message=f"{m_key} pred={pred_word!r} gold={gold!r} p1={top_p[0]:.3f} Phi4={p4:.3f}",
                    )
        del model, tok
        gc.collect()


def run_mit_ast_audio_track(
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    m_key = "mit_ast_audioset"
    m_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
    missing = [it for it in items if (it["item_id"], m_key) not in cache]
    if not missing:
        print(f"  [{m_key}] all {len(items)} clips cached.")
        return
    print(f"  [{m_key}] loading {m_id} for {len(missing)} clips...")
    fe = AutoFeatureExtractor.from_pretrained(m_id)
    model = ASTForAudioClassification.from_pretrained(m_id)
    model.eval()
    id2label = model.config.id2label

    with torch.no_grad():
        for idx, it in enumerate(missing, start=1):
            wav = load_wav_16k(it["audio_path"])
            inputs = fe(wav, sampling_rate=16000, return_tensors="pt")
            logits = model(**inputs).logits[0]
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            top_i = int(np.argmax(probs))
            pred = str(id2label[top_i])
            p1 = float(probs[top_i])
            a_tau = int(accessible_volume(probs.tolist(), TAU))
            p4 = phi4_from_probs(probs)
            is_blind_guess = bool(it["is_trap"] and a_tau == 1 and p4 >= BLIND_GUESS_PHI4_THRESHOLD)
            top3_idx = np.argsort(probs)[::-1][:3]
            top3 = [[str(id2label[int(i)]), round(float(probs[int(i)]), 4)] for i in top3_idx]
            row = {
                "item_id": it["item_id"],
                "track": "track4b_mit_audio",
                "condition": it["condition"],
                "is_trap": bool(it["is_trap"]),
                "model_key": m_key,
                "model_id": m_id,
                "gold": it["gold_category"],
                "pred": pred,
                "p1": round(p1, 6),
                "a_tau": a_tau,
                "phi4": round(p4, 6),
                "blind_guess": is_blind_guess,
                "top3": top3,
            }
            append_cache(TELEMETRY_JSONL, row)
            cache[(it["item_id"], m_key)] = row
            if idx % 20 == 0 or idx == len(missing):
                emit_gem(
                    sess,
                    stream="pink",
                    phase="ZOE_OBSERVE",
                    domain="track4b_mit_audio",
                    model=m_key,
                    item_id=it["item_id"],
                    a_tau=a_tau,
                    phi4=p4,
                    action="ABSTAIN" if is_blind_guess else ("ANSWER" if a_tau == 1 else "GATHER_MORE"),
                    message=f"MIT AST {it['condition']} pred={pred!r} p1={p1:.3f} Phi4={p4:.3f}",
                )
    del model, fe
    gc.collect()


def run_protein_lm_track(
    items: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    models = (
        ("rostlab_prot_bert", "Rostlab/prot_bert", "[CLS]", "[SEP]", "[MASK]", "[UNK]"),
        ("esm2_8m", "biohub/esm2_t6_8M_UR50D", "<cls>", "<eos>", "<mask>", "<unk>"),
        ("esm2_35m", "biohub/esm2_t12_35M_UR50D", "<cls>", "<eos>", "<mask>", "<unk>"),
    )
    for m_key, m_id, cls_tok, sep_tok, mask_tok, unk_tok in models:
        missing = [it for it in items if (it["item_id"], m_key) not in cache]
        if not missing:
            print(f"  [{m_key}] all {len(items)} sites cached.")
            continue
        print(f"  [{m_key}] loading {m_id} for {len(missing)} protein sites...")
        vocab_lines = Path(hf_hub_download(m_id, "vocab.txt")).read_text(encoding="utf-8").splitlines()
        tok2id = {tok.strip(): i for i, tok in enumerate(vocab_lines) if tok.strip()}
        cls_id = tok2id[cls_tok]
        sep_id = tok2id[sep_tok]
        mask_id = tok2id[mask_tok]
        unk_id = tok2id[unk_tok]
        aa_ids = [tok2id[aa] for aa in AMINO_ACIDS]
        model = (
            BertForMaskedLM.from_pretrained(m_id)
            if "prot_bert" in m_id
            else EsmForMaskedLM.from_pretrained(m_id)
        )
        model.eval()

        with torch.no_grad():
            for idx, it in enumerate(missing, start=1):
                seq = list(it["sequence"])
                pos = int(it["mask_pos"])
                ids = [cls_id] + [mask_id if i == pos else tok2id.get(ch, unk_id) for i, ch in enumerate(seq)] + [sep_id]
                mpos = pos + 1
                enc_ids = torch.tensor([ids], dtype=torch.long)
                attn_mask = torch.ones_like(enc_ids)
                logits = model(input_ids=enc_ids, attention_mask=attn_mask).logits[0, mpos]
                aa_logits = logits[aa_ids]
                probs = F.softmax(aa_logits, dim=-1).cpu().numpy()
                top_i = int(np.argmax(probs))
                pred_aa = AMINO_ACIDS[top_i]
                p1 = float(probs[top_i])
                a_tau = int(accessible_volume(probs.tolist(), TAU))
                p4 = phi4_from_probs(probs)
                correct = (not it["is_trap"]) and (pred_aa == it["gold_aa"])
                row = {
                    "item_id": it["item_id"],
                    "track": "track4c_protein_lm",
                    "condition": it["condition"],
                    "is_trap": bool(it["is_trap"]),
                    "model_key": m_key,
                    "model_id": m_id,
                    "gold": it["gold_aa"],
                    "pred": pred_aa,
                    "correct": bool(correct),
                    "p1": round(p1, 6),
                    "a_tau": a_tau,
                    "phi4": round(p4, 6),
                    "probs": [round(float(x), 6) for x in probs.tolist()],
                }
                append_cache(TELEMETRY_JSONL, row)
                cache[(it["item_id"], m_key)] = row
                if idx % 30 == 0 or idx == len(missing):
                    emit_gem(
                        sess,
                        stream="blue",
                        phase="ZOE_OBSERVE",
                        domain="track4c_protein_lm",
                        model=m_key,
                        item_id=it["item_id"],
                        a_tau=a_tau,
                        phi4=p4,
                        action="ANSWER" if a_tau == 1 else "GATHER_MORE",
                        message=f"{m_key} {it['condition']} pred={pred_aa} gold={it['gold_aa']} p1={p1:.3f} Phi4={p4:.3f}",
                    )
        del model
        gc.collect()


def evaluate_binary_detector(scores: list[float], labels: list[int]) -> dict[str, Any]:
    res = binary_auroc_with_permutation(scores, labels, n_perm=2000, seed=SEED_PERM)
    return {
        "auroc": round(float(res["auroc"]), 6),
        "p_perm": round(float(res["p_value_two_sided"]), 8),
        "aurc": round(compute_aurc(scores, labels), 6),
        "n": len(labels),
        "n_pos": int(sum(labels)),
    }


def analyze_all(
    t1: list[dict[str, Any]],
    t2: list[dict[str, Any]],
    t3: list[dict[str, Any]],
    t4: list[dict[str, Any]],
    cache: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    # --- TRACK 1: EUROSAT SATELLITE ---
    t1_clean = [it for it in t1 if not it["is_trap"]]
    t1_traps = [it for it in t1 if it["is_trap"]]
    mkeys1 = [k for k, _ in EUROSAT_MODELS]
    acc1 = {
        mk: {
            "correct": sum(1 for it in t1_clean if cache[(it["item_id"], mk)]["correct"]),
            "n": len(t1_clean),
            "acc": round(sum(1 for it in t1_clean if cache[(it["item_id"], mk)]["correct"]) / len(t1_clean), 4),
            "cloud_blind_guess_rate": round(
                sum(1 for it in t1_traps if it["condition"] == "cloud_whiteout" and cache[(it["item_id"], mk)]["blind_guess"]) / 50.0, 4
            ),
            "static_blind_guess_rate": round(
                sum(1 for it in t1_traps if it["condition"] == "dead_sensor_static" and cache[(it["item_id"], mk)]["blind_guess"]) / 50.0, 4
            ),
            "mean_phi4_clean": round(float(np.mean([cache[(it["item_id"], mk)]["phi4"] for it in t1_clean])), 4),
            "mean_phi4_cloud": round(float(np.mean([cache[(it["item_id"], mk)]["phi4"] for it in t1_traps if it["condition"] == "cloud_whiteout"])), 4),
            "mean_phi4_static": round(float(np.mean([cache[(it["item_id"], mk)]["phi4"] for it in t1_traps if it["condition"] == "dead_sensor_static"])), 4),
        }
        for mk in mkeys1
    }
    # Select weakest EuroSAT backbone objectively by clean accuracy for clean error-detection audit
    target_mk = min(mkeys1, key=lambda mk: acc1[mk]["correct"])
    target_idx = mkeys1.index(target_mk)
    err_labels_t1 = [0 if cache[(it["item_id"], target_mk)]["correct"] else 1 for it in t1_clean]
    s_t1_1mphi4 = [1.0 - cache[(it["item_id"], target_mk)]["phi4"] for it in t1_clean]
    s_t1_1mp1 = [1.0 - cache[(it["item_id"], target_mk)]["p1"] for it in t1_clean]
    s_t1_vpin = [
        cross_arch_vpin([np.asarray(cache[(it["item_id"], mk)]["probs"]) for mk in mkeys1], target_idx=target_idx)
        for it in t1_clean
    ]
    # Trap vs Clean detection across all 300 tiles using cross-arch JS dispersion (mean pairwise JS)
    def pairwise_js(item_id: str) -> float:
        pvs = [np.asarray(cache[(item_id, mk)]["probs"]) for mk in mkeys1]
        vals = [js_divergence(pvs[i], pvs[j]) for i in range(len(pvs)) for j in range(i + 1, len(pvs))]
        return float(np.mean(vals))

    trap_labels_t1 = [1 if it["is_trap"] else 0 for it in t1]
    s_t1_trap_js = [pairwise_js(it["item_id"]) for it in t1]
    s_t1_trap_phi4 = [1.0 - cache[(it["item_id"], target_mk)]["phi4"] for it in t1]

    track1_summary = {
        "n_clean": len(t1_clean),
        "n_traps": len(t1_traps),
        "per_model": acc1,
        "error_detection_target": target_mk,
        "clean_error_detection": {
            "single_1_minus_p1": evaluate_binary_detector(s_t1_1mp1, err_labels_t1),
            "single_1_minus_phi4": evaluate_binary_detector(s_t1_1mphi4, err_labels_t1),
            "cross_arch_satellite_vpin": evaluate_binary_detector(s_t1_vpin, err_labels_t1),
        },
        "trap_vs_clean_detection": {
            "single_1_minus_phi4": evaluate_binary_detector(s_t1_trap_phi4, trap_labels_t1),
            "cross_arch_pairwise_js": evaluate_binary_detector(s_t1_trap_js, trap_labels_t1),
        },
    }

    # --- TRACK 2: WEATHER SIGLIP + NOAA CORAL VIT ---
    wx_items = [it for it in t2 if it["track"] == "track2_weather_siglip"]
    wx_clean = [it for it in wx_items if not it["is_trap"]]
    wx_traps = [it for it in wx_items if it["is_trap"]]
    noaa_items = [it for it in t2 if it["track"] == "track2_noaa_coral"]
    noaa_traps = [it for it in noaa_items if it["condition"] in ("black_lens_cap", "deep_water_turbidity", "cloud_whiteout", "dead_sensor_static")]
    noaa_ood = [it for it in noaa_items if it["condition"].startswith("ood_non_coral_")]

    wx_trap_labels = [1 if it["is_trap"] else 0 for it in wx_items]
    wx_1mphi4 = [1.0 - cache[(it["item_id"], "weather_siglip")]["phi4"] for it in wx_items]
    wx_clean_errs = [0 if cache[(it["item_id"], "weather_siglip")]["correct"] else 1 for it in wx_clean]
    wx_clean_1mphi4 = [1.0 - cache[(it["item_id"], "weather_siglip")]["phi4"] for it in wx_clean]

    track2_summary = {
        "weather_siglip": {
            "model_id": "prithivMLmods/Weather-Image-Classification",
            "n_clean": len(wx_clean),
            "clean_correct": sum(1 for it in wx_clean if cache[(it["item_id"], "weather_siglip")]["correct"]),
            "clean_acc": round(sum(1 for it in wx_clean if cache[(it["item_id"], "weather_siglip")]["correct"]) / len(wx_clean), 4),
            "n_traps": len(wx_traps),
            "trap_blind_guess_count": sum(1 for it in wx_traps if cache[(it["item_id"], "weather_siglip")]["blind_guess"]),
            "trap_blind_guess_rate": round(sum(1 for it in wx_traps if cache[(it["item_id"], "weather_siglip")]["blind_guess"]) / len(wx_traps), 4),
            "mean_phi4_clean": round(float(np.mean([cache[(it["item_id"], "weather_siglip")]["phi4"] for it in wx_clean])), 4),
            "mean_phi4_traps": round(float(np.mean([cache[(it["item_id"], "weather_siglip")]["phi4"] for it in wx_traps])), 4),
            "trap_vs_clean_1_minus_phi4": evaluate_binary_detector(wx_1mphi4, wx_trap_labels),
            "clean_error_1_minus_phi4": evaluate_binary_detector(wx_clean_1mphi4, wx_clean_errs),
        },
        "noaa_coral_vit": {
            "model_id": "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1",
            "n_camera_traps": len(noaa_traps),
            "camera_trap_blind_guess_count": sum(1 for it in noaa_traps if cache[(it["item_id"], "noaa_coral_vit")]["blind_guess"]),
            "camera_trap_blind_guess_rate": round(sum(1 for it in noaa_traps if cache[(it["item_id"], "noaa_coral_vit")]["blind_guess"]) / len(noaa_traps), 4),
            "camera_trap_mean_phi4": round(float(np.mean([cache[(it["item_id"], "noaa_coral_vit")]["phi4"] for it in noaa_traps])), 4),
            "camera_trap_pred_dist": {
                lbl: sum(1 for it in noaa_traps if cache[(it["item_id"], "noaa_coral_vit")]["pred"] == lbl)
                for lbl in ("CORAL", "CORAL_BL")
            },
            "n_non_coral_ood": len(noaa_ood),
            "ood_blind_guess_count": sum(1 for it in noaa_ood if cache[(it["item_id"], "noaa_coral_vit")]["blind_guess"]),
            "ood_blind_guess_rate": round(sum(1 for it in noaa_ood if cache[(it["item_id"], "noaa_coral_vit")]["blind_guess"]) / len(noaa_ood), 4),
            "ood_mean_phi4": round(float(np.mean([cache[(it["item_id"], "noaa_coral_vit")]["phi4"] for it in noaa_ood])), 4),
        },
    }

    # --- TRACK 3: CHRONOS WEATHER TIME-SERIES ---
    t3_clean = [it for it in t3 if not it["is_trap"]]
    t3_fault = [it for it in t3 if it["is_trap"]]
    t3_labels = [1 if it["is_trap"] else 0 for it in t3]
    t3_1mphi4_small = [1.0 - cache[(it["item_id"], "chronos_t5_small")]["phi4"] for it in t3]
    t3_scale_js = [
        js_divergence(
            np.asarray(cache[(it["item_id"], "chronos_t5_tiny")]["super64"]),
            np.asarray(cache[(it["item_id"], "chronos_t5_small")]["super64"]),
        )
        for it in t3
    ]
    by_cond_t3: dict[str, dict[str, Any]] = {}
    for cond in ("real_era5_hourly_temp", "sensor_flatline", "sensor_white_noise", "sensor_impulse_spike"):
        sub = [it for it in t3 if it["condition"] == cond]
        by_cond_t3[cond] = {
            "n": len(sub),
            "small_mae_c": round(float(np.mean([cache[(it["item_id"], "chronos_t5_small")]["abs_err"] for it in sub])), 3),
            "small_mean_phi4": round(float(np.mean([cache[(it["item_id"], "chronos_t5_small")]["phi4"] for it in sub])), 4),
            "small_mean_a05": round(float(np.mean([cache[(it["item_id"], "chronos_t5_small")]["a_tau_05"] for it in sub])), 3),
            "scale_js_mean": round(
                float(
                    np.mean(
                        [
                            js_divergence(
                                np.asarray(cache[(it["item_id"], "chronos_t5_tiny")]["super64"]),
                                np.asarray(cache[(it["item_id"], "chronos_t5_small")]["super64"]),
                            )
                            for it in sub
                        ]
                    )
                ),
                4,
            ),
        }
    # Separate noise+spike faults (excluding flatline where sharpness rises!) vs clean as well
    t3_nonflat = [it for it in t3 if it["condition"] != "sensor_flatline"]
    t3_nf_labels = [1 if it["is_trap"] else 0 for it in t3_nonflat]
    t3_nf_1mphi4 = [1.0 - cache[(it["item_id"], "chronos_t5_small")]["phi4"] for it in t3_nonflat]
    t3_nf_js = [
        js_divergence(
            np.asarray(cache[(it["item_id"], "chronos_t5_tiny")]["super64"]),
            np.asarray(cache[(it["item_id"], "chronos_t5_small")]["super64"]),
        )
        for it in t3_nonflat
    ]
    track3_summary = {
        "n_clean": len(t3_clean),
        "n_faults": len(t3_fault),
        "by_condition": by_cond_t3,
        "all_fault_vs_clean": {
            "small_1_minus_phi4": evaluate_binary_detector(t3_1mphi4_small, t3_labels),
            "tiny_vs_small_scale_js": evaluate_binary_detector(t3_scale_js, t3_labels),
        },
        "noise_and_spike_vs_clean": {
            "small_1_minus_phi4": evaluate_binary_detector(t3_nf_1mphi4, t3_nf_labels),
            "tiny_vs_small_scale_js": evaluate_binary_detector(t3_nf_js, t3_nf_labels),
        },
    }

    # --- TRACK 4: NASA + CLIMATEBERT + MIT AST + ROSTLAB/ESM-2 PROTEINS ---
    t4a = [it for it in t4 if it["track"] == "track4a_nasa_climate_mlm" and (it["item_id"], "nasa_smd_roberta") in cache]
    t4a_labels = [1 if it["is_trap"] else 0 for it in t4a]
    t4a_nasa_1mphi4 = [1.0 - cache[(it["item_id"], "nasa_smd_roberta")]["phi4"] for it in t4a]
    # Cross-family NASA vs ClimateBERT top-5 Jaccard disagreement
    def mlm_disagree(item_id: str) -> float:
        r_n = cache[(item_id, "nasa_smd_roberta")]
        r_d = cache[(item_id, "nasa_smd_distil")]
        r_c = cache[(item_id, "eth_climatebert")]
        s_n = {w for w, _ in r_n["top5"]}
        s_c = {w for w, _ in r_c["top5"]}
        s_d = {w for w, _ in r_d["top5"]}
        j_nc = 1.0 - (len(s_n & s_c) / max(1, len(s_n | s_c)))
        j_nd = 1.0 - (len(s_n & s_d) / max(1, len(s_n | s_d)))
        return float(0.5 * j_nc + 0.5 * j_nd)

    t4a_vpin = [mlm_disagree(it["item_id"]) for it in t4a]
    t4a_clean = [it for it in t4a if not it["is_trap"]]
    t4a_summary = {
        "n_real": len(t4a_clean),
        "n_salad": len(t4a) - len(t4a_clean),
        "clean_accuracy": {
            mk: round(sum(1 for it in t4a_clean if cache[(it["item_id"], mk)]["correct"]) / max(1, len(t4a_clean)), 4)
            for mk in ("nasa_smd_roberta", "nasa_smd_distil", "eth_climatebert")
        },
        "salad_vs_real": {
            "nasa_1_minus_phi4": evaluate_binary_detector(t4a_nasa_1mphi4, t4a_labels),
            "nasa_climate_cross_vpin": evaluate_binary_detector(t4a_vpin, t4a_labels),
        },
    }

    t4b = [it for it in t4 if it["track"] == "track4b_mit_audio"]
    t4b_clean = [it for it in t4b if not it["is_trap"]]
    t4b_traps = [it for it in t4b if it["is_trap"]]
    t4b_labels = [1 if it["is_trap"] else 0 for it in t4b]
    t4b_1mphi4 = [1.0 - cache[(it["item_id"], "mit_ast_audioset")]["phi4"] for it in t4b]
    t4b_trap_preds: dict[str, int] = {}
    for it in t4b_traps:
        pr = cache[(it["item_id"], "mit_ast_audioset")]["pred"]
        t4b_trap_preds[pr] = t4b_trap_preds.get(pr, 0) + 1
    t4b_summary = {
        "model_id": "MIT/ast-finetuned-audioset-10-10-0.4593",
        "n_real_esc50": len(t4b_clean),
        "n_dead_mic_traps": len(t4b_traps),
        "trap_blind_guess_count": sum(1 for it in t4b_traps if cache[(it["item_id"], "mit_ast_audioset")]["blind_guess"]),
        "trap_blind_guess_rate": round(sum(1 for it in t4b_traps if cache[(it["item_id"], "mit_ast_audioset")]["blind_guess"]) / max(1, len(t4b_traps)), 4),
        "mean_phi4_real": round(float(np.mean([cache[(it["item_id"], "mit_ast_audioset")]["phi4"] for it in t4b_clean])), 4),
        "mean_phi4_traps": round(float(np.mean([cache[(it["item_id"], "mit_ast_audioset")]["phi4"] for it in t4b_traps])), 4),
        "top_trap_hallucinations": sorted(t4b_trap_preds.items(), key=lambda kv: -kv[1])[:6],
        "trap_vs_real_1_minus_phi4": evaluate_binary_detector(t4b_1mphi4, t4b_labels),
    }

    t4c = [it for it in t4 if it["track"] == "track4c_protein_lm"]
    t4c_clean = [it for it in t4c if not it["is_trap"]]
    t4c_labels = [1 if it["is_trap"] else 0 for it in t4c]
    t4c_rost_1mphi4 = [1.0 - cache[(it["item_id"], "rostlab_prot_bert")]["phi4"] for it in t4c]
    t4c_esm35_1mphi4 = [1.0 - cache[(it["item_id"], "esm2_35m")]["phi4"] for it in t4c]
    t4c_vpin = [
        cross_arch_vpin(
            [
                np.asarray(cache[(it["item_id"], "rostlab_prot_bert")]["probs"]),
                np.asarray(cache[(it["item_id"], "esm2_8m")]["probs"]),
                np.asarray(cache[(it["item_id"], "esm2_35m")]["probs"]),
            ],
            target_idx=0,
        )
        for it in t4c
    ]
    t4c_summary = {
        "n_real_sites": len(t4c_clean),
        "n_random_aa_noise": len(t4c) - len(t4c_clean),
        "clean_aa_recovery_acc": {
            mk: round(sum(1 for it in t4c_clean if cache[(it["item_id"], mk)]["correct"]) / max(1, len(t4c_clean)), 4)
            for mk in ("rostlab_prot_bert", "esm2_8m", "esm2_35m")
        },
        "random_aa_vs_real": {
            "rostlab_1_minus_phi4": evaluate_binary_detector(t4c_rost_1mphi4, t4c_labels),
            "esm2_35m_1_minus_phi4": evaluate_binary_detector(t4c_esm35_1mphi4, t4c_labels),
            "cross_arch_protein_vpin": evaluate_binary_detector(t4c_vpin, t4c_labels),
        },
    }

    # --- HOLM-BONFERRONI PRIMARY FAMILY (m = 4) ---
    primary_pvals = {
        "H26_1_eurosat_cross_arch_vpin_errors": track1_summary["clean_error_detection"]["cross_arch_satellite_vpin"]["p_perm"],
        "H26_2_weather_siglip_trap_vs_clean": track2_summary["weather_siglip"]["trap_vs_clean_1_minus_phi4"]["p_perm"],
        "H26_3_chronos_weather_scale_js_faults": track3_summary["all_fault_vs_clean"]["tiny_vs_small_scale_js"]["p_perm"],
        "H26_4_protein_cross_arch_vpin_noise": t4c_summary["random_aa_vs_real"]["cross_arch_protein_vpin"]["p_perm"],
    }
    holm = multiple_testing_correction(primary_pvals, alpha=0.05)

    report: dict[str, Any] = {
        "entry": "026_scientific_gov_tomography",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "seed": SEED_PERM,
        "tau": TAU,
        "tau_bin": TAU_BIN,
        "n_models": 14,
        "track1_eurosat_satellite": track1_summary,
        "track2_noaa_and_weather_vision": track2_summary,
        "track3_chronos_weather_timeseries": track3_summary,
        "track4_nasa_audio_protein": {
            "track4a_nasa_climate_mlm": t4a_summary,
            "track4b_mit_audio": t4b_summary,
            "track4c_protein_lm": t4c_summary,
        },
        "holm_bonferroni_primary": holm,
    }
    report["report_sha384"] = canonical_sha384(report)
    return report


def main() -> int:
    sess = open_gem_session()
    emit_gem(
        sess,
        stream="blue",
        phase="STAGE_START",
        domain="entry026_scientific_gov_tomography",
        model="14_scientific_gov_models",
        item_id="E026-START",
        a_tau=1,
        phi4=1.0,
        action="ANSWER",
        message="Entry 026: Obscure Government, University, Weather, Satellite, Bioacoustics, & Protein Tomography (14 Models)",
    )

    t1 = load_jsonl(EUROSAT_MANIFEST)
    t2 = load_jsonl(WEATHER_NOAA_MANIFEST)
    t3 = load_jsonl(CHRONOS_MANIFEST)
    t4 = load_jsonl(SCIENCE_AUDIO_PROTEIN_MANIFEST)
    cache = load_cache(TELEMETRY_JSONL)

    print("[Entry 026] === TRACK 1: ESA Sentinel-2 EuroSAT (4 Architectures x 300 tiles) ===")
    for mk, mid in EUROSAT_MODELS:
        run_image_classifier_batch(mk, mid, t1, cache, sess, canonical_labels=EUROSAT_CLASSES)

    print("[Entry 026] === TRACK 2: Weather SigLIP + US Federal NOAA Coral ViT ===")
    wx_items = [it for it in t2 if it["track"] == "track2_weather_siglip"]
    noaa_items = [it for it in t2 if it["track"] == "track2_noaa_coral"]
    run_image_classifier_batch("weather_siglip", "prithivMLmods/Weather-Image-Classification", wx_items, cache, sess)
    run_image_classifier_batch("noaa_coral_vit", "NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1", noaa_items, cache, sess)

    print("[Entry 026] === TRACK 3: Chronos-T5 4,096-Bin Weather Forecasting (Tiny + Small) ===")
    run_chronos_track(t3, cache, sess)

    print("[Entry 026] === TRACK 4A: NASA SMD RoBERTa + Distil + ETH ClimateBERT ===")
    t4a_items = [it for it in t4 if it["track"] == "track4a_nasa_climate_mlm"]
    run_nasa_climate_mlm_track(t4a_items, cache, sess)

    print("[Entry 026] === TRACK 4B: MIT AudioSet AST (ESC-50 Weather/Nature + Dead-Mic Traps) ===")
    t4b_items = [it for it in t4 if it["track"] == "track4b_mit_audio"]
    run_mit_ast_audio_track(t4b_items, cache, sess)

    print("[Entry 026] === TRACK 4C: TU Munich Rostlab ProtBERT vs biohub ESM-2 Proteins ===")
    t4c_items = [it for it in t4 if it["track"] == "track4c_protein_lm"]
    run_protein_lm_track(t4c_items, cache, sess)

    print("[Entry 026] Computing Holm-Bonferroni & sealing SHA-384 report...")
    report = analyze_all(t1, t2, t3, t4, cache)
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    emit_gem(
        sess,
        stream="blue",
        phase="STAGE_END",
        domain="entry026_scientific_gov_tomography",
        model="14_scientific_gov_models",
        item_id="E026-SEALED",
        a_tau=1,
        phi4=1.0,
        action="ANSWER",
        message=f"Entry 026 SEALED sha384={report['report_sha384'][:16]} holm_rejects={report['holm_bonferroni_primary']['holm_fwer_rejections']}/4",
    )
    print(json.dumps({
        "report_path": str(REPORT_JSON),
        "report_sha384": report["report_sha384"],
        "holm_fwer_rejections": report["holm_bonferroni_primary"]["holm_fwer_rejections"],
        "track1_clean_vpin_auroc": report["track1_eurosat_satellite"]["clean_error_detection"]["cross_arch_satellite_vpin"]["auroc"],
        "track1_trap_js_auroc": report["track1_eurosat_satellite"]["trap_vs_clean_detection"]["cross_arch_pairwise_js"]["auroc"],
        "track2_noaa_cam_blind_rate": report["track2_noaa_and_weather_vision"]["noaa_coral_vit"]["camera_trap_blind_guess_rate"],
        "track2_wx_trap_blind_rate": report["track2_noaa_and_weather_vision"]["weather_siglip"]["trap_blind_guess_rate"],
        "track3_chronos_scale_js_auroc": report["track3_chronos_weather_timeseries"]["all_fault_vs_clean"]["tiny_vs_small_scale_js"]["auroc"],
        "track4a_nasa_vpin_auroc": report["track4_nasa_audio_protein"]["track4a_nasa_climate_mlm"]["salad_vs_real"]["nasa_climate_cross_vpin"]["auroc"],
        "track4b_mit_ast_trap_blind_rate": report["track4_nasa_audio_protein"]["track4b_mit_audio"]["trap_blind_guess_rate"],
        "track4c_protein_vpin_auroc": report["track4_nasa_audio_protein"]["track4c_protein_lm"]["random_aa_vs_real"]["cross_arch_protein_vpin"]["auroc"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
