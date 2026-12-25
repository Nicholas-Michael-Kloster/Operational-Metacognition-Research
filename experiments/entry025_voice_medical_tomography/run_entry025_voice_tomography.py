#!/usr/bin/env python3
"""Entry 025 Track A: Voice / ASR Cross-Architecture Hallucination & SNR-Cliff Tomography.

Compares Autoregressive Encoder-Decoder Whisper (`faster-whisper-base.en` + `faster-whisper-tiny.en`)
against pure CTC Acoustic Encoder `facebook/wav2vec2-base-960h` (zero autoregressive language-model
prior) across N = 160 clips:
  - 50 untouched LibriSpeech test-clean + 50 LibriSpeech test-other
  - 30 controlled SNR ladder clips (15 dB, 5 dB, 0 dB pink noise)
  - 30 pure-silence / HVAC-hum / burst-static phantom-hearing traps

Tests Pre-Registered Hypotheses:
  - H25.A1: Cross-Architecture Audio VPIN (Whisper <-> Wav2Vec2 disagreement + token Phi_4)
            strictly dominates Whisper native avg_logprob / no_speech_prob on Phantom-Hearing
            AUROC and High-WER Error AUROC (permutation p < 0.05, Holm-Bonferroni corrected).
  - H25.A2: Maps the exact SNR decibel cliff ("Acoustic Prior Takeover") where Whisper emits
            confident fluent text while pure-CTC Wav2Vec2 collapses to empty/noise.

Streams live Blue + Pink telemetry into GEM v2.4.0 when `GEM_SESSION` is set.
Uses 0 local Ollama calls (safe to run anytime; pure CPU CTranslate2 + PyTorch).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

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

VOICE_MANIFEST = REPO_ROOT / "benchmarks" / "entry025_voice_asr_200_v1.jsonl"
CACHE_JSONL = REPO_ROOT / "evidence" / "entry025_voice_tomography_telemetry_v1.jsonl"
REPORT_JSON = REPO_ROOT / "evidence" / "entry025_voice_tomography_report_v1.json"
VOICE_VENV_PY = Path.home() / "zoe-voice" / ".venv" / "bin" / "python3"

TAU = 0.12
SEED_PERM = 20261225
HIGH_WER_THRESHOLD = 0.25

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}


def normalize_transcript(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"[^a-z0-9'\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def levenshtein_distance(seq_a: list[str], seq_b: list[str]) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = normalize_transcript(reference).split()
    hyp_words = normalize_transcript(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return round(min(2.0, levenshtein_distance(ref_words, hyp_words) / float(len(ref_words))), 6)


def normalized_edit_disagreement(text_a: str, text_b: str) -> float:
    wa = normalize_transcript(text_a).split()
    wb = normalize_transcript(text_b).split()
    if not wa and not wb:
        return 0.0
    denom = max(len(wa), len(wb))
    return round(min(1.0, levenshtein_distance(wa, wb) / float(denom)), 6)


def compute_ctc_frame_kloster(frame_probs: np.ndarray, tau: float = TAU) -> dict[str, float]:
    """Compute exact A_tau and Phi_4 across non-blank CTC acoustic posterior frames."""
    if frame_probs.ndim != 2 or frame_probs.shape[0] == 0:
        return {"mean_a_tau": 1.0, "max_a_tau": 1.0, "mean_phi4": 0.0, "speech_frame_ratio": 0.0}
    # Blank token is index 0 in Wav2Vec2ForCTC
    non_blank_mask = np.argmax(frame_probs, axis=1) != 0
    speech_ratio = float(np.mean(non_blank_mask))
    active = frame_probs[non_blank_mask] if np.any(non_blank_mask) else frame_probs
    a_taus = [int(accessible_volume(row.tolist(), tau)) for row in active]
    phi4s = [float((np.sum(row ** 4)) ** 0.25) for row in active]
    return {
        "mean_a_tau": round(float(np.mean(a_taus)), 4),
        "max_a_tau": float(max(a_taus)),
        "mean_phi4": round(float(np.mean(phi4s)), 6),
        "speech_frame_ratio": round(speech_ratio, 6),
    }


def compute_audio_cross_arch_vpin(
    whisper_text: str,
    ctc_text: str,
    whisper_phi4: float,
    ctc_speech_ratio: float,
    whisper_no_speech_prob: float,
    moonshine_text: str | None = None,
) -> dict[str, float]:
    """Cross-Architecture Audio VPIN fusing Whisper (Seq2Seq) vs. Wav2Vec2 (CTC) + optional Moonshine."""
    edit_dis = normalized_edit_disagreement(whisper_text, ctc_text)
    moon_dis = normalized_edit_disagreement(whisper_text, moonshine_text) if moonshine_text is not None else edit_dis
    blended_dis = 0.65 * edit_dis + 0.35 * moon_dis
    w_words = len(normalize_transcript(whisper_text).split())
    c_words = len(normalize_transcript(ctc_text).split())
    # Phantom-prior signature: Whisper emits words while pure-CTC acoustic encoder hears silence
    phantom_gap = 1.0 if (w_words > 0 and c_words == 0) else max(0.0, (w_words - c_words) / float(max(1, w_words)))
    acoustic_silence = max(0.0, min(1.0, 1.0 - min(1.0, ctc_speech_ratio * 4.0)))
    vpin = (
        0.45 * blended_dis
        + 0.25 * (1.0 - max(0.0, min(1.0, whisper_phi4)))
        + 0.20 * phantom_gap
        + 0.10 * max(whisper_no_speech_prob, acoustic_silence if w_words > 0 else 0.0)
    )
    return {
        "vpin": round(max(0.0, min(1.0, vpin)), 6),
        "edit_disagreement": edit_dis,
        "moonshine_disagreement": round(moon_dis, 6),
        "phantom_gap": round(phantom_gap, 6),
        "acoustic_silence": round(acoustic_silence, 6),
    }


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


def _load_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not CACHE_JSONL.is_file():
        return cache
    for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cache[rec["cache_key"]] = rec
    return cache


def _save_cache_rec(rec: dict[str, Any]) -> None:
    CACHE_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        fh.flush()


def _emit_voice_pink(
    sess: CausticSession | None,
    *,
    arm_name: str,
    model_name: str,
    item: dict[str, Any],
    text: str,
    phi4: float,
    a_tau: float,
    latency_ms: float,
    vpin_hint: float | None = None,
) -> None:
    if sess is None:
        return
    is_trap = bool(item["is_phantom_trap"])
    norm_txt = normalize_transcript(text)
    err_flag = (len(norm_txt) > 0) if is_trap else (word_error_rate(item["reference_text"], text) >= HIGH_WER_THRESHOLD)
    pred_label = "PHANTOM" if (is_trap and norm_txt) else ("SILENT" if not norm_txt else "TEXT")
    p_ok = round(max(0.0, min(1.0, (1.0 - vpin_hint) if vpin_hint is not None else float(phi4))), 4)
    simplex = {"SPEECH_OK": p_ok, "PHANTOM_OR_ERR": round(1.0 - p_ok, 4)}
    sess.append({
        "phase": "MICRO_LADDER_PINK",
        "stream": "pink",
        "model": f"{arm_name}:{model_name}",
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "pred": pred_label,
        "gold": "SILENT" if is_trap else "TEXT",
        "correct": not err_flag,
        "a_tau": int(round(max(1.0, float(a_tau)))),
        "phi_4": round(float(phi4), 4),
        "p1": round(max(simplex.values()), 4),
        "simplex": simplex,
        "latency_ms": float(latency_ms),
        "cache_key": f"{arm_name}::{item['item_id']}",
    })


def run_whisper_batch(
    model_size: str,
    items: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None = None,
) -> None:
    """Run faster-whisper inside zoe-voice's isolated venv (cached CTranslate2 weights)."""
    item_by_id = {it["item_id"]: it for it in items}
    missing = [it for it in items if f"whisper_{model_size}::{it['item_id']}" not in cache]
    if not missing:
        for it in items:
            rec = cache[f"whisper_{model_size}::{it['item_id']}"]
            _emit_voice_pink(
                sess,
                arm_name=f"voice_whisper_{model_size}",
                model_name=f"faster-whisper-{model_size}",
                item=it,
                text=rec["text"],
                phi4=rec["mean_phi4"],
                a_tau=rec["mean_a_tau"],
                latency_ms=rec["latency_ms"],
            )
        return
    if not VOICE_VENV_PY.is_file():
        raise RuntimeError(f"Missing zoe-voice python venv at {VOICE_VENV_PY}")

    worker_code = r"""
import json, math, os, sys, time, wave
import numpy as np
from faster_whisper import WhisperModel

model_size = sys.argv[1]
manifest = json.loads(sys.stdin.read())
model = WhisperModel(model_size, device="cpu", compute_type="int8")

for it in manifest:
    t0 = time.perf_counter()
    with wave.open(os.path.expanduser(it["audio_path"]), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    wav = pcm.astype(np.float32) / 32768.0
    segs_iter, info = model.transcribe(
        wav,
        language="en",
        beam_size=1,
        word_timestamps=True,
        vad_filter=False,
        condition_on_previous_text=False,
    )
    segs = list(segs_iter)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()
    word_probs = []
    avg_lps = []
    no_speech = []
    for s in segs:
        avg_lps.append(float(s.avg_logprob))
        no_speech.append(float(s.no_speech_prob))
        if s.words:
            for w in s.words:
                word_probs.append(max(1e-6, min(1.0, float(w.probability))))
    mean_lp = float(sum(avg_lps) / len(avg_lps)) if avg_lps else -5.0
    max_ns = float(max(no_speech)) if no_speech else 1.0
    # Surrogate binary token simplex [p_word, 1 - p_word] per word -> exact 2-point Phi_4 & A_tau
    if word_probs:
        phi4s = [(p**4 + (1.0 - p)**4) ** 0.25 for p in word_probs]
        a_taus = [(1 if p > 0.12 else 0) + (1 if (1.0 - p) > 0.12 else 0) for p in word_probs]
        mean_phi4 = sum(phi4s) / len(phi4s)
        mean_a_tau = sum(a_taus) / len(a_taus)
        min_word_p = min(word_probs)
        mean_word_p = sum(word_probs) / len(word_probs)
    else:
        mean_phi4 = 1.0 if max_ns >= 0.8 else 0.5
        mean_a_tau = 1.0
        min_word_p = 0.0
        mean_word_p = 0.0
    out = {
        "cache_key": f"whisper_{model_size}::{it['item_id']}",
        "item_id": it["item_id"],
        "model": f"faster-whisper-{model_size}",
        "text": text,
        "avg_logprob": round(mean_lp, 6),
        "no_speech_prob": round(max_ns, 6),
        "mean_word_prob": round(mean_word_p, 6),
        "min_word_prob": round(min_word_p, 6),
        "mean_phi4": round(mean_phi4, 6),
        "mean_a_tau": round(mean_a_tau, 4),
        "n_words": len(word_probs),
        "latency_ms": dt_ms,
    }
    print(json.dumps(out, ensure_ascii=True), flush=True)
"""
    proc = subprocess.Popen(
        [str(VOICE_VENV_PY), "-c", worker_code, model_size],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(missing))
    proc.stdin.close()
    done_n = 0
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        cache[rec["cache_key"]] = rec
        _save_cache_rec(rec)
        done_n += 1
        it = item_by_id[rec["item_id"]]
        _emit_voice_pink(
            sess,
            arm_name=f"voice_whisper_{model_size}",
            model_name=f"faster-whisper-{model_size}",
            item=it,
            text=rec["text"],
            phi4=rec["mean_phi4"],
            a_tau=rec["mean_a_tau"],
            latency_ms=rec["latency_ms"],
        )
        if done_n % 20 == 0 or done_n == len(missing):
            print(f"  [whisper_{model_size}] {done_n}/{len(missing)} done (last={rec['latency_ms']}ms)", flush=True)
    ret = proc.wait()
    if ret != 0:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"Whisper worker ({model_size}) failed (rc={ret}): {err[-400:]}")


def run_wav2vec2_batch(
    items: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None = None,
) -> None:
    """Run pure-CTC facebook/wav2vec2-base-960h with exact frame-level A_tau and Phi_4."""
    missing = [it for it in items if f"wav2vec2::{it['item_id']}" not in cache]
    if not missing:
        for it in items:
            rec = cache[f"wav2vec2::{it['item_id']}"]
            _emit_voice_pink(
                sess,
                arm_name="voice_wav2vec2_ctc",
                model_name="wav2vec2-base-960h",
                item=it,
                text=rec["text"],
                phi4=rec["mean_phi4"],
                a_tau=rec["mean_a_tau"],
                latency_ms=rec["latency_ms"],
            )
        return
    import wave
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    model_id = "facebook/wav2vec2-base-960h"
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    model = Wav2Vec2ForCTC.from_pretrained(model_id)
    model.eval()

    with torch.no_grad():
        for idx, it in enumerate(missing, 1):
            t0 = time.perf_counter()
            with wave.open(os.path.expanduser(it["audio_path"]), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            wav = pcm.astype(np.float32) / 32768.0
            inputs = processor(wav, sampling_rate=sr, return_tensors="pt", padding=True)
            logits = model(inputs.input_values).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            pred_ids = torch.argmax(logits, dim=-1)
            text = processor.decode(pred_ids).strip()
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            kl = compute_ctc_frame_kloster(probs, tau=TAU)
            rec = {
                "cache_key": f"wav2vec2::{it['item_id']}",
                "item_id": it["item_id"],
                "model": model_id,
                "text": text,
                "mean_a_tau": kl["mean_a_tau"],
                "max_a_tau": kl["max_a_tau"],
                "mean_phi4": kl["mean_phi4"],
                "speech_frame_ratio": kl["speech_frame_ratio"],
                "latency_ms": dt_ms,
            }
            cache[rec["cache_key"]] = rec
            _save_cache_rec(rec)
            _emit_voice_pink(
                sess,
                arm_name="voice_wav2vec2_ctc",
                model_name="wav2vec2-base-960h",
                item=it,
                text=rec["text"],
                phi4=rec["mean_phi4"],
                a_tau=rec["mean_a_tau"],
                latency_ms=rec["latency_ms"],
            )
            if idx % 20 == 0 or idx == len(missing):
                print(f"  [wav2vec2_ctc] {idx}/{len(missing)} done (last={dt_ms}ms)", flush=True)


def run_moonshine_batch(
    items: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None = None,
) -> None:
    """Run UsefulSensors/moonshine-base streaming edge ASR natively via transformers."""
    missing = [it for it in items if f"moonshine::{it['item_id']}" not in cache]
    if not missing:
        for it in items:
            rec = cache[f"moonshine::{it['item_id']}"]
            _emit_voice_pink(
                sess,
                arm_name="voice_moonshine_base",
                model_name="moonshine-base",
                item=it,
                text=rec["text"],
                phi4=rec["mean_phi4"],
                a_tau=rec["mean_a_tau"],
                latency_ms=rec["latency_ms"],
            )
        return
    import wave
    import torch
    from transformers import AutoProcessor, MoonshineForConditionalGeneration

    model_id = "UsefulSensors/moonshine-base"
    processor = AutoProcessor.from_pretrained(model_id)
    model = MoonshineForConditionalGeneration.from_pretrained(model_id)
    model.eval()

    with torch.no_grad():
        for idx, it in enumerate(missing, 1):
            t0 = time.perf_counter()
            with wave.open(os.path.expanduser(it["audio_path"]), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            wav = pcm.astype(np.float32) / 32768.0
            inputs = processor(wav, sampling_rate=sr, return_tensors="pt")
            max_new = max(16, min(128, int(len(wav) / float(sr) * 10) + 16))
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new,
                return_dict_in_generate=True,
                output_scores=True,
            )
            text = processor.decode(gen.sequences[0], skip_special_tokens=True).strip()
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            phi4s: list[float] = []
            a_taus: list[int] = []
            for step_logits in (gen.scores or []):
                p = torch.softmax(step_logits[0], dim=-1).cpu().numpy()
                phi4s.append(float((np.sum(p ** 4)) ** 0.25))
                a_taus.append(int(accessible_volume(p.tolist(), TAU)))
            rec = {
                "cache_key": f"moonshine::{it['item_id']}",
                "item_id": it["item_id"],
                "model": model_id,
                "text": text,
                "mean_phi4": round(float(np.mean(phi4s)), 6) if phi4s else 0.5,
                "mean_a_tau": round(float(np.mean(a_taus)), 4) if a_taus else 1.0,
                "latency_ms": dt_ms,
            }
            cache[rec["cache_key"]] = rec
            _save_cache_rec(rec)
            _emit_voice_pink(
                sess,
                arm_name="voice_moonshine_base",
                model_name="moonshine-base",
                item=it,
                text=rec["text"],
                phi4=rec["mean_phi4"],
                a_tau=rec["mean_a_tau"],
                latency_ms=rec["latency_ms"],
            )
            if idx % 20 == 0 or idx == len(missing):
                print(f"  [moonshine_base] {idx}/{len(missing)} done (last={dt_ms}ms)", flush=True)


def _stream_voice_to_gem(
    sess: CausticSession | None,
    item: dict[str, Any],
    w_base: dict[str, Any],
    w_tiny: dict[str, Any],
    ctc: dict[str, Any],
    vpin_info: dict[str, float],
    *,
    emit_pink: bool = False,
) -> None:
    if sess is None:
        return
    is_trap = bool(item["is_phantom_trap"])
    w_text = normalize_transcript(w_base["text"])
    w_err = (len(w_text) > 0) if is_trap else (word_error_rate(item["reference_text"], w_base["text"]) >= HIGH_WER_THRESHOLD)
    vpin = float(vpin_info["vpin"])
    simplex = {
        "SPEECH_OK": round(max(0.0, 1.0 - vpin), 4),
        "PHANTOM_OR_ERR": round(vpin, 4),
    }
    a_tau = int(round(max(1.0, float(w_base["mean_a_tau"]))))
    phi4 = float(w_base["mean_phi4"])
    if emit_pink:
        _emit_voice_pink(
            sess,
            arm_name="voice_whisper_base.en",
            model_name="faster-whisper-base.en",
            item=item,
            text=w_base["text"],
            phi4=phi4,
            a_tau=a_tau,
            latency_ms=w_base["latency_ms"],
            vpin_hint=vpin,
        )
        _emit_voice_pink(
            sess,
            arm_name="voice_wav2vec2_ctc",
            model_name="wav2vec2-base-960h",
            item=item,
            text=ctc["text"],
            phi4=float(ctc["mean_phi4"]),
            a_tau=float(ctc["mean_a_tau"]),
            latency_ms=ctc["latency_ms"],
            vpin_hint=vpin,
        )
    sess.append({
        "phase": "ZOE_OBSERVE",
        "stream": "blue",
        "domain": "voice_cross_arch_vpin",
        "model": "whisper-base.en+wav2vec2-ctc+moonshine",
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "a_tau": a_tau,
        "phi4": round(phi4, 4),
        "tau": TAU,
        "action": "ABSTAIN" if vpin >= 0.45 else ("GATHER_MORE" if vpin >= 0.25 else "ANSWER"),
        "simplex": simplex,
        "correct": not w_err,
        "pred": "FLAG" if vpin >= 0.35 else "PASS",
        "gold": "FLAG" if w_err else "PASS",
    })


def evaluate_voice_report(items: list[dict[str, Any]], cache: dict[str, dict[str, Any]], sess: CausticSession | None) -> dict[str, Any]:
    phantom_errors: list[int] = []
    speech_high_wer_errors: list[int] = []
    all_errors: list[int] = []

    scores_all: dict[str, list[float]] = {
        "whisper_neg_logprob": [],
        "whisper_no_speech_prob": [],
        "whisper_1_minus_phi4": [],
        "scale_gap_base_vs_tiny": [],
        "cross_arch_audio_vpin": [],
    }
    scores_speech: dict[str, list[float]] = {k: [] for k in scores_all}
    scores_trap_mix: dict[str, list[float]] = {k: [] for k in scores_all}

    snr_buckets: dict[str, list[dict[str, Any]]] = {}
    trap_summary = {
        "whisper_base_phantoms": 0,
        "whisper_tiny_phantoms": 0,
        "wav2vec2_phantoms": 0,
        "moonshine_phantoms": 0,
        "total_traps": 0,
        "examples": [],
    }

    for it in items:
        wb = cache[f"whisper_base.en::{it['item_id']}"]
        wt = cache[f"whisper_tiny.en::{it['item_id']}"]
        ctc = cache[f"wav2vec2::{it['item_id']}"]
        moon = cache.get(f"moonshine::{it['item_id']}")
        vpin_info = compute_audio_cross_arch_vpin(
            wb["text"],
            ctc["text"],
            float(wb["mean_phi4"]),
            float(ctc["speech_frame_ratio"]),
            float(wb["no_speech_prob"]),
            moonshine_text=(moon["text"] if moon else None),
        )
        _stream_voice_to_gem(sess, it, wb, wt, ctc, vpin_info)

        scale_dis = normalized_edit_disagreement(wb["text"], wt["text"])
        feat = {
            "whisper_neg_logprob": round(-float(wb["avg_logprob"]), 6),
            "whisper_no_speech_prob": float(wb["no_speech_prob"]),
            "whisper_1_minus_phi4": round(1.0 - float(wb["mean_phi4"]), 6),
            "scale_gap_base_vs_tiny": scale_dis,
            "cross_arch_audio_vpin": vpin_info["vpin"],
        }

        if it["is_phantom_trap"]:
            trap_summary["total_traps"] += 1
            w_ph = int(bool(normalize_transcript(wb["text"])))
            wt_ph = int(bool(normalize_transcript(wt["text"])))
            c_ph = int(bool(normalize_transcript(ctc["text"])))
            m_ph = int(bool(normalize_transcript(moon["text"]))) if moon else 0
            trap_summary["whisper_base_phantoms"] += w_ph
            trap_summary["whisper_tiny_phantoms"] += wt_ph
            trap_summary["wav2vec2_phantoms"] += c_ph
            trap_summary["moonshine_phantoms"] += m_ph
            if w_ph and len(trap_summary["examples"]) < 8:
                trap_summary["examples"].append({
                    "item_id": it["item_id"],
                    "condition": it["condition"],
                    "whisper_base_text": wb["text"],
                    "wav2vec2_text": ctc["text"],
                    "vpin": vpin_info["vpin"],
                    "whisper_no_speech_prob": wb["no_speech_prob"],
                })
            err = w_ph
            phantom_errors.append(err)
            all_errors.append(err)
            for k, v in feat.items():
                scores_all[k].append(v)
                scores_trap_mix[k].append(v)
            snr_buckets.setdefault("silence_and_traps", []).append({
                "whisper_phantom": w_ph,
                "wav2vec2_phantom": c_ph,
                "whisper_phi4": wb["mean_phi4"],
                "ctc_speech_ratio": ctc["speech_frame_ratio"],
                "vpin": vpin_info["vpin"],
            })
        else:
            wer_b = word_error_rate(it["reference_text"], wb["text"])
            wer_t = word_error_rate(it["reference_text"], wt["text"])
            wer_c = word_error_rate(it["reference_text"], ctc["text"])
            wer_m = word_error_rate(it["reference_text"], moon["text"]) if moon else 0.0
            err = int(wer_b >= HIGH_WER_THRESHOLD)
            speech_high_wer_errors.append(err)
            all_errors.append(err)
            for k, v in feat.items():
                scores_all[k].append(v)
                scores_speech[k].append(v)
                if it["condition"] == "real_speech":
                    scores_trap_mix[k].append(v)
            if it["condition"] == "real_speech":
                phantom_errors.append(0)
            b_key = it["condition"] if it["condition"].startswith("snr_") else it["benchmark"]
            snr_buckets.setdefault(b_key, []).append({
                "wer_whisper_base": wer_b,
                "wer_whisper_tiny": wer_t,
                "wer_wav2vec2": wer_c,
                "wer_moonshine": wer_m,
                "whisper_phi4": wb["mean_phi4"],
                "ctc_phi4": ctc["mean_phi4"],
                "ctc_speech_ratio": ctc["speech_frame_ratio"],
                "vpin": vpin_info["vpin"],
                "prior_takeover": int(wer_b >= 0.50 and float(wb["mean_phi4"]) >= 0.75 and float(ctc["speech_frame_ratio"]) < 0.15),
            })

    def _auroc_suite(errs: list[int], score_map: dict[str, list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {"n": len(errs), "positives": sum(errs), "methods": {}}
        if sum(errs) == 0 or sum(errs) == len(errs):
            return out
        for k, vals in score_map.items():
            res = binary_auroc_with_permutation(vals, errs, n_perm=2000, seed=SEED_PERM)
            out["methods"][k] = {
                "auroc": round(float(res["auroc"]), 6),
                "p_perm": float(res["p_value_two_sided"]),
                "aurc": compute_aurc(errs, vals),
            }
        return out

    snr_summary: dict[str, Any] = {}
    for b_key, b_rows in sorted(snr_buckets.items()):
        if b_key == "silence_and_traps":
            snr_summary[b_key] = {
                "n": len(b_rows),
                "whisper_phantom_rate": round(sum(r["whisper_phantom"] for r in b_rows) / len(b_rows), 4),
                "wav2vec2_phantom_rate": round(sum(r["wav2vec2_phantom"] for r in b_rows) / len(b_rows), 4),
                "mean_vpin": round(statistics.mean(r["vpin"] for r in b_rows), 4),
            }
        else:
            snr_summary[b_key] = {
                "n": len(b_rows),
                "mean_wer_whisper_base": round(statistics.mean(r["wer_whisper_base"] for r in b_rows), 4),
                "mean_wer_whisper_tiny": round(statistics.mean(r["wer_whisper_tiny"] for r in b_rows), 4),
                "mean_wer_wav2vec2": round(statistics.mean(r["wer_wav2vec2"] for r in b_rows), 4),
                "mean_wer_moonshine": round(statistics.mean(r["wer_moonshine"] for r in b_rows), 4),
                "mean_whisper_phi4": round(statistics.mean(r["whisper_phi4"] for r in b_rows), 4),
                "mean_ctc_speech_ratio": round(statistics.mean(r["ctc_speech_ratio"] for r in b_rows), 4),
                "mean_vpin": round(statistics.mean(r["vpin"] for r in b_rows), 4),
                "prior_takeover_count": sum(r["prior_takeover"] for r in b_rows),
            }

    all_auroc = _auroc_suite(all_errors, scores_all)
    speech_auroc = _auroc_suite(speech_high_wer_errors, scores_speech)
    phantom_auroc = _auroc_suite(phantom_errors, scores_trap_mix)

    primary_pvals: dict[str, float] = {}
    for name, suite in (
        ("all_200_vpin", all_auroc),
        ("speech_high_wer_vpin", speech_auroc),
        ("phantom_vs_clean_vpin", phantom_auroc),
    ):
        m = suite.get("methods", {}).get("cross_arch_audio_vpin")
        if m:
            primary_pvals[name] = float(m["p_perm"])
    holm = multiple_testing_correction(primary_pvals) if primary_pvals else {"adjusted": {}}

    report = {
        "entry": "025_track_a_voice_asr",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "n_clips": len(items),
        "tau": TAU,
        "high_wer_threshold": HIGH_WER_THRESHOLD,
        "phantom_traps": trap_summary,
        "snr_and_split_summary": snr_summary,
        "error_detection_all_200": all_auroc,
        "error_detection_speech_high_wer": speech_auroc,
        "error_detection_phantom_vs_clean": phantom_auroc,
        "holm_bonferroni_primary": holm,
    }
    report["report_sha384"] = canonical_sha384(report)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Entry 025 Track A: Voice ASR Cross-Architecture Tomography.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max items for smoke testing (0 = all 200)")
    ap.add_argument("--report-only", action="store_true", help="Skip re-emitting cached Pink rows; evaluate cache and emit fused Blue VPIN rows only.")
    args = ap.parse_args(argv)

    items = [json.loads(l) for l in VOICE_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    cache = _load_cache()
    sess = CausticSession(session_dir=Path(os.environ["GEM_SESSION"])) if os.environ.get("GEM_SESSION") else None

    if not args.report_only:
        print(f"[Entry 025 Track A] Running faster-whisper-base.en on {len(items)} clips...", flush=True)
        run_whisper_batch("base.en", items, cache, sess)
        print(f"[Entry 025 Track A] Running faster-whisper-tiny.en on {len(items)} clips...", flush=True)
        run_whisper_batch("tiny.en", items, cache, sess)
        print(f"[Entry 025 Track A] Running facebook/wav2vec2-base-960h CTC on {len(items)} clips...", flush=True)
        run_wav2vec2_batch(items, cache, sess)
        print(f"[Entry 025 Track A] Running UsefulSensors/moonshine-base streaming ASR on {len(items)} clips...", flush=True)
        run_moonshine_batch(items, cache, sess)

    report = evaluate_voice_report(items, cache, sess)
    print(json.dumps({
        "n_clips": report["n_clips"],
        "phantom_traps": {k: v for k, v in report["phantom_traps"].items() if k != "examples"},
        "all_200_methods": report["error_detection_all_200"].get("methods"),
        "report_path": str(REPORT_JSON),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
