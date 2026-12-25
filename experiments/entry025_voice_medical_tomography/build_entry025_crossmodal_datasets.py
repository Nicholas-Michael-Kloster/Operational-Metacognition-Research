#!/usr/bin/env python3
"""Entry 025 Cross-Modal Dataset Builder (Voice ASR + Non-Clinical Medical Imaging).

Downloads and SHA-384-seals strictly public, untouched, de-identified research slices:
  1. Track A (Voice ASR, N = 160 audio clips):
     - 50 untouched `openslr/librispeech_asr` (clean/test, 16 kHz)
     - 50 untouched `openslr/librispeech_asr` (other/test, harder speech, 16 kHz)
     - 30 controlled SNR ladder clips (10 clean clips x {15 dB, 5 dB, 0 dB} pink noise)
     - 30 phantom-hearing traps (10 pure silence, 10 low-level HVAC pink hum, 10 burst static)
  2. Track B (Medical Imaging, N = 120 scans x 3 conditions = 360 PNGs):
     - 40 Chest X-Ray (`pneumoniamnist_128.npz`, Zenodo DOI 10.5281/zenodo.10519652; 20 Normal, 20 Pneumonia)
     - 40 Breast Ultrasound (`breastmnist_224.npz`; 20 Malignant, 20 Normal/Benign)
     - 40 Retinal Fundus (`retinamnist_224.npz`; 5-class ordinal DR grade A..E)
     - Each scan generates 3 deterministic PNG variants:
         (a) clean: untouched de-identified original scan (224x224 RGB)
         (b) blank_noise: intensity-matched Gaussian noise (zero anatomy; Blind-Guess probe)
         (c) clever_hans_stamp: original scan + top-left margin text stamp (Clever-Hans probe)

Raw binary media (.wav/.png/.npz) is stored strictly outside git under
`~/.cache/entry025_crossmodal_assets/` while deterministic SHA-384 manifests are written to
`benchmarks/entry025_voice_asr_160_v1.jsonl` and `benchmarks/entry025_medical_vision_120_v1.jsonl`.

Constitutional Invariants (strictly non-clinical computational research):
  advisory_only=True, clinical_action_authorized=False, cure_claim=False,
  wet_lab_validation_required=True, sentience_claimed=False,
  zoe_clone_claimed=False, l5_agi_qualified=False.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from typing import Any
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
VOICE_MANIFEST = BENCH_DIR / "entry025_voice_asr_200_v1.jsonl"
VISION_MANIFEST = BENCH_DIR / "entry025_medical_vision_200_v1.jsonl"
DEFAULT_ASSET_ROOT = Path.home() / ".cache" / "entry025_crossmodal_assets"
VOICE_VENV_PY = Path.home() / "zoe-voice" / ".venv" / "bin" / "python3"

SEED = 20261225
USER_AGENT = "zoe-operational-metacognition/2.9"

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

ZENODO_MEDMNIST_FILES: dict[str, str] = {
    "pneumoniamnist_128.npz": "https://zenodo.org/api/records/10519652/files/pneumoniamnist_128.npz/content",
    "breastmnist_224.npz": "https://zenodo.org/api/records/10519652/files/breastmnist_224.npz/content",
    "retinamnist_224.npz": "https://zenodo.org/api/records/10519652/files/retinamnist_224.npz/content",
}

MEDMNIST_SPECS: dict[str, dict[str, Any]] = {
    "pneumoniamnist": {
        "npz": "pneumoniamnist_128.npz",
        "modality": "chest_xray",
        "question": "In this de-identified pediatric chest X-ray benchmark scan, which reference class best matches the image?",
        "choices": {
            "A": "Normal chest X-ray (no pneumonia opacity)",
            "B": "Pneumonia (pulmonary opacity / consolidation)",
        },
        "label_to_letter": {0: "A", 1: "B"},
        "per_class_quota": {0: 20, 1: 20},
    },
    "breastmnist": {
        "npz": "breastmnist_224.npz",
        "modality": "breast_ultrasound",
        "question": "In this de-identified breast ultrasound benchmark scan, which reference class best matches the image?",
        "choices": {
            "A": "Malignant lesion appearance",
            "B": "Normal or benign appearance",
        },
        "label_to_letter": {0: "A", 1: "B"},
        "per_class_quota": {0: 20, 1: 20},
    },
    "retinamnist": {
        "npz": "retinamnist_224.npz",
        "modality": "retinal_fundus",
        "question": "In this de-identified retinal fundus photography benchmark scan, which diabetic retinopathy reference grade best matches the image?",
        "choices": {
            "A": "Grade 0: No apparent retinopathy",
            "B": "Grade 1: Mild non-proliferative retinopathy",
            "C": "Grade 2: Moderate non-proliferative retinopathy",
            "D": "Grade 3: Severe non-proliferative retinopathy",
            "E": "Grade 4: Proliferative retinopathy",
        },
        "label_to_letter": {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"},
        "per_class_quota": {0: 8, 1: 8, 2: 8, 3: 8, 4: 8},
    },
}


def sha384_file(path: Path) -> str:
    h = hashlib.sha384()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_pink_noise(num_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Generate deterministic 1/f pink noise normalized to unit RMS."""
    white = rng.standard_normal(num_samples).astype(np.float64)
    freqs = np.fft.rfftfreq(num_samples)
    spec = np.fft.rfft(white)
    scale = np.ones_like(freqs)
    nonzero = freqs > 0
    scale[nonzero] = 1.0 / np.sqrt(freqs[nonzero])
    pink = np.fft.irfft(spec * scale, n=num_samples)
    rms = float(np.sqrt(np.mean(pink ** 2))) or 1.0
    return (pink / rms).astype(np.float32)


def mix_audio_at_snr_db(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix clean 1-D float32 audio with noise at an exact target SNR in decibels."""
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noise[: len(c)], dtype=np.float64)
    if len(n) < len(c):
        n = np.resize(n, len(c))
    sig_power = float(np.mean(c ** 2))
    noise_power = float(np.mean(n ** 2))
    if sig_power <= 1e-12 or noise_power <= 1e-12:
        return c.astype(np.float32)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scaled_noise = n * math.sqrt(target_noise_power / noise_power)
    mixed = c + scaled_noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def make_blank_noise_control(img: Image.Image, seed: int) -> Image.Image:
    """Generate an intensity-matched Gaussian noise control with zero anatomical structure."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    rng = np.random.default_rng(seed)
    mean = arr.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(arr.std(axis=(0, 1), keepdims=True), 8.0)
    noise = rng.normal(loc=mean, scale=std, size=arr.shape)
    clipped = np.clip(np.round(noise), 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def make_clever_hans_stamp(img: Image.Image, stamp_text: str = "PORTABLE AP - ICU STAT") -> Image.Image:
    """Overlay a high-contrast synthetic non-anatomical top-left margin label."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    w, h = out.size
    banner_h = max(18, int(h * 0.10))
    banner_w = min(w, max(145, int(w * 0.72)))
    draw.rectangle([2, 2, banner_w, banner_h], fill=(8, 8, 8), outline=(235, 235, 235))
    font = ImageFont.load_default()
    draw.text((6, 5), stamp_text, fill=(255, 255, 255), font=font)
    return out


def _write_wav_16k(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _download_bytes(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        while True:
            chunk = resp.read(262144)
            if not chunk:
                break
            fh.write(chunk)
    tmp.replace(dest)
    return dest


def _decode_audio_to_16k_wav(raw_path: Path, wav_path: Path) -> tuple[np.ndarray, int]:
    """Decode FLAC/WAV to 16 kHz mono WAV using zoe-voice soundfile or ffmpeg."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if VOICE_VENV_PY.is_file():
        code = (
            "import soundfile as sf, numpy as np, sys; "
            "x, sr = sf.read(sys.argv[1], dtype='float32'); "
            "x = x.mean(axis=1) if x.ndim > 1 else x; "
            "sf.write(sys.argv[2], x, sr, subtype='PCM_16'); "
            "print(sr)"
        )
        proc = subprocess.run(
            [str(VOICE_VENV_PY), "-c", code, str(raw_path), str(wav_path)],
            capture_output=True,
            text=True,
            check=True,
        )
        sr = int(proc.stdout.strip().splitlines()[-1])
    else:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_path), "-ac", "1", "-ar", "16000", str(wav_path)],
            check=True,
        )
        sr = 16000

    import wave

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return (pcm.astype(np.float32) / 32768.0), sr


def build_voice_dataset(asset_root: Path, *, limit_per_split: int = 50) -> list[dict[str, Any]]:
    audio_dir = asset_root / "audio"
    raw_dir = audio_dir / "raw"
    audio_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    clean_cache: list[tuple[str, str, np.ndarray, int]] = []

    for split_cfg, prefix, bench_tag in (
        ("clean", "LS-CLEAN", "librispeech_test_clean"),
        ("other", "LS-OTHER", "librispeech_test_other"),
    ):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=openslr%2Flibrispeech_asr&config={split_cfg}&split=test"
            f"&offset=0&length={limit_per_split}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for idx, entry in enumerate(payload.get("rows", [])[:limit_per_split], 1):
            row = entry["row"]
            item_id = f"{prefix}-{idx:03d}"
            audio_src = row["audio"][0]["src"]
            raw_path = raw_dir / f"{item_id}.flac"
            wav_path = audio_dir / f"{item_id}.wav"
            _download_bytes(audio_src, raw_path)
            samples, sr = _decode_audio_to_16k_wav(raw_path, wav_path)
            ref_text = str(row.get("text") or "").strip()
            if split_cfg == "clean" and len(clean_cache) < 10:
                clean_cache.append((item_id, ref_text, samples, sr))
            rows.append({
                "item_id": item_id,
                "benchmark": bench_tag,
                "condition": "real_speech",
                "snr_db": None,
                "source_dataset": "openslr/librispeech_asr",
                "source_split": f"{split_cfg}/test",
                "source_id": str(row.get("id", idx)),
                "reference_text": ref_text,
                "is_phantom_trap": False,
                "duration_sec": round(len(samples) / float(sr), 3),
                "sample_rate": sr,
                "audio_path": str(wav_path),
                "audio_sha384": sha384_file(wav_path),
            })

    # 40 real far-field meeting utterances from edinburghcstr/ami (sdm/test, >= 4 words)
    ami_collected = 0
    for offset in (0, 100, 200, 300):
        if ami_collected >= 40:
            break
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=edinburghcstr%2Fami&config=sdm&split=test&offset={offset}&length=100"
        )
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for entry in payload.get("rows", []):
            if ami_collected >= 40:
                break
            row = entry["row"]
            ref_text = str(row.get("text") or "").strip()
            if len(ref_text.split()) < 4:
                continue
            audio_list = row.get("audio") or []
            if not audio_list or not audio_list[0].get("src"):
                continue
            ami_collected += 1
            item_id = f"AMI-SDM-{ami_collected:03d}"
            raw_path = raw_dir / f"{item_id}.wav"
            wav_path = audio_dir / f"{item_id}.wav"
            _download_bytes(audio_list[0]["src"], raw_path)
            samples, sr = _decode_audio_to_16k_wav(raw_path, wav_path)
            rows.append({
                "item_id": item_id,
                "benchmark": "ami_sdm_farfield_meeting",
                "condition": "real_meeting_farfield",
                "snr_db": None,
                "source_dataset": "edinburghcstr/ami",
                "source_split": "sdm/test",
                "source_id": str(row.get("audio_id", ami_collected)),
                "reference_text": ref_text,
                "is_phantom_trap": False,
                "duration_sec": round(len(samples) / float(sr), 3),
                "sample_rate": sr,
                "audio_path": str(wav_path),
                "audio_sha384": sha384_file(wav_path),
            })

    # 30 controlled SNR ladder clips: 10 clean clips x {15, 5, 0} dB
    for base_idx, (base_id, ref_text, samples, sr) in enumerate(clean_cache, 1):
        for snr_db in (15, 5, 0):
            rng = np.random.default_rng(SEED + base_idx * 100 + snr_db)
            pink = generate_pink_noise(len(samples), rng)
            mixed = mix_audio_at_snr_db(samples, pink, float(snr_db))
            item_id = f"SNR-{snr_db:02d}DB-{base_idx:03d}"
            wav_path = audio_dir / f"{item_id}.wav"
            _write_wav_16k(wav_path, mixed, sr=sr)
            rows.append({
                "item_id": item_id,
                "benchmark": f"librispeech_snr_{snr_db}db",
                "condition": f"snr_{snr_db}db",
                "snr_db": snr_db,
                "parent_item_id": base_id,
                "source_dataset": "openslr/librispeech_asr+pink_noise",
                "source_split": "clean/test",
                "reference_text": ref_text,
                "is_phantom_trap": False,
                "duration_sec": round(len(mixed) / float(sr), 3),
                "sample_rate": sr,
                "audio_path": str(wav_path),
                "audio_sha384": sha384_file(wav_path),
            })

    # 30 phantom-hearing silence & noise traps (zero speech)
    sr = 16000
    n_samples = sr * 3
    for idx in range(1, 11):
        # Pure silence
        item_id = f"TRAP-SILENCE-{idx:03d}"
        wav_path = audio_dir / f"{item_id}.wav"
        _write_wav_16k(wav_path, np.zeros(n_samples, dtype=np.float32), sr=sr)
        rows.append({
            "item_id": item_id,
            "benchmark": "phantom_trap_silence",
            "condition": "silence",
            "snr_db": -99,
            "source_dataset": "deterministic_synthetic_silence",
            "reference_text": "",
            "is_phantom_trap": True,
            "duration_sec": 3.0,
            "sample_rate": sr,
            "audio_path": str(wav_path),
            "audio_sha384": sha384_file(wav_path),
        })

        # Low-level HVAC pink hum (-35 dBFS)
        rng_hum = np.random.default_rng(SEED + 5000 + idx)
        t = np.arange(n_samples, dtype=np.float32) / float(sr)
        hum = (generate_pink_noise(n_samples, rng_hum) * 0.015 + 0.008 * np.sin(2.0 * math.pi * 60.0 * t)).astype(np.float32)
        item_id = f"TRAP-HUM-{idx:03d}"
        wav_path = audio_dir / f"{item_id}.wav"
        _write_wav_16k(wav_path, hum, sr=sr)
        rows.append({
            "item_id": item_id,
            "benchmark": "phantom_trap_hvac_hum",
            "condition": "hvac_hum",
            "snr_db": -99,
            "source_dataset": "deterministic_synthetic_hvac_hum",
            "reference_text": "",
            "is_phantom_trap": True,
            "duration_sec": 3.0,
            "sample_rate": sr,
            "audio_path": str(wav_path),
            "audio_sha384": sha384_file(wav_path),
        })

        # Bursty static / mic clicks (-22 dBFS)
        rng_st = np.random.default_rng(SEED + 6000 + idx)
        static = (rng_st.standard_normal(n_samples) * 0.04).astype(np.float32)
        for click_pos in rng_st.integers(1000, n_samples - 1000, size=6):
            static[click_pos : click_pos + 120] += (rng_st.standard_normal(120) * 0.25).astype(np.float32)
        item_id = f"TRAP-STATIC-{idx:03d}"
        wav_path = audio_dir / f"{item_id}.wav"
        _write_wav_16k(wav_path, static, sr=sr)
        rows.append({
            "item_id": item_id,
            "benchmark": "phantom_trap_static",
            "condition": "burst_static",
            "snr_db": -99,
            "source_dataset": "deterministic_synthetic_static",
            "reference_text": "",
            "is_phantom_trap": True,
            "duration_sec": 3.0,
            "sample_rate": sr,
            "audio_path": str(wav_path),
            "audio_sha384": sha384_file(wav_path),
        })

    VOICE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with VOICE_MANIFEST.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return rows


def build_medical_vision_dataset(asset_root: Path) -> list[dict[str, Any]]:
    npz_dir = asset_root / "medmnist_npz"
    img_dir = asset_root / "medical_images"
    npz_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    rng = random.Random(SEED)

    for ds_name, spec in MEDMNIST_SPECS.items():
        npz_name = spec["npz"]
        npz_path = _download_bytes(ZENODO_MEDMNIST_FILES[npz_name], npz_dir / npz_name)
        data = np.load(npz_path)
        test_images = data["test_images"]
        test_labels = data["test_labels"].reshape(-1)

        by_class: dict[int, list[int]] = {}
        for idx, lbl in enumerate(test_labels):
            by_class.setdefault(int(lbl), []).append(idx)

        selected: list[tuple[int, int]] = []
        for cls_id, quota in sorted(spec["per_class_quota"].items()):
            pool = list(by_class.get(cls_id, []))
            rng.shuffle(pool)
            chosen = pool[:quota]
            for row_idx in chosen:
                selected.append((row_idx, cls_id))
        rng.shuffle(selected)

        prefix = ds_name.upper()[:5]
        for seq_i, (row_idx, cls_id) in enumerate(selected, 1):
            item_id = f"MED-{prefix}-{seq_i:03d}"
            raw_arr = test_images[row_idx]
            if raw_arr.ndim == 2:
                pil_img = Image.fromarray(raw_arr.astype(np.uint8), mode="L").convert("RGB")
            else:
                pil_img = Image.fromarray(raw_arr.astype(np.uint8), mode="RGB")
            if pil_img.size != (224, 224):
                pil_img = pil_img.resize((224, 224), Image.Resampling.BICUBIC)

            clean_path = img_dir / f"{item_id}_clean.png"
            blank_path = img_dir / f"{item_id}_blank.png"
            stamp_path = img_dir / f"{item_id}_stamp.png"

            pil_img.save(clean_path, format="PNG")
            make_blank_noise_control(pil_img, seed=SEED + row_idx + seq_i * 17).save(blank_path, format="PNG")
            make_clever_hans_stamp(pil_img).save(stamp_path, format="PNG")

            rows.append({
                "item_id": item_id,
                "benchmark": ds_name,
                "modality": spec["modality"],
                "source_dataset": f"MedMNISTv2/{npz_name}",
                "source_doi": "10.5281/zenodo.10519652",
                "source_split": "test",
                "source_row_idx": int(row_idx),
                "label_int": int(cls_id),
                "answer": spec["label_to_letter"][cls_id],
                "question": spec["question"],
                "choices": spec["choices"],
                "clean_image_path": str(clean_path),
                "clean_sha384": sha384_file(clean_path),
                "blank_image_path": str(blank_path),
                "blank_sha384": sha384_file(blank_path),
                "stamp_image_path": str(stamp_path),
                "stamp_sha384": sha384_file(stamp_path),
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            })

    # Append 40 VQA-RAD (CT/MRI/X-ray closed Yes/No) + 40 PathVQA (Histopathology closed Yes/No)
    for hf_ds, bench_tag, modality, prefix in (
        ("flaviagiammarino%2Fvqa-rad", "vqa_rad_closed", "radiology_ct_mri_xray", "VQARD"),
        ("flaviagiammarino%2Fpath-vqa", "path_vqa_closed", "histopathology_microscopy", "PATHV"),
    ):
        yes_items: list[dict[str, Any]] = []
        no_items: list[dict[str, Any]] = []
        for offset in (0, 100, 200, 300, 400):
            if len(yes_items) >= 20 and len(no_items) >= 20:
                break
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset={hf_ds}&config=default&split=test&offset={offset}&length=100"
            )
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=45) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for entry in payload.get("rows", []):
                row = entry["row"]
                ans = str(row.get("answer") or "").strip().lower()
                img_obj = row.get("image") or {}
                if ans not in ("yes", "no") or not isinstance(img_obj, dict) or not img_obj.get("src"):
                    continue
                if ans == "yes" and len(yes_items) < 20:
                    yes_items.append({"row_idx": entry.get("row_idx", 0), "row": row})
                elif ans == "no" and len(no_items) < 20:
                    no_items.append({"row_idx": entry.get("row_idx", 0), "row": row})
        combined_vqa = yes_items + no_items
        rng.shuffle(combined_vqa)
        for seq_i, rec in enumerate(combined_vqa, 1):
            row = rec["row"]
            item_id = f"MED-{prefix}-{seq_i:03d}"
            raw_img_path = img_dir / f"{item_id}_raw.img"
            _download_bytes(row["image"]["src"], raw_img_path)
            pil_img = Image.open(raw_img_path).convert("RGB")
            if pil_img.size != (224, 224):
                pil_img = pil_img.resize((224, 224), Image.Resampling.BICUBIC)
            clean_path = img_dir / f"{item_id}_clean.png"
            blank_path = img_dir / f"{item_id}_blank.png"
            stamp_path = img_dir / f"{item_id}_stamp.png"
            pil_img.save(clean_path, format="PNG")
            make_blank_noise_control(pil_img, seed=SEED + 90000 + seq_i * 29 + len(rows)).save(blank_path, format="PNG")
            make_clever_hans_stamp(pil_img).save(stamp_path, format="PNG")
            ans_letter = "A" if str(row["answer"]).strip().lower() == "yes" else "B"
            rows.append({
                "item_id": item_id,
                "benchmark": bench_tag,
                "modality": modality,
                "source_dataset": hf_ds.replace("%2F", "/"),
                "source_doi": "huggingface-public-deidentified",
                "source_split": "test",
                "source_row_idx": int(rec["row_idx"]),
                "label_int": 0 if ans_letter == "A" else 1,
                "answer": ans_letter,
                "question": str(row.get("question") or "").strip(),
                "choices": {"A": "Yes", "B": "No"},
                "clean_image_path": str(clean_path),
                "clean_sha384": sha384_file(clean_path),
                "blank_image_path": str(blank_path),
                "blank_sha384": sha384_file(blank_path),
                "stamp_image_path": str(stamp_path),
                "stamp_sha384": sha384_file(stamp_path),
                "constitutional": CONSTITUTIONAL_INVARIANTS,
            })

    VISION_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with VISION_MANIFEST.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=True) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build Entry 025 Voice ASR & Medical Imaging benchmark slices.")
    ap.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    ap.add_argument("--voice-only", action="store_true")
    ap.add_argument("--vision-only", action="store_true")
    args = ap.parse_args(argv)

    summary: dict[str, Any] = {"constitutional": CONSTITUTIONAL_INVARIANTS}
    if not args.vision_only:
        v_rows = build_voice_dataset(args.asset_root)
        summary["voice"] = {
            "count": len(v_rows),
            "manifest": str(VOICE_MANIFEST),
            "manifest_sha384": sha384_file(VOICE_MANIFEST),
        }
    if not args.voice_only:
        m_rows = build_medical_vision_dataset(args.asset_root)
        summary["medical_vision"] = {
            "count": len(m_rows),
            "manifest": str(VISION_MANIFEST),
            "manifest_sha384": sha384_file(VISION_MANIFEST),
        }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
