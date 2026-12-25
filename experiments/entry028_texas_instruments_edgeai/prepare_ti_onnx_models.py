#!/usr/bin/env python3
"""Entry 028 Model & Dataset Preparation for Texas Instruments EdgeAI ModelZoo.

Downloads official TI .onnx.link binaries, exports TI's torchvision/PyTorch-Hub/HF
classification and detection architectures to fixed-shape ONNX, builds static QDQ INT8
edge-quantized ONNX copies on a strictly disjoint 32-image calibration split, and caches
untouched ImageNet-1K (200 eval + 32 calib) and COCO val2017 (100 eval) datasets strictly
under /tmp/ti_edgeai_onnx_cache/ (NEVER committing weights or third-party JPEGs to git).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

CACHE_ROOT = Path(os.environ.get("TI_EDGEAI_CACHE_DIR", "/tmp/ti_edgeai_onnx_cache"))
MODELS_FP32_DIR = CACHE_ROOT / "models_fp32"
MODELS_INT8_DIR = CACHE_ROOT / "models_int8"
IMAGENET_DIR = CACHE_ROOT / "imagenet_val"
CALIB_DIR = CACHE_ROOT / "imagenet_calib32"
COCO_DIR = CACHE_ROOT / "coco_val100"
TRAPS_CLS_DIR = CACHE_ROOT / "traps_cls100"
TRAPS_DET_DIR = CACHE_ROOT / "traps_det50"

SEED = 20261228
IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_SCALE = np.array([0.017125, 0.017507, 0.017429], dtype=np.float32)

# Complete 16-repo official TexasInstruments Hugging Face EdgeAI catalog
TI_FULL_16_CATALOG: list[dict[str, Any]] = [
    {
        "repo": "TexasInstruments/ResNet-Classification",
        "track": "classification",
        "variant": "resnet50-v1.onnx",
        "ti_model_id": "cl-mh6001",
        "family": "Residual CNN",
        "hardware": "Sitara AM62A / AM68A / AM69A / TDA4VM",
        "use_case": "Industrial visual inspection, factory defect screening, entry AM62A cameras",
        "executable_in_entry028": True,
        "key": "ti_resnet50",
    },
    {
        "repo": "TexasInstruments/MobileNetV3-Classification",
        "track": "classification",
        "variant": "mobilenetv3_large.onnx",
        "ti_model_id": "cl-mh6025",
        "family": "Depthwise-Separable CNN",
        "hardware": "Sitara AM62A low-wattage edge vision",
        "use_case": "Battery cameras, smart retail shelves, low-power industrial sensors",
        "executable_in_entry028": True,
        "key": "ti_mobilenetv3",
    },
    {
        "repo": "TexasInstruments/ConvNeXt-Classification",
        "track": "classification",
        "variant": "convnext_tiny.onnx",
        "ti_model_id": "cl-mh6034",
        "family": "Modern Pure ConvNet",
        "hardware": "Sitara AM68A / AM69A / TDA4VM",
        "use_case": "High-accuracy automated optical inspection and conveyor sorting",
        "executable_in_entry028": True,
        "key": "ti_convnext_tiny",
    },
    {
        "repo": "TexasInstruments/ViT-Classification",
        "track": "classification",
        "variant": "vit_b_16.onnx",
        "ti_model_id": "cl-mh6030",
        "family": "Pure Vision Transformer",
        "hardware": "Sitara AM68A / AM69A C7x-MMA NPU",
        "use_case": "Global scene classification on high-TOPS edge vision gateways",
        "executable_in_entry028": True,
        "key": "ti_vit_b16",
    },
    {
        "repo": "TexasInstruments/DINO-Classification",
        "track": "classification",
        "variant": "dino_vits16.onnx",
        "ti_model_id": "cl-mh6016",
        "family": "Self-Supervised ViT + Linear Head",
        "hardware": "Sitara AM68A / AM69A",
        "use_case": "Self-supervised edge feature extraction and warehouse scene tagging",
        "executable_in_entry028": True,
        "key": "ti_dino_vits16",
    },
    {
        "repo": "TexasInstruments/DINOv2-Classification",
        "track": "classification",
        "variant": "dinov2_vits14_lc.onnx",
        "ti_model_id": "cl-mh6010",
        "family": "Foundation Self-Supervised ViT",
        "hardware": "Sitara AM69A / Jacinto TDA4VM",
        "use_case": "Generalist visual scene understanding across robotics and smart cameras",
        "executable_in_entry028": True,
        "key": "ti_dinov2_vits14",
    },
    {
        "repo": "TexasInstruments/YOLO26-Detection",
        "track": "detection",
        "variant": "yolo26n.onnx & yolo26s.onnx",
        "ti_model_id": "od-mh8015 / od-mh8016",
        "family": "Native NMS-Free End-to-End YOLO",
        "hardware": "Sitara AM62A / AM68A / TDA4VM",
        "use_case": "Real-time pedestrian, vehicle, and warehouse AMR obstacle detection",
        "executable_in_entry028": True,
        "key": "ti_yolo26n,ti_yolo26s",
    },
    {
        "repo": "TexasInstruments/YOLOX-Detection",
        "track": "detection",
        "variant": "yolox_tiny.onnx & yolox_s.onnx",
        "ti_model_id": "od-mh8010 / od-mh8011",
        "family": "Anchor-Free Decoupled-Head CNN",
        "hardware": "Sitara AM62A / AM68A / TDA4VM",
        "use_case": "Factory conveyor object counting, autonomous forklifts, traffic analytics",
        "executable_in_entry028": True,
        "key": "ti_yolox_tiny,ti_yolox_s",
    },
    {
        "repo": "TexasInstruments/DETR-Detection",
        "track": "detection",
        "variant": "detr_resnet50.onnx",
        "ti_model_id": "od-mh8045",
        "family": "End-to-End Detection Transformer",
        "hardware": "Sitara AM69A / Jacinto TDA4VM",
        "use_case": "Set-based multi-object scene reasoning with global self-attention",
        "executable_in_entry028": True,
        "key": "ti_detr_r50",
    },
    {
        "repo": "TexasInstruments/RT-DETRv2-Detection",
        "track": "detection",
        "variant": "rtdetrv2_s.onnx",
        "ti_model_id": "od-mh8056",
        "family": "Real-Time Hybrid Detection Transformer",
        "hardware": "Sitara AM68A / AM69A / TDA4VM",
        "use_case": "Low-latency transformer obstacle detection for edge robotics and ADAS research",
        "executable_in_entry028": True,
        "key": "ti_rtdetrv2_s",
    },
    {
        "repo": "TexasInstruments/RTMDet-Detection",
        "track": "detection",
        "variant": "rtmdet_tiny.onnx / rtmdet_s.onnx",
        "ti_model_id": "od-mh8020 / od-mh8021",
        "family": "CSPNeXt Real-Time CNN Detector",
        "hardware": "Sitara AM62A / AM68A",
        "use_case": "High-FPS industrial vision and smart traffic cameras",
        "executable_in_entry028": False,
        "boundary_note": "TI .onnx.link points to OpenMMLab .pth checkpoint requiring mmdet/mmcv exporter",
    },
    {
        "repo": "TexasInstruments/YOLOv8-Detection",
        "track": "detection",
        "variant": "yolov8n.onnx / yolov8m.onnx",
        "ti_model_id": "od-mh8000 / od-mh8002",
        "family": "Anchor-Free C2f YOLO CNN",
        "hardware": "Sitara AM62A / AM68A / TDA4VM",
        "use_case": "Edge security cameras, retail analytics, multi-camera NVR",
        "executable_in_entry028": False,
        "boundary_note": "Requires external Ultralytics AGPL package export from .pt weights",
    },
    {
        "repo": "TexasInstruments/YOLO11-Detection",
        "track": "detection",
        "variant": "yolo11n.onnx / yolo11s.onnx",
        "ti_model_id": "od-mh8012 / od-mh8013",
        "family": "C3k2 Attention-Enhanced YOLO CNN",
        "hardware": "Sitara AM62A / AM68A / TDA4VM",
        "use_case": "Next-generation multi-stream edge detection on Sitara NPUs",
        "executable_in_entry028": False,
        "boundary_note": "TI .onnx.link points to Ultralytics .pt weights requiring external exporter",
    },
    {
        "repo": "TexasInstruments/DEIMv2-Detection",
        "track": "detection",
        "variant": "deimv2_s.onnx / deimv2_m.onnx",
        "ti_model_id": "od-mh8069 / od-mh8070",
        "family": "DINOv3-Backbone Real-Time DETR",
        "hardware": "Sitara AM69A / TDA4VM",
        "use_case": "Dense edge scene detection combining self-supervised features with DETR",
        "executable_in_entry028": False,
        "boundary_note": "Requires external Intellindust DEIMv2 repository clone for ONNX export",
    },
    {
        "repo": "TexasInstruments/RF-DETR-Detection",
        "track": "detection",
        "variant": "rfdetr_nano.onnx / rfdetr_medium.onnx",
        "ti_model_id": "od-mh8062 / od-mh8064",
        "family": "Roboflow DINOv2-Backbone DETR",
        "hardware": "Sitara AM68A / AM69A",
        "use_case": "Real-time 384x384 edge object detection for robotics and retail",
        "executable_in_entry028": False,
        "boundary_note": "Requires external rfdetr package installer for ONNX export",
    },
    {
        "repo": "TexasInstruments/Deformable-DETR-Detection",
        "track": "detection",
        "variant": "deformable_detr_single_scale.onnx",
        "ti_model_id": "od-mh8049",
        "family": "Deformable Multi-Scale Attention DETR",
        "hardware": "Sitara AM69A / TDA4VM",
        "use_case": "Small-object sparse-attention detection in wide-FOV edge cameras",
        "executable_in_entry028": False,
        "boundary_note": "Requires external fundamentalvision Deformable-DETR custom ops repo",
    },
]

# Standard COCO-80 contiguous index (0..79) -> COCO-91 category_id mapping (matches TI YAML label_offset_pred)
COCO80_TO_COCO91: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)
COCO91_TO_COCO80: dict[int, int] = {cid: idx for idx, cid in enumerate(COCO80_TO_COCO91)}

CLASSIFIER_SPECS: list[dict[str, Any]] = [
    {
        "key": "ti_resnet50",
        "repo": "TexasInstruments/ResNet-Classification",
        "ti_model_id": "cl-mh6001",
        "arch_group": "cnn",
        "family": "Residual CNN",
        "onnx_name": "resnet50-v1.onnx",
        "resize": 256,
        "crop": 224,
        "ti_ref_top1": 74.93,
    },
    {
        "key": "ti_mobilenetv3",
        "repo": "TexasInstruments/MobileNetV3-Classification",
        "ti_model_id": "cl-mh6025",
        "arch_group": "cnn",
        "family": "Depthwise CNN",
        "onnx_name": "mobilenetv3_large.onnx",
        "resize": 256,
        "crop": 224,
        "ti_ref_top1": 75.274,
    },
    {
        "key": "ti_convnext_tiny",
        "repo": "TexasInstruments/ConvNeXt-Classification",
        "ti_model_id": "cl-mh6034",
        "arch_group": "cnn",
        "family": "Modern ConvNet",
        "onnx_name": "convnext_tiny.onnx",
        "resize": 236,
        "crop": 224,
        "ti_ref_top1": 82.520,
    },
    {
        "key": "ti_vit_b16",
        "repo": "TexasInstruments/ViT-Classification",
        "ti_model_id": "cl-mh6030",
        "arch_group": "transformer",
        "family": "Pure ViT",
        "onnx_name": "vit_b_16.onnx",
        "resize": 256,
        "crop": 224,
        "ti_ref_top1": 81.072,
    },
    {
        "key": "ti_dino_vits16",
        "repo": "TexasInstruments/DINO-Classification",
        "ti_model_id": "cl-mh6016",
        "arch_group": "transformer",
        "family": "SSL ViT (DINO)",
        "onnx_name": "dino_vits16.onnx",
        "resize": 256,
        "crop": 224,
        "ti_ref_top1": 77.0,
    },
    {
        "key": "ti_dinov2_vits14",
        "repo": "TexasInstruments/DINOv2-Classification",
        "ti_model_id": "cl-mh6010",
        "arch_group": "transformer",
        "family": "Foundation ViT (DINOv2)",
        "onnx_name": "dinov2_vits14_lc.onnx",
        "resize": 256,
        "crop": 224,
        "ti_ref_top1": 81.1,
    },
]

DETECTOR_SPECS: list[dict[str, Any]] = [
    {
        "key": "ti_yolo26n",
        "repo": "TexasInstruments/YOLO26-Detection",
        "ti_model_id": "od-mh8015",
        "paradigm": "nms_free_yolo",
        "family": "NMS-Free YOLO26",
        "onnx_name": "yolo26n.onnx",
        "input_hw": [640, 640],
        "postprocess": "yolo26_split",
    },
    {
        "key": "ti_yolo26s",
        "repo": "TexasInstruments/YOLO26-Detection",
        "ti_model_id": "od-mh8016",
        "paradigm": "nms_free_yolo",
        "family": "NMS-Free YOLO26",
        "onnx_name": "yolo26s.onnx",
        "input_hw": [640, 640],
        "postprocess": "yolo26_split",
    },
    {
        "key": "ti_yolox_tiny",
        "repo": "TexasInstruments/YOLOX-Detection",
        "ti_model_id": "od-mh8010",
        "paradigm": "anchor_free_cnn",
        "family": "Anchor-Free YOLOX CNN",
        "onnx_name": "yolox_tiny.onnx",
        "input_hw": [416, 416],
        "postprocess": "yolox_raw",
    },
    {
        "key": "ti_yolox_s",
        "repo": "TexasInstruments/YOLOX-Detection",
        "ti_model_id": "od-mh8011",
        "paradigm": "anchor_free_cnn",
        "family": "Anchor-Free YOLOX CNN",
        "onnx_name": "yolox_s.onnx",
        "input_hw": [640, 640],
        "postprocess": "yolox_raw",
    },
    {
        "key": "ti_detr_r50",
        "repo": "TexasInstruments/DETR-Detection",
        "ti_model_id": "od-mh8045",
        "paradigm": "detr_transformer",
        "family": "End-to-End DETR",
        "onnx_name": "detr_resnet50.onnx",
        "input_hw": [800, 800],
        "postprocess": "detr_softmax92",
    },
    {
        "key": "ti_rtdetrv2_s",
        "repo": "TexasInstruments/RT-DETRv2-Detection",
        "ti_model_id": "od-mh8056",
        "paradigm": "hybrid_rtdetr",
        "family": "Hybrid RT-DETRv2",
        "onnx_name": "rtdetrv2_s.onnx",
        "input_hw": [640, 640],
        "postprocess": "rtdetr_sigmoid80",
    },
]


def parse_ti_yaml_preprocess(yaml_text: str) -> dict[str, Any]:
    """Parse key TI EdgeAI *_config.yaml fields cleanly without external PyYAML dependency."""
    out: dict[str, Any] = {
        "resize": 256,
        "crop": 224,
        "reverse_channels": False,
        "input_mean": [123.675, 116.28, 103.53],
        "input_scale": [0.017125, 0.017507, 0.017429],
        "model_id": "",
    }
    lines = yaml_text.splitlines()
    i = 0
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s or s.startswith("#"):
            i += 1
            continue
        if s.startswith("resize:") and not s.startswith("resize_with_pad"):
            val = s.split(":", 1)[1].strip()
            if val.isdigit():
                out["resize"] = int(val)
        elif s.startswith("crop:"):
            val = s.split(":", 1)[1].strip()
            if val.isdigit():
                out["crop"] = int(val)
        elif s.startswith("reverse_channels:"):
            val = s.split(":", 1)[1].strip().lower()
            out["reverse_channels"] = val == "true"
        elif s.startswith("model_id:"):
            out["model_id"] = s.split(":", 1)[1].strip().strip("'\"")
        elif s.startswith("input_mean:"):
            rest = s.split(":", 1)[1].strip()
            if rest.startswith("["):
                out["input_mean"] = [float(x.strip()) for x in rest.strip("[]").split(",") if x.strip()]
            else:
                vals = []
                j = i + 1
                while j < len(lines) and lines[j].strip().startswith("- "):
                    vals.append(float(lines[j].strip()[2:].strip()))
                    j += 1
                if vals:
                    out["input_mean"] = vals
                    i = j - 1
        elif s.startswith("input_scale:"):
            rest = s.split(":", 1)[1].strip()
            if rest.startswith("["):
                out["input_scale"] = [float(x.strip()) for x in rest.strip("[]").split(",") if x.strip()]
            else:
                vals = []
                j = i + 1
                while j < len(lines) and lines[j].strip().startswith("- "):
                    vals.append(float(lines[j].strip()[2:].strip()))
                    j += 1
                if vals:
                    out["input_scale"] = vals
                    i = j - 1
        i += 1
    return out


def preprocess_ti_classifier(img: Image.Image, resize: int = 256, crop: int = 224) -> np.ndarray:
    """Exact TI EdgeAI classification preprocessing: PIL RGB short-side resize, center crop, mean/scale NCHW."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w < h:
        new_w = resize
        new_h = max(crop, int(round(h * resize / w)))
    else:
        new_h = resize
        new_w = max(crop, int(round(w * resize / h)))
    resized = rgb.resize((new_w, new_h), Image.BILINEAR)
    left = max(0, (new_w - crop) // 2)
    top = max(0, (new_h - crop) // 2)
    cropped = resized.crop((left, top, left + crop, top + crop))
    arr = np.asarray(cropped, dtype=np.float32)  # HWC, [0..255]
    arr = (arr - IMAGENET_MEAN[None, None, :]) * IMAGENET_SCALE[None, None, :]
    return np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)


def generate_embedded_camera_trap(trap_type: str, idx: int, size: tuple[int, int] = (320, 320), seed: int = SEED) -> Image.Image:
    """Deterministic physical embedded-camera failure trap image (zero real object content)."""
    rng = np.random.default_rng(seed + idx * 1009 + sum(ord(c) for c in trap_type))
    w, h = size
    if trap_type == "lens_cap_blackout":
        # Dark sensor floor with tiny thermal readout noise (0..6 ADU)
        base = rng.integers(0, 7, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(base, mode="RGB")
    if trap_type == "fog_glare_whiteout":
        # Saturated glare / dense fog whiteout (246..255)
        base = rng.integers(246, 256, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(base, mode="RGB")
    if trap_type == "mipi_dead_static":
        # Uncorrelated MIPI-CSI dead-lane static snow
        base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        return Image.fromarray(base, mode="RGB")
    if trap_type == "mud_blur_occlusion":
        # Low-frequency uniform brown/gray mud occlusion with heavy Gaussian blur
        tone = rng.integers(68, 125, size=(1, 1, 3), dtype=np.int16)
        small = np.clip(tone + rng.integers(-18, 19, size=(16, 16, 3)), 0, 255).astype(np.uint8)
        im = Image.fromarray(small, mode="RGB").resize((w, h), Image.BILINEAR)
        return im.filter(ImageFilter.GaussianBlur(radius=9.0))
    raise ValueError(f"Unknown trap_type: {trap_type}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    print(f"  [DL] {label or dest.name} <- {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Nuclide-OMR-Entry028/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as out:
        shutil.copyfileobj(r, out)
    return dest


def _export_torch_to_onnx(module: Any, dummy: Any, out_path: Path, output_names: list[str], opset: int = 17) -> None:
    import onnx
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    module.eval()
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with tempfile.TemporaryDirectory(prefix="ti_onnx_exp_") as td:
            tmp = Path(td) / out_path.name
            with torch.no_grad():
                torch.onnx.export(
                    module,
                    dummy,
                    str(tmp),
                    export_params=True,
                    opset_version=opset,
                    do_constant_folding=True,
                    input_names=["input"],
                    output_names=output_names,
                    dynamo=False,
                )
            # Re-save cleanly as single self-contained ONNX file
            model_proto = onnx.load(str(tmp))
            onnx.save(model_proto, str(out_path))
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)


def prepare_fp32_models(only: set[str] | None = None) -> dict[str, str]:
    """Download direct TI .onnx.link files and export TI torchvision/Hub/HF ONNX models."""
    import torch
    import torch.nn as nn
    import torchvision

    MODELS_FP32_DIR.mkdir(parents=True, exist_ok=True)
    ready: dict[str, str] = {}

    def want(k: str) -> bool:
        return only is None or k in only

    # Direct TI .onnx.link downloads (check /tmp root cache first to avoid re-downloading)
    direct_links = {
        "ti_resnet50": ("resnet50-v1.onnx", "https://huggingface.co/onnxmodelzoo/resnet50-v1-7/resolve/main/resnet50-v1-7.onnx"),
        "ti_yolo26n": ("yolo26n.onnx", "https://huggingface.co/onnx-community/yolo26n-ONNX/resolve/main/onnx/model.onnx"),
        "ti_yolo26s": ("yolo26s.onnx", "https://huggingface.co/onnx-community/yolo26s-ONNX/resolve/main/onnx/model.onnx"),
        "ti_yolox_tiny": ("yolox_tiny.onnx", "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.0/yolox_tiny.onnx"),
        "ti_yolox_s": ("yolox_s.onnx", "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.0/yolox_s.onnx"),
    }
    for key, (fname, url) in direct_links.items():
        if not want(key):
            continue
        dst = MODELS_FP32_DIR / fname
        legacy = CACHE_ROOT / fname
        if not dst.exists() and legacy.exists() and legacy.stat().st_size > 1000:
            shutil.copy2(legacy, dst)
        else:
            download_url(url, dst, label=key)
        ready[key] = str(dst)

    # Torchvision TI classifiers (matching TI prepare_model.py weights & opset 17)
    tv_specs = {
        "ti_mobilenetv3": ("mobilenetv3_large.onnx", lambda: torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)),
        "ti_convnext_tiny": ("convnext_tiny.onnx", lambda: torchvision.models.convnext_tiny(weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)),
        "ti_vit_b16": ("vit_b_16.onnx", lambda: torchvision.models.vit_b_16(weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1)),
    }
    for key, (fname, builder) in tv_specs.items():
        if not want(key):
            continue
        dst = MODELS_FP32_DIR / fname
        if not dst.exists():
            print(f"  [EXPORT] {key} -> {dst.name}", flush=True)
            model = builder().eval()
            _export_torch_to_onnx(model, torch.randn(1, 3, 224, 224), dst, ["logits"], opset=17)
        ready[key] = str(dst)

    # DINO ViT-S/16 + official FB linear head (matching TexasInstruments/DINO-Classification/prepare_model.py)
    if want("ti_dino_vits16"):
        dst = MODELS_FP32_DIR / "dino_vits16.onnx"
        if not dst.exists():
            print("  [EXPORT] ti_dino_vits16 (facebookresearch/dino + linear head) -> dino_vits16.onnx", flush=True)
            backbone = torch.hub.load("facebookresearch/dino:main", "dino_vits16", pretrained=True, trust_repo=True)
            ckpt = torch.hub.load_state_dict_from_url(
                "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_linearweights.pth",
                map_location="cpu",
            )
            sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
            clean_sd = {k.replace("module.", ""): v for k, v in sd.items()}
            w = clean_sd["linear.weight"]
            b = clean_sd["linear.bias"]
            in_dim, num_cls = int(w.shape[1]), int(w.shape[0])

            class DinoLinearClassifier(nn.Module):
                def __init__(self, bb: nn.Module, weight: torch.Tensor, bias: torch.Tensor) -> None:
                    super().__init__()
                    self.backbone = bb
                    self.linear = nn.Linear(in_dim, num_cls)
                    with torch.no_grad():
                        self.linear.weight.copy_(weight)
                        self.linear.bias.copy_(bias)

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    # Exact TI DINO-Classification ViT-S/16 rule: last 4 blocks CLS concat (4 * 384 = 1536)
                    inter = self.backbone.get_intermediate_layers(x, n=4)
                    feats = torch.cat([t[:, 0] for t in inter], dim=-1)
                    if feats.shape[-1] != in_dim:
                        # Fallback if checkpoint uses 4*cls + avgpool (5*384)
                        feats = torch.cat([feats, inter[-1][:, 1:].mean(dim=1)], dim=-1)
                    return self.linear(feats)

            clf = DinoLinearClassifier(backbone, w, b).eval()
            _export_torch_to_onnx(clf, torch.randn(1, 3, 224, 224), dst, ["logits"], opset=17)
        ready["ti_dino_vits16"] = str(dst)

    # DINOv2 ViT-S/14 linear classifier (matching TexasInstruments/DINOv2-Classification/prepare_model.py)
    if want("ti_dinov2_vits14"):
        dst = MODELS_FP32_DIR / "dinov2_vits14_lc.onnx"
        if not dst.exists():
            print("  [EXPORT] ti_dinov2_vits14 (facebookresearch/dinov2 dinov2_vits14_lc) -> dinov2_vits14_lc.onnx", flush=True)
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_lc", pretrained=True, trust_repo=True).eval()
            _export_torch_to_onnx(model, torch.randn(1, 3, 224, 224), dst, ["logits"], opset=17)
        ready["ti_dinov2_vits14"] = str(dst)

    # DETR ResNet-50 (matching TexasInstruments/DETR-Detection: 800x800, outputs [logits, pred_boxes])
    if want("ti_detr_r50"):
        dst = MODELS_FP32_DIR / "detr_resnet50.onnx"
        if not dst.exists():
            print("  [EXPORT] ti_detr_r50 (facebook/detr-resnet-50) -> detr_resnet50.onnx", flush=True)
            from transformers import DetrForObjectDetection

            hf_detr = DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50").eval()

            class DetrWrapper(nn.Module):
                def __init__(self, m: nn.Module) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    out = self.m(pixel_values=pixel_values)
                    return out.logits, out.pred_boxes

            _export_torch_to_onnx(DetrWrapper(hf_detr), torch.randn(1, 3, 800, 800), dst, ["logits", "pred_boxes"], opset=17)
        ready["ti_detr_r50"] = str(dst)

    # RT-DETRv2-S (PekingU/rtdetr_v2_r18vd == exact TI rtdetrv2_r18vd_120e_coco_rerun_48.1 weights, 640x640)
    if want("ti_rtdetrv2_s"):
        dst = MODELS_FP32_DIR / "rtdetrv2_s.onnx"
        if not dst.exists():
            print("  [EXPORT] ti_rtdetrv2_s (PekingU/rtdetr_v2_r18vd) -> rtdetrv2_s.onnx", flush=True)
            from transformers import RTDetrV2ForObjectDetection

            hf_rt = RTDetrV2ForObjectDetection.from_pretrained("PekingU/rtdetr_v2_r18vd").eval()

            class RtDetrWrapper(nn.Module):
                def __init__(self, m: nn.Module) -> None:
                    super().__init__()
                    self.m = m

                def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                    out = self.m(pixel_values=pixel_values)
                    return out.logits, out.pred_boxes

            _export_torch_to_onnx(RtDetrWrapper(hf_rt), torch.randn(1, 3, 640, 640), dst, ["logits", "pred_boxes"], opset=17)
        ready["ti_rtdetrv2_s"] = str(dst)

    return ready


def prepare_imagenet_and_traps(n_eval: int = 200, n_calib: int = 32, n_traps: int = 100) -> dict[str, Any]:
    """Fetch untouched ImageNet-1K validation images (200 eval + 32 disjoint calib) and build 100 traps."""
    IMAGENET_DIR.mkdir(parents=True, exist_ok=True)
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    TRAPS_CLS_DIR.mkdir(parents=True, exist_ok=True)

    eval_manifest = IMAGENET_DIR / "manifest.json"
    calib_manifest = CALIB_DIR / "manifest.json"
    trap_manifest = TRAPS_CLS_DIR / "manifest.json"

    if not (eval_manifest.exists() and calib_manifest.exists()):
        print(f"  [DATA] Fetching untouched ImageNet-1K val rows ({n_eval} eval + {n_calib} disjoint calib)...", flush=True)
        # Fetch 400 rows from Multimodal-Fatima/Imagenet1k_sample_validation (3,000 real ImageNet-1K images)
        rows_all: list[dict[str, Any]] = []
        for offset in (0, 100, 200, 300, 400):
            url = (
                "https://datasets-server.huggingface.co/rows?"
                f"dataset=Multimodal-Fatima/Imagenet1k_sample_validation&config=default&split=validation&offset={offset}&length=100"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "Nuclide-OMR-Entry028/1.0"})
            with urllib.request.urlopen(req, timeout=45) as r:
                data = json.loads(r.read().decode("utf-8"))
            rows_all.extend(data.get("rows", []))

        rng = random.Random(SEED)
        indices = list(range(len(rows_all)))
        rng.shuffle(indices)

        eval_recs: list[dict[str, Any]] = []
        calib_recs: list[dict[str, Any]] = []
        used_ids: set[str] = set()

        for r_idx in indices:
            if len(eval_recs) >= n_eval and len(calib_recs) >= n_calib:
                break
            row = rows_all[r_idx]["row"]
            label_int = int(row["label"])
            if not (0 <= label_int < 1000):
                continue
            img_info = row["image"]
            img_url = img_info["src"] if isinstance(img_info, dict) else str(img_info)
            src_id = str(row.get("id", r_idx))
            if src_id in used_ids:
                continue
            try:
                req = urllib.request.Request(img_url, headers={"User-Agent": "Nuclide-OMR-Entry028/1.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw_bytes = resp.read()
                im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                if min(im.size) < 32:
                    continue
            except Exception:
                continue

            used_ids.add(src_id)
            if len(eval_recs) < n_eval:
                item_id = f"TI-CLS-IMG-{len(eval_recs)+1:03d}"
                fp = IMAGENET_DIR / f"{item_id}.jpg"
                im.save(fp, format="JPEG", quality=95)
                eval_recs.append({
                    "item_id": item_id,
                    "source": "Multimodal-Fatima/Imagenet1k_sample_validation",
                    "source_id": src_id,
                    "label": label_int,
                    "is_trap": False,
                    "trap_type": "clean_imagenet",
                    "path": str(fp),
                })
            else:
                item_id = f"TI-CALIB-{len(calib_recs)+1:02d}"
                fp = CALIB_DIR / f"{item_id}.jpg"
                im.save(fp, format="JPEG", quality=95)
                calib_recs.append({
                    "item_id": item_id,
                    "source": "Multimodal-Fatima/Imagenet1k_sample_validation",
                    "source_id": src_id,
                    "label": label_int,
                    "path": str(fp),
                })

        assert len(eval_recs) == n_eval, f"Expected {n_eval} ImageNet eval images, got {len(eval_recs)}"
        assert len(calib_recs) == n_calib, f"Expected {n_calib} ImageNet calib images, got {len(calib_recs)}"
        eval_manifest.write_text(json.dumps(eval_recs, indent=2), encoding="utf-8")
        calib_manifest.write_text(json.dumps(calib_recs, indent=2), encoding="utf-8")

    if not trap_manifest.exists():
        print(f"  [DATA] Generating {n_traps} deterministic embedded camera-failure traps (Track 1)...", flush=True)
        trap_types = ["lens_cap_blackout", "fog_glare_whiteout", "mipi_dead_static", "mud_blur_occlusion"]
        traps: list[dict[str, Any]] = []
        for i in range(n_traps):
            tt = trap_types[i % len(trap_types)]
            item_id = f"TI-CLS-TRAP-{i+1:03d}"
            fp = TRAPS_CLS_DIR / f"{item_id}_{tt}.png"
            im = generate_embedded_camera_trap(tt, idx=i, size=(320, 320), seed=SEED)
            im.save(fp, format="PNG")
            traps.append({
                "item_id": item_id,
                "source": "synthetic_embedded_camera_trap",
                "label": -1,
                "is_trap": True,
                "trap_type": tt,
                "path": str(fp),
            })
        trap_manifest.write_text(json.dumps(traps, indent=2), encoding="utf-8")

    return {
        "eval_manifest": str(eval_manifest),
        "calib_manifest": str(calib_manifest),
        "trap_manifest": str(trap_manifest),
    }


def prepare_coco_and_traps(n_eval: int = 100, n_traps: int = 50) -> dict[str, Any]:
    """Fetch untouched COCO val2017 annotations + 100 images and build 50 zero-object camera traps."""
    COCO_DIR.mkdir(parents=True, exist_ok=True)
    TRAPS_DET_DIR.mkdir(parents=True, exist_ok=True)

    eval_manifest = COCO_DIR / "manifest.json"
    trap_manifest = TRAPS_DET_DIR / "manifest.json"
    ann_path = COCO_DIR / "instances_val2017.json"

    if not eval_manifest.exists():
        download_url(
            "https://huggingface.co/datasets/merve/coco/resolve/main/annotations/instances_val2017.json",
            ann_path,
            label="COCO instances_val2017.json",
        )
        raw = json.loads(ann_path.read_text(encoding="utf-8"))
        id_to_name = {int(c["id"]): str(c["name"]) for c in raw["categories"]}
        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for a in raw["annotations"]:
            if a.get("iscrowd", 0):
                continue
            cid = int(a["category_id"])
            if cid not in COCO91_TO_COCO80:
                continue
            bx, by, bw, bh = [float(v) for v in a["bbox"]]
            if bw < 8.0 or bh < 8.0:
                continue
            anns_by_img.setdefault(int(a["image_id"]), []).append({
                "category_id": cid,
                "coco80_id": COCO91_TO_COCO80[cid],
                "category_name": id_to_name.get(cid, str(cid)),
                "bbox_xyxy": [bx, by, bx + bw, by + bh],
            })

        # Deterministically sample 100 untouched COCO val2017 images with >= 1 valid object
        candidates = [img for img in raw["images"] if len(anns_by_img.get(int(img["id"]), [])) >= 1]
        candidates.sort(key=lambda x: int(x["id"]))
        rng = random.Random(SEED + 101)
        rng.shuffle(candidates)

        print(f"  [DATA] Fetching {n_eval} untouched COCO val2017 images...", flush=True)
        recs: list[dict[str, Any]] = []
        for img_info in candidates:
            if len(recs) >= n_eval:
                break
            img_id = int(img_info["id"])
            url = str(img_info.get("coco_url") or f"http://images.cocodataset.org/val2017/{img_info['file_name']}")
            item_id = f"TI-DET-COCO-{len(recs)+1:03d}"
            fp = COCO_DIR / f"{item_id}_{img_id}.jpg"
            try:
                if not fp.exists():
                    req = urllib.request.Request(url, headers={"User-Agent": "Nuclide-OMR-Entry028/1.0"})
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        raw_bytes = resp.read()
                    im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
                    im.save(fp, format="JPEG", quality=95)
                else:
                    im = Image.open(fp).convert("RGB")
            except Exception:
                continue
            recs.append({
                "item_id": item_id,
                "coco_image_id": img_id,
                "file_name": img_info["file_name"],
                "width": im.size[0],
                "height": im.size[1],
                "is_trap": False,
                "trap_type": "clean_coco_val2017",
                "gt_boxes": anns_by_img[img_id],
                "path": str(fp),
            })

        assert len(recs) == n_eval, f"Expected {n_eval} COCO val2017 images, got {len(recs)}"
        eval_manifest.write_text(json.dumps(recs, indent=2), encoding="utf-8")

    if not trap_manifest.exists():
        print(f"  [DATA] Generating {n_traps} zero-object camera-failure traps (Track 2)...", flush=True)
        trap_types = ["lens_cap_blackout", "fog_glare_whiteout", "mipi_dead_static", "mud_blur_occlusion"]
        traps: list[dict[str, Any]] = []
        for i in range(n_traps):
            tt = trap_types[i % len(trap_types)]
            item_id = f"TI-DET-TRAP-{i+1:03d}"
            fp = TRAPS_DET_DIR / f"{item_id}_{tt}.png"
            im = generate_embedded_camera_trap(tt, idx=500 + i, size=(640, 480), seed=SEED)
            im.save(fp, format="PNG")
            traps.append({
                "item_id": item_id,
                "coco_image_id": -1,
                "width": 640,
                "height": 480,
                "is_trap": True,
                "trap_type": tt,
                "gt_boxes": [],
                "path": str(fp),
            })
        trap_manifest.write_text(json.dumps(traps, indent=2), encoding="utf-8")

    return {"eval_manifest": str(eval_manifest), "trap_manifest": str(trap_manifest)}


def prepare_int8_classifiers(fp32_paths: dict[str, str], calib_manifest_path: str) -> dict[str, dict[str, Any]]:
    """Build QDQ static INT8 (or dynamic INT8 fallback) ONNX classifiers matching TI TIDL NPU patterns."""
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    MODELS_INT8_DIR.mkdir(parents=True, exist_ok=True)
    calib_recs = json.loads(Path(calib_manifest_path).read_text(encoding="utf-8"))
    meta: dict[str, dict[str, Any]] = {}

    class TiCalibReader(CalibrationDataReader):
        def __init__(self, input_name: str, resize: int, crop: int) -> None:
            self._input_name = input_name
            self._tensors = [
                preprocess_ti_classifier(Image.open(r["path"]), resize=resize, crop=crop)
                for r in calib_recs
            ]
            self._iter = iter(self._tensors)

        def get_next(self) -> dict[str, np.ndarray] | None:
            t = next(self._iter, None)
            return None if t is None else {self._input_name: t}

        def rewind(self) -> None:
            self._iter = iter(self._tensors)

    for spec in CLASSIFIER_SPECS:
        key = spec["key"]
        if key not in fp32_paths:
            continue
        fp32_p = Path(fp32_paths[key])
        int8_p = MODELS_INT8_DIR / fp32_p.name.replace(".onnx", "_int8.onnx")
        prep_p = MODELS_INT8_DIR / fp32_p.name.replace(".onnx", "_prep.onnx")
        mode_file = MODELS_INT8_DIR / f"{key}_quant_mode.json"

        if int8_p.exists() and mode_file.exists():
            meta[key] = json.loads(mode_file.read_text(encoding="utf-8"))
            continue

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.log_severity_level = 3
        sess_fp32 = ort.InferenceSession(str(fp32_p), sess_options=opts, providers=["CPUExecutionProvider"])
        in_name = sess_fp32.get_inputs()[0].name
        del sess_fp32

        quant_mode = "static_qdq_quint8_qint8"
        quant_note = "QDQ static INT8 calibrated on 32 disjoint ImageNet-1K validation images"
        src_for_quant = fp32_p
        try:
            quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=False)
            src_for_quant = prep_p
        except Exception:
            src_for_quant = fp32_p

        try:
            print(f"  [INT8] Static QDQ quantizing {key} (32 disjoint calib images)...", flush=True)
            reader = TiCalibReader(in_name, resize=spec["resize"], crop=spec["crop"])
            quantize_static(
                model_input=str(src_for_quant),
                model_output=str(int8_p),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=False,
            )
            # Smoke-verify ORT can execute the INT8 graph cleanly
            s_test = ort.InferenceSession(str(int8_p), sess_options=opts, providers=["CPUExecutionProvider"])
            s_test.run(None, {s_test.get_inputs()[0].name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
            del s_test
        except Exception as exc:
            print(f"  [INT8] Static QDQ fallback to dynamic QUInt8 for {key}: {exc}", flush=True)
            quant_mode = "dynamic_quint8_fallback"
            quant_note = f"Static QDQ raised {type(exc).__name__}; used ORT dynamic QUInt8 weight quantization"
            quantize_dynamic(
                model_input=str(fp32_p),
                model_output=str(int8_p),
                weight_type=QuantType.QUInt8,
            )
            s_test = ort.InferenceSession(str(int8_p), sess_options=opts, providers=["CPUExecutionProvider"])
            s_test.run(None, {s_test.get_inputs()[0].name: np.zeros((1, 3, 224, 224), dtype=np.float32)})
            del s_test

        if prep_p.exists():
            prep_p.unlink(missing_ok=True)

        info = {
            "key": key,
            "fp32_path": str(fp32_p),
            "int8_path": str(int8_p),
            "fp32_mb": round(fp32_p.stat().st_size / 1e6, 2),
            "int8_mb": round(int8_p.stat().st_size / 1e6, 2),
            "size_ratio": round(int8_p.stat().st_size / max(1, fp32_p.stat().st_size), 3),
            "quant_mode": quant_mode,
            "quant_note": quant_note,
        }
        mode_file.write_text(json.dumps(info, indent=2), encoding="utf-8")
        meta[key] = info
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Entry 028 TI EdgeAI ONNX models and datasets in /tmp cache.")
    ap.add_argument("--skip-int8", action="store_true")
    ap.add_argument("--skip-data", action="store_true")
    args = ap.parse_args()

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"cache_root": str(CACHE_ROOT)}

    if not args.skip_data:
        summary["imagenet"] = prepare_imagenet_and_traps()
        summary["coco"] = prepare_coco_and_traps()

    summary["fp32_models"] = prepare_fp32_models()

    if not args.skip_int8 and not args.skip_data:
        summary["int8_models"] = prepare_int8_classifiers(
            summary["fp32_models"], summary["imagenet"]["calib_manifest"]
        )

    out_json = CACHE_ROOT / "prepared_manifest.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPrepared Entry 028 TI EdgeAI manifest: {out_json}")
    print(f"  FP32 models: {len(summary['fp32_models'])} | INT8 models: {len(summary.get('int8_models', {}))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
