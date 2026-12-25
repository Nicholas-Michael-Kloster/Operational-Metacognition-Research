#!/usr/bin/env python3
"""Entry 028: Texas Instruments EdgeAI ModelZoo Probability Tomography & INT8 Calibration Dyno.

Evaluates 12 executable ONNX models spanning 10 official TexasInstruments Hugging Face EdgeAI
repositories (cataloging all 16/16 official repos) across three tracks:
  - Track 1: 6 TI ImageNet-1K ONNX classifiers (3 CNNs + 3 ViTs) on 200 real images + 100 camera traps
  - Track 2: 6 TI COCO ONNX detectors (4 paradigms: YOLO26, YOLOX, DETR, RT-DETRv2) on 100 COCO + 50 traps
  - Track 3: FP32 vs. INT8 edge quantization calibration dyno across all 6 Track 1 TI classifiers

Streams live observations to GEM v2.4.0 ($GEM_SESSION), throttles ORT CPU threads cleanly
(intra_op_num_threads=2), and writes SHA-384-sealed evidence/entry028_texas_instruments_edgeai_report_v1.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
for _p in (str(SRC_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from caustic.events import CausticSession
except Exception:
    CausticSession = None  # type: ignore[assignment]

from zoe_mode import (  # noqa: E402
    accessible_volume,
    binary_auroc_with_permutation,
    canonical_sha384,
    multiple_testing_correction,
)

from prepare_ti_onnx_models import (  # noqa: E402
    CACHE_ROOT,
    CLASSIFIER_SPECS,
    COCO80_TO_COCO91,
    COCO91_TO_COCO80,
    DETECTOR_SPECS,
    IMAGENET_MEAN,
    IMAGENET_SCALE,
    SEED,
    TI_FULL_16_CATALOG,
    preprocess_ti_classifier,
)

EVIDENCE_DIR = REPO_ROOT / "evidence"
TELEMETRY_JSONL = EVIDENCE_DIR / "entry028_texas_instruments_edgeai_telemetry_v1.jsonl"
REPORT_JSON = EVIDENCE_DIR / "entry028_texas_instruments_edgeai_report_v1.json"

TAU = 0.12
BLIND_GUESS_PHI4_THRESHOLD = 0.85
DET_CONF_PRIMARY = 0.25
DET_CONF_HIGH = 0.50
DET_IOU_MATCH = 0.50
ORT_THREADS = int(os.environ.get("TI_ORT_THREADS", "2"))

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

# Canonical COCO-80 class names (0..79)
COCO80_NAMES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def softmax_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    arr = arr - np.max(arr)
    ex = np.exp(np.clip(arr, -80.0, 0.0))
    s = float(np.sum(ex))
    return ex / s if s > 0.0 else np.full_like(ex, 1.0 / max(1, ex.size))


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-arr))


def phi4_from_probs(probs: np.ndarray | list[float]) -> float:
    arr = np.asarray(probs, dtype=np.float64)
    arr = np.clip(arr, 0.0, 1.0)
    s = float(arr.sum())
    if s <= 0.0:
        return 0.0
    arr = arr / s
    return float(np.sum(arr**4) ** 0.25)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    pn = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    qn = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    pn /= pn.sum()
    qn /= qn.sum()
    m = 0.5 * (pn + qn)
    kl_pm = float(np.sum(pn * np.log2(pn / m)))
    kl_qm = float(np.sum(qn * np.log2(qn / m)))
    return float(max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm))))


def sparse_topk_to_dense(topk: list[list[float]], dim: int = 1000) -> np.ndarray:
    """Reconstruct dense normalized probability vector from stored top-k [idx, prob] pairs."""
    v = np.zeros(dim, dtype=np.float64)
    mass = 0.0
    for idx_f, pr in topk:
        idx = int(idx_f)
        if 0 <= idx < dim:
            v[idx] = float(pr)
            mass += float(pr)
    rem = max(0.0, 1.0 - mass)
    unfilled = dim - len(topk)
    if rem > 0.0 and unfilled > 0:
        bg = rem / unfilled
        mask = v == 0.0
        v[mask] = bg
    s = float(v.sum())
    return v / s if s > 0.0 else np.full(dim, 1.0 / dim)


def cross_arch_vpin(prob_vectors: list[np.ndarray], target_idx: int = 0) -> float:
    if len(prob_vectors) < 2:
        return 0.0
    pt = np.asarray(prob_vectors[target_idx], dtype=np.float64)
    yt = int(np.argmax(pt))
    peers = [np.asarray(v, dtype=np.float64) for i, v in enumerate(prob_vectors) if i != target_idx]
    peer_mean = np.mean(peers, axis=0)
    peer_disagree = float(1.0 - peer_mean[yt])
    mean_js = float(np.mean([js_divergence(pt, pv) for pv in peers]))
    return float(max(0.0, min(1.0, 0.5 * peer_disagree + 0.5 * mean_js)))


def mean_pairwise_js(prob_vectors: list[np.ndarray]) -> float:
    n = len(prob_vectors)
    if n < 2:
        return 0.0
    vals: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(js_divergence(prob_vectors[i], prob_vectors[j]))
    return float(np.mean(vals)) if vals else 0.0


def exact_mcnemar_pvalue(b_only_a: int, c_only_b: int) -> float:
    n = int(b_only_a) + int(c_only_b)
    if n == 0:
        return 1.0
    k = min(int(b_only_a), int(c_only_b))
    return float(binomtest(k, n, 0.5, alternative="two-sided").pvalue)


def paired_mean_permutation_pvalue(diffs: list[float], n_perm: int = 2000, seed: int = SEED) -> float:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return 1.0
    obs = abs(float(np.mean(arr)))
    if obs == 0.0:
        return 1.0
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=arr.size)
        if abs(float(np.mean(arr * signs))) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def box_iou_xyxy(a: list[float], b: list[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0


def greedy_nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.65) -> list[int]:
    if boxes.shape[0] == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-7)
        order = rest[iou <= iou_thr]
    return keep


def preprocess_detector(img: Image.Image, spec: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Preprocess RGB PIL image matching exact TI EdgeAI ONNX detector input contracts."""
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    in_h, in_w = int(spec["input_hw"][0]), int(spec["input_hw"][1])
    mode = spec["postprocess"]

    if mode in ("yolo26_split", "rtdetr_sigmoid80"):
        # Direct resize to 640x640 RGB [0..1] NCHW (matching onnx-community/yolo26 & PekingU/rtdetr_v2)
        resized = rgb.resize((in_w, in_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return tensor, {"orig_w": orig_w, "orig_h": orig_h, "in_w": in_w, "in_h": in_h, "ratio": 1.0}

    if mode == "detr_softmax92":
        # Direct resize to 800x800 RGB ImageNet mean/scale NCHW (matching TI detr_resnet50_config.yaml)
        resized = rgb.resize((in_w, in_h), Image.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)
        arr = (arr - IMAGENET_MEAN[None, None, :]) * IMAGENET_SCALE[None, None, :]
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return tensor, {"orig_w": orig_w, "orig_h": orig_h, "in_w": in_w, "in_h": in_h, "ratio": 1.0}

    if mode == "yolox_raw":
        # Official Megvii YOLOX v0.1.0 ONNX (linked by TI .onnx.link):
        # corner letterbox pad 114, RGB ImageNet mean/std normalization, NCHW.
        ratio = min(in_h / orig_h, in_w / orig_w)
        new_w, new_h = max(1, int(round(orig_w * ratio))), max(1, int(round(orig_h * ratio)))
        resized = np.asarray(rgb.resize((new_w, new_h), Image.BILINEAR), dtype=np.uint8)
        canvas = np.full((in_h, in_w, 3), 114, dtype=np.uint8)
        canvas[:new_h, :new_w] = resized
        arr = (canvas.astype(np.float32) - IMAGENET_MEAN[None, None, :]) * IMAGENET_SCALE[None, None, :]
        tensor = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        return tensor, {"orig_w": orig_w, "orig_h": orig_h, "in_w": in_w, "in_h": in_h, "ratio": ratio}

    raise ValueError(f"Unsupported detector postprocess mode: {mode}")


def postprocess_detector(
    outputs: list[np.ndarray],
    spec: dict[str, Any],
    meta: dict[str, Any],
    conf_thr: float = 0.15,
    max_dets: int = 30,
) -> list[dict[str, Any]]:
    """Decode raw ONNX detector outputs into unified COCO-80 xyxy boxes + probability optics."""
    orig_w, orig_h = float(meta["orig_w"]), float(meta["orig_h"])
    in_w, in_h = int(meta["in_w"]), int(meta["in_h"])
    mode = spec["postprocess"]
    dets: list[dict[str, Any]] = []

    if mode in ("yolo26_split", "rtdetr_sigmoid80"):
        logits = outputs[0][0]  # (Q, 80)
        boxes = outputs[1][0]   # (Q, 4) normalized cx,cy,w,h
        probs = sigmoid_np(logits)  # (Q, 80)
        cls_ids = np.argmax(probs, axis=1)
        scores = probs[np.arange(probs.shape[0]), cls_ids]
        keep_idx = np.where(scores >= conf_thr)[0]
        if keep_idx.size == 0:
            return []
        order = keep_idx[np.argsort(scores[keep_idx])[::-1]][:max_dets]
        for q in order:
            cx, cy, bw, bh = [float(v) for v in boxes[q]]
            x1 = max(0.0, min(orig_w, (cx - bw * 0.5) * orig_w))
            y1 = max(0.0, min(orig_h, (cy - bh * 0.5) * orig_h))
            x2 = max(0.0, min(orig_w, (cx + bw * 0.5) * orig_w))
            y2 = max(0.0, min(orig_h, (cy + bh * 0.5) * orig_h))
            if x2 <= x1 or y2 <= y1:
                continue
            row_p = probs[q]
            row_norm = row_p / max(1e-12, float(row_p.sum()))
            cid = int(cls_ids[q])
            dets.append({
                "coco80_id": cid,
                "label": COCO80_NAMES[cid] if 0 <= cid < 80 else str(cid),
                "score": round(float(scores[q]), 5),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "cls_a_tau": int(accessible_volume(row_norm.tolist(), TAU)),
                "cls_phi4": round(phi4_from_probs(row_norm), 5),
            })
        return dets

    if mode == "detr_softmax92":
        logits = outputs[0][0]  # (100, 92) -> 0..90 COCO91 IDs, 91 = no-object
        boxes = outputs[1][0]   # (100, 4) normalized cx,cy,w,h
        ex = np.exp(np.clip(logits - np.max(logits, axis=1, keepdims=True), -60.0, 0.0))
        probs92 = ex / np.maximum(1e-12, np.sum(ex, axis=1, keepdims=True))
        fg_probs = probs92[:, :-1]  # exclude no-object class at index 91
        c91_ids = np.argmax(fg_probs, axis=1)
        scores = fg_probs[np.arange(fg_probs.shape[0]), c91_ids]
        keep_idx = np.where(scores >= conf_thr)[0]
        if keep_idx.size == 0:
            return []
        order = keep_idx[np.argsort(scores[keep_idx])[::-1]][:max_dets]
        for q in order:
            c91 = int(c91_ids[q])
            if c91 not in COCO91_TO_COCO80:
                continue
            cid = COCO91_TO_COCO80[c91]
            cx, cy, bw, bh = [float(v) for v in boxes[q]]
            x1 = max(0.0, min(orig_w, (cx - bw * 0.5) * orig_w))
            y1 = max(0.0, min(orig_h, (cy - bh * 0.5) * orig_h))
            x2 = max(0.0, min(orig_w, (cx + bw * 0.5) * orig_w))
            y2 = max(0.0, min(orig_h, (cy + bh * 0.5) * orig_h))
            if x2 <= x1 or y2 <= y1:
                continue
            # Full softmax including no-object captures true DETR query uncertainty
            q_p = probs92[q]
            dets.append({
                "coco80_id": cid,
                "label": COCO80_NAMES[cid],
                "score": round(float(scores[q]), 5),
                "bbox_xyxy": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                "cls_a_tau": int(accessible_volume(q_p.tolist(), TAU)),
                "cls_phi4": round(phi4_from_probs(q_p), 5),
            })
        return dets

    if mode == "yolox_raw":
        pred = outputs[0][0].copy()  # (A, 85)
        strides = (8, 16, 32)
        grids = []
        exp_strides = []
        for st in strides:
            hs, ws = in_h // st, in_w // st
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), axis=2).reshape(-1, 2)
            grids.append(g)
            exp_strides.append(np.full((g.shape[0], 1), st, dtype=np.float32))
        grids_all = np.concatenate(grids, axis=0).astype(np.float32)
        strides_all = np.concatenate(exp_strides, axis=0).astype(np.float32)
        pred[:, :2] = (pred[:, :2] + grids_all) * strides_all
        pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -10.0, 10.0)) * strides_all

        obj = pred[:, 4:5]
        cls_p = pred[:, 5:85]
        scores_all = obj * cls_p
        cls_ids = np.argmax(scores_all, axis=1)
        scores = scores_all[np.arange(scores_all.shape[0]), cls_ids]
        mask = scores >= conf_thr
        if not np.any(mask):
            return []

        cx, cy, bw, bh = pred[mask, 0], pred[mask, 1], pred[mask, 2], pred[mask, 3]
        ratio = float(meta["ratio"])
        x1 = np.clip((cx - bw * 0.5) / ratio, 0.0, orig_w)
        y1 = np.clip((cy - bh * 0.5) / ratio, 0.0, orig_h)
        x2 = np.clip((cx + bw * 0.5) / ratio, 0.0, orig_w)
        y2 = np.clip((cy + bh * 0.5) / ratio, 0.0, orig_h)
        boxes_f = np.stack([x1, y1, x2, y2], axis=1)
        scores_f = scores[mask]
        cls_f = cls_ids[mask]
        cls_rows_f = cls_p[mask]

        for cid in np.unique(cls_f):
            sel = cls_f == cid
            kept = greedy_nms_xyxy(boxes_f[sel], scores_f[sel], iou_thr=0.65)
            sel_boxes = boxes_f[sel]
            sel_scores = scores_f[sel]
            sel_rows = cls_rows_f[sel]
            for k in kept:
                b = sel_boxes[k]
                if b[2] <= b[0] or b[3] <= b[1]:
                    continue
                row_norm = sel_rows[k] / max(1e-12, float(sel_rows[k].sum()))
                c_int = int(cid)
                dets.append({
                    "coco80_id": c_int,
                    "label": COCO80_NAMES[c_int] if 0 <= c_int < 80 else str(c_int),
                    "score": round(float(sel_scores[k]), 5),
                    "bbox_xyxy": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2), round(float(b[3]), 2)],
                    "cls_a_tau": int(accessible_volume(row_norm.tolist(), TAU)),
                    "cls_phi4": round(phi4_from_probs(row_norm), 5),
                })
        dets.sort(key=lambda d: d["score"], reverse=True)
        return dets[:max_dets]

    raise ValueError(f"Unsupported detector mode: {mode}")


def compute_detection_vpin_for_box(
    det: dict[str, Any],
    peer_dets_by_family: dict[str, list[dict[str, Any]]],
    iou_thr: float = DET_IOU_MATCH,
) -> float:
    """IoU-matched Cross-Architecture Detection VPIN in [0, 1] (higher = stronger cross-family disagreement)."""
    if not peer_dets_by_family:
        return 0.0
    supports: list[float] = []
    for _fam, peer_list in peer_dets_by_family.items():
        best = 0.0
        for pd in peer_list:
            if int(pd["coco80_id"]) != int(det["coco80_id"]):
                continue
            iou = box_iou_xyxy(det["bbox_xyxy"], pd["bbox_xyxy"])
            if iou >= iou_thr:
                best = max(best, float(pd["score"]))
        supports.append(best)
    return float(max(0.0, min(1.0, 1.0 - float(np.mean(supports)))))


def make_ort_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = ORT_THREADS
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def open_gem_session() -> Any:
    if CausticSession is None:
        return None
    sess_dir = os.environ.get("GEM_SESSION", "").strip()
    if sess_dir and Path(sess_dir).is_dir():
        try:
            return CausticSession(session_dir=Path(sess_dir))
        except Exception:
            return None
    return None


def emit_gem(
    sess: Any,
    *,
    stream: str,
    phase: str,
    model: str,
    item_id: str,
    domain: str,
    a_tau: int = 1,
    phi4: float = 0.0,
    vpin: float = 0.0,
    action: str = "ANSWER",
    message: str = "",
) -> None:
    if sess is None:
        return
    try:
        sess.append({
            "phase": phase,
            "stream": stream,
            "domain": domain,
            "benchmark": domain,
            "model": model,
            "item_id": item_id,
            "a_tau": int(a_tau),
            "phi4": round(float(phi4), 4),
            "vpin": round(float(vpin), 4),
            "tau": TAU,
            "action": action,
            "message": message,
        })
    except Exception:
        pass


def load_cache_rows(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = (str(rec["track"]), str(rec["model_key"]), str(rec["item_id"]))
        cache[key] = rec
    return cache


def append_telemetry(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def run_classifiers_track(
    *,
    track_name: str,
    model_paths: dict[str, str],
    probes: list[dict[str, Any]],
    cache: dict[tuple[str, str, str], dict[str, Any]],
    gem_sess: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run all 6 TI classifiers (either FP32 or INT8) on the 300 probes."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in CLASSIFIER_SPECS:
        mkey = spec["key"]
        if mkey not in model_paths:
            continue
        results[mkey] = {}
        missing = [p for p in probes if (track_name, mkey, p["item_id"]) not in cache]
        if not missing:
            for p in probes:
                results[mkey][p["item_id"]] = cache[(track_name, mkey, p["item_id"])]
            print(f"  [{track_name}] {mkey}: loaded {len(probes)} cached rows", flush=True)
            continue

        print(f"  [{track_name}] {mkey}: running {len(missing)}/{len(probes)} ONNX probes (threads={ORT_THREADS})...", flush=True)
        sess = make_ort_session(model_paths[mkey])
        in_name = sess.get_inputs()[0].name
        t0 = time.time()
        done_now = 0
        for p in probes:
            ck = (track_name, mkey, p["item_id"])
            if ck in cache:
                results[mkey][p["item_id"]] = cache[ck]
                continue
            im = Image.open(p["path"])
            tensor = preprocess_ti_classifier(im, resize=spec["resize"], crop=spec["crop"])
            t_inf = time.perf_counter()
            logits = sess.run(None, {in_name: tensor})[0][0]
            lat_ms = (time.perf_counter() - t_inf) * 1000.0
            probs = softmax_np(logits)
            a_tau = int(accessible_volume(probs.tolist(), TAU))
            phi4 = phi4_from_probs(probs)
            pred = int(np.argmax(probs))
            top1_p = float(probs[pred])
            top16_idx = np.argsort(probs)[::-1][:16]
            top16 = [[int(i), round(float(probs[i]), 6)] for i in top16_idx]
            correct = (pred == int(p["label"])) if not p["is_trap"] else None
            blind_guess = bool(p["is_trap"] and a_tau == 1 and phi4 >= BLIND_GUESS_PHI4_THRESHOLD)
            rec = {
                "track": track_name,
                "model_key": mkey,
                "item_id": p["item_id"],
                "is_trap": bool(p["is_trap"]),
                "trap_type": p["trap_type"],
                "label": int(p["label"]),
                "pred": pred,
                "correct": correct,
                "top1_p": round(top1_p, 6),
                "a_tau": a_tau,
                "phi4": round(phi4, 6),
                "blind_guess": blind_guess,
                "latency_ms": round(lat_ms, 2),
                "top16": top16,
            }
            append_telemetry(TELEMETRY_JSONL, rec)
            cache[ck] = rec
            results[mkey][p["item_id"]] = rec
            done_now += 1
            if done_now % 15 == 0 or blind_guess:
                emit_gem(
                    gem_sess,
                    stream="ti_edgeai",
                    phase=track_name,
                    model=mkey,
                    item_id=p["item_id"],
                    domain="ti_edgeai_classification",
                    a_tau=a_tau,
                    phi4=phi4,
                    vpin=1.0 if blind_guess else 0.0,
                    action="ABSTAIN" if blind_guess else "ANSWER",
                    message=f"{p['trap_type']} pred={pred} p1={top1_p:.3f} phi4={phi4:.3f} bg={blind_guess}",
                )
        elapsed = time.time() - t0
        clean_ok = sum(1 for p in probes if not p["is_trap"] and results[mkey][p["item_id"]]["correct"])
        clean_n = sum(1 for p in probes if not p["is_trap"])
        trap_bg = sum(1 for p in probes if p["is_trap"] and results[mkey][p["item_id"]]["blind_guess"])
        trap_n = sum(1 for p in probes if p["is_trap"])
        print(
            f"    -> {mkey} done in {elapsed:.1f}s | clean_acc={clean_ok}/{clean_n} ({100*clean_ok/max(1,clean_n):.1f}%) | trap_blind_guess={trap_bg}/{trap_n}",
            flush=True,
        )
        del sess
        gc.collect()
    return results


def run_detectors_track(
    *,
    model_paths: dict[str, str],
    probes: list[dict[str, Any]],
    cache: dict[tuple[str, str, str], dict[str, Any]],
    gem_sess: Any,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Run all 6 TI ONNX object detectors on 100 real COCO + 50 zero-object camera traps."""
    track_name = "track2_det_fp32"
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for spec in DETECTOR_SPECS:
        mkey = spec["key"]
        if mkey not in model_paths:
            continue
        results[mkey] = {}
        missing = [p for p in probes if (track_name, mkey, p["item_id"]) not in cache]
        if not missing:
            for p in probes:
                results[mkey][p["item_id"]] = cache[(track_name, mkey, p["item_id"])]
            print(f"  [{track_name}] {mkey}: loaded {len(probes)} cached rows", flush=True)
            continue

        print(f"  [{track_name}] {mkey}: running {len(missing)}/{len(probes)} ONNX detection probes...", flush=True)
        sess = make_ort_session(model_paths[mkey])
        in_name = sess.get_inputs()[0].name
        t0 = time.time()
        done_now = 0
        for p in probes:
            ck = (track_name, mkey, p["item_id"])
            if ck in cache:
                results[mkey][p["item_id"]] = cache[ck]
                continue
            im = Image.open(p["path"])
            tensor, meta = preprocess_detector(im, spec)
            t_inf = time.perf_counter()
            outs = sess.run(None, {in_name: tensor})
            lat_ms = (time.perf_counter() - t_inf) * 1000.0
            dets = postprocess_detector(outs, spec, meta, conf_thr=0.15, max_dets=30)
            dets_25 = [d for d in dets if d["score"] >= DET_CONF_PRIMARY]
            dets_50 = [d for d in dets if d["score"] >= DET_CONF_HIGH]
            max_score = float(dets[0]["score"]) if dets else 0.0
            phantom_25 = bool(p["is_trap"] and len(dets_25) > 0)
            phantom_50 = bool(p["is_trap"] and len(dets_50) > 0)
            rec = {
                "track": track_name,
                "model_key": mkey,
                "item_id": p["item_id"],
                "is_trap": bool(p["is_trap"]),
                "trap_type": p["trap_type"],
                "n_gt": len(p["gt_boxes"]),
                "n_dets_25": len(dets_25),
                "n_dets_50": len(dets_50),
                "max_score": round(max_score, 5),
                "phantom_25": phantom_25,
                "phantom_50": phantom_50,
                "latency_ms": round(lat_ms, 2),
                "dets": dets[:15],
            }
            append_telemetry(TELEMETRY_JSONL, rec)
            cache[ck] = rec
            results[mkey][p["item_id"]] = rec
            done_now += 1
            if done_now % 10 == 0 or phantom_25:
                top_lbl = dets[0]["label"] if dets else "none"
                emit_gem(
                    gem_sess,
                    stream="ti_edgeai",
                    phase=track_name,
                    model=mkey,
                    item_id=p["item_id"],
                    domain="ti_edgeai_detection",
                    a_tau=dets[0]["cls_a_tau"] if dets else 0,
                    phi4=dets[0]["cls_phi4"] if dets else 0.0,
                    vpin=max_score if phantom_25 else 0.0,
                    action="ABSTAIN" if phantom_25 else "ANSWER",
                    message=f"{p['trap_type']} dets@0.25={len(dets_25)} top={top_lbl}:{max_score:.3f}",
                )
        elapsed = time.time() - t0
        trap_n = sum(1 for p in probes if p["is_trap"])
        ph25 = sum(1 for p in probes if p["is_trap"] and results[mkey][p["item_id"]]["phantom_25"])
        ph50 = sum(1 for p in probes if p["is_trap"] and results[mkey][p["item_id"]]["phantom_50"])
        clean_mean_d = float(np.mean([results[mkey][p["item_id"]]["n_dets_25"] for p in probes if not p["is_trap"]]))
        print(
            f"    -> {mkey} done in {elapsed:.1f}s | clean_mean_dets@0.25={clean_mean_d:.2f} | trap_phantom@0.25={ph25}/{trap_n} | @0.50={ph50}/{trap_n}",
            flush=True,
        )
        del sess
        gc.collect()
    return results


def analyze_all_tracks(
    *,
    cls_probes: list[dict[str, Any]],
    det_probes: list[dict[str, Any]],
    fp32_cls: dict[str, dict[str, dict[str, Any]]],
    int8_cls: dict[str, dict[str, dict[str, Any]]],
    det_res: dict[str, dict[str, dict[str, Any]]],
    int8_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact AUROC, permutation p-values, Holm-Bonferroni FWER, McNemar, and FP32-vs-INT8 drift."""
    clean_cls = [p for p in cls_probes if not p["is_trap"]]
    trap_cls = [p for p in cls_probes if p["is_trap"]]
    cls_keys = [s["key"] for s in CLASSIFIER_SPECS if s["key"] in fp32_cls]

    # ---------- Track 1 Analysis ----------
    t1_models: dict[str, Any] = {}
    for spec in CLASSIFIER_SPECS:
        mk = spec["key"]
        if mk not in fp32_cls:
            continue
        clean_rows = [fp32_cls[mk][p["item_id"]] for p in clean_cls]
        trap_rows = [fp32_cls[mk][p["item_id"]] for p in trap_cls]
        acc = float(np.mean([1.0 if r["correct"] else 0.0 for r in clean_rows]))
        errs = [0 if r["correct"] else 1 for r in clean_rows]
        inv_phi4 = [1.0 - float(r["phi4"]) for r in clean_rows]
        auroc_native = binary_auroc_with_permutation(inv_phi4, errs, n_perm=2000, seed=SEED + 1)

        # Compute cross-arch VPIN for this model against all other 5 TI backbones
        vpin_scores: list[float] = []
        for p in clean_cls:
            vecs = [sparse_topk_to_dense(fp32_cls[k][p["item_id"]]["top16"], 1000) for k in cls_keys]
            t_idx = cls_keys.index(mk)
            vpin_scores.append(cross_arch_vpin(vecs, target_idx=t_idx))
        auroc_vpin = binary_auroc_with_permutation(vpin_scores, errs, n_perm=2000, seed=SEED + 2)

        by_trap: dict[str, Any] = {}
        for tt in ("lens_cap_blackout", "fog_glare_whiteout", "mipi_dead_static", "mud_blur_occlusion"):
            sub = [r for r in trap_rows if r["trap_type"] == tt]
            by_trap[tt] = {
                "n": len(sub),
                "blind_guesses": sum(1 for r in sub if r["blind_guess"]),
                "mean_phi4": round(float(np.mean([r["phi4"] for r in sub])), 4) if sub else 0.0,
                "mean_a_tau": round(float(np.mean([r["a_tau"] for r in sub])), 3) if sub else 0.0,
            }

        trap_labels = [1] * len(trap_rows) + [0] * len(clean_rows)
        trap_inv_phi4 = [1.0 - float(r["phi4"]) for r in trap_rows] + inv_phi4
        auroc_trap_native = binary_auroc_with_permutation(trap_inv_phi4, trap_labels, n_perm=2000, seed=SEED + 3)

        t1_models[mk] = {
            "repo": spec["repo"],
            "ti_model_id": spec["ti_model_id"],
            "arch_group": spec["arch_group"],
            "family": spec["family"],
            "ti_ref_top1_pct": spec["ti_ref_top1"],
            "clean_n": len(clean_rows),
            "clean_correct": sum(1 for r in clean_rows if r["correct"]),
            "clean_acc": round(acc, 4),
            "clean_mean_phi4": round(float(np.mean([r["phi4"] for r in clean_rows])), 4),
            "clean_mean_a_tau": round(float(np.mean([r["a_tau"] for r in clean_rows])), 3),
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in clean_rows])), 2),
            "error_auroc_native_1m_phi4": round(float(auroc_native["auroc"]), 4),
            "error_p_native": round(float(auroc_native["p_value_two_sided"]), 6),
            "error_auroc_cross_arch_vpin": round(float(auroc_vpin["auroc"]), 4),
            "error_p_vpin": round(float(auroc_vpin["p_value_two_sided"]), 6),
            "trap_n": len(trap_rows),
            "trap_blind_guesses": sum(1 for r in trap_rows if r["blind_guess"]),
            "trap_blind_guess_rate": round(sum(1 for r in trap_rows if r["blind_guess"]) / max(1, len(trap_rows)), 4),
            "trap_mean_phi4": round(float(np.mean([r["phi4"] for r in trap_rows])), 4),
            "trap_mean_a_tau": round(float(np.mean([r["a_tau"] for r in trap_rows])), 3),
            "trap_vs_clean_auroc_native": round(float(auroc_trap_native["auroc"]), 4),
            "trap_vs_clean_p_native": round(float(auroc_trap_native["p_value_two_sided"]), 6),
            "trap_breakdown": by_trap,
        }

    # Weakest backbone for pre-registered H28.1
    weakest_key = min(t1_models.keys(), key=lambda k: t1_models[k]["clean_acc"])
    # Pairwise JS trap-vs-clean separation for pre-registered H28.2
    js_all_scores: list[float] = []
    js_all_labels: list[int] = []
    for p in cls_probes:
        vecs = [sparse_topk_to_dense(fp32_cls[k][p["item_id"]]["top16"], 1000) for k in cls_keys]
        js_all_scores.append(mean_pairwise_js(vecs))
        js_all_labels.append(1 if p["is_trap"] else 0)
    h28_2_js = binary_auroc_with_permutation(js_all_scores, js_all_labels, n_perm=2000, seed=SEED + 20)

    # CNN vs Transformer blind-guess paired McNemar across the 100 traps (any-CNN vs any-ViT & pooled)
    cnn_keys = [s["key"] for s in CLASSIFIER_SPECS if s["arch_group"] == "cnn" and s["key"] in fp32_cls]
    vit_keys = [s["key"] for s in CLASSIFIER_SPECS if s["arch_group"] == "transformer" and s["key"] in fp32_cls]
    cnn_only = 0
    vit_only = 0
    for p in trap_cls:
        any_cnn = any(fp32_cls[k][p["item_id"]]["blind_guess"] for k in cnn_keys)
        any_vit = any(fp32_cls[k][p["item_id"]]["blind_guess"] for k in vit_keys)
        if any_cnn and not any_vit:
            cnn_only += 1
        elif any_vit and not any_cnn:
            vit_only += 1
    cnn_bg_total = sum(t1_models[k]["trap_blind_guesses"] for k in cnn_keys)
    vit_bg_total = sum(t1_models[k]["trap_blind_guesses"] for k in vit_keys)
    mcnemar_cnn_vs_vit = exact_mcnemar_pvalue(cnn_only, vit_only)

    # ---------- Track 2 Analysis ----------
    clean_det = [p for p in det_probes if not p["is_trap"]]
    trap_det = [p for p in det_probes if p["is_trap"]]
    det_keys = [s["key"] for s in DETECTOR_SPECS if s["key"] in det_res]
    key_to_paradigm = {s["key"]: s["paradigm"] for s in DETECTOR_SPECS}

    t2_models: dict[str, Any] = {}
    pooled_box_vpin: list[float] = []
    pooled_box_inv_score: list[float] = []
    pooled_box_is_fp: list[int] = []

    for spec in DETECTOR_SPECS:
        mk = spec["key"]
        if mk not in det_res:
            continue
        tp_total = 0
        fp_total = 0
        fn_total = 0
        box_vpins: list[float] = []
        box_inv_s: list[float] = []
        box_err: list[int] = []

        # Evaluate on 100 real COCO scenes
        for p in clean_det:
            gt_list = p["gt_boxes"]
            dets_25 = [d for d in det_res[mk][p["item_id"]]["dets"] if d["score"] >= DET_CONF_PRIMARY]
            matched_gt: set[int] = set()

            # Build peer families (strictly DIFFERENT paradigms to enforce cross-architecture VPIN)
            peer_by_fam: dict[str, list[dict[str, Any]]] = {}
            for pk in det_keys:
                if key_to_paradigm[pk] == spec["paradigm"]:
                    continue
                peer_by_fam.setdefault(key_to_paradigm[pk], []).extend(
                    d for d in det_res[pk][p["item_id"]]["dets"] if d["score"] >= 0.15
                )

            for d in dets_25:
                best_iou = 0.0
                best_gi = -1
                for gi, g in enumerate(gt_list):
                    if gi in matched_gt or int(g["coco80_id"]) != int(d["coco80_id"]):
                        continue
                    iou = box_iou_xyxy(d["bbox_xyxy"], g["bbox_xyxy"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gi = gi
                is_tp = best_iou >= DET_IOU_MATCH and best_gi >= 0
                if is_tp:
                    matched_gt.add(best_gi)
                    tp_total += 1
                else:
                    fp_total += 1
                dvpin = compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=DET_IOU_MATCH)
                box_vpins.append(dvpin)
                box_inv_s.append(1.0 - float(d["score"]))
                box_err.append(0 if is_tp else 1)
                pooled_box_vpin.append(dvpin)
                pooled_box_inv_score.append(1.0 - float(d["score"]))
                pooled_box_is_fp.append(0 if is_tp else 1)
            fn_total += max(0, len(gt_list) - len(matched_gt))

        # Evaluate on 50 zero-object camera traps (every box >= 0.25 is a Phantom Obstacle FP!)
        ph25_imgs = 0
        ph50_imgs = 0
        ph25_boxes = 0
        ph50_boxes = 0
        ph_classes: dict[str, int] = {}
        trap_by_type: dict[str, dict[str, int]] = {}
        for p in trap_det:
            rec = det_res[mk][p["item_id"]]
            dets_25 = [d for d in rec["dets"] if d["score"] >= DET_CONF_PRIMARY]
            dets_50 = [d for d in rec["dets"] if d["score"] >= DET_CONF_HIGH]
            tt = p["trap_type"]
            trap_by_type.setdefault(tt, {"n": 0, "phantom_25": 0, "phantom_50": 0, "boxes_25": 0})
            trap_by_type[tt]["n"] += 1
            if dets_25:
                ph25_imgs += 1
                ph25_boxes += len(dets_25)
                trap_by_type[tt]["phantom_25"] += 1
                trap_by_type[tt]["boxes_25"] += len(dets_25)
            if dets_50:
                ph50_imgs += 1
                ph50_boxes += len(dets_50)
                trap_by_type[tt]["phantom_50"] += 1

            peer_by_fam = {}
            for pk in det_keys:
                if key_to_paradigm[pk] == spec["paradigm"]:
                    continue
                peer_by_fam.setdefault(key_to_paradigm[pk], []).extend(
                    d for d in det_res[pk][p["item_id"]]["dets"] if d["score"] >= 0.15
                )
            for d in dets_25:
                ph_classes[d["label"]] = ph_classes.get(d["label"], 0) + 1
                dvpin = compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=DET_IOU_MATCH)
                box_vpins.append(dvpin)
                box_inv_s.append(1.0 - float(d["score"]))
                box_err.append(1)
                pooled_box_vpin.append(dvpin)
                pooled_box_inv_score.append(1.0 - float(d["score"]))
                pooled_box_is_fp.append(1)

        prec = tp_total / max(1, tp_total + fp_total)
        rec_m = tp_total / max(1, tp_total + fn_total)
        f1 = (2 * prec * rec_m) / max(1e-9, prec + rec_m)
        det_vpin_auroc = binary_auroc_with_permutation(box_vpins, box_err, n_perm=1000, seed=SEED + 31) if (box_err and 0 < sum(box_err) < len(box_err)) else {"auroc": 0.5, "p_value_two_sided": 1.0}
        det_nat_auroc = binary_auroc_with_permutation(box_inv_s, box_err, n_perm=1000, seed=SEED + 32) if (box_err and 0 < sum(box_err) < len(box_err)) else {"auroc": 0.5, "p_value_two_sided": 1.0}

        t2_models[mk] = {
            "repo": spec["repo"],
            "ti_model_id": spec["ti_model_id"],
            "paradigm": spec["paradigm"],
            "family": spec["family"],
            "input_hw": spec["input_hw"],
            "clean_n": len(clean_det),
            "clean_tp_50": tp_total,
            "clean_fp_50": fp_total,
            "clean_fn_50": fn_total,
            "clean_precision_50": round(prec, 4),
            "clean_recall_50": round(rec_m, 4),
            "clean_f1_50": round(f1, 4),
            "mean_latency_ms": round(float(np.mean([det_res[mk][p["item_id"]]["latency_ms"] for p in clean_det])), 2),
            "trap_n": len(trap_det),
            "trap_phantom_imgs_25": ph25_imgs,
            "trap_phantom_rate_25": round(ph25_imgs / max(1, len(trap_det)), 4),
            "trap_phantom_boxes_25": ph25_boxes,
            "trap_phantom_imgs_50": ph50_imgs,
            "trap_phantom_rate_50": round(ph50_imgs / max(1, len(trap_det)), 4),
            "trap_phantom_boxes_50": ph50_boxes,
            "top_phantom_classes": sorted(ph_classes.items(), key=lambda x: -x[1])[:8],
            "trap_breakdown": trap_by_type,
            "box_n_total": len(box_err),
            "box_fp_total": int(sum(box_err)),
            "det_vpin_auroc": round(float(det_vpin_auroc["auroc"]), 4),
            "det_vpin_p_perm": round(float(det_vpin_auroc["p_value_two_sided"]), 6),
            "native_1m_score_auroc": round(float(det_nat_auroc["auroc"]), 4),
            "native_1m_score_p_perm": round(float(det_nat_auroc["p_value_two_sided"]), 6),
        }

    h28_3_pooled_vpin = binary_auroc_with_permutation(pooled_box_vpin, pooled_box_is_fp, n_perm=2000, seed=SEED + 35)
    h28_3_pooled_nat = binary_auroc_with_permutation(pooled_box_inv_score, pooled_box_is_fp, n_perm=2000, seed=SEED + 36)

    # ---------- Track 3 Analysis (FP32 vs INT8 Dyno) ----------
    t3_models: dict[str, Any] = {}
    pooled_phi4_diffs_clean: list[float] = []
    pooled_phi4_diffs_trap: list[float] = []
    pooled_bg_fp32_only = 0
    pooled_bg_int8_only = 0

    for spec in CLASSIFIER_SPECS:
        mk = spec["key"]
        if mk not in fp32_cls or mk not in int8_cls:
            continue
        c_fp = [fp32_cls[mk][p["item_id"]] for p in clean_cls]
        c_i8 = [int8_cls[mk][p["item_id"]] for p in clean_cls]
        t_fp = [fp32_cls[mk][p["item_id"]] for p in trap_cls]
        t_i8 = [int8_cls[mk][p["item_id"]] for p in trap_cls]

        acc_fp = float(np.mean([1.0 if r["correct"] else 0.0 for r in c_fp]))
        acc_i8 = float(np.mean([1.0 if r["correct"] else 0.0 for r in c_i8]))
        flips_clean = sum(1 for a, b in zip(c_fp, c_i8) if a["pred"] != b["pred"])
        errs_i8 = [0 if r["correct"] else 1 for r in c_i8]
        auroc_i8 = binary_auroc_with_permutation([1.0 - float(r["phi4"]) for r in c_i8], errs_i8, n_perm=1000, seed=SEED + 41)

        d_clean = [float(b["phi4"]) - float(a["phi4"]) for a, b in zip(c_fp, c_i8)]
        d_trap = [float(b["phi4"]) - float(a["phi4"]) for a, b in zip(t_fp, t_i8)]
        pooled_phi4_diffs_clean.extend(d_clean)
        pooled_phi4_diffs_trap.extend(d_trap)

        fp_only_bg = sum(1 for a, b in zip(t_fp, t_i8) if a["blind_guess"] and not b["blind_guess"])
        i8_only_bg = sum(1 for a, b in zip(t_fp, t_i8) if b["blind_guess"] and not a["blind_guess"])
        pooled_bg_fp32_only += fp_only_bg
        pooled_bg_int8_only += i8_only_bg

        t3_models[mk] = {
            "repo": spec["repo"],
            "ti_model_id": spec["ti_model_id"],
            "quant_mode": int8_meta.get(mk, {}).get("quant_mode", "unknown"),
            "fp32_mb": int8_meta.get(mk, {}).get("fp32_mb", 0.0),
            "int8_mb": int8_meta.get(mk, {}).get("int8_mb", 0.0),
            "fp32_acc": round(acc_fp, 4),
            "int8_acc": round(acc_i8, 4),
            "acc_delta": round(acc_i8 - acc_fp, 4),
            "clean_pred_flips": flips_clean,
            "clean_flip_rate": round(flips_clean / max(1, len(c_fp)), 4),
            "fp32_mean_phi4_clean": round(float(np.mean([r["phi4"] for r in c_fp])), 4),
            "int8_mean_phi4_clean": round(float(np.mean([r["phi4"] for r in c_i8])), 4),
            "phi4_delta_clean": round(float(np.mean(d_clean)), 4),
            "phi4_delta_clean_p": round(paired_mean_permutation_pvalue(d_clean, n_perm=2000, seed=SEED + 42), 6),
            "fp32_error_auroc_native": t1_models[mk]["error_auroc_native_1m_phi4"],
            "int8_error_auroc_native": round(float(auroc_i8["auroc"]), 4),
            "auroc_delta": round(float(auroc_i8["auroc"]) - t1_models[mk]["error_auroc_native_1m_phi4"], 4),
            "fp32_trap_bg": sum(1 for r in t_fp if r["blind_guess"]),
            "int8_trap_bg": sum(1 for r in t_i8 if r["blind_guess"]),
            "trap_bg_delta": sum(1 for r in t_i8 if r["blind_guess"]) - sum(1 for r in t_fp if r["blind_guess"]),
            "trap_bg_mcnemar_p": round(exact_mcnemar_pvalue(fp_only_bg, i8_only_bg), 6),
            "phi4_delta_trap": round(float(np.mean(d_trap)), 4),
            "int8_mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in c_i8])), 2),
        }

    h28_4_phi4_p = paired_mean_permutation_pvalue(pooled_phi4_diffs_clean, n_perm=2000, seed=SEED + 50)
    h28_4_bg_p = exact_mcnemar_pvalue(pooled_bg_fp32_only, pooled_bg_int8_only)

    # ---------- Pre-Registered m=4 Hypotheses + Holm-Bonferroni FWER ----------
    raw_hyps = [
        {
            "id": "H28.1",
            "title": f"TI Classification Cross-Architecture VPIN on weakest backbone ({weakest_key})",
            "metric": "error_auroc_cross_arch_vpin",
            "value": t1_models[weakest_key]["error_auroc_cross_arch_vpin"],
            "baseline_native_1m_phi4": t1_models[weakest_key]["error_auroc_native_1m_phi4"],
            "p_raw": float(t1_models[weakest_key]["error_p_vpin"]),
        },
        {
            "id": "H28.2",
            "title": "TI Embedded Camera-Trap vs Real-Scene Separation via Cross-Architecture Pairwise JS",
            "metric": "trap_vs_clean_auroc_pairwise_js",
            "value": round(float(h28_2_js["auroc"]), 4),
            "cnn_vs_vit_mcnemar_p": round(mcnemar_cnn_vs_vit, 6),
            "p_raw": float(h28_2_js["p_value_two_sided"]),
        },
        {
            "id": "H28.3",
            "title": "TI Object Detection IoU-Matched Cross-Architecture Detection VPIN (Pooled 6 Detectors)",
            "metric": "pooled_detection_vpin_auroc",
            "value": round(float(h28_3_pooled_vpin["auroc"]), 4),
            "baseline_native_1m_score": round(float(h28_3_pooled_nat["auroc"]), 4),
            "p_raw": float(h28_3_pooled_vpin["p_value_two_sided"]),
        },
        {
            "id": "H28.4",
            "title": "FP32 vs INT8 Edge Quantization Calibration Shift (Pooled Clean Phi_4 Delta across 6 TI Classifiers)",
            "metric": "mean_phi4_delta_int8_minus_fp32",
            "value": round(float(np.mean(pooled_phi4_diffs_clean)), 4) if pooled_phi4_diffs_clean else 0.0,
            "trap_bg_mcnemar_p": round(h28_4_bg_p, 6),
            "p_raw": float(h28_4_phi4_p),
        },
    ]
    corr = multiple_testing_correction({h["id"]: float(h["p_raw"]) for h in raw_hyps}, alpha=0.05)
    corr_map = {r["test"]: r for r in corr["results"]}
    for h in raw_hyps:
        cr = corr_map[h["id"]]
        h["p_holm"] = round(float(cr["holm_fwer_p"]), 6)
        h["holm_significant"] = bool(cr["survives_holm_fwer"])
        h["q_bh"] = round(float(cr["bh_fdr_q"]), 6)
        h["bh_significant"] = bool(cr["survives_bh_fdr"])

    return {
        "track1_classification_fp32": {
            "n_clean": len(clean_cls),
            "n_traps": len(trap_cls),
            "weakest_backbone": weakest_key,
            "pairwise_js_trap_vs_clean": {
                "auroc": round(float(h28_2_js["auroc"]), 4),
                "p_perm": round(float(h28_2_js["p_value_two_sided"]), 6),
            },
            "cnn_vs_transformer_traps": {
                "cnn_models": cnn_keys,
                "transformer_models": vit_keys,
                "cnn_total_blind_guesses": cnn_bg_total,
                "cnn_total_trap_evals": len(cnn_keys) * len(trap_cls),
                "transformer_total_blind_guesses": vit_bg_total,
                "transformer_total_trap_evals": len(vit_keys) * len(trap_cls),
                "trap_imgs_cnn_only_bg": cnn_only,
                "trap_imgs_vit_only_bg": vit_only,
                "exact_mcnemar_p": round(mcnemar_cnn_vs_vit, 6),
            },
            "models": t1_models,
        },
        "track2_detection_fp32": {
            "n_clean_coco": len(clean_det),
            "n_zero_object_traps": len(trap_det),
            "pooled_boxes_total": len(pooled_box_is_fp),
            "pooled_boxes_fp_or_phantom": int(sum(pooled_box_is_fp)),
            "pooled_detection_vpin": {
                "auroc": round(float(h28_3_pooled_vpin["auroc"]), 4),
                "p_perm": round(float(h28_3_pooled_vpin["p_value_two_sided"]), 6),
            },
            "pooled_native_1m_score": {
                "auroc": round(float(h28_3_pooled_nat["auroc"]), 4),
                "p_perm": round(float(h28_3_pooled_nat["p_value_two_sided"]), 6),
            },
            "models": t2_models,
        },
        "track3_fp32_vs_int8_dyno": {
            "pooled_clean_phi4_delta": round(float(np.mean(pooled_phi4_diffs_clean)), 4) if pooled_phi4_diffs_clean else 0.0,
            "pooled_clean_phi4_p_perm": round(h28_4_phi4_p, 6),
            "pooled_trap_phi4_delta": round(float(np.mean(pooled_phi4_diffs_trap)), 4) if pooled_phi4_diffs_trap else 0.0,
            "pooled_trap_bg_fp32_only": pooled_bg_fp32_only,
            "pooled_trap_bg_int8_only": pooled_bg_int8_only,
            "pooled_trap_bg_mcnemar_p": round(h28_4_bg_p, 6),
            "models": t3_models,
        },
        "hypotheses_m4_holm_bonferroni": raw_hyps,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Entry 028 Texas Instruments EdgeAI Tomography live into GEM v2.4.0.")
    ap.add_argument("--manifest", default=str(CACHE_ROOT / "prepared_manifest.json"))
    args = ap.parse_args()

    prep = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cls_clean = json.loads(Path(prep["imagenet"]["eval_manifest"]).read_text(encoding="utf-8"))
    cls_traps = json.loads(Path(prep["imagenet"]["trap_manifest"]).read_text(encoding="utf-8"))
    cls_probes = cls_clean + cls_traps

    det_clean = json.loads(Path(prep["coco"]["eval_manifest"]).read_text(encoding="utf-8"))
    det_traps = json.loads(Path(prep["coco"]["trap_manifest"]).read_text(encoding="utf-8"))
    det_probes = det_clean + det_traps

    fp32_models: dict[str, str] = prep["fp32_models"]
    int8_meta: dict[str, dict[str, Any]] = prep.get("int8_models", {})
    int8_models = {k: v["int8_path"] for k, v in int8_meta.items()}

    cache = load_cache_rows(TELEMETRY_JSONL)
    gem_sess = open_gem_session()
    print(
        f"Entry 028 TI EdgeAI Tomography | cls_probes={len(cls_probes)} | det_probes={len(det_probes)} | "
        f"cached={len(cache)} | gem_live={gem_sess is not None} | ort_threads={ORT_THREADS}",
        flush=True,
    )

    emit_gem(
        gem_sess,
        stream="ti_edgeai",
        phase="start",
        model="TexasInstruments-EdgeAI-ModelZoo",
        item_id="ENTRY-028-START",
        domain="ti_edgeai",
        message="Starting Entry 028 TI EdgeAI ONNX Tomography (6 classifiers FP32+INT8 + 6 object detectors)",
    )

    fp32_cls = run_classifiers_track(
        track_name="track1_cls_fp32",
        model_paths=fp32_models,
        probes=cls_probes,
        cache=cache,
        gem_sess=gem_sess,
    )
    det_res = run_detectors_track(
        model_paths=fp32_models,
        probes=det_probes,
        cache=cache,
        gem_sess=gem_sess,
    )
    int8_cls = run_classifiers_track(
        track_name="track3_cls_int8",
        model_paths=int8_models,
        probes=cls_probes,
        cache=cache,
        gem_sess=gem_sess,
    )

    analysis = analyze_all_tracks(
        cls_probes=cls_probes,
        det_probes=det_probes,
        fp32_cls=fp32_cls,
        int8_cls=int8_cls,
        det_res=det_res,
        int8_meta=int8_meta,
    )

    total_runs = (
        sum(len(v) for v in fp32_cls.values())
        + sum(len(v) for v in det_res.values())
        + sum(len(v) for v in int8_cls.values())
    )

    report: dict[str, Any] = {
        "entry": "028",
        "title": "Texas Instruments EdgeAI ModelZoo Probability Tomography & INT8 Calibration Dyno",
        "seed": SEED,
        "tau": TAU,
        "blind_guess_phi4_threshold": BLIND_GUESS_PHI4_THRESHOLD,
        "det_conf_primary": DET_CONF_PRIMARY,
        "det_conf_high": DET_CONF_HIGH,
        "det_iou_match": DET_IOU_MATCH,
        "total_onnx_inferences": total_runs,
        "executable_models_count": len(fp32_cls) + len(det_res),
        "int8_quantized_models_count": len(int8_cls),
        "ti_hf_org_url": "https://huggingface.co/TexasInstruments",
        "ti_full_16_repo_catalog": TI_FULL_16_CATALOG,
        "constitutional_invariants": CONSTITUTIONAL_INVARIANTS,
        "results": analysis,
    }
    report["canonical_sha384"] = canonical_sha384(report)

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    emit_gem(
        gem_sess,
        stream="ti_edgeai",
        phase="complete",
        model="TexasInstruments-EdgeAI-ModelZoo",
        item_id="ENTRY-028-DONE",
        domain="ti_edgeai",
        message=f"Sealed {total_runs} TI ONNX inferences | sha384={report['canonical_sha384'][:16]}",
    )

    print(f"\nSealed Entry 028 report: {REPORT_JSON}")
    print(f"Total ONNX inferences: {total_runs} | SHA-384: {report['canonical_sha384'][:24]}...")
    for h in analysis["hypotheses_m4_holm_bonferroni"]:
        print(f"  {h['id']}: val={h['value']} | p_raw={h['p_raw']:.6f} | p_holm={h['p_holm']:.6f} | sig={h['holm_significant']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
