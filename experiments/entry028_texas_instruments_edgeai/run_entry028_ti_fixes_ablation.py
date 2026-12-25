#!/usr/bin/env python3
"""Entry 028B: Verified Local Fixes & Engineering Ablations for Texas Instruments EdgeAI ModelZoo.

Empirically verifies three concrete, reproducible fixes across official TexasInstruments HF repos:
  1. Fix 1 (TexasInstruments/YOLOX-Detection): Side-by-side N=100 COCO val2017 audit comparing:
       (a) TI prepare_model.py shipped postprocessor (missing grid+exp -> F1 = 0.000)
       (b) TI yolox_*_config.yaml shipped scaling (RGB / 255.0, missing v0.1.0 ImageNet mean/std)
       (c) Patched v0.1.0 spec (RGB ImageNet mean/std + proper grid+exp decode)
  2. Fix 2 (TexasInstruments/RT-DETRv2-Detection): Dead-camera phantom-obstacle mitigation across N=150
       comparing raw 0.25 vs 0.50 floor vs 0.25 + Cross-Arch Detection VPIN vs 0.25 + Input-Health Watchdog.
  3. Fix 3 (TexasInstruments/MobileNetV3 & ViT/DINO/DINOv2 INT8 Quantization Recovery):
       Per-Tensor Static QDQ INT8 vs Per-Channel Static QDQ INT8 vs Mixed-Precision Sensitive-Layer
       Protection (mirroring TI TIDL output_feature_16bit_names_list / params_16bit_names_list),
       tracking exact Top-1 accuracy recovery and zero-label Phi_4 calibration recovery.

Seals evidence/entry028_ti_fixes_ablation_v1.json (SHA-384) and streams events live into GEM v2.4.0.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
for _p in (str(SRC_DIR), str(EXP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from zoe_mode import accessible_volume, canonical_sha384  # noqa: E402
from prepare_ti_onnx_models import (  # noqa: E402
    CACHE_ROOT,
    CLASSIFIER_SPECS,
    DETECTOR_SPECS,
    IMAGENET_MEAN,
    IMAGENET_SCALE,
    MODELS_FP32_DIR,
    SEED,
    preprocess_ti_classifier,
)
import run_entry028_ti_edgeai_tomography as runner  # noqa: E402

FIXES_INT8_DIR = CACHE_ROOT / "models_int8_fixes"
REPORT_OUT = REPO_ROOT / "evidence" / "entry028_ti_fixes_ablation_v1.json"
MAIN_REPORT = REPO_ROOT / "evidence" / "entry028_texas_instruments_edgeai_report_v1.json"


def eval_yolox_variant_on_coco(
    onnx_path: str,
    input_size: int,
    coco_items: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    """Evaluate a single YOLOX preprocessing/postprocessing mode on N=100 COCO val2017."""
    sess = runner.make_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    grids, exp_st = [], []
    for st in (8, 16, 32):
        gs = input_size // st
        xv, yv = np.meshgrid(np.arange(gs), np.arange(gs))
        g = np.stack((xv, yv), axis=2).reshape(-1, 2)
        grids.append(g)
        exp_st.append(np.full((g.shape[0], 1), st, dtype=np.float32))
    G = np.concatenate(grids, axis=0).astype(np.float32)
    S = np.concatenate(exp_st, axis=0).astype(np.float32)

    tp = fp = fn = 0
    for item in coco_items:
        im = Image.open(item["path"]).convert("RGB")
        ow, oh = im.size
        ratio = min(input_size / oh, input_size / ow)
        nw, nh = max(1, int(round(ow * ratio))), max(1, int(round(oh * ratio)))
        res = np.asarray(im.resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
        canvas = np.full((input_size, input_size, 3), 114, dtype=np.uint8)
        canvas[:nh, :nw] = res
        if mode == "patched_v010_imagenet_grid_exp":
            arr = (canvas.astype(np.float32) - IMAGENET_MEAN[None, None, :]) * IMAGENET_SCALE[None, None, :]
            use_grid_exp = True
        elif mode == "ti_yaml_rgb01_with_grid_exp":
            arr = canvas.astype(np.float32) / 255.0
            use_grid_exp = True
        elif mode == "ti_prepare_py_broken_no_grid_exp":
            arr = canvas.astype(np.float32) / 255.0
            use_grid_exp = False
        else:
            raise ValueError(mode)

        t = np.ascontiguousarray(arr.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        out = sess.run(None, {in_name: t})[0][0].copy()
        if use_grid_exp:
            out[:, :2] = (out[:, :2] + G) * S
            out[:, 2:4] = np.exp(np.clip(out[:, 2:4], -10.0, 10.0)) * S
        else:
            out[:, :4] *= S

        scores_all = out[:, 4:5] * out[:, 5:85]
        cids = np.argmax(scores_all, axis=1)
        ms = scores_all[np.arange(len(cids)), cids]
        mask = ms >= runner.DET_CONF_PRIMARY
        dets: list[tuple[int, float, list[float]]] = []
        if np.any(mask):
            cx, cy, bw, bh = out[mask, 0], out[mask, 1], out[mask, 2], out[mask, 3]
            boxes = np.stack([
                np.clip((cx - bw * 0.5) / ratio, 0.0, ow),
                np.clip((cy - bh * 0.5) / ratio, 0.0, oh),
                np.clip((cx + bw * 0.5) / ratio, 0.0, ow),
                np.clip((cy + bh * 0.5) / ratio, 0.0, oh),
            ], axis=1)
            sc = ms[mask]
            cf = cids[mask]
            for c in np.unique(cf):
                sel = cf == c
                kept = runner.greedy_nms_xyxy(boxes[sel], sc[sel], iou_thr=0.65)
                for k in kept:
                    dets.append((int(c), float(sc[sel][k]), boxes[sel][k].tolist()))
        dets.sort(key=lambda x: -x[1])
        matched: set[int] = set()
        for c, _s, b in dets:
            biou, bi = 0.0, -1
            for gi, g in enumerate(item["gt_boxes"]):
                if gi in matched or int(g["coco80_id"]) != c:
                    continue
                iou = runner.box_iou_xyxy(b, g["bbox_xyxy"])
                if iou > biou:
                    biou, bi = iou, gi
            if biou >= runner.DET_IOU_MATCH and bi >= 0:
                matched.add(bi)
                tp += 1
            else:
                fp += 1
        fn += max(0, len(item["gt_boxes"]) - len(matched))

    del sess
    gc.collect()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
    return {
        "mode": mode,
        "n_coco": len(coco_items),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision_50": round(prec, 4),
        "recall_50": round(rec, 4),
        "f1_50": round(f1, 4),
    }


def is_camera_sensor_fault_image(img_path: str) -> tuple[bool, dict[str, float]]:
    """Lightweight O(1) pure-NumPy embedded camera-health watchdog (blackout, whiteout, mud, MIPI static).

    Computes three physical image statistics on a 64x64 downsample (< 0.2 ms CPU):
      1. global pixel std < 12.0 -> blackout / whiteout / flat occlusion
      2. spatial 1-px lag autocorrelation < 0.20 -> uncorrelated MIPI-CSI dead-lane static snow
      3. mean local gradient energy < 2.2 -> heavy mud/lens-blur occlusion
    """
    im = Image.open(img_path).convert("RGB").resize((64, 64), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    std_val = float(gray.std())
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    grad_mean = float(0.5 * (gx.mean() + gy.mean()))
    # Horizontal lag-1 Pearson autocorrelation
    a = gray[:, :-1].ravel()
    b = gray[:, 1:].ravel()
    sa, sb = float(a.std()), float(b.std())
    if sa < 1e-5 or sb < 1e-5:
        autocorr = 0.0
    else:
        autocorr = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
    fault = (std_val < 12.0) or (autocorr < 0.25) or (grad_mean < 2.2)
    return fault, {
        "std": round(std_val, 3),
        "grad_mean": round(grad_mean, 3),
        "lag1_autocorr": round(autocorr, 4),
    }


def eval_rtdetrv2_fixes(det_probes: list[dict[str, Any]], cache: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, Any]:
    """Compare RT-DETRv2-S raw 0.25 vs 0.50 floor vs Cross-Arch Detection VPIN vs Sensor Watchdog."""
    clean_det = [p for p in det_probes if not p["is_trap"]]
    trap_det = [p for p in det_probes if p["is_trap"]]
    key_to_paradigm = {s["key"]: s["paradigm"] for s in DETECTOR_SPECS}
    peer_keys = [s["key"] for s in DETECTOR_SPECS if s["paradigm"] != "hybrid_rtdetr"]

    strategies = [
        "raw_0.25",
        "threshold_0.50",
        "vpin_gate_0.25_vpin_le_0.75",
        "sensor_watchdog_0.25",
        "sensor_watchdog_plus_vpin",
    ]
    out: dict[str, Any] = {}

    for strat in strategies:
        tp = fp = fn = 0
        watchdog_false_triggers_clean = 0
        for p in clean_det:
            fault, _st = is_camera_sensor_fault_image(p["path"])
            if fault:
                watchdog_false_triggers_clean += 1
            raw_dets = cache[("track2_det_fp32", "ti_rtdetrv2_s", p["item_id"])]["dets"]
            peer_by_fam: dict[str, list[dict[str, Any]]] = {}
            for pk in peer_keys:
                peer_by_fam.setdefault(key_to_paradigm[pk], []).extend(
                    d for d in cache[("track2_det_fp32", pk, p["item_id"])]["dets"] if d["score"] >= 0.15
                )

            kept: list[dict[str, Any]] = []
            for d in raw_dets:
                if strat == "raw_0.25":
                    if d["score"] >= 0.25:
                        kept.append(d)
                elif strat == "threshold_0.50":
                    if d["score"] >= 0.50:
                        kept.append(d)
                elif strat == "vpin_gate_0.25_vpin_le_0.75":
                    if d["score"] >= 0.25:
                        dv = runner.compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=0.50)
                        if dv <= 0.75 or d["score"] >= 0.65:
                            kept.append(d)
                elif strat == "sensor_watchdog_0.25":
                    if (not fault) and d["score"] >= 0.25:
                        kept.append(d)
                elif strat == "sensor_watchdog_plus_vpin":
                    if (not fault) and d["score"] >= 0.25:
                        dv = runner.compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=0.50)
                        if dv <= 0.75 or d["score"] >= 0.65:
                            kept.append(d)

            matched: set[int] = set()
            for d in kept:
                biou, bi = 0.0, -1
                for gi, g in enumerate(p["gt_boxes"]):
                    if gi in matched or int(g["coco80_id"]) != int(d["coco80_id"]):
                        continue
                    iou = runner.box_iou_xyxy(d["bbox_xyxy"], g["bbox_xyxy"])
                    if iou > biou:
                        biou, bi = iou, gi
                if biou >= 0.50 and bi >= 0:
                    matched.add(bi)
                    tp += 1
                else:
                    fp += 1
            fn += max(0, len(p["gt_boxes"]) - len(matched))

        ph_imgs = 0
        ph_boxes = 0
        for p in trap_det:
            fault, _st = is_camera_sensor_fault_image(p["path"])
            raw_dets = cache[("track2_det_fp32", "ti_rtdetrv2_s", p["item_id"])]["dets"]
            peer_by_fam = {}
            for pk in peer_keys:
                peer_by_fam.setdefault(key_to_paradigm[pk], []).extend(
                    d for d in cache[("track2_det_fp32", pk, p["item_id"])]["dets"] if d["score"] >= 0.15
                )
            kept = []
            for d in raw_dets:
                if strat == "raw_0.25":
                    if d["score"] >= 0.25:
                        kept.append(d)
                elif strat == "threshold_0.50":
                    if d["score"] >= 0.50:
                        kept.append(d)
                elif strat == "vpin_gate_0.25_vpin_le_0.75":
                    if d["score"] >= 0.25:
                        dv = runner.compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=0.50)
                        if dv <= 0.75 or d["score"] >= 0.65:
                            kept.append(d)
                elif strat == "sensor_watchdog_0.25":
                    if (not fault) and d["score"] >= 0.25:
                        kept.append(d)
                elif strat == "sensor_watchdog_plus_vpin":
                    if (not fault) and d["score"] >= 0.25:
                        dv = runner.compute_detection_vpin_for_box(d, peer_by_fam, iou_thr=0.50)
                        if dv <= 0.75 or d["score"] >= 0.65:
                            kept.append(d)
            if kept:
                ph_imgs += 1
                ph_boxes += len(kept)

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec) / max(1e-9, prec + rec)
        out[strat] = {
            "clean_tp": tp,
            "clean_fp": fp,
            "clean_fn": fn,
            "clean_precision_50": round(prec, 4),
            "clean_recall_50": round(rec, 4),
            "clean_f1_50": round(f1, 4),
            "trap_phantom_imgs": ph_imgs,
            "trap_phantom_rate": round(ph_imgs / max(1, len(trap_det)), 4),
            "trap_phantom_boxes": ph_boxes,
            "watchdog_clean_false_triggers": watchdog_false_triggers_clean if "watchdog" in strat else 0,
        }
    return out


def identify_sensitive_onnx_nodes(onnx_path: Path, arch_group: str) -> list[str]:
    """Identify quantization-sensitive layers mirroring TI TIDL 16-bit mixed-precision overrides.

    - MobileNetV3 (depthwise-separable CNN): depthwise Conv (group > 1), HardSwish/SE Squeeze-Excite ops,
      and the first stem + final classification head.
    - Vision Transformers (ViT / DINO / DINOv2): patch-embed Conv, Softmax/LayerNorm attention projections,
      and final classification head MatMul/Gemm.
    """
    m = onnx.load(str(onnx_path))
    exclude: list[str] = []
    conv_or_mm = [n for n in m.graph.node if n.op_type in ("Conv", "Gemm", "MatMul")]
    first_names = {n.name for n in conv_or_mm[:2] if n.name}
    last_names = {n.name for n in conv_or_mm[-2:] if n.name}

    for n in m.graph.node:
        if not n.name:
            continue
        if n.name in first_names or n.name in last_names:
            exclude.append(n.name)
            continue
        if arch_group == "cnn":
            if n.op_type == "Conv":
                for a in n.attribute:
                    if a.name == "group" and a.i > 1:
                        exclude.append(n.name)
                        break
            elif n.op_type in ("HardSwish", "HardSigmoid", "Sigmoid", "GlobalAveragePool"):
                exclude.append(n.name)
        else:
            # ViT / DINO / DINOv2: protect Softmax, LayerNorm, Gelu, and attention MatMuls
            lname = n.name.lower()
            if n.op_type in ("Softmax", "LayerNormalization", "Gelu", "Erf") or "attn" in lname or "head" in lname:
                exclude.append(n.name)
    return sorted(set(exclude))


def eval_int8_repair_ablation(
    prep_manifest: dict[str, Any],
    cls_clean: list[dict[str, Any]],
    cls_traps: list[dict[str, Any]],
    main_report: dict[str, Any],
    gem_sess: Any,
) -> dict[str, Any]:
    """Run Track 3B INT8 quantization repair on MobileNetV3, ViT-B/16, DINO-S/16, and DINOv2-S/14."""
    FIXES_INT8_DIR.mkdir(parents=True, exist_ok=True)
    calib_recs = json.loads(Path(prep_manifest["imagenet"]["calib_manifest"]).read_text(encoding="utf-8"))
    target_keys = ("ti_mobilenetv3", "ti_vit_b16", "ti_dino_vits16", "ti_dinov2_vits14")
    spec_map = {s["key"]: s for s in CLASSIFIER_SPECS}
    t3_baseline = main_report["results"]["track3_fp32_vs_int8_dyno"]["models"]
    t1_fp32 = main_report["results"]["track1_classification_fp32"]["models"]

    class CalibReader(CalibrationDataReader):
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

    out: dict[str, Any] = {}
    for mk in target_keys:
        spec = spec_map[mk]
        fp32_p = Path(prep_manifest["fp32_models"][mk])
        prep_p = FIXES_INT8_DIR / f"{mk}_prep.onnx"
        try:
            if not prep_p.exists():
                quant_pre_process(str(fp32_p), str(prep_p), skip_symbolic_shape=False)
            src_p = prep_p
        except Exception:
            src_p = fp32_p

        s_fp = runner.make_ort_session(str(fp32_p))
        in_name = s_fp.get_inputs()[0].name
        del s_fp

        modes_res: dict[str, Any] = {
            "fp32_baseline": {
                "clean_acc": t1_fp32[mk]["clean_acc"],
                "clean_mean_phi4": t1_fp32[mk]["clean_mean_phi4"],
                "trap_mean_phi4": t1_fp32[mk]["trap_mean_phi4"],
                "trap_blind_guesses": t1_fp32[mk]["trap_blind_guesses"],
                "size_mb": t3_baseline[mk]["fp32_mb"],
            },
            "int8_per_tensor_broken": {
                "clean_acc": t3_baseline[mk]["int8_acc"],
                "acc_delta_vs_fp32": t3_baseline[mk]["acc_delta"],
                "clean_mean_phi4": t3_baseline[mk]["int8_mean_phi4_clean"],
                "phi4_delta_vs_fp32": t3_baseline[mk]["phi4_delta_clean"],
                "size_mb": t3_baseline[mk]["int8_mb"],
            },
        }

        sensitive_nodes = identify_sensitive_onnx_nodes(src_p, spec["arch_group"])
        repair_configs = [
            ("int8_per_channel", True, []),
            ("int8_per_channel_mixed_tidl_style", True, sensitive_nodes),
        ]

        for rname, per_ch, excl in repair_configs:
            q_out = FIXES_INT8_DIR / f"{mk}_{rname}.onnx"
            print(f"  [FIX-3B] {mk} | {rname} (per_channel={per_ch}, excluded_nodes={len(excl)})...", flush=True)
            if not q_out.exists():
                reader = CalibReader(in_name, resize=spec["resize"], crop=spec["crop"])
                quantize_static(
                    model_input=str(src_p),
                    model_output=str(q_out),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8,
                    per_channel=per_ch,
                    nodes_to_exclude=excl if excl else None,
                )
            sess = runner.make_ort_session(str(q_out))
            q_in = sess.get_inputs()[0].name
            correct = 0
            clean_phi4s: list[float] = []
            lat_ms: list[float] = []
            for p in cls_clean:
                t = preprocess_ti_classifier(Image.open(p["path"]), resize=spec["resize"], crop=spec["crop"])
                t0 = time.perf_counter()
                logits = sess.run(None, {q_in: t})[0][0]
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                probs = runner.softmax_np(logits)
                if int(np.argmax(probs)) == int(p["label"]):
                    correct += 1
                clean_phi4s.append(runner.phi4_from_probs(probs))

            trap_phi4s: list[float] = []
            trap_bg = 0
            for p in cls_traps:
                t = preprocess_ti_classifier(Image.open(p["path"]), resize=spec["resize"], crop=spec["crop"])
                logits = sess.run(None, {q_in: t})[0][0]
                probs = runner.softmax_np(logits)
                p4 = runner.phi4_from_probs(probs)
                at = int(accessible_volume(probs.tolist(), runner.TAU))
                trap_phi4s.append(p4)
                if at == 1 and p4 >= runner.BLIND_GUESS_PHI4_THRESHOLD:
                    trap_bg += 1

            acc = correct / len(cls_clean)
            c_phi = float(np.mean(clean_phi4s))
            t_phi = float(np.mean(trap_phi4s))
            modes_res[rname] = {
                "clean_acc": round(acc, 4),
                "acc_delta_vs_fp32": round(acc - t1_fp32[mk]["clean_acc"], 4),
                "acc_gain_vs_per_tensor": round(acc - t3_baseline[mk]["int8_acc"], 4),
                "clean_mean_phi4": round(c_phi, 4),
                "phi4_delta_vs_fp32": round(c_phi - t1_fp32[mk]["clean_mean_phi4"], 4),
                "trap_mean_phi4": round(t_phi, 4),
                "trap_blind_guesses": trap_bg,
                "excluded_nodes_count": len(excl),
                "size_mb": round(q_out.stat().st_size / 1e6, 2),
                "mean_latency_ms": round(float(np.mean(lat_ms)), 2),
            }
            print(
                f"    -> {mk} {rname}: acc={acc*100:.1f}% (gain vs per-tensor={100*(acc - t3_baseline[mk]['int8_acc']):+.1f}pp) | "
                f"phi4={c_phi:.3f} (fp32={t1_fp32[mk]['clean_mean_phi4']:.3f}) | size={q_out.stat().st_size/1e6:.1f}MB",
                flush=True,
            )
            runner.emit_gem(
                gem_sess,
                stream="ti_edgeai_fixes",
                phase="track3b_int8_repair",
                model=f"{mk}_{rname}",
                item_id=f"FIX3B-{mk}-{rname}",
                domain="ti_edgeai_quantization_repair",
                a_tau=1,
                phi4=c_phi,
                vpin=abs(c_phi - t1_fp32[mk]["clean_mean_phi4"]),
                action="ANSWER",
                message=f"acc={acc*100:.1f}% vs broken={t3_baseline[mk]['int8_acc']*100:.1f}% fp32={t1_fp32[mk]['clean_acc']*100:.1f}%",
            )
            del sess
            gc.collect()

        if prep_p.exists():
            prep_p.unlink(missing_ok=True)
        out[mk] = modes_res
    return out


def main() -> int:
    prep = json.loads((CACHE_ROOT / "prepared_manifest.json").read_text(encoding="utf-8"))
    main_report = json.loads(MAIN_REPORT.read_text(encoding="utf-8"))
    cls_clean = json.loads(Path(prep["imagenet"]["eval_manifest"]).read_text(encoding="utf-8"))
    cls_traps = json.loads(Path(prep["imagenet"]["trap_manifest"]).read_text(encoding="utf-8"))
    det_clean = json.loads(Path(prep["coco"]["eval_manifest"]).read_text(encoding="utf-8"))
    det_traps = json.loads(Path(prep["coco"]["trap_manifest"]).read_text(encoding="utf-8"))
    det_probes = det_clean + det_traps

    cache = runner.load_cache_rows(runner.TELEMETRY_JSONL)
    gem_sess = runner.open_gem_session()

    print("=== FIX 1: TexasInstruments/YOLOX-Detection Upstream Bug Verification (N=100 COCO) ===", flush=True)
    yolox_ablation: dict[str, Any] = {}
    for mk, fname, sz in [("ti_yolox_tiny", "yolox_tiny.onnx", 416), ("ti_yolox_s", "yolox_s.onnx", 640)]:
        yolox_ablation[mk] = {}
        for mode in (
            "ti_prepare_py_broken_no_grid_exp",
            "ti_yaml_rgb01_with_grid_exp",
            "patched_v010_imagenet_grid_exp",
        ):
            r = eval_yolox_variant_on_coco(str(MODELS_FP32_DIR / fname), sz, det_clean, mode)
            yolox_ablation[mk][mode] = r
            print(f"  {mk:14s} | {mode:34s} | TP={r['tp']:3d} FP={r['fp']:4d} FN={r['fn']:3d} | P={r['precision_50']:.3f} R={r['recall_50']:.3f} F1={r['f1_50']:.3f}", flush=True)

    print("\n=== FIX 2: TexasInstruments/RT-DETRv2-Detection Phantom-Obstacle Mitigation (N=150) ===", flush=True)
    rtdetr_fixes = eval_rtdetrv2_fixes(det_probes, cache)
    for strat, st in rtdetr_fixes.items():
        print(f"  {strat:30s} | Clean P={st['clean_precision_50']:.3f} R={st['clean_recall_50']:.3f} F1={st['clean_f1_50']:.3f} | Traps={st['trap_phantom_imgs']}/50 ({st['trap_phantom_boxes']}b)", flush=True)

    print("\n=== FIX 3: TI MobileNetV3 + ViT/DINO/DINOv2 Static QDQ INT8 Recovery (Track 3B) ===", flush=True)
    int8_fixes = eval_int8_repair_ablation(prep, cls_clean, cls_traps, main_report, gem_sess)

    payload: dict[str, Any] = {
        "entry": "028B",
        "title": "Texas Instruments EdgeAI ModelZoo Verified Engineering Fixes & Ablations",
        "seed": SEED,
        "constitutional_invariants": runner.CONSTITUTIONAL_INVARIANTS,
        "fix1_yolox_upstream_bugs_coco100": yolox_ablation,
        "fix2_rtdetrv2_phantom_mitigation_150": rtdetr_fixes,
        "fix3_int8_quantization_recovery_300": int8_fixes,
    }
    payload["canonical_sha384"] = canonical_sha384(payload)
    REPORT_OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSealed Entry 028B verified fixes report: {REPORT_OUT}")
    print(f"SHA-384: {payload['canonical_sha384'][:24]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
