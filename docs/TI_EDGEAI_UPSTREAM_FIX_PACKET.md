# Texas Instruments EdgeAI Upstream Fix Packet (Submitted Log)

> **Status:** Submitted on `2026-12-25` under `Frontal-Lobe` (Hugging Face) and `@nicholasplus` (X.com) following explicit user approval. Every number below is reproduced from sealed `evidence/entry028_texas_instruments_edgeai_report_v1.json` (`SHA-384: 5c35c3b2...`) and `evidence/entry028_ti_fixes_ablation_v1.json` (`SHA-384: 90e74d6a...`).
>
> **Live Upstream Links:**
> - `TexasInstruments/YOLOX-Detection` Discussion `#1`: `https://huggingface.co/TexasInstruments/YOLOX-Detection/discussions/1`
> - `TexasInstruments/RT-DETRv2-Detection` Discussion `#1`: `https://huggingface.co/TexasInstruments/RT-DETRv2-Detection/discussions/1`
> - `TexasInstruments/MobileNetV3-Classification` Discussion `#1`: `https://huggingface.co/TexasInstruments/MobileNetV3-Classification/discussions/1`
> - X.com (`@nicholasplus`) release announcement: `https://x.com/nicholasplus/status/2136339693134364930`

---

## Draft 1 -- `TexasInstruments/YOLOX-Detection` (HF Community PR / Discussion)

**Title:** Fix `prepare_model.py` box decode (`grid + exp`), `0.1.0` ImageNet mean/std config mismatch, and `yolox_tiny_config.yaml` formatter typo (`+6.6` to `+9.4` F1 pts on COCO val2017)

**Body:**
Hi Texas Instruments EdgeAI team,

Thank you for maintaining the official `TexasInstruments` EdgeAI ModelZoo ONNX repositories. While benchmarking `TexasInstruments/YOLOX-Detection` (`yolox_tiny.onnx` and `yolox_s.onnx`) across `N = 100` COCO `val2017` images (`768` ground-truth objects) as part of an open-science edge-vision evaluation, we identified three reproducible issues in this repo and verified exact fixes locally:

1. **Missing FPN grid offsets and `exp(w, h)` in `prepare_model.py` (`_postprocess_onnx_output`, lines 775-817):**
   The pre-built Megvii `v0.1.0` ONNX graphs linked by `yolox_tiny.onnx.link` and `yolox_s.onnx.link` output raw anchor offsets `(tx, ty, tw, th)` rather than decoded pixel boxes. Multiplying directly by `stride_scale` without adding `(grid_x, grid_y)` and exponentiating `(tw, th)` yields **`TP = 0, F1 = 0.000`** (`2,166` FP on `yolox_tiny`, `3,163` FP on `yolox_s`) on `100` COCO `val2017` images.
2. **Release `0.1.0` vs. `v0.1.1rc0` normalization mismatch (`yolox_*_config.yaml` & `prepare_model.py` line 1002):**
   `yolox_tiny.onnx.link` and `yolox_s.onnx.link` fetch Megvii release **`0.1.0`**, which was trained with ImageNet RGB mean/std normalization (`input_mean: [123.675, 116.28, 103.53]`, `input_scale: [0.017125, 0.017507, 0.017429]`). Passing `pixel / 255.0` without mean/std (as currently specified in `yolox_*_config.yaml` and `prepare_model.py:1002`, while the docstring cites `v0.1.1rc0`) drops `yolox_tiny` from **`F1 = 0.538` (`R = 0.469`) -> `0.444` (`R = 0.341`, `-9.4` pts)** and `yolox_s` from **`F1 = 0.570` (`R = 0.602`) -> `0.504` (`R = 0.453`, `-6.6` pts)** at `conf >= 0.25, IoU >= 0.50`.
3. **Formatter name typo in `yolox_tiny_config.yaml` (line 51):**
   `formatter.name` currently reads `DetectionXYWHDetectionCenterXYWH2XYXY2XYXYCenterXY` instead of `DetectionCenterXYWH2XYXY`.

### Measured Before / After (`N = 100` COCO `val2017`, `conf >= 0.25`, `IoU >= 0.50`)

| Variant | Shipped `prepare_model.py` | Shipped YAML (`RGB/255` + fixed decode) | Patched `v0.1.0` Mean/Std + Fixed Decode |
|---|---|---|---|
| `yolox_tiny.onnx` (`416`) | `TP=0, FP=2166, F1=0.000` | `TP=262, P=0.636, R=0.341, F1=0.444` | **`TP=360, P=0.633, R=0.469, F1=0.538`** |
| `yolox_s.onnx` (`640`) | `TP=0, FP=3163, F1=0.000` | `TP=348, P=0.568, R=0.453, F1=0.504` | **`TP=462, P=0.542, R=0.602, F1=0.570`** |

### Minimal Verified Fix Snippet (`prepare_model.py`)
```python
# 1. Decode Megvii v0.1.0 raw anchor offsets before letterbox unscaling:
grids, exp_strides = [], []
for st in (8, 16, 32):
    hs, ws = input_h // st, input_w // st
    xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
    g = np.stack((xv, yv), axis=2).reshape(-1, 2)
    grids.append(g)
    exp_strides.append(np.full((g.shape[0], 1), st, dtype=np.float32))
pred[:, :2] = (pred[:, :2] + np.concatenate(grids, axis=0)) * np.concatenate(exp_strides, axis=0)
pred[:, 2:4] = np.exp(np.clip(pred[:, 2:4], -10.0, 10.0)) * np.concatenate(exp_strides, axis=0)

# 2. Match Megvii v0.1.0 training normalization (or point .onnx.link to v0.1.1rc0):
mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
scale = np.array([0.017125, 0.017507, 0.017429], dtype=np.float32)
inp = ((padded.astype(np.float32) - mean) * scale).transpose(2, 0, 1)[None]
```

Full reproducible benchmark and SHA-384 receipts: `https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research/blob/main/docs/TEXAS_INSTRUMENTS_EDGEAI_DATALOG.md`

---

## Draft 2 -- `TexasInstruments/RT-DETRv2-Detection` (HF Discussion Note)

**Title:** Embedded camera-failure audit on `rtdetrv2_s.onnx`: `52%` phantom detections in `[0.25, 0.47]` eliminated cleanly at `>= 0.50` (`+8.8` COCO F1) or via `<0.2 ms` sensor watchdog

**Body:**
Hi Texas Instruments EdgeAI team,

While benchmarking `rtdetrv2_s.onnx` (`od-mh8056`) alongside `YOLO26`, `YOLOX`, and `DETR-R50` on `100` COCO `val2017` images + `50` physical embedded-camera failure frames (`13` lens-cap blackout, `13` glare/fog whiteout, `12` MIPI-CSI dead-lane static, `12` mud/blur occlusion), we observed a clean threshold boundary worth documenting in the model card / deployment config:

- At `score >= 0.25`, `rtdetrv2_s` emitted phantom detections on **`26/50 (52.0%)`** of zero-object camera-failure frames: **`13/13 (100%)`** lens-cap blackouts (`remote`/`sink`, max `0.392`) and **`12/12 (100%)`** MIPI-CSI dead-lane static frames (`pizza`/`dining table`, max `0.470`). By contrast, TI's `yolo26n`, `yolo26s`, and `detr_resnet50` stayed at **`0/50`**.
- **Simple Verified Mitigations (`N = 150`):**
  - Raising the default postprocess threshold to **`score >= 0.50`** eliminates **`26/50 -> 0/50`** dead-camera phantoms while **improving** clean COCO `F1@0.50` from **`0.538 -> 0.626` (`+8.8` pts, precision `0.484 -> 0.701`)**.
  - For high-recall pipelines that must stay at `0.25`, adding a `< 0.2 ms` input-health watchdog (`64x64` pixel `std < 12`, lag-1 spatial autocorrelation `< 0.25`, or mean gradient `< 2.2`) cuts dead-camera phantoms **`26/50 -> 0/50`** with **`0/100`** false triggers on real COCO scenes (`0.0%` recall loss).

Reproducible DataLog & scripts: `https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research/blob/main/docs/TEXAS_INSTRUMENTS_EDGEAI_DATALOG.md`

---

## Draft 3 -- `TexasInstruments/MobileNetV3-Classification` (HF Discussion Note)

**Title:** Static QDQ INT8 calibration note for `mobilenetv3_large.onnx`: per-channel quantization recovers `+25.0 pp` Top-1 accuracy (`54.0% -> 79.0%`) at `6.0 MB`

**Body:**
Hi Texas Instruments EdgeAI team,

During a 6-architecture FP32 vs. static QDQ INT8 comparison across TI's official ImageNet classification repos (`ResNet-50`, `MobileNetV3-Large`, `ConvNeXt-Tiny`, `ViT-B/16`, `DINO-S/16`, `DINOv2-S/14`; `N = 200` ImageNet-1K val images + `32` disjoint calibration images + `100` dead-camera traps), we observed:

- `ResNet-50` (`81.0% -> 81.0%`) and `ConvNeXt-Tiny` (`85.0% -> 85.0%`) held `0.0 pp` accuracy drift under default per-tensor static QDQ INT8, and all 6 FP32 models held **`0/100` (`0/600` total)** dead-camera blind guesses.
- Default per-tensor static QDQ INT8 (`per_channel=False`) dropped `mobilenetv3_large.onnx` (`cl-mh6025`) from **`83.5% -> 54.0% (-29.5 pp)`** (and reduced `DINOv2-S/14` `-6.0 pp`, `DINO-S/16` `-9.0 pp`, `ViT-B/16` `-6.5 pp`).
- Enabling **per-channel static QDQ INT8 (`per_channel=True`)** recovered `mobilenetv3_large.onnx` by **`+25.0 pp` (`54.0% -> 79.0%`)** at `6.0 MB` (vs. `5.8 MB` per-tensor) and recovered `+3.5 pp` on both `DINO-S/16` (`74.0% -> 77.5%`) and `DINOv2-S/14` (`81.5% -> 85.0%`). Adding a note recommending per-channel calibration in the model card / export guide can save edge developers significant debugging time.

Full DataLog & SHA-384 receipts: `https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research/blob/main/docs/TEXAS_INSTRUMENTS_EDGEAI_DATALOG.md`
