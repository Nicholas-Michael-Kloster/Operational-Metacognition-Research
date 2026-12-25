# Texas Instruments EdgeAI ModelZoo DataLog (Entry 028 & 028B)

Nuclide Research audited **18 executable ONNX checkpoints** (`12` FP32 + `6` static QDQ INT8) plus `8` INT8 repair ablations across **10 official `TexasInstruments` Hugging Face repositories**, cataloging all **16/16** TI EdgeAI ModelZoo repositories targeting Sitara `AM62A`, `AM68A`, `AM69A`, and Jacinto `TDA4VM` vision processors. All **4/4** pre-registered Holm-Bonferroni hypotheses passed at `p_holm = 0.0020` across `4,500` primary ONNX inferences (`SHA-384: 5c35c3b2...`) and `3,000+` fix-ablation inferences (`SHA-384: 90e74d6a...`), streamed live into **GEM `v2.4.0`**.

> **Constitutional & Engineering Scope:** Independent open-science computational research only (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`). `measurement != evidence != belief update != action`. Zero automotive safety certification, zero ASIL/ISO-26262 claims, and zero vehicle or robotic actuation. All raw ONNX weights and third-party datasets stay outside git in local temporary cache.

---

## 1. Pre-Registered Scorecard (`m = 4`, Holm-Bonferroni `alpha = 0.05`, `SEED = 20261228`)

| ID | Pre-Registered Hypothesis | Measured Metric | Baseline Comparison | Raw `p` | Holm `p` | Verdict |
|---|---|---|---|---:|---:|---|
| **`H28.1`** | Cross-Arch TI `VPIN` on weakest classifier (`ResNet-50`, `N = 200` ImageNet-1K) | **`0.9475` AUROC** | Native `1 - Phi_4`: `0.8892` (`+5.83` pts) | `0.0005` | **`0.0020`** | **PASS** |
| **`H28.2`** | Dead-camera trap vs. real-scene separation via Cross-Arch Pairwise JS (`N = 300`) | **`0.8488` AUROC** | CNN vs. ViT blind-guess McNemar `p = 1.0000` (`0/600` FP32) | `0.0005` | **`0.0020`** | **PASS** |
| **`H28.3`** | Pooled IoU-matched Cross-Arch Detection `VPIN` (`3,939` boxes across `6` detectors) | **`0.8752` AUROC** | Native `1 - score`: `0.7780` (`+9.72` pts) | `0.0005` | **`0.0020`** | **PASS** |
| **`H28.4`** | Static QDQ INT8 vs. FP32 clean `Phi_4` shift across all `6` TI classifiers (`1,200` pairs) | **`-0.1196` Delta `Phi_4`** | Paired trap blind-guess McNemar `p = 1.0000` | `0.0005` | **`0.0020`** | **PASS** |

---

## 2. Track 1 -- TI Image Classification Zoo (FP32 ONNX, `N = 200` ImageNet-1K + `100` Camera Traps)

Every TI classification model ran with exact TI `*_config.yaml` ImageNet RGB NCHW preprocessing (`mean = [123.675, 116.28, 103.53]`, `scale = [0.017125, 0.017507, 0.017429]`, `224x224` crop). Traps spanned `25` lens-cap blackouts, `25` fog/glare whiteouts, `25` MIPI-CSI dead-lane static frames, and `25` uniform mud/blur occlusions.

| TI Repo & Model ID | Family | Target Hardware & Typical Deployment | Clean Top-1 Acc | Native `1-Phi_4` AUROC | Cross-Arch `VPIN` AUROC | Clean -> Trap `Phi_4` | Trap Blind Guesses (`>=0.85`) | CPU ms |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [`ResNet-Classification`](https://huggingface.co/TexasInstruments/ResNet-Classification) (`cl-mh6001`) | Residual CNN | Sitara `AM62A/AM68A/TDA4VM` optical inspection | `81.0%` (`162/200`) | `0.8892` | **`0.9475`** | `0.830 -> 0.196` | `0 / 100` | `69.0` |
| [`MobileNetV3-Classification`](https://huggingface.co/TexasInstruments/MobileNetV3-Classification) (`cl-mh6025`) | Depthwise CNN | Low-wattage `AM62A` smart cameras & retail | `83.5%` (`167/200`) | `0.8697` | **`0.9341`** | `0.619 -> 0.117` | `0 / 100` | `7.3` |
| [`ConvNeXt-Classification`](https://huggingface.co/TexasInstruments/ConvNeXt-Classification) (`cl-mh6034`) | Modern ConvNet | `AM68A/AM69A` conveyor sorting & defect QA | `85.0%` (`170/200`) | `0.8571` | **`0.9206`** | `0.629 -> 0.096` | `0 / 100` | `102.4` |
| [`ViT-Classification`](https://huggingface.co/TexasInstruments/ViT-Classification) (`cl-mh6030`) | Pure ViT | `AM68A/AM69A` global scene classification | `86.0%` (`172/200`) | `0.8816` | **`0.9126`** | `0.805 -> 0.095` | `0 / 100` | `375.5` |
| [`DINO-Classification`](https://huggingface.co/TexasInstruments/DINO-Classification) (`cl-mh6016`) | SSL ViT + Linear | `AM68A/AM69A` self-supervised edge features | `83.0%` (`166/200`) | `0.8804` | **`0.9330`** | `0.841 -> 0.121` | `0 / 100` | `108.2` |
| [`DINOv2-Classification`](https://huggingface.co/TexasInstruments/DINOv2-Classification) (`cl-mh6010`) | Foundation ViT | `AM69A/TDA4VM` generalist scene embeddings | **`87.5%`** (`175/200`) | `0.8551` | **`0.8800`** | `0.881 -> 0.165` | `0 / 100` | `154.0` |

**Key Structural Law (`1,000`-Class vs. Small-Head Blind Guesses):** In Entry 025 and Entry 026, narrow fine-tuned heads (`2`-class MedGemma `91.5%`, `5`-class Weather SigLIP `68.0%`, `10`-class EuroSAT ViT/Swin `100.0%`) emitted ultra-sharp blind guesses on blank frames. Across TI's `1,000`-class ImageNet zoo, **all 6 FP32 architectures stayed at `0/100` (`0/600` total)** blind guesses (`trap_vs_clean` native AUROC `0.9673-0.9997`), showing that narrow-head fine-tuning is a primary amplifier of dead-sensor saturation. Even so, Cross-Architecture `VPIN` beat single-model `1 - Phi_4` on **every single classifier (`6/6`)** by `+2.49` to `+6.44` AUROC points.

---

## 3. Track 2 -- TI Object Detection Zoo (`N = 100` Untouched COCO `val2017` + `50` Zero-Object Traps)

Six ONNX detectors across four distinct paradigms ran on `100` untouched COCO `val2017` scenes (`768` ground-truth objects) and `50` zero-object physical camera traps (`13` blackout, `13` whiteout, `12` MIPI static, `12` mud blur). `ti_yolox_tiny` and `ti_yolox_s` ran under their true Megvii `v0.1.0` RGB ImageNet normalization (with TI's shipped YAML/script bugs benchmarked separately in Section 5).

| TI Repo & Model ID | Paradigm | Input | Clean `P@0.50` | Clean `R@0.50` | Clean `F1@0.50` | Trap Phantom `@0.25` | Trap Phantom `@0.50` | Top Phantom Classes | Det `VPIN` AUROC (vs. Native) | CPU ms |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| [`YOLO26-Detection`](https://huggingface.co/TexasInstruments/YOLO26-Detection) (`od-mh8015`, `yolo26n`) | NMS-Free YOLO | `640` | `0.731` | `0.418` | `0.532` | **`0/50`** (`0` box) | **`0/50`** | none | **`0.8111`** (`0.7850`) | `75.0` |
| [`YOLO26-Detection`](https://huggingface.co/TexasInstruments/YOLO26-Detection) (`od-mh8016`, `yolo26s`) | NMS-Free YOLO | `640` | **`0.752`** | `0.536` | **`0.626`** | **`0/50`** (`0` box) | **`0/50`** | none | `0.8133` (`0.8502`) | `218.5` |
| [`YOLOX-Detection`](https://huggingface.co/TexasInstruments/YOLOX-Detection) (`od-mh8010`, `yolox_tiny`*) | Anchor-Free CNN | `416` | `0.655` | `0.448` | `0.532` | `1/50` (`1` box) | **`0/50`** | `dining table` (`1`) | **`0.8847`** (`0.7946`) | `88.0` |
| [`YOLOX-Detection`](https://huggingface.co/TexasInstruments/YOLOX-Detection) (`od-mh8011`, `yolox_s`*) | Anchor-Free CNN | `640` | `0.667` | `0.540` | `0.597` | `10/50` (`10` box) | **`0/50`** | `umbrella` (`10`) | **`0.8748`** (`0.8169`) | `274.0` |
| [`DETR-Detection`](https://huggingface.co/TexasInstruments/DETR-Detection) (`od-mh8045`, `detr_r50`) | End-to-End DETR | `800` | `0.523` | `0.551` | `0.537` | **`0/50`** (`0` box) | **`0/50`** | none | `0.8783` (`0.8918`) | `1293.0` |
| [`RT-DETRv2-Detection`](https://huggingface.co/TexasInstruments/RT-DETRv2-Detection) (`od-mh8056`, `rtdetrv2_s`) | Hybrid RT-DETR | `640` | `0.484` | **`0.604`** | `0.538` | **`26/50`** (`28` box) | **`0/50`** | `pizza` (`12`), `remote` (`7`), `sink` (`7`) | `0.8846` (`0.9085`) | `590.8` |

*\*Patched `v0.1.0` RGB ImageNet normalization + grid/exp decode; see Section 5 for TI's shipped YAML/script comparison.*

**Where TI Models Excel:** `YOLO26s` (`od-mh8016`) led the entire zoo with **`F1 = 0.626`**, **`0.752` precision**, and **`0/50`** dead-camera phantoms (`max_trap_score = 0.000`). Both `YOLO26n` and `DETR-R50` also held **`0/50`** phantoms. Pooled across all `3,939` bounding boxes (`1,560` false positives/phantoms), IoU-matched Cross-Architecture Detection `VPIN` beat native `1 - score` by **`+9.72` AUROC points** (`0.8752` vs. `0.7780`, Holm `p = 0.0020`).

---

## 4. Track 3 & 3B -- Edge FP32 vs. Static QDQ INT8 Quantization Dyno & Verified Recovery

All `6` Track 1 classifiers were quantized via ONNX Runtime static QDQ INT8 calibrated on `32` strictly disjoint ImageNet validation images (mirroring TI TIDL C7x-MMA calibration). Track 3B tested two fixes on the `4` degraded models: **Per-Channel QDQ INT8 (`per_channel=True`)** and **Mixed-Precision Sensitive-Layer Exclusion**.

| TI Classifier | FP32 Acc (`Phi_4`, MB) | Per-Tensor INT8 (`Phi_4`, MB) | Per-Channel INT8 Fix (`Phi_4`, MB) | Mixed-Exclusion INT8 (`Phi_4`, MB) | Per-Channel Recovery |
|---|---|---|---|---|---|
| `ti_resnet50` | `81.0%` (`0.830`, `102.6 MB`) | **`81.0%`** (`0.821`, `25.8 MB`) | *(already `0.0 pp` drift)* | *(already `0.0 pp` drift)* | Rock-solid |
| `ti_convnext_tiny` | `85.0%` (`0.629`, `114.4 MB`) | **`85.0%`** (`0.545`, `29.2 MB`) | *(already `0.0 pp` drift)* | *(already `0.0 pp` drift)* | Accuracy intact (`-0.084` `Phi_4` warning) |
| `ti_mobilenetv3` | `83.5%` (`0.619`, `21.9 MB`) | **`54.0%`** (`0.327`, `5.8 MB`, **`-29.5 pp`**) | **`79.0%`** (`0.541`, `6.0 MB`) | `51.5%` (`0.350`, `13.7 MB`) | **`+25.0 pp`** at `+0.2 MB` |
| `ti_vit_b16` | `86.0%` (`0.805`, `346.5 MB`) | `79.5%` (`0.599`, `87.6 MB`, `-6.5 pp`) | **`80.0%`** (`0.613`, `88.1 MB`) | `79.5%` (`0.616`, `104.5 MB`) | `+0.5 pp` (`-0.192` `Phi_4` residual) |
| `ti_dino_vits16` | `83.0%` (`0.841`, `92.9 MB`) | `74.0%` (`0.783`, `23.8 MB`, `-9.0 pp`) | **`77.5%`** (`0.791`, `24.3 MB`) | `77.5%` (`0.795`, `52.4 MB`) | **`+3.5 pp`** at `+0.5 MB` |
| `ti_dinov2_vits14` | `87.5%` (`0.881`, `96.0 MB`) | `81.5%` (`0.813`, `24.2 MB`, `-6.0 pp`) | **`85.0%`** (`0.817`, `24.7 MB`) | `82.5%` (`0.826`, `53.7 MB`) | **`+3.5 pp`** at `+0.5 MB` |

**Zero-Label Quantization Damage Radar:** Without a single ground-truth label, `Delta Phi_4` flagged the `MobileNetV3-Large` quantization cliff (`-0.2928`, `p = 0.0005`), tracked its Per-Channel recovery (`0.327 -> 0.541`, `+25.0 pp` accuracy), and immediately caught the mixed-exclusion regression (`51.5%`, `Phi_4 -> 0.350`).

---

## 5. Verified Upstream Fixes (`Entry 028B`, `SHA-384: 90e74d6a...`)

### Fix 1: Three Reproducible Bugs in `TexasInstruments/YOLOX-Detection` (`N = 100` COCO `val2017`)

| Model | TI Shipped `prepare_model.py` (No Grid/Exp) | TI Shipped `yolox_*_config.yaml` (`RGB/255` No Norm) | Patched `v0.1.0` RGB ImageNet Norm + Grid/Exp |
|---|---|---|---|
| `yolox_tiny.onnx` (`416`) | `TP=0, FP=2166, F1=0.000` | `TP=262, R=0.341, F1=0.444` | **`TP=360, R=0.469, F1=0.538` (`+9.4` F1 pts)** |
| `yolox_s.onnx` (`640`) | `TP=0, FP=3163, F1=0.000` | `TP=348, R=0.453, F1=0.504` | **`TP=462, R=0.602, F1=0.570` (`+6.6` F1 pts)** |

*(Additionally, `yolox_tiny_config.yaml` line 51 contains a broken formatter string: `DetectionXYWHDetectionCenterXYWH2XYXY2XYXYCenterXY` instead of `DetectionCenterXYWH2XYXY`.)*

### Fix 2: `TexasInstruments/RT-DETRv2-Detection` Dead-Camera Phantom Mitigation (`N = 150`)

| Mitigation Strategy | Clean `P@0.50` | Clean `R@0.50` | Clean `F1@0.50` | Dead-Camera Phantoms (`N=50`) | Clean Watchdog False Triggers |
|---|---:|---:|---:|---:|---:|
| Raw `score >= 0.25` (baseline) | `0.484` | `0.604` | `0.538` | `26/50` (`28` boxes) | n/a |
| Confidence floor `score >= 0.50` | **`0.701`** | `0.566` | **`0.626`** (`+8.8` pts) | **`0/50`** (`0` boxes) | n/a |
| Cross-Arch Detection `VPIN <= 0.75` (`0.25` base) | `0.688` | `0.559` | **`0.616`** (`+7.8` pts) | **`0/50`** (`0` boxes) | n/a |
| `<0.2 ms` Pure-NumPy Sensor Watchdog (`0.25` base) | `0.484` | **`0.604`** | `0.538` (`0%` recall loss) | **`0/50`** (`0` boxes) | **`0 / 100`** |

---

## 6. Documented Counterexamples (`F26-F27`) & Full `16/16` TI Repo Catalog

- **`F26` (`MobileNetV3` Per-Tensor Static INT8 Cliff & `RT-DETRv2` `[0.25, 0.47]` Dead-Camera Band):** Per-tensor static QDQ INT8 crashes `MobileNetV3-Large` by `-29.5 pp` (`83.5% -> 54.0%`, `86/200` flips, `Phi_4` `0.619 -> 0.327`); fixed to `79.0%` (`+25.0 pp`) via Per-Channel QDQ INT8. `RT-DETRv2-S` emits `26/50` dead-camera phantoms (`13/13` blackout, `12/12` MIPI static) strictly below `0.50`; cut to `0/50` via `0.50` floor, Detection `VPIN`, or `<0.2 ms` sensor watchdog.
- **`F27` (Naive ORT QDQ Node-Exclusion Scale-Chain Break):** Excluding depthwise convolutions and `HardSwish` inside ORT QDQ (`35` nodes) degraded `MobileNetV3` from `79.0% -> 51.5%` (`Phi_4` `0.541 -> 0.350`, `13.7 MB`) and degraded `DINOv2` from `85.0% -> 82.5%` (`53.7 MB`) due to broken requantization scale chains -- caught automatically with zero labels by `Phi_4`.

### Complete `16/16` Official `TexasInstruments` Hugging Face ModelZoo Inventory

| # | Official TI HF Repo | Task | TI Model ID(s) | Entry 028 Execution Status |
|---:|---|---|---|---|
| 1 | `TexasInstruments/ResNet-Classification` | ImageNet-1K | `cl-mh6001` | Executed FP32 + INT8 (`600` runs) |
| 2 | `TexasInstruments/MobileNetV3-Classification` | ImageNet-1K | `cl-mh6025` | Executed FP32 + INT8 + 2 Fix Ablations (`1,200` runs) |
| 3 | `TexasInstruments/ConvNeXt-Classification` | ImageNet-1K | `cl-mh6034` | Executed FP32 + INT8 (`600` runs) |
| 4 | `TexasInstruments/ViT-Classification` | ImageNet-1K | `cl-mh6030` | Executed FP32 + INT8 + 2 Fix Ablations (`1,200` runs) |
| 5 | `TexasInstruments/DINO-Classification` | ImageNet-1K | `cl-mh6016` | Executed FP32 + INT8 + 2 Fix Ablations (`1,200` runs) |
| 6 | `TexasInstruments/DINOv2-Classification` | ImageNet-1K | `cl-mh6010` | Executed FP32 + INT8 + 2 Fix Ablations (`1,200` runs) |
| 7 | `TexasInstruments/YOLO26-Detection` | COCO-80 | `od-mh8015`, `od-mh8016` | Executed `yolo26n` & `yolo26s` (`300` runs) |
| 8 | `TexasInstruments/YOLOX-Detection` | COCO-80 | `od-mh8010`, `od-mh8011` | Executed `yolox_tiny` & `yolox_s` + 3-way Fix Audit (`900` runs) |
| 9 | `TexasInstruments/DETR-Detection` | COCO-80 | `od-mh8045` | Executed `detr_resnet50` (`150` runs) |
| 10 | `TexasInstruments/RT-DETRv2-Detection` | COCO-80 | `od-mh8056` | Executed `rtdetrv2_s` + 5-way Phantom Mitigation (`150` runs) |
| 11 | `TexasInstruments/RTMDet-Detection` | COCO-80 | `od-mh8020`, `od-mh8021` | Cataloged (OpenMMLab `.pth` requires `mmdet`/`mmcv`) |
| 12 | `TexasInstruments/YOLOv8-Detection` | COCO-80 | `od-mh8000`, `od-mh8002` | Cataloged (requires external Ultralytics AGPL `.pt` export) |
| 13 | `TexasInstruments/YOLO11-Detection` | COCO-80 | `od-mh8012`, `od-mh8013` | Cataloged (TI `.onnx.link` points to Ultralytics `.pt`) |
| 14 | `TexasInstruments/DEIMv2-Detection` | COCO-80 | `od-mh8069`, `od-mh8070` | Cataloged (requires external Intellindust DEIMv2 repo clone) |
| 15 | `TexasInstruments/RF-DETR-Detection` | COCO-80 | `od-mh8062`, `od-mh8064` | Cataloged (requires external `rfdetr` package exporter) |
| 16 | `TexasInstruments/Deformable-DETR-Detection` | COCO-80 | `od-mh8049` | Cataloged (requires external `fundamentalvision` custom ops) |
