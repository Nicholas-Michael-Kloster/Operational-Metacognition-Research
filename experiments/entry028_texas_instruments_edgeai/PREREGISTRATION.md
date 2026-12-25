# Entry 028 Pre-Registration: Texas Instruments EdgeAI ModelZoo Probability Tomography & INT8 Calibration Dyno

- **Commit Lock Policy:** This pre-registration, model preparation utility, tomography runner, and offline unit test suite are committed to git BEFORE executing any benchmark inference in Entry 028.
- **Seed:** `SEED = 20261228` (deterministic dataset sampling, permutations, INT8 calibration split, and synthetic camera-fault generation).
- **Fixed Optics Threshold:** `tau = 0.12` (primary); Blind-Guess Hallucination criterion `A_tau == 1` and `Phi_4 >= 0.85` on zero-signal embedded camera traps; Phantom Obstacle criterion `score >= 0.25` (primary) and `score >= 0.50` (high-confidence) on zero-object embedded camera traps; IoU match threshold `IoU >= 0.50`.
- **Multiple-Testing Control:** Holm-Bonferroni FWER and Benjamini-Hochberg FDR across the `m = 4` pre-registered primary hypotheses (`alpha = 0.05`, two-sided permutation tests `n_perm = 2,000`, exact binomial McNemar where paired binary).
- **Constitutional Invariants (Strict Non-Operational Computational Research):** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`. Axiom: `measurement != evidence != belief update != action`. Independent open-science computational audit only; zero automotive safety certification, zero ASIL/ISO-26262 claims, and zero vehicle, robotic, or flight control actuation.

## Complete 16-Repository Official `TexasInstruments` Hugging Face Scope

Target hardware context: TI Sitara `AM62A`, `AM68A`, `AM69A`, and Jacinto `TDA4VM` EdgeAI vision processors (C7x-MMA NPU). All raw ONNX weights, calibration images, and third-party validation JPEGs are cached strictly in local temporary scratch (`/tmp/ti_edgeai_onnx_cache/`) and NEVER committed to git.

### Track 1 -- TI EdgeAI Image Classification Zoo (`6` Official TI Repos, FP32 ONNX, ImageNet-1K `1,000` Classes)
1. `ti_resnet50` (`TexasInstruments/ResNet-Classification`, `resnet50-v1.onnx`, TI `cl-mh6001`, direct `.onnx.link`, `resize=256, crop=224`)
2. `ti_mobilenetv3` (`TexasInstruments/MobileNetV3-Classification`, `mobilenetv3_large.onnx`, TI `cl-mh6025`, torchvision export, `resize=256, crop=224`)
3. `ti_convnext_tiny` (`TexasInstruments/ConvNeXt-Classification`, `convnext_tiny.onnx`, TI `cl-mh6034`, torchvision export, `resize=236, crop=224`)
4. `ti_vit_b16` (`TexasInstruments/ViT-Classification`, `vit_b_16.onnx`, TI `cl-mh6030`, torchvision export, `resize=256, crop=224`)
5. `ti_dino_vits16` (`TexasInstruments/DINO-Classification`, `dino_vits16.onnx`, TI `cl-mh6016`, PyTorch Hub `facebookresearch/dino` + linear head export, `resize=256, crop=224`)
6. `ti_dinov2_vits14` (`TexasInstruments/DINOv2-Classification`, `dinov2_vits14_lc.onnx`, TI `cl-mh6010`, PyTorch Hub `facebookresearch/dinov2` linear-classifier export, `resize=256, crop=224`)

- **Evaluation Slice (`N = 300` probes x `6` models = `1,800` FP32 ONNX inferences):**
  - `200` untouched real ImageNet-1K validation images (`Multimodal-Fatima/Imagenet1k_sample_validation`, `validation` split, stratified deterministic sample `SEED = 20261228`, disjoint from the 32-image INT8 calibration set).
  - `100` Embedded Camera-Failure Traps (`25` Lens-Cap Blackout, `25` Fog/Headlight Whiteout, `25` MIPI-CSI Dead-Sensor Static, `25` Mud/Occlusion Blur).

### Track 2 -- TI EdgeAI Object Detection Zoo (`6` Executable ONNX Detectors across `4` TI Repos & `4` Distinct Detector Paradigms, COCO `80` Classes)
7. `ti_yolo26n` (`TexasInstruments/YOLO26-Detection`, `yolo26n.onnx`, TI `od-mh8015`, direct `.onnx.link`, `640x640`, native NMS-free end-to-end YOLO)
8. `ti_yolo26s` (`TexasInstruments/YOLO26-Detection`, `yolo26s.onnx`, TI `od-mh8016`, direct `.onnx.link`, `640x640`, native NMS-free end-to-end YOLO)
9. `ti_yolox_tiny` (`TexasInstruments/YOLOX-Detection`, `yolox_tiny.onnx`, TI `od-mh8010`, direct `.onnx.link`, `416x416`, anchor-free decoupled-head CNN)
10. `ti_yolox_s` (`TexasInstruments/YOLOX-Detection`, `yolox_s.onnx`, TI `od-mh8011`, direct `.onnx.link`, `640x640`, anchor-free decoupled-head CNN)
11. `ti_detr_r50` (`TexasInstruments/DETR-Detection`, `detr_resnet50.onnx`, TI `od-mh8045`, `facebook/detr-resnet-50` ONNX export, `800x800`, End-to-End Detection Transformer)
12. `ti_rtdetrv2_s` (`TexasInstruments/RT-DETRv2-Detection`, `rtdetrv2_s.onnx`, TI `od-mh8056`, `PekingU/rtdetr_v2_r18vd` ONNX export, `640x640`, Hybrid Real-Time Detection Transformer)

- **Cataloged Remaining `6` TI Detection Repos (`16/16` Full Catalog Scope):** `RTMDet-Detection` (OpenMMLab `mmdet`/`mmcv` `.pth` export dependency), `YOLOv8-Detection` & `YOLO11-Detection` (Ultralytics AGPL `.pt` export dependency), `DEIMv2-Detection`, `RF-DETR-Detection`, and `Deformable-DETR-Detection` (external repo/package export boundaries) are profiled transparently in the sealed report and TI EdgeAI DataLog with official TI `model_id` and preprocessing specs.
- **Evaluation Slice (`N = 150` probes x `6` detectors = `900` ONNX inferences):**
  - `100` untouched real COCO `val2017` images (`merve/coco` `instances_val2017.json`, `>= 1` ground-truth object per image, deterministic sample `SEED = 20261228`).
  - `50` Zero-Object Embedded Camera-Failure Traps (`13` Lens-Cap Blackout, `13` Fog/Headlight Whiteout, `12` MIPI-CSI Dead-Sensor Static, `12` Uniform Mud/Blank Wall).

### Track 3 -- TI Edge INT8 Quantization Calibration Dyno (FP32 vs. INT8 ONNX across all `6` Track 1 TI Classifiers)
- Static QDQ INT8 calibration (`onnxruntime.quantization.quantize_static` with `QDQ` format on `32` strictly disjoint ImageNet validation calibration images; automatic transparent fallback to `quantize_dynamic` only if an op fails static calibration, logged verbatim per model) evaluated on the exact same `N = 300` Track 1 probes (`1,800` INT8 ONNX inferences; **`4,500` total ONNX inferences** across Tracks 1-3).

## Pre-Registered Primary Hypotheses (`m = 4`, Holm-Bonferroni `alpha = 0.05`)

1. **`H28.1` (TI Classification Cross-Architecture `VPIN`, `N = 200` Real ImageNet-1K):** Zero-label Cross-Architecture TI `VPIN` across the `6` TI classification families (3 CNNs + 3 ViTs) achieves statistically significant error detection (`AUROC > 0.5`, `p_perm < 0.05`) on the weakest TI backbone's errors and is compared honestly against native `1 - Phi_4`.
2. **`H28.2` (TI Embedded Camera-Trap Blind-Guess & Dead-Sensor Separation, `N = 100` Traps + `200` Real):** Measure exact Blind-Guess Hallucination rates (`A_0.12 == 1, Phi_4 >= 0.85`) across all `6` TI classifiers on Blackout, Whiteout, MIPI Static, and Mud/Blur traps, testing whether Cross-Architecture Mean JS separates camera-failure traps from real scenes (`AUROC > 0.5`, `p_perm < 0.05`) and comparing CNN vs. Transformer blind-guess rates (`exact McNemar`).
3. **`H28.3` (TI Object Detection Phantom-Obstacle Audit & IoU-Matched Detection `VPIN`, `N = 150`):** Measure exact Phantom Obstacle Hallucination rates (`score >= 0.25` and `score >= 0.50`) on zero-object camera traps across `YOLO26`, `YOLOX`, `DETR`, and `RT-DETRv2`, and test whether IoU-matched Cross-Architecture Detection `VPIN` separates false/phantom detections from true COCO objects (`AUROC > 0.5`, `p_perm < 0.05`) compared against native `1 - score`.
4. **`H28.4` (FP32 vs. INT8 Edge Quantization Calibration Shift, `6` TI Classifiers):** Test whether INT8 ONNX quantization induces a statistically significant shift in `Phi_4` calibration (`mean(Phi_4_int8 - Phi_4_fp32)`, paired permutation test) or camera-trap blind-guess rate (`exact McNemar`) relative to FP32 ONNX across TI's classification zoo.

## Honest Failure Policy

Every null result, single-model inversion, quantization degradation, or clean pass (including models showing `0%` phantom obstacles or `0%` blind guesses) stays verbatim in the sealed JSON report and is logged openly as a finding or counterexample (`F26+`). No thresholds, seeds, calibration sets, or sample subsets may be altered after viewing outputs.
