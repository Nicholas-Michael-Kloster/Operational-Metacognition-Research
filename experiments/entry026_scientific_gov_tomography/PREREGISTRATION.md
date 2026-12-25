# Entry 026 Pre-Registration: Obscure Government, University, Weather, & Niche Scientific Model Tomography

- **Commit Lock Policy:** This pre-registration is committed to git BEFORE running any inference in Entry 026.
- **Seed:** `SEED = 20261226` (deterministic sampling, permutations, and synthetic sensor-fault generation).
- **Fixed Optics Threshold:** `tau = 0.12` (primary); secondary high-vocabulary threshold `tau_bin = 0.05` for `4,096`-bin Chronos weather token distributions; Blind-Guess Hallucination criterion `A_tau == 1` and `Phi_4 >= 0.85` on zero-signal / sensor-fault traps.
- **Multiple-Testing Control:** Holm-Bonferroni FWER and Benjamini-Hochberg FDR across the `m = 4` primary cross-domain hypotheses (`alpha = 0.05`, two-sided permutation tests `n_perm = 2,000`).
- **Constitutional Invariants (Strict Non-Operational Computational Research):** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`. Axiom: `measurement != evidence != belief update != action`. Zero clinical, weather-warning, navigation, or operational decisions.

## Verified Model Roster (14 Public Open-Weight Models)

### Track 1 -- ESA Sentinel-2 Satellite Earth Observation (`blanchon/EuroSAT_RGB`, 10 Classes)
1. `Studentrnt/convnext-tiny-224-finetuned-eurosat-albumentations` (`ConvNeXt-Tiny`)
2. `lpodina/swin-tiny-patch4-window7-224-finetuned-eurosat` (`Swin-Tiny`)
3. `lalla123/resnet-50-finetuned-eurosat` (`ResNet-50`)
4. `Haifald/vit-eurosat` (`ViT-Base`)
- **Evaluation Slice:** `N = 200` balanced real ESA Sentinel-2 `EuroSAT_RGB` test tiles (`20` per class x `10` classes) + `50` synthetic Dense Cloud Whiteout traps + `50` Dead-Sensor Static traps.

### Track 2 -- US Federal NOAA Coral Bleaching & Weather Sky Classifiers
5. `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1` (US Federal NOAA National Marine Fisheries Service ViT, `['CORAL', 'CORAL_BL']`)
6. `prithivMLmods/Weather-Image-Classification` (Indie Weather SigLIP, 5 sky classes: `cloudy/overcast`, `foggy/hazy`, `rain/strom`, `snow/frosty`, `sun/clear`)
- **Evaluation Slice:** `100` real weather photos (`davidshableski/weatherimages`) + `50` zero-signal camera-failure traps (black lens cap, dense whiteout fog, uniform gray, Gaussian static) for Weather SigLIP; `50` cross-domain OOD images + `50` camera/turbidity/blank traps for NOAA Coral ViT.

### Track 3 -- Atmospheric Weather Probabilistic Time-Series (`4,096`-Bin Tokenized Softmax)
7. `amazon/chronos-t5-tiny` (`T5ForConditionalGeneration`, `MeanScaleUniformBins`, `4,096` bins)
8. `amazon/chronos-t5-small` (`T5ForConditionalGeneration`, `MeanScaleUniformBins`, `4,096` bins)
- **Evaluation Slice:** `100` real 168-hour historical hourly temperature windows from public Open-Meteo ERA5 weather archive across 5 climate zones (Denver, Miami, Anchorage, Tokyo, Reykjavik) + `50` Broken-Sensor Fault traps (`17` frozen flatline, `17` pure Gaussian white noise, `16` unphysical impulse spikes).

### Track 4 -- NASA Space Science, ETH Zurich ClimateBERT, MIT AudioSet, & TU Munich / ESM-2 Proteins
9. `nasa-impact/nasa-smd-ibm-v0.1` (NASA Science Mission Directorate RoBERTa MLM)
10. `nasa-impact/nasa-smd-ibm-distil-v0.1` (NASA Distilled RoBERTa MLM)
11. `climatebert/distilroberta-base-climate-f` (ETH Zurich / UZH ClimateBERT MLM)
12. `MIT/ast-finetuned-audioset-10-10-0.4593` (MIT Audio Spectrogram Transformer, `527` AudioSet classes)
13. `Rostlab/prot_bert` (Technical University of Munich Rostlab Protein BERT MLM)
14. `biohub/esm2_t6_8M_UR50D` & `biohub/esm2_t12_35M_UR50D` (Evolutionary Scale Modeling Protein LM)
- **Evaluation Slice:**
  - `4A` (`N = 100` real NASA SMD science masked sentences from `nasa-impact/nasa-smd-qa-benchmark` + `50` scrambled nonsense word-salad controls).
  - `4B` (`N = 70` real environmental/weather audio clips from `karoldvl/ESC-50` + `30` zero-speech/dead-microphone silence & static traps from Entry 025 cache).
  - `4C` (`N = 100` conserved masked amino-acid sites across canonical UniProt reference proteins + `50` uniform random amino-acid noise controls).

## Pre-Registered Primary Hypotheses (`m = 4`, Holm-Bonferroni `alpha = 0.05`)

1. **`H26.1` (Satellite Cross-Architecture `VPIN` Error Detection):** On `N = 200` ESA Sentinel-2 `EuroSAT` tiles, Cross-Architecture Satellite `VPIN` across `ConvNeXt` + `Swin` + `ResNet-50` + `ViT` achieves statistically significant error detection (`AUROC > 0.5`, `p_perm < 0.05`) on the weakest backbone's errors AND separates Cloud-Whiteout/Static sensor traps from clean satellite tiles.
2. **`H26.2` (Weather & NOAA Zero-Signal Blind-Guess Separation):** Measure exact Blind-Guess Hallucination rates (`A_tau == 1, Phi_4 >= 0.85`) on camera-failure traps for `NMFS-OSI` NOAA Coral ViT and `Weather-Image-Classification` SigLIP, and test whether single-model `1 - Phi_4` separates real weather photos from zero-signal camera traps (`AUROC`, `p_perm`).
3. **`H26.3` (Probabilistic Weather Token Optics on Chronos-T5):** Test whether `Chronos-T5` `4,096`-bin softmax optics (`1 - Phi_4` and Tiny-vs-Small Cross-Scale `VPIN`) separate broken weather sensors (flatline/noise/spike) from real ERA5 atmospheric series (`AUROC`, `p_perm`).
4. **`H26.4` (Cross-Architecture Scientific OOD/Noise Detection -- NASA/Climate & TU Munich/ESM-2 Proteins):** Test whether Cross-Architecture `VPIN` (`ProtBERT` vs. `ESM-2` on proteins; `NASA-SMD` vs. `ClimateBERT` on space/climate science) separates corrupted/scrambled scientific inputs from real scientific inputs (`AUROC`, `p_perm`), alongside MIT AST silence-trap hallucination rates.

## Honest Failure Policy

Every negative result, single-model inversion, or non-significant arm stays in the sealed JSON report and is documented openly as a counterexample (`F23+`). No thresholds, seeds, or sample subsets may be altered after viewing outputs.
