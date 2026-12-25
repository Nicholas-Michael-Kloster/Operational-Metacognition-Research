# Real-World Scientific & Public-Sector AI Field Guide (15 Entry 026 Models Across 6 Domains)

This guide organizes all `15` public scientific, government, university, satellite, weather, audio, and protein checkpoints evaluated in **Operational Metacognition Research Entry 026** (`1,100` probes, `2,750` inferences, `SHA-384: 9052b54ef58f0bc5...`) by **who built them**, **where they are used in the real world**, **what fails silently**, and **what GEM measured**.

> **Constitutional Research Scope:** Every real-world deployment context below documents the upstream model's published research or public-sector domain. All Nuclide Research and GEM evaluations operate strictly under non-clinical, non-operational computational research boundaries (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).

---

## 1. Government & Federal Agencies (3 Checkpoints)

### 1.1 `NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`
- **Built By:** US Federal NOAA National Marine Fisheries Service (Pacific Islands Fisheries Science Center, Ecosystem Sciences Division)
- **Hugging Face:** `https://huggingface.co/NMFS-OSI/noaa-esd-coral-bleaching-vit-classifier-v1`
- **Where It Is Used:** Automated triage of underwater diver and towed-camera benthic reef surveys across Pacific marine monuments to monitor coral bleaching (`CORAL` vs `CORAL_BL`).
- **What Breaks Silently:** Turbid water, lens obstructions, dark camera failures, and non-reef frames still force a binary classification unless gated externally.
- **What GEM Measured (Entry 026 Track 2):** Emitted `10.0%` (`5/50`) blind guesses on camera/turbidity traps (mean `Phi_4 = 0.7810`, predicting `47 CORAL` and `3 CORAL_BL`) and `22.0%` (`11/50`) blind guesses on non-coral satellite out-of-domain frames.

### 1.2 `nasa-impact/nasa-smd-ibm-v0.1`
- **Built By:** NASA Science Mission Directorate (IMPACT) and IBM Research
- **Hugging Face:** `https://huggingface.co/nasa-impact/nasa-smd-ibm-v0.1`
- **Where It Is Used:** Scientific literature retrieval, mission-report question answering, and metadata indexing across NASA Earth Science, Planetary Science, Heliophysics, Astrophysics, and Biological & Physical Sciences archives.
- **What Breaks Silently:** Corrupted OCR text, malformed metadata fragments, or scrambled technical terms can silently poison search embeddings if not filtered by token sharpness.
- **What GEM Measured (Entry 026 Track 4A):** Achieved `33.0%` masked NASA science QA recovery (`N = 100`) and separated real NASA science sentences from scrambled word-salad controls (`N = 50`) at **`0.8096 AUROC`** (`p = 0.0005`, `AURC 0.1410`) via single-model `1 - Phi_4`.

### 1.3 `nasa-impact/nasa-smd-ibm-distil-v0.1`
- **Built By:** NASA Science Mission Directorate (IMPACT) and IBM Research
- **Hugging Face:** `https://huggingface.co/nasa-impact/nasa-smd-ibm-distil-v0.1`
- **Where It Is Used:** Low-latency, CPU-friendly archive indexing and fast document triage over NASA science corpora where full RoBERTa inference is too heavy.
- **What Breaks Silently:** Aggressive distillation cuts masked scientific recall nearly in half relative to the full encoder (`16.0%` vs `33.0%`).
- **What GEM Measured (Entry 026 Track 4A):** Reached `16.0%` masked NASA QA recovery and served as the distilled cross-scale peer alongside full NASA SMD RoBERTa and ETH Zurich ClimateBERT (`cross-model Jaccard VPIN 0.5934 AUROC`).

---

## 2. University Research Labs (3 Checkpoints)

### 2.1 `climatebert/distilroberta-base-climate-f`
- **Built By:** ETH Zurich, University of Zurich, and University of Mannheim (ClimateBERT consortium)
- **Hugging Face:** `https://huggingface.co/climatebert/distilroberta-base-climate-f`
- **Where It Is Used:** Automated screening of corporate climate disclosures, TCFD sustainability filings, environmental policy briefs, and IPCC climate-risk text.
- **What Breaks Silently:** Cross-domain transfer onto adjacent space-science terminology produces moderate inter-model disagreement even on valid text.
- **What GEM Measured (Entry 026 Track 4A):** Achieved `31.0%` masked NASA QA recovery (`N = 100`), closely tracking NASA SMD RoBERTa (`33.0%`) while providing an independent university peer for cross-domain science comparison.

### 2.2 `MIT/ast-finetuned-audioset-10-10-0.4593`
- **Built By:** MIT Computer Science and Artificial Intelligence Laboratory (CSAIL)
- **Hugging Face:** `https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593`
- **Where It Is Used:** Wildlife bioacoustic surveys, urban environmental soundscape monitoring, industrial equipment anomaly sensing, and field microphone arrays classifying `527` AudioSet acoustic events.
- **What Breaks Silently:** Unplugged microphones, wind static, and silent recording windows trigger phantom labels in audio models that lack explicit null classes (e.g., `Whisper` hallucinated on `80.0%` of dead-mic traps in Entry 025, `F19`).
- **What GEM Measured (Entry 026 Track 4B):** Recorded **`0/30 (0.0%)` dead-mic blind guesses** across `70` ESC-50 real clips + `30` silence/static traps because its `527`-class ontology explicitly models **`Static` (`20/30`)** and **`Silence` (`10/30`)**.

### 2.3 `Rostlab/prot_bert`
- **Built By:** Technical University of Munich (TUM Rostlab)
- **Hugging Face:** `https://huggingface.co/Rostlab/prot_bert`
- **Where It Is Used:** Computational protein representation learning, secondary-structure prediction, subcellular localization, and conserved amino-acid modeling across `UniRef100` biochemistry pipelines (`wet_lab_validation_required=True`).
- **What Breaks Silently:** When paired against lower-capacity peers on random amino-acid noise, all protein models collapse honestly to the same uniform distribution, inverting cross-model VPIN (`F25`).
- **What GEM Measured (Entry 026 Track 4C):** Achieved `80.0%` masked amino-acid recovery on canonical `UniProt` sites and separated real proteins from random amino-acid noise at **`0.9992 AUROC`** (`p = 0.0005`, `AURC 0.0644`) using single-model `1 - Phi_4`.

---

## 3. Satellite & Earth Observation (4 Checkpoints)

All four models classify `10` land-use and land-cover classes (forest, annual crop, permanent crop, river, highway, residential, industrial, pasture, herbaceous vegetation, sea/lake) from **ESA Copernicus Sentinel-2** RGB imagery (`EuroSAT`), used in crop-yield monitoring, deforestation tracking, urban-sprawl audits, and flood mapping.

### 3.1 `Studentrnt/convnext-tiny-224-finetuned-eurosat-albumentations`
- **Built By:** Indie Hugging Face Earth-observation builder (`Studentrnt`, ConvNeXt-Tiny architecture)
- **Hugging Face:** `https://huggingface.co/Studentrnt/convnext-tiny-224-finetuned-eurosat-albumentations`
- **Where It Is Used:** Sentinel-2 RGB land-cover mapping pipelines favoring fast convolutional inference with strong augmentation robustness.
- **What Breaks Silently:** Standard accuracy leaderboards rank `ConvNeXt` (`89.5%`) behind `ViT` (`96.5%`), hiding `ConvNeXt`'s massive resistance to obscured cloud tiles.
- **What GEM Measured (Entry 026 Track 1):** `89.5%` (`179/200`) clean accuracy with **`0.0%` cloud whiteout** and **`0.0%` dead-sensor static** blind guesses (`Phi_4` dropped cleanly from `0.872` on real terrain to `0.509` on clouds and `0.466` on static).

### 3.2 `Haifald/vit-eurosat`
- **Built By:** Indie Hugging Face Earth-observation builder (`Haifald`, Vision Transformer Base)
- **Hugging Face:** `https://huggingface.co/Haifald/vit-eurosat`
- **Where It Is Used:** High-accuracy Sentinel-2 land-cover classification where clean benchmark accuracy drives model selection.
- **What Breaks Silently:** Solid white cloud cover over a region causes global self-attention to saturate into `99.1%`-confident false land-cover labels instead of flagging cloud occlusion.
- **What GEM Measured (Entry 026 Track 1):** Highest clean accuracy at **`96.5%` (`193/200`)**, yet emitted **`100.0%` cloud whiteout blind guesses** (`Phi_4 = 0.9912`) and `18.0%` static blind guesses.

### 3.3 `lpodina/swin-tiny-patch4-window7-224-finetuned-eurosat`
- **Built By:** Indie Hugging Face Earth-observation builder (`lpodina`, Hierarchical Swin-Tiny Transformer)
- **Hugging Face:** `https://huggingface.co/lpodina/swin-tiny-patch4-window7-224-finetuned-eurosat`
- **Where It Is Used:** Multi-scale shifted-window satellite tile classification for regional land-use segmentation and change detection.
- **What Breaks Silently:** Both solid cloud cover and dead-sensor static saturate Swin's softmax ceiling, masking total loss of orbital visibility.
- **What GEM Measured (Entry 026 Track 1):** `87.0%` (`174/200`) clean accuracy, yet **`100.0%` cloud whiteout** (`Phi_4 = 0.9994`) and **`100.0%` dead-sensor static** (`Phi_4 = 0.9523`) blind guesses.

### 3.4 `lalla123/resnet-50-finetuned-eurosat`
- **Built By:** Indie Hugging Face Earth-observation builder (`lalla123`, ResNet-50)
- **Hugging Face:** `https://huggingface.co/lalla123/resnet-50-finetuned-eurosat`
- **Where It Is Used:** Legacy convolutional baseline in Sentinel-2 land-cover evaluation pipelines and low-budget remote-sensing deployments.
- **What Breaks Silently:** Under-calibrated flat confidence (`Phi_4 = 0.178`) makes native single-model error detection barely better than chance (`0.5904 AUROC`).
- **What GEM Measured (Entry 026 Track 1):** `31.5%` (`63/200`) clean accuracy; pairing with independent architectures via **Cross-Architecture Satellite VPIN** caught errors at **`0.9991 AUROC`** (`AURC 0.3235` vs `0.6623` native, `Holm p = 0.0020`, `-51.2%` risk).

---

## 4. Weather & Atmospheric Forecasting (3 Checkpoints)

### 4.1 `amazon/chronos-t5-small`
- **Built By:** Amazon Science (Chronos foundation time-series forecasting family)
- **Hugging Face:** `https://huggingface.co/amazon/chronos-t5-small`
- **Where It Is Used:** Zero-shot probabilistic hourly temperature forecasting (`ERA5` meteorological reanalysis), solar/wind generation curves, and regional energy grid-load planning (`4,096`-bin tokenized softmax).
- **What Breaks Silently:** **Opposite-sign sensor fault cancellation (`F24`):** a frozen thermometer flatline drives confidence sharpness UP to `0.9966`, while pure Gaussian white noise drives sharpness DOWN to `0.0103`, causing any one-sided scalar alarm to cancel out (`0.5818 AUROC`).
- **What GEM Measured (Entry 026 Track 3):** `0.584 C` clean MAE across `100` real ERA5 windows (Denver, Miami, Anchorage, Tokyo, Reykjavik; baseline `Phi_4 = 0.1558`); noise + spike detection alone hit **`0.8815 AUROC`**, proving physical time-series monitors require a **two-sided bandpass** (`tau_min <= Phi_4 <= tau_max`).

### 4.2 `amazon/chronos-t5-tiny`
- **Built By:** Amazon Science
- **Hugging Face:** `https://huggingface.co/amazon/chronos-t5-tiny`
- **Where It Is Used:** Edge weather-station and IoT time-series forecasting where fast CPU inference over tokenized numeric streams is required.
- **What Breaks Silently:** Single-model sharpness alone cannot distinguish an unphysical single-step sensor impulse spike from a noisy weather front without scale comparison.
- **What GEM Measured (Entry 026 Track 3):** Anchored Tiny-vs-Small **Scale JS divergence**, which jumped **`10x`** on unphysical impulse spikes (`0.0114` clean -> `0.1101` spikes; **`0.7336 AUROC`** on noise + spike faults, `p = 0.0005`).

### 4.3 `prithivMLmods/Weather-Image-Classification`
- **Built By:** Indie Hugging Face vision builder (`prithivMLmods`, SigLIP architecture)
- **Hugging Face:** `https://huggingface.co/prithivMLmods/Weather-Image-Classification`
- **Where It Is Used:** Road-weather camera feeds, outdoor sky-condition dashboards, and environmental visibility classification across 5 sky states (`cloudy/overcast`, `foggy/hazy`, `rain`, `snow`, `sun/clear`).
- **What Breaks Silently:** **In-domain calibration hides total camera-trap blindness (`F23`):** native confidence tracks errors well on real photos (`0.8310 AUROC`), yet emits sharp weather labels even when a black lens cap covers the camera or the sensor outputs static.
- **What GEM Measured (Entry 026 Track 2):** `78.0%` clean accuracy (`0.8310` clean error AUROC, `AURC 0.0668`), yet **`68.0%` (`34/50`) blind guesses** on lens-cap, whiteout, and static traps at identical sharpness (`0.8033` traps vs `0.8026` clean; `0.4912` trap AUROC).

---

## 5. Environmental Audio & Bioacoustics (1 Entry 026 Checkpoint + 4 Entry 025 Speech ASR Peers)

- **Primary Entry 026 Checkpoint:** `MIT/ast-finetuned-audioset-10-10-0.4593` (profiled in Section 2.2 above: `0/30` dead-mic blind guesses via explicit `Static` and `Silence` classes).
- **Cross-Linked Entry 025 Speech ASR Peers (`N = 200` LibriSpeech + AMI Far-Field + Silence/Hum Traps):** `faster-whisper-base.en` (`80.0%` phantom `"You"` hallucinations on silence traps, `F19`), `faster-whisper-tiny.en` (`0/30` phantoms), `facebook/wav2vec2-base-960h` (`0/30` phantoms, `0.720` WER at `0 dB` SNR, `F20`), and `UsefulSensors/moonshine-base` (`0.041` clean WER, `0/30` phantoms). Combined **Cross-Architecture Audio VPIN = `0.9588 AUROC`** overall and **`1.0000 AUROC`** on silence/hum traps (`3/3` Holm `p = 0.0015`).

---

## 6. Protein Biology & Molecular Sequences (3 Checkpoints)

*(All protein models below are evaluated strictly as computational sequence-modeling research; `wet_lab_validation_required=True`, `clinical_action_authorized=False`.)*

### 6.1 `Rostlab/prot_bert`
- *(Profiled in Section 2.3 above: TU Munich Rostlab; `80.0%` masked UniProt AA recovery; **`0.9992 AUROC`** via single-model `1 - Phi_4` on random amino-acid noise.)*

### 6.2 `biohub/esm2_t12_35M_UR50D`
- **Built By:** EvolutionaryScale / Chan Zuckerberg Biohub (ESM-2 35M parameter protein language model)
- **Hugging Face:** `https://huggingface.co/biohub/esm2_t12_35M_UR50D`
- **Where It Is Used:** Fast evolutionary conservation scoring, mutational variant-effect pre-screening, and structural-biology sequence embeddings on consumer GPUs/CPUs over `UniRef50`/`UniProt`.
- **What Breaks Silently:** Lower capacity (`30.0%` clean AA recovery vs `80.0%` for ProtBERT) creates genuine disagreement on real proteins while matching ProtBERT's uniform collapse on random noise (`F25`).
- **What GEM Measured (Entry 026 Track 4C):** `30.0%` masked AA recovery and **`0.9646 AUROC`** (`p = 0.0005`, `AURC 0.0760`) separating real conserved protein sites from random amino-acid noise via single-model `1 - Phi_4`.

### 6.3 `biohub/esm2_t6_8M_UR50D`
- **Built By:** EvolutionaryScale / Chan Zuckerberg Biohub (ESM-2 8M parameter compact protein LM)
- **Hugging Face:** `https://huggingface.co/biohub/esm2_t6_8M_UR50D`
- **Where It Is Used:** Ultra-lightweight protein sequence prototyping, high-throughput sequence filtering, and educational structural bioinformatics workflows.
- **What Breaks Silently:** Pooling an 8M model (`18.0%` acc) with a 420M ProtBERT (`80.0%` acc) under honest uniform noise collapse drives Cross-Architecture Protein VPIN into full inversion (`0.1668 AUROC`, `F25`).
- **What GEM Measured (Entry 026 Track 4C):** `18.0%` masked AA recovery; established the **F25 Complementarity Law**: Cross-Family VPIN catches *sharp hallucinations* (`Satellite 0.9991`, `Speech 1.0000`, `Text 0.9688`), while single-model `1 - Phi_4` catches *honest uniform collapse* (`ProtBERT 0.9992`, `ESM-2 35M 0.9646`).
