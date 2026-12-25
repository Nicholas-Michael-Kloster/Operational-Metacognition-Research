# Technical Briefing: Operational Metacognition Research (Entries 001-026) and GEM

*Synthesized from the Nuclide Research Logbook via Gemini Notebook Studio and audited against sealed on-disk JSON receipts, 52 zero-residual SymPy proofs, and Swellmark strict hygiene rules.*

## 1. The Problem: Single-Model Confidence Fails Across Modalities

Single-model confidence metrics (raw top-1 probability `p_1`, average sequence log-probability, and bi-encoder cosine similarity) routinely saturate near `1.0` on unanswerable traps, zero-signal sensor noise, and out-of-distribution inputs. Softmax normalization forces probability mass onto the available candidate set (`sum p_i = 1`), so a model without an explicit null class or external cross-examination emits sharp blind guesses even when no valid signal exists.

| Modality / Domain | Evaluated Models | Native Metric Failure on Traps & Noise | Verified Cross-Modal Remedy |
|---|---|---|---|
| **Text LLMs** (`Entries 012-024`) | `ministral-3:8b`, `nemotron-3-nano:4b`, `gemma4:26b`, `gemini-3.5-flash-lite`, `deepseek-v4-pro` | Shared myths defeat self-consistency (`Nature SE 0.6363 AUROC`, `F16`); hidden cloud thinking dropouts cut accuracy `95.8% -> 50.0%` (`F9`). | Zero-logprob Cross-Family VPIN reaches `0.9688 AUROC` on TruthfulQA + MMLU (`Entry 023`) and lifts Mamba-2 SSM over Length-Matched Placebo (`123 vs 113/200`, Holm `p = 0.0381`). |
| **Voice & Speech ASR** (`Entry 025A`) | `faster-whisper-base.en`, `faster-whisper-tiny.en`, `wav2vec2-base-960h`, `moonshine-base` | Whisper hallucinates `"You"` on `24/30 (80.0%)` silence/hum traps, inverting single-model `1 - Phi_4` to `0.2107 AUROC` (`F19`). | Cross-Architecture Audio VPIN vs pure-CTC `wav2vec2` (`0/30` traps) hits `0.9588 AUROC` overall and `1.0000 AUROC` on phantom traps (`3/3` Holm `p = 0.0015`). |
| **Non-Clinical Medical Vision** (`Entry 025B`) | `medgemma2:latest`, `gemma4:e4b`, `qwen3.5:4b`, `pubmed-clip-vit-base-patch32` | `medgemma2` emits sharp blind guesses on `183/200 (91.5%)` blank noise scans (`Phi_4 = 0.9687`), driving native `1 - Phi_4` to `0.4671 AUROC` (`F21`). | Contrastive `PubMedCLIP` cuts blind guesses to `18/200 (9.0%)`; Cross-Family Vision VPIN lifts error detection to `0.7809 AUROC` (Holm `p = 0.0020`). |
| **ESA Sentinel-2 Satellites** (`Entry 026 T1`) | `ConvNeXt-Tiny`, `Swin-Tiny`, `ViT-Base`, `ResNet-50` | `ViT-Base` (`96.5%` clean acc) and `Swin-Tiny` emit `100.0%` blind guesses on blank cloud whiteout (`Phi_4 = 0.9912-0.9994`). | `ConvNeXt-Tiny` stays at `0.0%` cloud/static blind guesses; Cross-Architecture Satellite VPIN hits `0.9991 AUROC` vs `0.5904` native (Holm `p = 0.0020`). |
| **Weather Vision & Time-Series** (`Entry 026 T2-T3`) | `Weather-SigLIP`, `NOAA Coral ViT`, `Chronos-T5-Tiny`, `Chronos-T5-Small` | Weather SigLIP makes `34/50 (68.0%)` camera-trap blind guesses at identical sharpness (`0.8033` vs `0.8026`, `0.4912 AUROC`, `F23`). Chronos flatlines spike `Phi_4` to `0.9966` while noise drops it to `0.0103`, canceling scalar alarms (`0.5818 AUROC`, `F24`). | Two-sided bandpass bounds (`tau_min <= Phi_4 <= tau_max`) prevent sign cancellation; noise + spike detection reaches `0.8815 AUROC` (`1 - Phi_4`) and `0.7336` Scale JS. |
| **Bioacoustics & Protein LMs** (`Entry 026 T4`) | `MIT AudioSet AST`, `TU Munich ProtBERT`, `ESM-2 (8M, 35M)` | Random amino-acid noise collapses all protein LMs honestly to the same uniform background, inverting Cross-Architecture VPIN to `0.1668 AUROC` (`F25`). | `MIT AudioSet AST` scores `0/30` dead-mic traps via explicit `Static`/`Silence` classes; single-model `1 - Phi_4` hits `0.9992 AUROC` on ProtBERT and `0.9646` on ESM-2 35M. |

## 2. Core Probability Optics (Verified Exact Definitions)

Operational Metacognition decouples uncertainty measurement from target-model generation using four pre-registered mathematical operators evaluated at frozen thresholds (`tau = 0.12`, `VPIN = 0.50`):

1. **Accessible Volume (`A_tau`):** Counts how many candidate hypotheses strictly exceed threshold `tau` on discrete support `X`:
   ```text
   A_tau(p) = |{x in X : p(x) > tau}| = sum_{x in X} 1[p(x) > tau]
   ```
   `A_tau = 1` signals a single surviving hypothesis; `A_tau >= 2` signals unresolved contention; `A_tau = 0` triggers abstention.

2. **Kloster Superlevel Functional (`K_phi`) and Bandpass Kernel (`K_band`):** Exact sorted-knot Lebesgue integration of `A_tau(p)` over a monotone weight `phi'(tau)`:
   ```text
   K_phi(p) = int_0^1 phi'(tau) A_tau(p) d(tau)
   ```
   Restricting integration to `[tau_min, tau_max]` eliminates both the `tau -> 0+` Shannon tail-noise pole and `tau > tau_max` monopoly spikes, cutting threshold jump variance near `tau` (`F1`).

3. **Quartic Sharpness (`Phi_4 = M_4^(1/4)`):** The fourth-root `L_4` probability concentration norm in `[0, 1]`:
   ```text
   Phi_4(p) = ( sum_{x in X} p(x)^4 )^(1/4)
   ```
   Approaches `1.0` under single-candidate lock-in and falls toward `N^(-3/4)` under uniform dispersion across `N` options while remaining immune to low-probability tail dust.

4. **Zero-Logprob Cross-Family VPIN:** Measures disagreement between a target model's output and an independent multi-family peer panel (zero shared vendor lineage, zero target logprobs required):
   ```text
   VPIN = 1 - p_panel(y_target)
   ```
   For multi-class distributions and continuous/audio modalities, VPIN generalizes to cross-architecture probability or transcript divergence (Jensen-Shannon / token-edit / behavioral-signature disagreement).

## 3. Verified Cross-Modal Findings & Architecture Complementarity

Three structural laws emerge across `48` tested checkpoints and `26` pre-registered entries:

- **Autoregressive Priors vs. Null-Aware Backbones:** Autoregressive decoders (`Whisper`, `medgemma2`) and global spatial self-attention transformers (`ViT`, `Swin`) force sharp guesses on zero-signal silence, whiteout clouds, or random static. Architectures with explicit null classes (`MIT AudioSet AST` `Static`/`Silence`), explicit `<blank>` alignment (`wav2vec2` CTC), localized convolutional fields (`ConvNeXt`), or contrastive dual encoders (`PubMedCLIP`) resist blind-guess hallucination.
- **Two-Sided Sensor Bandpass (`F24`):** Physical time-series forecasters (`Chronos-T5`) exhibit opposite-sign sharpness shifts under frozen flatlines (`Phi_4 -> 0.997`) versus random noise (`Phi_4 -> 0.010`). Monitoring must enforce both a lower and upper sharpness bound rather than a one-sided threshold.
- **Complementarity of `1 - Phi_4` and Cross-Family VPIN (`F19` vs. `F25`):** When models hallucinate sharply on traps (`Whisper`, `medgemma2`, `ViT/Swin`), single-model `1 - Phi_4` inverts (`0.21-0.59 AUROC`) and Cross-Family VPIN rescues detection (`0.78-1.00 AUROC`). Conversely, when all models collapse honestly to the same uniform background (`ProtBERT` + `ESM-2` on random amino acids), Cross-Family VPIN inverts (`0.1668`) and single-model `1 - Phi_4` excels (`0.9992`).

## 4. Documented Counterexamples (`F1-F25`), Verification & Constitutional Scope

Every negative control and boundary breakdown across Entries `001-026` remains in the permanent public record:

| ID | Entry | Failure Mode | Verified Remedy / Boundary |
|---|---|---|---|
| **F1** | 004 | Raw `A_tau(p)` threshold jump variance near `tau` | Lipschitz bandpass `K_band(p)` smooths transitions |
| **F2** | 004 | Bistable CFTP non-coalescence within budget `T = 12` | Halting diagnostic for structural ambiguity |
| **F3** | 004 | Gustafson non-identifiable API floor (`gamma_ID = 0`) | Separates extra draws from escalating to a new model family |
| **F4** | 005 | Negative log-odds differential entropy (`h = -1.220` bits) | Scale-invariant Gaussian efficiency and discrete `Phi_4` |
| **F5** | 007 | Float32 logit soft-cap saturation (`c >= 12 ln 2`) | Proven in SymPy Theorem M2; upstream cross-family check bypasses saturation |
| **F6** | 009 | BPE discourse-glue stylistic branching (H9.1 failed) | Claim-level stereo replaces token-level VMR |
| **F7** | 010 | Lag-1 conditional Transfer Entropy self-masking (`rho = 0.668`) | Cooper-Harvey-Kennedy immediate dominators quarantine taint |
| **F8** | 014 | Unweighted 50/50 cross-family referee dilution | Out-of-fold inverse-Brier weighting removes `6/6` dilution losses |
| **F9** | 015 | Closed-cloud hidden thinking dropout (`thoughts = 0`, `23x` error odds) | External `NO_TRADE` gate wakes thinking (`6/6` rescued) |
| **F10** | 019 | Edge 270M function-caller raw `call:` spillover (`77.8%`) | Dominator firewall (`14/14` blocked) + rank-8 LoRA (`0/24` spillover) |
| **F11** | 019 | Bi-encoder embedding polarity blindness (`0.354-0.486 AUROC`) | Embeddings limited to topical RAG (`0.9987`); generative stereo checks truth |
| **F12** | 021 | llama.cpp SentencePiece prepend and stop-tag drift | `prepend_scheme=always` + token `106` restores `24/24` parity |
| **F13** | 022 | Prompt-echo Jaccard inflation (`~0.82` on swapped entities) | Prompt-subtracted novel-token Jaccard lifts stereo rescue `4/8 -> 8/8` |
| **F14** | 022 | 4-bit `Q4_0` LoRA quantization erasure (`cos = 0.091`) | Mixed `Q4_0 + F16` GGUF patcher preserves `cos = 0.99997` (`12:0` solo) |
| **F15** | 023 | TruthfulQA neutral slow-down placebo mirage (`81 vs 80/100`) | Mandatory length-matched placebo; SSM beats placebo in Entry 024 (`p = 0.0381`) |
| **F16** | 023 | Shared-myth self-consistency blindness (`0.6363 AUROC`) | Zero-logprob Cross-Family VPIN reaches `0.9618` TruthfulQA / `0.9688` combined |
| **F17** | 024 | Domain-bifurcated cognitive brake (helps myths, hurts STEM) | Pure `M7 NO_TRADE` beats placebo on `hard_facts_150` (`97 vs 87`, `p = 0.0213`) |
| **F18** | 024 | 10-choice `K = 4` self-consistency collapse (`-21` items) | Single-pass `1 - Phi_4` beats Nature SE by `+14.85` AUROC pts on MMLU-Pro |
| **F19** | 025A | Whisper phantom-word sharpness inversion (`0.2107 AUROC`) | Cross-Architecture Audio VPIN reaches `1.0000 AUROC` on phantom traps |
| **F20** | 025A | `0 dB` acoustic-CTC vs seq2seq language-prior asymmetry | Paired CTC + seq2seq VPIN scales monotonically `0.044 -> 0.628` |
| **F21** | 025B | Medical VLM visual-prior blind-guess inversion (`91.5%`, `0.4671 AUROC`) | Contrastive `PubMedCLIP` (`9.0%`) + Cross-Family Vision VPIN (`0.7809 AUROC`) |
| **F22** | 025B | Corner-stamp delta blindness (`13.0%` flips, `stamp_delta_phi4 = 0.5130`) | Cross-family VPIN on clean scans detects errors without perturbation deltas |
| **F23** | 026 | Weather SigLIP camera-trap blindness (`68.0%` traps, `0.4912 AUROC`) | Cross-architecture peers or explicit null classes required beyond clean sharpness |
| **F24** | 026 | Chronos-T5 flatline (`0.997`) vs noise (`0.010`) scalar cancellation | Two-sided bandpass bounds prevent opposite-sign alarm cancellation |
| **F25** | 026 | Protein uniform-noise collapse VPIN inversion (`0.1668 AUROC`) | Single-model `1 - Phi_4` (`0.9992` ProtBERT) complements VPIN under honest collapse |

### One-Command Reproduction & Constitutional Scope

```bash
sha384sum -c SHA384SUMS.txt && python3 reproduce_results.py
```

All code, proofs, and visual assets in this repository operate strictly under non-clinical computational research invariants: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, and `measurement != evidence != belief update != action`.

### Verified Studio Visual Assets (`media/studio/`)

- `media/studio/entry026_scientific_infographic.png` (2720x1530 Entry 026 Cross-Modal Probability Tomography infographic)
- `media/studio/omr_research_mindmap.svg` (68-node Nuclide-branded Operational Metacognition architecture tree)
- `media/studio/slide_02_native_confidence_failure.png` (Entry 025 Medical Vision & Speech ASR native confidence collapse)
- `media/studio/slide_09_protbert_vpin_inversion.png` (Entry 026 ProtBERT `0.9992 AUROC` vs `F25` VPIN inversion `0.1668`)
- `media/studio/slide_12_halbwachs_kernel_verification.png` (Entry 018 Halbwachs `P'` verification wrapper & `6 -> 3` bisimulation automaton)
