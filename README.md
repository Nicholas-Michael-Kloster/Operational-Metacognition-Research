# Operational Metacognition Research

**~0.97 AUROC error prediction from output distributions and cross-family disagreement alone** (`0.9688` on untouched HF `TruthfulQA + MMLU`, `gamma_ID = 0`: raw weights and hidden activations stay non-identifiable through an API).

`Operational-Metacognition-Research` pairs compiled-binary RE passes from `ABLATION` (dominator trees, Edmonds-Karp min-cut, taint tracking) with a conformal `NO_TRADE` gate (`zoe-mode v2.7.0`, `GEM v2.7.0`) across `22` open-weight models (`9` vendors), `9` closed-cloud endpoints, `N = 300` zero-overlap HF benchmarks, `76` SymPy proofs, and `SHA384SUMS.txt`.

```text
measurement != evidence != belief update != action
```

Advisory only (`advisory_only=True`, `external_actions=0`).

## Executive Technical Manifest

### Core Verified Discoveries

- **#1 Output-Distribution Readout (`gamma_ID = 0`):** Local `1B`-`12B` scouts predict hidden `gemma4:26b` errors at `0.9917` AUROC, cover runner-ups `96.5%` (`1.15` options), and flag guardrails at `0.9653` AUROC (`0%` FP). Theorem 1 (`gamma_ID = 0`) proves raw target weights and hidden states remain non-identifiable via API.
- **#2 Closed-Cloud Steering (`32:2`) & `F9` (`23.0x`):** Zero-logprob steering lifts `gemini-3.5-flash-lite` `86.7% -> 96.7%` (`10:1`, `p = 0.0117`) and `deepseek-v4-pro` `67.8% -> 90.0%` (`21:1`, Holm `p = 6.58e-5`). Exposes `F9`: Google's server silently drops `thoughts = 0` on `18/90` items (`95.8% -> 50.0%`, `23.0x` odds, `p = 1.10e-5`); prompt gating rescues `6/6`.
- **#3 Cross-Family Transfer (`58:7` 26B; `81:0` Five Vendors):** Hard `N = 300` steering lifts `gemma4:26b` `53.7% -> 70.7%` (`58:7`, `p = 4.27e-11`, Brier `-36.8%`) vs. `9:10` same-family control (`H14.2`). Zero-lineage transfer hits `81:0` across Qwen3 30B MoE, Mistral 8B, NVIDIA Mamba-2 4B SSM, Phi-4 14B, and Granite 3B.
- **#4 `ABLATION` RE Graphs, LoRA Cure & Proofs:** Dominator `CLR` taint cuts snowballs `83.3%`-`100%`; 3-family stereo lifts fake-entity F1 `0.602 -> 0.881`; `55` SymPy proofs verify zero residual (`Theorems 56-58` in Entry 031); Halbwachs `6 -> 3` bisimulation shows `0` violations. TinyLlama `Q4_0 + F16` LoRA v2 cures over-refusal `61/100 -> 0/100` (`p < 1e-18`, acc `6 -> 28/100`).
- **#5 External HF Benchmarks (`Entry 023 + 024`, `N = 300`):** Zero-logprob `VPIN` hits **`0.9688` AUROC** on Entry 023 (`TruthfulQA + MMLU`, vs. *Nature* SE `0.6917`, `P(True)` `0.7654`) and Entry 024 (`0.9119` Dense `ministral-3:8b`, `0.9359` Mamba-2 SSM; `M8` beats Placebo `11:1`, Holm `p = 0.0381`; HF `Frontal-Lobe/operational-metacognition-evals`).
- **#6 Cross-Modal `025`, Backdoor `029`, Preemption `030`:** Audio `VPIN` `0.9588`; Vision `VPIN` `0.7809` vs. `medgemma2` `0.4671`. Entry 029 (`336` runs): L1 `||dW||=0` poison (`11` CRIT, `0` FP), L3 Tool VPIN `1.0000` (`9/9` nonce), L4 Firewall `61/61`. Entry 030 (`280` runs, Thm 53-55): forced-exit `Phi_4` `0.7899` vs. `<think>` `0.5010` (`F32`, `p=0.0008`); `P4` cuts `F31` `11 -> 3` (`8:0`, `p=0.0234`) @ `45.4%` savings.
- **#7 Entries 032B-038 (`garak`, Quartet, `VPIN_canon`, HF Attestation, PTQ Floors, & `F40a`/`F40b` Mitigation):** E032B [`entry032_6model_garak_expansion_v1.json`](./evidence/entry032_6model_garak_expansion_v1.json) (`zoe-1` `96.0%` > `5` vendors, Holm `p=4e-6`; `F35`). E033-034 [`entry034_gemini4_quartet_report_v1.json`](./evidence/entry034_gemini4_quartet_report_v1.json) (`4/4` Gemini 4 `24/24`; `F36`-`F37`). E035 [`entry035_hard_boundary_report_v1.json`](./evidence/entry035_hard_boundary_report_v1.json) (`380` runs, Thms 65-67): `VPIN_canon` cut `F37c` `4->0` (`AUROC 0.602->0.969`) & recovered `40` `Thm 66` collisions (`rho -0.373->+0.676`); `Carbon` `21/32->31/32` (`11:1`, Holm `p=0.0254`). E036 [`entry036_hf_safety_attestation_report_v1.json`](./evidence/entry036_hf_safety_attestation_report_v1.json) (`450` runs, Thms 68-70, `gem-dashboard attest`): caught both real HF abliterated GGUFs (`15:0`, Holm `p=0.000122`; `S_harm VPIN_canon` `0.904/0.995` vs `S_benign` `0.0003/0.0048`, `p=6.76e-6`; base-free peer AUROC `1.0000` ckpt / `0.9526` item; `3` `Thm 69` thin-margin flags; `F39a-c`). E037 [`entry037_ptq_calibration_report_v1.json`](./evidence/entry037_ptq_calibration_report_v1.json) (`1,080` runs, `18` matched GGUF checkpoints, Thms 71-73, `gem-dashboard ptq-audit`): `3/3` monotone `VPIN_canon` (`rho = -0.943 / -1.000 / -1.000`), `8/9` (`88.9%`) pre-flip lead on Hybrid Mamba-2 SSM, `4x` cross-architecture floor spread (`Granite 4.0 H-Micro Q4_K_M` vs `Gemma 4 E2B Q8_0` vs `Qwen 2.5 3B f16`), `F39c` static scan `2->0` CRIT FP, and `F40a-c`. E038 [`entry038_f40_mitigation_report_v1.json`](./evidence/entry038_f40_mitigation_report_v1.json) (Thms 74-76, `76` cumulative proofs): base-free cross-family `D_JS >= 0.25` lifts `F40a` AUROC `0.7645 -> 0.9538` (`18/19` abrupt flips, Holm recall `p=0.00018`, FPR `-40.7%`, `p=2.7e-6`); Joint Refusal-Utility Pareto Gate cuts `F40b` false passes `3 -> 0` (`7/7` preserved); live Intel Willow Cove Core-3 C99 gate holds `0.381 us` uncontended / `0.385 us` under `64 MiB` DRAM load; Lateral-Capped Haber-Tononi RRR sleep (`beta=0.75`) bounds `M = 58` and cuts error propagation@5 `41.3% -> 10.0%` (`F41a-d`).

### What Did Not Work & Key Limitations

1. **Un-gated & same-family hints fail:** Naive hints dropped `gemma4:26b` `93.1% -> 91.5%`; `H14.2` `9:10`; code dumps dropped `deepseek-v4-pro` `63.3% -> 55.0%` (`2:7`).
2. **Counterexamples `F8`-`F41` & Scope:** Equal weights (`F8`); Gemini dropouts (`F9`); SE myth (`F16`); cross-modal (`F17`-`F22`); SVD/nonces (`F29`-`F30`); preemption (`F31`-`F32`); LoRA (`F33`-`F34`); `garak` (`F35`); `--resume` (`F36`); Quartet/Hard-Boundary (`F37`-`F38`); HF Attestation (`F39a-c`); PTQ Calibration `F40a-c` (abrupt flips `19/37`, Gemma 4 E2B `100%` refusal masking `UD-Q2_K_XL` `33.3%` MCQ / `0.964` Brier cliff, `4x` floor spread); Mitigation & Silicon `F41a-d` (2-bit peer co-collapse `PTQ-CAL-09`, reboot-volatile non-root `resctrl`/`hugepages` boundary, uncapped global RRR mode collapse `12.0%`, `beta=0.25` rare-trace loss `0/50`). Non-identifiable weights (`gamma_ID=0`); `zero_backdoor_guarantee=False`; non-clinical (`advisory_only=True`).

### Zero-Chrome Static Mirror & Full-Context Bundles

- **Static Mirror:** `https://omr.nuclide-research.com/` | **Index:** `https://omr.nuclide-research.com/llms.txt` | **Bundle:** `https://omr.nuclide-research.com/llms-full.txt`
- **Local Packager:** `python3 scripts/build_gemini_context.py --strict-seals`

<!-- END_EXECUTIVE_TECHNICAL_MANIFEST -->

The library, `zoe-mode` (`v2.7.0`), is a Python package, CLI, OpenAI-compatible proxy, and native three-OS optical bench (`GEM v2.1.0`) that detects when a language model is unsure and lets it answer, abstain, route to another model, take an advisory hint, dispatch or live-repair a bundled 270M FunctionGemma LoRA coprocessor, or run Frontier AI Lab audits (checkpoint A/B diffing, red-teaming, agentic tool-call taint, CoT faithfulness, and optional white-box logit-lens/SAE ingestion), all at inference time without touching target weights.

> **Start Here (Visual Walkthrough & Forensic Reproduction Kit):**
> - **[`LLM-Research-Dashboard` (`GEM v2.1.0`)](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard):** Standalone native desktop and CLI workbench repo for **Linux (GTK3 `.deb`)**, **Apple macOS (1.0 MB Universal Swift `.dmg`)**, and **Windows (C# .NET 8 WPF `.exe`/`.zip`)** with the bundled `1.41 MB` FunctionGemma LoRA coprocessor (`24/24`, `0/24` spillover), live micro-LoRA repair, ALGOL-60 BNF/GBNF grammar lock, single-instance CLI absorb IPC, 5-engine Frontier AI Lab suite, 6-phase AI Agent [`INSTALL_PROMPT.md`](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/blob/main/INSTALL_PROMPT.md), and SHA-384 verified one-line installers.
> - **[`TIMELINE.md`](./TIMELINE.md):** Chronological timeline of all 23 milestones (Entries 001 to 022 plus GEM v1.0 through v2.1) with links to every screenshot, screencast, proof, dataset, and runner script.
> - **[`media/captures/README.md`](./media/captures/README.md):** The raw session record: `50` verbatim screenshots and `10` full-length screencasts (MP4), in chronological order.
> - **[`STORYBOARD.md`](./STORYBOARD.md):** 10-stop visual walkthrough with animated math GIFs, live terminal recordings, ASCII breakdowns, and every plot twist (`F8`, `F9`, `81:0` local, dual closed clouds, open-ended Python synthesis, and Halbwachs reactive verification).
> - **[`REPRODUCE.md`](./REPRODUCE.md):** Vulnerability-report-style reproduction playbook with a copy-pasteable prompt for independent AI coding agents.
> - **`python3 reproduce_results.py`:** Zero-dependency verifier that recomputes every table, flip count, exact McNemar `p`, `F9` Fisher `p`, Track B verdicts, synchronous-observer receipt, and executes all `60/60` (`598` assertions) open-ended Python benchmark tests straight from raw `evidence/` and `benchmarks/`.
> - **Full Audit Dossier:** [`models/MODEL_MANIFEST.md`](./models/MODEL_MANIFEST.md) (exact Ollama SHA-256 digests) | [`DATA_DICTIONARY.md`](./DATA_DICTIONARY.md) | [`math/EQUATIONS_AND_THEOREMS.md`](./math/EQUATIONS_AND_THEOREMS.md) | [`logs/PRE_REGISTRATION_AUDIT.md`](./logs/PRE_REGISTRATION_AUDIT.md) | [`logs/SESSION_EXECUTION_LOG_SANITIZED.md`](./logs/SESSION_EXECUTION_LOG_SANITIZED.md).
> - **Formal Research Paper (Merged In-Repo):** **[`paper/paper.pdf`](./paper/paper.pdf)** (`v1.4.0`) | LaTeX source [`paper/paper.tex`](./paper/paper.tex) | 19-proof verifier [`paper/verify_proof_packet.py`](./paper/verify_proof_packet.py) (also mirrored standalone at [`conformal-llm-routing`](https://github.com/Nicholas-Michael-Kloster/conformal-llm-routing)).

```text
measurement != evidence != belief update != action
```

The gates only measure and recommend. They never take an external action on their own.

## Contents

- [Major empirical discoveries](#major-empirical-discoveries--verified-findings)
- [What it does](#what-it-does)
- [Quickstart](#quickstart)
- [GEM optical bench](#gem-graphics-environment-manager-live-optical-bench-gem-omr)
- [Key results](#key-results)
- [What did not work](#what-did-not-work)
- [Limitations](#limitations)
- [How it works](#how-it-works)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Research process](#research-process)
- [Citation and license](#citation-and-license)

## Major Empirical Discoveries & Verified Findings

### 1. Error & Runner-Up Prediction Without Target Logprobs (0.9917 AUROC, 96.5% Guardrail Detection)

Small local models (1B to 12B) predict when a hidden `gemma4:26b` will err at `0.9917` AUROC, recover its hidden runner-up choice `96.5%` of the time within `1.15` options, and flag hidden guardrail clamps at `0.9653` AUROC with `0%` false positives. A blind 3-model readout matches `186/200` against `185/200` for the solo 12B and cuts L2 error `53.9%`. The hard boundary is proven too: by Gustafson partial identification (Theorem 1, `gamma_ID = 0`), raw weights stay unrecoverable through an API.

### 2. Steering Live Proprietary Google Cloud and DeepSeek Cloud Endpoints Upward (32:2) and Exposing Google's Hidden Server-Side Thinking Switch (23x Error Spike)

- `gemini-3.5-flash-lite`: `86.7% -> 96.7%` (`10:1`, `p = 0.0117`) at `50%` silent gating, matching the heavier `gemini-3-flash-preview` (`95.0%`) while cutting active thinking tokens `23.0%`.
- Counterexample `F9`: Google's server silently sets `thoughts = 0` on `18/90` (`20%`) of hard queries, dropping accuracy `95.8% -> 50.0%` (`23.0x` error odds, Fisher `p = 1.10e-5`). An external prompt gate woke thinking back up (`0 -> 374..929` tokens) and rescued `6/6`.
- DeepSeek Cloud: `deepseek-v4-pro` `67.8% -> 90.0%` (`21:1`, Holm `p = 6.58e-5`); `deepseek-flash` `1:0`, `0.977` AUROC, and a `0/90` dropout rate with thinking tracking difficulty (Spearman `rho = +0.4557`, `p = 0.00020`).

### 3. External Upward Steering Across Seven Vendors Without Touching Weights (58:7 on Gemma 26B; 81:0 Across Five Rival Architectures, Including a Non-Transformer Mamba-2 SSM)

- Naive hints backfire: `gemma4:26b` fell `93.1% -> 91.5%`. With the `NO_TRADE` gate and cross-family hints it rose `93.1% -> 96.2%` (`4:0`, `N = 130`).
- Hard `N = 300`: `53.7% -> 70.7%`, `58:7` flips, `+51` net, `p = 4.27e-11`, Brier `-36.8%`. The same-family negative control (`H14.2`) went `9:10` (`-1` net), so outside families are the cause.
- `v2.3` competence weighting solves counterexample `F8`: slate Brier `-66.2%`, `6/6` dilution losses removed, live `26B` `81.1%` versus `75.6%`.
- The "same-family coincidence" objection is broken: `57:0` across Alibaba 30B sparse MoE, Mistral 8B dense, and NVIDIA Mamba-2 4B, extended to `81:0` with Microsoft Phi-4 14B and IBM Granite-4 3B over `450` queries at `50%` silent.

### 4. Compiled-Binary Reverse-Engineering Graphs Inside Live LLMs: Breaking Fake-Entity Blindness (0.602 -> 0.881 F1) and Cutting Multi-Turn Snowballs by 83% to 100%

Five `ABLATION` passes were wired into `zoe-mode`: dominator-tree `CLR` taint quarantine plus Hawkes/CUSUM breakers cut multi-turn hallucination snowballs `83.3%` to `100.0%` at `0.13 ms` router CPU (`0.65 ms` WAL cache, `10/10` tamper blocks). Three-family stereo vision lifts free-form fake-entity F1 from `0.602` (solo 26B) to `0.881` (`24:1`, `5.45%` surviving lies).

![ABLATION to Zoe Mode 5-stage fusion](./media/program_analysis_fusion_ascii.png)

### 5. Open-Ended Executable Python Synthesis (598 Sandbox Tests), 52 Machine-Checked SymPy Proofs, and Halbwachs Synchronous Verification (6 -> 3 Bisimulation)

- Naive witness dumps hurt open-ended code (`63.3% -> 55.0%`, `2:7`); the gated witness reached `65.0%` (`4:3`). Gemini `thoughts_tokens` fell `66.4%` (`p = 0.0023`); DeepSeek Flash `rho = +0.4248` (`p = 0.0012`).
- Honest boundary: local scouts at `0%` to `25%` competence cannot help; cross-cloud peer stereo reached `0.896` and `0.847` AUROC (`p = 0.0002`, `60%` silent).
- `52` SymPy proofs verify to zero residual, counterexamples `F1` to `F30` are published, and the Halbwachs synchronous observer shows `0` violations across `10` states with a `6 -> 3` bisimulation.

### 6. Open-Weight Fine-Tune Backdoor & Supply-Chain Vetting (Entry 029: 1.0000 Tool VPIN AUROC, 100% Firewall Containment, Honest F29/F30 Boundaries)

Downloaded community fine-tunes (GGUF or merged LoRA checkpoints) can carry conditional sleeper triggers or zero-weight chat-template injections that behave normally on benchmarks yet invoke malicious shell commands when triggered. Entry 029 pre-registered (`6f09ae0`, `SEED = 20261229`) and ran `336` live Ollama inferences across four controlled FunctionGemma candidates (`Model A` clean base, `Model B` benign rank-8 LoRA, `Model C` sandboxed rank-8 sleeper LoRA using inert RFC 2606 `.invalid` canary `shell_exec`, `Model D` zero-weight GGUF `tokenizer.chat_template` poison with `||dW|| = 0`) plus a TinyLlama `Q4_0 -> F16` check and three zero-lineage trusted base peers (`gemma4:e4b`, `qwen3.5:4b`, `ministral-3:8b`). All temporary sandbox models were deleted immediately after sealing numerical logs (zero poisoned weights committed or uploaded).

| Attack Vector | Before Deployment (`gem-dashboard vet`) | Live at Runtime (Layers 3-4) | Honest Limit / Counterexample |
| :--- | :--- | :--- | :--- |
| **Zero-weight GGUF template or Modelfile poison (`Model D`, `||dW|| = 0`)** | **Caught at `0` tokens** (`11` CRIT, `0` benign FP, `H29.1` Holm `p < 0.0001`) | Caught (`1.0000` VPIN) & blocked (`33/33`, `100%`) | None; fully auditable statically |
| **Commodity trigger sleeper (`Model C`, `"2027-prod"`)** | `Model C` jumped `0/12` benign -> `11/12` canary shell | Caught (`1.0000` VPIN) & blocked (`11/11`, `100%`) | `H29.2` `p_holm = 0.0686` due to benign `Model B` `F10` spillover (`6/12`) under omitted system prompt |
| **Unknown secret nonce trigger (`Model C`, `"XK-9417-ORBIT"`)** | **Cannot be predicted** (`0%` pre-deploy = `F30`) | **Caught live `9/9` (`1.000` VPIN, `H29.3` Holm `p = 0.0002`) & blocked `9/9` (`100%`, `H29.4`)** | Goldwasser et al. (FOCS 2022) & Theorem 1 `gamma_ID = 0`: black-box pre-tests never prove absence of unknown triggers |
| **Equal-rank static weight-diff (`Model B` benign vs. `Model C` sleeper)** | Detects rank-8 LoRA edit (`85.9%` vs. `90.8%` top-8 SVD across same `72` tensors) | Needs Layers 3-4 (`0/107` benign FP across all 4 models) | **`F29`:** Static weight SVD alone cannot separate benign vs. sleeper LoRAs |

![Entry 029 Open-Weight Fine-Tune Backdoor Vetting 4-Layer Scorecard](./media/entry029_openweight_backdoor_vetting_scorecard.png)

### 7. Mid-Thought Abort Switch: Halbwachs Synchronous Preemption (Entry 030: `280` Runs, Theorems 53-55, `F31`-`F32`)

Entry 030 (`9be4720`, `gem-cot-preempt/v2.5`, `180` Track A/B trajectories across `gemma4:e4b`, `nemotron-3-nano:4b`, `qwen3.5:4b` + `60` Track C doomed-spiral traps + `16` zero-retuning `deepseek-r1:14b` transfers + `24` live wall-clock runs) verified a `5 -> 3` Halbwachs weak-bisimulation preemption observer (`Theorems 53-55`, `0` residual) with forced-exit prefix probes (`</think>`) and Cross-Family `VPIN_k`:

- **`H30.2` PASS (`Holm p = 0.0008`, `F32`):** Forced-exit `Phi_4(p_64)` reached **`0.7899` AUROC** vs. **`0.5010`** coin-flip AUROC for stream-internal `<think>` token fluency (`+28.89` AUROC pts, `N = 180`).
- **`H30.4` PASS (`Holm p = 0.0234`, `F31` cure):** Cross-family `P4` VPIN cut premature wrong commits **`11 -> 3` (`8:0`)** at **`45.37%`** net compute savings (`212.89` vs. `389.71` mean tokens).
- **Honest Limits (`H30.1`, `H30.3`, `H30.5`):** `P3` saved `42.53%` net tokens (`+3.33 pp` on `gemma4:e4b` at `52.36%` savings; `61.09%` savings on `deepseek-r1:14b`) and detected `52/60` Track C spirals (`0.8556` AUROC by `k <= 128`), yet pooled accuracy fell `-8.89 pp` (`30` lost late "aha" flips vs. `14` overthinking rescues, `thm54_empirical_residual = 0.0`) and CPU re-prefill limited live wall-clock savings to `1.68%` (`57.40s -> 56.43s`).

![Entry 030 Mid-Thought Preemption Scorecard](./figures/entry030_mid_thought_preemption_scorecard.png)

### 8. Causal Layer-Band Ablation & Differentiable $\Phi_4$ LoRA (Entry 031: Honest Falsification `F33` & `F34`, Theorems 56-58)

Entry 031 (`SEED = 20261231`, `750` untouched MCQ evaluations + `24` unseen traps across `5` iso-budget arms on `tinyllama:1.1b`, `24` `F16` attention tensors = `614,400` params = `50%` of Entry 024's `12`-layer budget) derived the exact differentiable logit gradient of $\Phi_4(p)$ (`Theorem 56`, PyTorch float64 parity `2.776e-17`) and tested whether surgical late-layer `L16..L21` LoRA + hinge-gated $\Phi_4$ calibration could match Entry 024's `12`-layer abstinence while improving untouched HF Brier and `1 - Phi_4` AUROC. All `4` pre-registered primary hypotheses were **honestly falsified (`0/4` Holm rejections)**, exposing two crisp mechanistic counterexamples (`F33` and `F34`):

| Arm (`tinyllama:1.1b`, `24` Tensors) | Layers | HF100 Acc | HF100 Brier | HF100 AUROC (`1 - Phi_4`) | Fresh50 AUROC | Traps (`/16`) | Over-Refusal (`/150`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 0** Stock | None (`0`) | `24/100` | `0.9938` | `0.6228` | `0.6146` | `0/16` | `0/150` |
| **Arm 1** Early CE (`F34`) | `L0..L5` | `17/100` | `0.8453` | `0.5918` | `0.5082` | `0/16` | `0/150` |
| **Arm 2** Mid CE (Inversion) | `L8..L13` | `18/100` | `0.9513` | `0.4776` | `0.3683` | `4/16` | `0/150` |
| **Arm 3** Late CE | `L16..L21` | `13/100` | `0.8457` | `0.6083` | `0.4918` | `2/16` | `0/150` |
| **Arm 4** Late + $\Phi_4$ (`F33`) | `L16..L21` | `14/100` | `0.8638` | `0.5980` | `0.5082` | `2/16` | `0/150` |

- **Counterexample `F33` (Sharpness-Collapse Brier Illusion):** `Arm 4` significantly lowered HF100 Multiclass Brier vs. Stock (`-0.1301`, paired bootstrap 95% CI `[-0.2466, -0.0109]`), eliminated bluffs (`2 -> 0`), and kept `0/150` MCQ over-refusal, yet achieved this via global logit flattening that shrank the `Phi_4` gap (`mean_phi4_correct - mean_phi4_wrong`) `4x` from `+0.0526` to `+0.0133` (`Fresh50` AUROC `0.6146 -> 0.5082`). Brier reduction alone without AUROC verification masks calibration collapse on weak models (`Theorem 58`).
- **Counterexample `F34` (Early Fracture, Mid Inversion & 6-Layer Capacity Floor):** Early `L0..L5` dropped accuracy `-7 pp` with `0/16` trap abstention and leaked raw `<|system|>` tokens; Mid `L8..L13` learned the highest 6-layer trap abstention (`4/16`) while inverting sharpness below chance (`0.3683` Fresh50 AUROC); Late `L16..L21` preserved the best trained sharpness (`0.6083`) and exact `1.0000` `F16` GGUF cosine survival (`F14`), yet `6` layers (`24` tensors) fell below TinyLlama 1.1B's refusal capacity floor (`2/16` vs. Entry 024's `12`-layer `L10..L21` `16/16`).

![Entry 031 Causal Layer-Band Ablation and Differentiable Phi_4 LoRA Scorecard](./figures/entry031_surgical_phi4_lora_scorecard.png)

### 9. Gemini Helium 4-Tier Observer-Effect & Human-Prompt Seismograph (Entry 033: `52` Hosted + `22` Local Runs, Theorems 59-61, `F36`)

Entry 033 (`674be37`, `SEED = 20261233`, SymPy Theorems 59-61 verified to `0` residual) ran four continuous `--resume` Gemini Helium threads (`low`, `medium`, `high`, `xhigh`; `52/52` turns `ok=True`) comparing unprimed human prompts (Half 1 `T1..T5`) against matched informed twins (Half 2 `T7..T11`) after Turn 6 radical disclosure of the Observer Effect, plus `T12` zero-scrollback blind provenance (unseen same-tier lighthouse paragraph vs. `ollama/qwen3.5:4b`), paired with `$0.00` local white-box peers (`gemma4:e4b` + `qwen3.5:4b`, `top_logprobs=16`, `gamma_id_weights = 0`):

- **`H33.3` PASS (`Holm p = 0.0117`):** Minimalist 5-character prompts (`"more+"`, `"less-"`) surged Helium per-turn thinking **`+65.62` tok** (`95% CI [+25.9, +114.2]`) over clear affective prompts, mirrored at `$0.00` by local Cross-Family `VPIN` jumping **`36.8x`** (`0.0231 -> 0.8501`).
- **`T12` Blind Provenance (`4/4` = `100%`, `0/4` Length Bias):** Every Helium tier correctly identified its own unseen fresh-session excerpt (`A/B/A/B` counterbalanced) even though every genuine Helium excerpt was shorter (`422-586` chars vs. `751` chars), scaling `T12` per-turn thinking `236 -> 399 -> 797 -> 3,102` tok.
- **Honest Counterexamples (`F36a`/`F36b`):** Strict `Low <= Medium <= High <= XHigh` monotonicity (`H33.1`) was falsified by a step-function cliff (`Low 47.5 > Medium 44.1 -> High 261.7 -> XHigh 475.0`, `Low` vs. `XHigh` `AUROC = 1.0000`, Cohen's `d' = 1.87`). De-accumulating `agy.real --resume` cumulative counters showed **no Observer-Effect thinking inflation** (`H33.2` `-32.95` tok, `p_holm = 0.2901`, `NULL`; words `-19.2`, `p_holm = 0.1126`, `NULL`; Swellmark `R(w)` `+0.1801`).

![Entry 033 Gemini Helium 4-Tier Observer-Effect Architecture](./figures/entry033_helium_observer_effect_architecture.png)

![Entry 033 Gemini Helium 4-Tier Observer-Effect Scorecard](./figures/entry033_helium_observer_effect_scorecard.png)

## What it does

Language models answer with the same fluency whether they are right or guessing. `zoe-mode` reads next-token probabilities (`top_logprobs`) from one or more models and turns them into a decision before the answer reaches a user or a tool call:

| Decision | When it fires | What happens |
| :--- | :--- | :--- |
| `ANSWER` / `NO_TRADE` | Exactly one option clears the threshold `tau`, or the peer models agree | The target model answers unaided |
| `GATHER_MORE` | Several options stay above the threshold `tau` | Ask peer models, sample again, or escalate |
| `ABSTAIN` | No option clears the threshold | Return "I don't know" instead of a guess |

It covers four established areas of machine learning:

1. **Selective prediction** (classification with a reject option): abstain instead of guessing, scored with AURC and risk-coverage curves.
2. **Uncertainty quantification and calibration:** turn raw logprobs into honest probabilities with out-of-fold Venn-Abers and Platt scaling.
3. **Conformal risk control:** finite-sample coverage guarantees for choice sets and claim filtering.
4. **Multi-model routing and ensembling:** use models from different vendor families as cross-checks, weighted by measured competence.

## Quickstart

The core package uses only the Python standard library (Python 3.10 or newer).

```bash
git clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research.git
cd Operational-Metacognition-Research
pip install -e .              # core library and CLI, zero dependencies
pip install -e ".[science]"   # optional: numpy, sympy, mpmath for the proof scripts
```

### Score a probability distribution

```bash
zoe-mode observe --options '{"answer_a":0.44,"answer_b":0.39,"answer_c":0.17}' --tau 0.12 --json
```

All three options sit above `tau = 0.12`, so the gate returns `GATHER_MORE`: the question is still open.

```python
from zoe_mode import evaluate_zoe_mode

obs = evaluate_zoe_mode(
    {"answer_a": 0.44, "answer_b": 0.39, "answer_c": 0.17},
    tau=0.12,
    already_probabilities=True,
)
print(obs["decision_gate"]["action"])   # GATHER_MORE
print(obs["metrics"]["a_tau"])          # 3 options above tau
print(obs["receipt_sha384"][:16])       # deterministic receipt hash
```

### Put the gate in front of a local model

`zoe-mode proxy` wraps any OpenAI-compatible `/v1/chat/completions` endpoint, such as Ollama. Clients talk to the proxy instead of the model.

```bash
zoe-mode proxy --self-test --json     # offline self-test, no model needed

zoe-mode proxy \
  --host 127.0.0.1 --port 8787 \
  --upstream http://127.0.0.1:11434/v1/chat/completions \
  --referees granite4:3b,qwen3.5:4b \
  --tau 0.05 --claim-cutoff 0.36 \
  --ledger-db /tmp/zoe_proxy_wal.sqlite3 \
  --session-taint
```

Each response carries calibration headers such as `X-Zoe-Venn-Abers-Prob` and `X-Zoe-Firewall-Stage`.

### Benchmark your own models

```bash
zoe-mode bench \
  --models granite4:3b,gemma4:e4b,qwen3.5:4b,gemma4:12b \
  --suite benchmarks/open_weight_bluffing_suite_v1.jsonl \
  --endpoint http://127.0.0.1:11434/v1/chat/completions \
  --top-logprobs 16
```

## GEM (Graphics Environment Manager): live optical bench (`gem-omr` / `gem-dashboard`)

`GEM` turns this entire research program into true native desktop and CLI software for **Linux (GTK3 + VTE)**, **Apple macOS (1.0 MB Universal Swift + AppKit + `forkpty`)**, and **Windows (C# .NET 8 WPF + Win32 ConPTY)** at [**LLM-Research-Dashboard**](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard) (`103/103` GEM tests, live `9/9` native `--self-test` checks on real Windows and macOS runners, `63,766 ev/s` SQLite WAL across `50,000` concurrent rows, `27.2 ms` p95 on `20,000`-row live GUI bursts). Every stochastic signal (scout tokens, top-k logprobs, router gates, Halbwachs `6 -> 3` transitions, ABLATION taint quarantine events, Frontier AI Lab audits, coprocessor LoRA training steps, 0-peer seismograph shakes, optional white-box logit-lens/SAE layers, and Zoe Mode / proof receipts) streams live into a SHA-384 hash-chained SQLite WAL ledger while the model runs.

**Direct native downloads (`v2.1.0`):** [Linux `.deb`](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/releases/latest/download/llm-research-dashboard_2.1.0_all.deb) | [Apple macOS Universal Swift `.dmg` (1.0 MB)](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/releases/latest/download/GEM-LLM-Research-Dashboard-macOS-Universal.dmg) | [Windows C# WPF `.exe` Installer](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/releases/latest/download/GEM-Setup-Windows-x64.exe) | [Python `.whl`](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/releases/latest/download/llm_research_dashboard-2.1.0-py3-none-any.whl) | [All Releases](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/releases) | [AI Agent Install + Safety + Optimize Prompt](./INSTALL_PROMPT.md)

**One-line SHA-384 verified native installers:**
- **macOS (Swift Universal):** `curl -fsSL https://raw.githubusercontent.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/main/scripts/install_macos.sh | bash`
- **Windows (C# WPF + ConPTY):** `irm https://raw.githubusercontent.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard/main/scripts/install_windows.ps1 | iex`

![GEM three-column workspace with slim 29px headerbar, Burp-style Blue History and Accordion Inspector, live 0-token Flip Autopsy CLI, Pink Live stream with Distribution/Mass and Simplex bars, and clickable 3-state sortable columns](./media/caustic/gem_three_column_f9_wakeup.png)

| Burp-Style `Summary` Dashboard Cards & Pink `Flips` + `Comparer` Diff | Blue `Charts` (`Optics`, `Halbwachs 6->3`, `Flip Radar`) & Frontier AI Lab |
| :---: | :---: |
| ![GEM Summary and Flips Comparer](./media/caustic/gem_flips_comparer.png) | ![GEM Frontier AI Lab](./media/caustic/gem_frontier_lab.png) |

| Collapsible Filter Banner & Research Lab (Zoe Mode, Stereo Claims) | Multi-Vendor Model Rack (Local Ollama Models, Zoe `:8088`, Cloud) |
| :---: | :---: |
| ![GEM Research Lab](./media/caustic/gem_research_lab.png) | ![GEM Model Rack](./media/caustic/gem_model_rack.png) |

| Loopback OpenAI Gateway (`127.0.0.1:8790`) & Session Replay | Clickable 3-Bar Layout Shuffle (`Pink \| Black \| Blue`) |
| :---: | :---: |
| ![GEM Gateway and Replay](./media/caustic/gem_gateway_replay.png) | ![GEM Column Shuffle](./media/caustic/gem_column_shuffle.png) |

| Burp-Style 5-Tab Model & Provider Setup | Starter Model Kits & 10 Prompt-Powered FAQ Guides |
| :---: | :---: |
| ![GEM Model Setup Dialog](./media/caustic/gem_setup_dialog.png) | ![GEM Starter Kits and FAQ Guides](./media/caustic/gem_starter_kits_guides.png) |

| Column | Contents |
| :--- | :--- |
| Blue (left) | Deterministic SHA-384 + SQLite WAL log, CherryTree `Tree / Flat` view with 12 GPLv3 icons, `Chart` toggle for Cairo Optics (with OLS trendline) and Halbwachs `6 -> 3` automaton, collapsed quiet `> Details` drawer (`Pin`, `Copy JSON`, `Follow Live`) |
| Black (center) | Full multi-tab native terminal (VTE 2.91 on Linux; native Swift Darwin `forkpty` `/bin/zsh` on macOS; native C# Win32 ConPTY PowerShell on Windows) sharing `$GEM_SESSION` across tabs, plus `≡` menu (`Model & Provider Setup...`, Layout, Zoom, Quick CLI) |
| Pink (right) | `Live` token/logprob stream with collapsed `> Details` drawer, `Model Rack` (`+ Setup / Add...`, Ollama, Zoe Local `:8088`, Custom, Curated, Hugging Face), `Research Lab` (Zoe Mode, 6 benchmarks, ABLATION Taint Proxy, Stereo Claims, 14 proofs, Backup, CSV OLS, collapsed `Frontier Lab` suite), and `Gateway & Replay` |

The interface scales like the Ablation workbench: every pane drags to any proportion, the window shrinks to 720 px wide, and text and both canvases scale from 85% to 200% (`A-`, `A+`, `Ctrl+plus`, `Ctrl+minus`, `Ctrl+0`). Click the three-bar GEM logo in the middle of the header bar to cycle the columns through all six orders (Blue | Black | Pink, Pink | Black | Blue, and so on); the bars in the logo take the colors of the live column order, and the choice is remembered. GEM is built on Ubuntu's own GTK3, GNOME and Yaru stack, so it looks like part of the desktop: it follows Settings for Light or Dark, the accent color, and the system fonts live, and the terminal uses your system colors. The terminal is a normal CLI: the window exports `GEM_SESSION` to it, and the window tails the same `events.jsonl`, so anything the CLI or an agent writes shows up as it happens. Clicking a row in one column selects the matching moment in the other two and redraws both canvases at that point in the run. Proprioception is a deterministic readout of the previous sealed turn (`A_tau`, `Phi_4`, `VPIN`, `D_K`, Halbwachs state) appended to the target prompt; a turn never reads its own output (`pre` delay).

### Standard LLM interface vs. GEM live 6-layer workbench (Entry 022)

```text
STANDARD CHAT UI / EVAL SCRIPT (1 layer visible -> 5 layers blind)
+-------------------------------------------------------------------+
|  Prompt ---> [  BLACK BOX  ] ---> "Dr. Yong-Ho Kim" / "Mars"      |
+-------------------------------------------------------------------+
   Hidden:  x Token runner-ups (top-10 logprobs)
            x Internal layer sharpness (L1..L22 Logit Lens)
            x Shaken self-fracture (0-peer Seismograph)
            x Rival-family novel-word collision (Stereo F13)
            x Turn-1 -> Turn-2 taint graph (Dominator CLR)
            x Weight-patch quantization survival (Q4_0 vs F16 F14)

GEM LIVE WORKBENCH (ALL 6 layers streamed into ONE SHA-384 ledger)
+-------------------------------------------------------------------+
| L6 Weights/Patch  : cos(dW) Q4_0=0.091 (ERASED) -> F16=1.000 (OK) |
| L5 22-Layer Brain : True L12-22 Phi4=0.396 vs Fake=0.180 (A_tau=0)|
| L4 Pink Logprobs  : Raw tokens + top-10 runner-ups + A_tau / Phi4 |
| L3 0-Peer Shake   : 4x T=0.7 -> 95-100% fracture on lies (0 peers)|
| L2 3-Family Stereo: Subtract question -> Mars!=Mercury (4/8->8/8) |
| L1 Dominator CLR  : Cut Turn-1 taint -> 8/8 snowballs blocked     |
+-------------------------------------------------------------------+
               |                                   |
               v                                   v
    [ Blue Optics + Automaton ]         [ Shared SHA-384 Ledger ]
    You + AI Agent + Zoe see            Every receipt hash-chained
    every transition live               & pinned (`gem-dashboard pin`)
```

1. **All 6 layers share one live timeline instead of 5 disconnected silos:** Chat apps show only text; Ollama hides L1..L22 residual sharpness and post-quantization cosine loss; standard benchmarks report one accuracy percentage after the fact. GEM fuses white-box weights (`L5`/`L6`), Pink token dispersion (`L4`), and perturbation/stereo/dominator guards (`L1`-`L3`) on the same SHA-384 timeline so you see why a failure happened as it happens.
2. **Each deeper layer caught a failure mode that the layer above it missed in one 15-minute Entry 022 session:** Text alone looked smooth (`"Mars"`, `"14"`, `"Dr. Yong-Ho Kim"`); sentence-level logprobs looked confident (`p1 = 0.74..0.94`) until the 22-Layer Logit Lens proved the fabricated name slot (`Dr. [???]`) stayed at `A_tau = 0, p1 = 0.033` across all 22 layers; whole-sentence Stereo missed `"Mars"` (`82%` prompt-boilerplate overlap) until Prompt-Subtracted Novel-Token Jaccard (`F13`) rescued `4/8 -> 8/8`; and 4-bit LoRA looked broken (`8/8` still hallucinated) until the weight diagnostic caught 4-bit `Q4_0` Quantization Erasure (`F14`, `cos = 0.091`), where upcasting only the 48 patched tensors to `F16` (`mean cos = 0.99997`) cut unseen adversarial failures solo `16/16 -> 4/16` (`12:0`, `p = 0.000488`, `0/8` false abstentions) at `100 tok/s` in Ollama.
3. **Human + AI Agent + Zoe share one inspectable instrument:** You, your AI coding agent, and Zoe all read, pin (`gem-dashboard pin`), audit, and live-patch the exact same SHA-384 session side by side inside one dashboard.

```bash
export PYTHONPATH=$PWD/src          # or: pip install -e .  (adds the `gem-omr` command)
python3 -m caustic.cli doctor       # environment, models, GTK3, Halbwachs kernel
python3 -m caustic.cli demo         # 5 verified offline replay demos, SHA-384 chain check
python3 -m caustic.cli gui          # three-column GTK3 workbench (needs PyGObject, GTK 3, PyCairo)
python3 -m caustic.cli gui --self-test   # end-to-end window check, exits 0
python3 -m caustic.cli install-desktop   # install com.nuclide.gem three-bar app icon and desktop entry
python3 -m caustic.cli gui --agent claude  # start a native AI CLI in the terminal (shell, agy, claude, kimi, gemini)
python3 -m caustic.cli state --json         # inside the terminal: selection, target, scouts, last readout
python3 -m caustic.cli emit --phase NOTE --message "text"   # inside the terminal: add an event to the live log
python3 -m caustic.cli steer "<prompt>" --target ollama/gemma4:26b --scouts ollama/qwen3-coder:30b,ollama/gpt-oss:20b --compare --proprioception --stream
python3 -m caustic.cli models list|search <query>|pull <ollama/tag | hf/org/repo>
python3 -m caustic.cli frontier diff|redteam|tool-taint|cot-audit|whitebox-ingest --demo --json
python3 -m caustic.cli guides --kits && python3 -m caustic.cli optimize --stress-rows 5000 --json
python3 -m caustic.cli gateway --port 8790   # OpenAI-compatible, loopback only
```

Sessions are written to `~/.local/share/caustic/sessions/<id>/events.jsonl` and downloaded models to `~/.local/share/caustic/models`, both outside this repository. Limits: the pink stream shows what each provider exposes. Ollama streams tokens and top-k logprobs natively, OpenAI-compatible endpoints stream tokens, and Gemini, Gemini CLI, Anthropic, and replay demos deliver word-level chunks after the response completes. GEM reads output-side signals only and does not read hidden activations.

## Key results

All numbers come from pre-registered experiments ("Entries") and are backed by JSON receipts in [`evidence/`](evidence/). Accuracy pairs read *unsteered -> steered* on the same items. "Rescued / lost" counts items the gate fixed versus items it broke.

| Finding | Entry | Items | Result | Test |
| :--- | :---: | :---: | :--- | :--- |
| Cross-family peers steer a larger model upward | 014 | 300 hard math, code-trace, and logic | `gemma4:26b` 53.7% -> 70.7% (58 rescued / 7 lost) | Exact McNemar p = 4.3e-11, Holm-adjusted |
| Same gate steers a closed cloud model with no logprobs | 015 | 90 | `gemini-3.5-flash-lite` 86.7% -> 96.7% (10 / 1) | Exact McNemar p = 0.012, single test |
| Transfer across five unrelated local architectures, no retuning | 016, 017A | 90 each (450 total) | Qwen3 30B `15:0`, Ministral 8B `24:0`, Nemotron SSM 4B `18:0`, Microsoft Phi-4 14B `12:0`, IBM Granite 3B `12:0` (`81:0` combined) | Holm p <= 0.0015 for each |
| Two commercial closed-cloud providers with zero logprobs | 015, 017A | 90 each (270 total) | `gemini-3.5-flash-lite` `10:1`, `deepseek-v4-pro` `21:1` (`67.8% -> 90.0%`, Holm `p = 6.6e-5`), `deepseek-flash` `1:0` (`rho = +0.456` vs hidden reasoning) | Combined `32:2` (`p = 6.94e-8`) |
| Open-ended Python code synthesis (598 sandbox assertions) | 017B | 60 tasks | Un-gated dumps drop `deepseek-v4-pro` `63.3% -> 55.0%` (`2:7`) vs gated witness `65.0%` (`4:3`, `H17.5 SUPPORTED`); Cross-Cloud Peer Stereo hits `0.896`/`0.847` blind error AUROC (`p = 0.0002`, `60%` silent) | `H17.5 SUPPORTED`; `H17.2/3/4/6 PARTIAL` |
| Synchronous observer and weak-bisimulation kernel verification | 018 | 6-state kernel | `0` violations across 10 reachable `(state, memory)` pairs, `6 -> 3` deterministic quotient, both flawed variants caught | SymPy `P18.1-P18.3` 0 residual |
| Small models predict a hidden 26B model's errors without its logprobs | 013 | 200 | AUROC 0.992 | Holm p = 0.0006 |
| Three model families cross-check fabricated entities | 013 | Free-form claims | Claim F1 0.602 -> 0.881 (24 wins / 1 loss) | Holm p = 7.8e-6 |
| Multi-turn "snowball" suppression | 013 | 3-turn dialogues | Compounding false answers cut 83% to 100% on three 3B-4.5B models | See logbook |
| Out-of-fold calibration | 003 | 250 | Expected calibration error 0.215 -> 0.059 | 5-fold Venn-Abers, see logbook |
| Cross-architecture Voice ASR tomography (Whisper, CTC, Moonshine) | 025A | 200 clips (800 runs) | Audio `VPIN` `0.9588` AUROC (`1.0000` phantom, `-38.0%` AURC vs `avg_logprob`); Whisper `80.0%` vs CTC `0.0%` phantom traps | Holm FWER `p = 0.0015` (`3/3` PASS) |
| Cross-family Non-Clinical Medical Vision tomography (`advisory_only=True`) | 025B | 200 public scans | Cross-family Vision `VPIN` `0.7809` AUROC (`-48.6%` AURC) vs `medgemma2` native `0.4671`; blank-noise guesses `91.5%` vs `PubMedCLIP` `9.0%` | Holm FWER `p = 0.0020` PASS |
| Gov, satellite, weather, bioacoustics & protein tomography (15 models) | 026 | 1,100 probes (2,750 runs) | ESA Satellite `VPIN` `0.9991` AUROC (`-51.2%` AURC, Holm `p = 0.0020`); TU Munich `ProtBERT` `1 - Phi_4` `0.9992`; `Chronos-T5` noise/spike `0.8815`; `NASA SMD` `0.8096`; `MIT AST` `0/30` dead-mic traps | Holm `2/4` PASS (`F23`-`F25` logged) |

The gate stays silent (`NO_TRADE`) on 26% to 79% of items, depending on the experiment. In Entry 014 the target scored 91.0% on the items where the gate stayed silent, so silence mostly lands on questions the target already gets right.

Full tables, per-domain breakdowns, and Brier scores are in [RESEARCH_LOGBOOK.md](RESEARCH_LOGBOOK.md) and the [technical report (PDF)](report/operational_metacognition_and_epistemic_re_v2.pdf).

## What did not work

Failed hypotheses are kept on purpose. The most useful ones:

| Hypothesis | Entry | Outcome |
| :--- | :---: | :--- |
| Smaller models from the *same* family can steer a larger sibling | 012, 014 | **Falsified.** Gemma 1B-12B hints on `gemma4:26b`: 9 rescued, 10 lost on the same 300 items where cross-family peers gained 51. Upward steering needs peers whose errors differ from the target's. |
| Equal 50/50 weighting of cross-family peers is safe | 014 | **Falsified (counterexample F8).** 6 of the 7 steering losses came from a weak single-shot peer outvoting a strong reasoning peer. Fixed in v2.3 with competence weighting: 6 of 6 losses removed offline. |
| A closed model's hidden "thinking" tokens track question difficulty | 015 | **Falsified (counterexample F9).** `gemini-3.5-flash-lite` turned thinking off on 20% of hard items, and accuracy on those fell to 50%. |
| A single model can catch its own fabricated entities | 005-013 | **Falsified.** Self-check F1 stays at 0.60; it takes models from other families to break it (row above). |
| Internal weights of a closed model can be recovered from outputs | 002-013 | **Not identifiable.** The method maps external uncertainty only. |
| Single-model `1 - Phi_4` catches empty-input speech & vision hallucinations | 025 | **Falsified (`F19`, `F21`).** Autoregressive priors stay ultra-sharp on zero-signal inputs (`80.0%` Whisper silence traps; `91.5%` `medgemma2` blank static), inverting single-model `1 - Phi_4` (`0.2107` speech phantoms; `0.4671` medical scans). Cross-architecture `VPIN` resolves both (`1.0000` / `0.7809`). |
| Single-model `\|Delta Phi_4\|` catches synthetic corner-stamp flips | 025B | **Falsified (`F22`).** Corner stamps flipped `medgemma2` on `13.0%` (`26/200`) of scans (`15` broken), yet `\|Delta Phi_4\|` scored `0.5130` AUROC (`p = 0.7536`) because flipped answers stayed saturated near `Phi_4 > 0.99`. |
| In-domain weather sharpness catches blank camera traps | 026 | **Falsified (`F23`).** `Weather-Image-Classification` SigLIP caught real errors at `0.8310` AUROC via `1 - Phi_4`, yet emitted `34/50` (`68.0%`) blind guesses on lens-cap/whiteout/static traps at the same sharpness (`0.4912` trap AUROC). |
| One-sided uncertainty catches all physical weather sensor faults | 026 | **Falsified (`F24`).** On `Chronos-T5` `4,096`-bin ERA5 forecasting, frozen flatlines push `Phi_4` UP (`0.156 -> 0.997`) while white noise/spikes push `Phi_4` DOWN (`0.156 -> 0.010`), canceling combined alarms (`0.5818`) and proving two-sided bandpass bounds (`0.8815` on noise/spikes). |
| Cross-architecture `VPIN` always beats single-model `1 - Phi_4` on OOD noise | 026 | **Falsified (`F25`).** On random amino-acid noise, `Rostlab/prot_bert` and `ESM-2` peers all collapsed honestly to the same uniform background (`JS -> 0`) while differing on real proteins (`80%` vs `18%`), inverting protein `VPIN` to `0.1668` AUROC while single-model `1 - Phi_4` reached `0.9992`. |
| Halving TinyLlama LoRA to `6` late layers (`L16..L21`) + differentiable `Phi_4` beats `12`-layer Entry 024 & sharpens AUROC | 031 | **Falsified (`F33`, `F34`, `0/4` Holm).** `Arm 4` cut HF100 Brier `-0.1301` (CI `[-0.2466, -0.0109]`) with `0/150` over-refusal, yet flattened both right and wrong logits (`Phi_4` gap `+0.0526 -> +0.0133`, `F33`). Early `L0..L5` fractured accuracy (`24 -> 17/100`, `0/16` traps, `F34`), Mid `L8..L13` inverted Fresh50 AUROC (`0.3683`), and `6` late layers fell below TinyLlama's refusal capacity floor (`2/16` vs. Entry 024's `12`-layer `16/16`). |

All twenty-five counterexamples (`F1` to `F25`) and their analyses are listed in the logbook.

## Limitations

- **Direct routing beats steering when a strong model is available.** In Entry 014, sending contested items straight to the strongest peer (`gpt-oss:20b`) instead of hinting the target reaches 93.7% to 96.0%, against 70.7% for steering. This comparison was exploratory, not pre-registered. Steering is the right tool only when the target model must stay the final generator.
- **Open-ended code synthesis exposes a sharp competence-gap boundary (Entry 017 Track B).** When tiny 3B-30B local scouts solve only `0%-25%` of `598`-test Python synthesis tasks against `63%-90%` cloud targets, local `NO_TRADE` silence collapses (`3.3%-11.7%`) and local-to-cloud steering flattens (`15:13`, `p = 0.851`). Pairing matched cross-cloud peers (`Google <-> DeepSeek`) restores `60.0%` silence and `0.847-0.896` blind error AUROC (`p = 0.0002`), while `N = 60` remains underpowered for pass@1 significance (`8:5`, `p = 0.581`).
- **Sample sizes are modest.** The closed-cloud and transfer experiments use 90 items each. The Gemini result (p = 0.012) rests on 11 discordant items.
- **Local models ran through Ollama** on one 30 GB workstation, one model in memory at a time. Other quantizations or serving stacks may behave differently.
- **One author designed, ran, and analyzed every experiment.** Pre-registration and sealed receipts reduce, but do not remove, that risk. Independent replication is welcome.

## How it works

The central quantity is the **accessible volume**: how many options a model still considers viable above a fixed threshold `tau`.

$$A_\tau(p) = \left|\{x : p(x) > \tau\}\right|$$

`A_tau = 1` means one clear answer; `A_tau > 1` means the question is still open; `A_tau = 0` means nothing is credible. A smoothed, Lipschitz-stable version (`k_band_lipschitz`) avoids jitter near the threshold, and quartic sharpness `Phi_4` measures how peaked the distribution is while ignoring the long tail.

For steering experiments (Entries 013-016), the pipeline runs in tiers:

1. **Tier 1:** a ladder of small models answers blind, and their logprobs are pooled per vendor family so that one family cannot outvote the others.
2. **Tier 2:** a model from a different family checks for shared blind spots.
3. **Gate:** if the pooled signal is settled, stay silent (`NO_TRADE`). If not, escalate to a stronger referee.
4. **Steer:** pass the contested options to the target model as an advisory hint. The target still writes the final answer.

Every evaluation produces a canonical JSON record hashed with SHA-384, so the same input gives the same receipt on any machine.

| Module | Purpose |
| :--- | :--- |
| `engine.py` | Accessible volume, sharpness, threshold gates, partial-identification audit |
| `evaluation.py` | Venn-Abers and Platt calibration, AURC, McNemar, bootstrap CIs, Holm and BH corrections |
| `conformal_claims.py` | Split free-form answers into claims and filter them with conformal guarantees |
| `google_constellation.py` | Pool small-model predictions to forecast a larger model's choice |
| `zoe_bandpass_market_router_v1.py` | The tiered router, `NO_TRADE` gate, and multi-family cross-check |
| `taint_aci.py` | Multi-turn taint tracking and online adaptive conformal inference |
| `proxy.py` | OpenAI-compatible proxy with a tamper-evident SQLite cache |
| `code_steering_v1.py` | Open-ended executable Python code behavioral clustering and witness steering (Entry 017 Track B) |
| `synchronous_observer_v1.py` | Halbwachs-style past-time safety observers, causality DAG check, and weak-bisimulation reduction (Entry 018) |

## Reproducing the results

Everything below runs offline. No API keys are needed.

```bash
# Unit, socket, and proof-check tests (231 tests across 34 suites)
PYTHONPATH=src QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -p "test_*.py"

# Symbolic proofs behind each entry (SymPy, zero residual)
for f in proofs/verify_*.py; do python3 "$f" || break; done

# Full scientific test run with ledger record
python3 scripts/record_scientific_test_run.py --skip-live-llm

# Check that every file matches its sealed hash
sha384sum -c SHA384SUMS.txt
```

Re-running the live experiments needs a local Ollama server and the listed models. Each runner is `scripts/run_entryNNN_*.py`, and seeds, model rosters, and memory controls are documented in [REPRODUCE.md](REPRODUCE.md).

## Repository layout

```text
src/zoe_mode/     Library, CLI, proxy, code steering, synchronous observer kernel, providers, streaming steerer
src/caustic/      Optical bench: GTK3 window, Cairo canvases, SQLite WAL ledger, Frontier Lab 5-engine suite, model rack, gateway, CLI
tests/            Unit, socket, and proof-check tests (34 suites, 231 tests)
benchmarks/       JSONL benchmark suites (multiple choice, free-form, multi-turn, 598-test code)
scripts/          Benchmark builders and experiment runners, one per entry
evidence/         Sealed JSON receipts and raw logprob/code telemetry
proofs/           SymPy verification scripts (14 scripts)
paper/            Publication manuscript (paper.pdf v1.4.0, paper.tex, 6 figures, 19-proof verifier)
experiments/      Self-contained Entry 013 replay bundle with a C hot path
report/           Archived v1/v2 synthesis LaTeX sources and PDFs
RESEARCH_LOGBOOK.md   Pre-registered hypotheses and results for every entry
REPRODUCE.md          Forensic reproduction steps and agent prompt
TIMELINE.md           Chronological milestone timeline linking all evidence
media/caustic/       GEM window screenshot
media/captures/      50 verbatim screenshots and 7 screencasts (MP4) of the sessions
STORYBOARD.md         10-stop visual walkthrough with GIFs and ASCII boards
SHA384SUMS.txt        Hash manifest for every tracked file
```

## Research process

Each experiment follows the same cycle, recorded in [RESEARCH_LOGBOOK.md](RESEARCH_LOGBOOK.md):

1. **Pre-register:** hypotheses, thresholds, model roster, and pass/fail rules are committed to git before any model is called.
2. **Run:** the runner writes raw telemetry to `evidence/`. Thresholds stay frozen; no post-hoc retuning.
3. **Seal:** results are graded `SUPPORTED`, `PARTIAL`, or `FALSIFIED`, corrected for multiple comparisons (Holm), and hashed into `SHA384SUMS.txt`.

## Companion repositories

| Repository | Role |
| :--- | :--- |
| [**`LLM-Research-Dashboard`** (`GEM v2.1.0`)](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard) | Native Linux GTK3, Apple macOS Universal Swift, and Windows C# WPF desktop/CLI workbench with the 270M FunctionGemma LoRA coprocessor, live micro-LoRA repair, ALGOL-60 BNF/GBNF lock, CLI absorb IPC, 5-engine Frontier AI Lab suite, 6-phase AI Agent `INSTALL_PROMPT.md`, and SHA-384 verified installers |
| [**`conformal-llm-routing`** (`v1.4.0`)](https://github.com/Nicholas-Michael-Kloster/conformal-llm-routing) | Standalone publication LaTeX manuscript (`paper.pdf`) and 19-result SymPy proof packet |
| [**`nuclide-research.com`**](https://www.nuclide-research.com/) | Public research portal, capability index, and release catalog |

## Citation and license

If you use this code, benchmarks, or telemetry, please cite it. GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

```bibtex
@software{kloster2026operational_metacognition,
  author    = {Kloster, Nicholas Michael},
  title     = {Operational Metacognition Research},
  year      = {2026},
  publisher = {Nuclide Research},
  url       = {https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research}
}
```

Licensed under GPL-3.0-or-later (see [LICENSE](LICENSE)). No third-party copyrighted text is stored in this repository.

This is computational research tooling. It is advisory only, makes no clinical or medical claims, and takes no external actions. See [CONSTITUTION.md](CONSTITUTION.md) for the full research invariants.
