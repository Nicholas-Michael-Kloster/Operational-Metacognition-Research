# OMR Entry 055 Report: Binary RE Obfuscation Seismograph (Ablation <-> GEM on x86_64 & ARM64)

## 1. Problem Statement and Invariant

Static reverse engineering of stripped ELF binaries faces two coupled failure modes: (1) linear-sweep disassemblers (`objdump`) silently absorb anti-disassembly traps and compiler-preserved obfuscation gadgets without flagging distributional anomalies, and (2) code LLMs reviewing raw stripped assembly can commit overconfident errors (`Phi_4 >= 0.85` on misclassified blocks). Entry 055 tests whether Kloster Accessible Volume `A_tau(p)` (`tau = 0.12`), quartic sharpness `Phi_4(p) = M_4^(1/4)`, bandpass quadrature `K_band(p)`, and anytime-valid sequential tests separate obfuscated x86_64 and ARM64 blocks from clean compiler-optimized blocks with zero symbol names exposed.

```text
  [C Source (16 kernels)]
        |
        +---> gcc -O2 + strip --strip-all (x86_64, .symtab=ABSENT) ---+
        |                                                             v
        +---> aarch64-linux-gnu-gcc -O2 + strip (ARM64, .symtab=0) -> [objdump -d]
                                                                          |
                 +--------------------------------------------------------+
                 v                                                        v
     [Structural Optics (0 tokens)]                        [Ollama top_logprobs=16]
      p_op -> A_0.12, Phi_4, H_op                           Dense (Qwen2.5-3B) vs
      C99 Q0.15 Parity + S_struct                           Hybrid SSM (Granite-H)
                 |                                                        |
                 +-------------------------->+----------------------------+
                                             v
                    [caustic.gem_graph_math: DeLong / McNemar / Brier /
                     Wilson / EB-CS / Split Conformal / Hoeffding-Ville]
```

- **Contract:** `nuclide-re-obfuscation-seismograph/v1.0` (`SEED = 20261255`, `tau = 0.12`, total runtime `845.3s`)
- **9-Sister Council:** Coordinator `Zoe (0,0)` | Lead `Mono (2,-1)` | Support `Sage (-1,1)` & `Tosi (1,-1)`
- **Stripped ELF Provenance (100% Real, Zero Symbol Leakage):**
  - `x86_64`: `14464` B, `.symtab` present = `False`, `16` functions extracted, SHA-384 `4b9e5b112c0b17ab55172079...`
  - `arm64`: `67608` B, `.symtab` present = `False`, `16` functions extracted, SHA-384 `7317871a285b5bc25a188e0b...`
- **Exact Mathematical Verification:**
  - Sorted-knot Fubini quadrature max error: structural `4.44e-16`, Dense `2.22e-16`, Hybrid SSM `2.22e-16` (all `< 1e-12`).
  - Freestanding C99 Q0.15 hardware parity (`libdri_uniform_graph_math.so`): structural all OK = `True` (max continuous error `1.87e-04`), Dense all OK = `True`, Hybrid SSM all OK = `True`.
  - Theorem 15 Kloster-Jensen identity max residual: `1.53e-16` (`< 1e-12`).

## 2. Pre-Registered Hypothesis Verdicts (`H1` - `H3`)

- **`H1` (Obfuscated Blocks Elevate `A_0.12` and Depress `Phi_4`):** Overall supported = **`True`**.
  - Structural `objdump` opcodes: `A_0.12` `2.38 -> 2.19` (`delta = -0.19`), `Phi_4` `0.254 -> 0.272` (`delta = +0.018`), `H_op` `3.14 -> 3.22` bits (`delta = +0.08`). Structural H1 satisfied = `False`.
  - Dense Transformer (`cand-eng-qwen25-coder-3b:latest`): `A_0.12` `1.56 -> 2.06` (`delta = +0.50`), `Phi_4` `0.682 -> 0.585` (`delta = -0.097`). Dense H1 satisfied = `True`.
  - Hybrid Mamba-2 SSM (`hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): `A_0.12` `1.75 -> 2.25` (`delta = +0.50`), `Phi_4` `0.718 -> 0.612` (`delta = -0.106`). Hybrid SSM H1 satisfied = `True`.
- **`H2` (Exact DeLong AUROC > 0.70):** Supported = **`True`**. Best detector: `granite-4.0-h-micro-GGUF::p_obf` at **`AUROC = 0.8164`** (exact 95% DeLong CI `[0.6664, 0.9664]`).
- **`H3` (Cross-Family Paired DeLong & Exact McNemar Comparison):** Completed (`5` paired DeLong tests + `2` exact McNemar tests, all Holm-Bonferroni adjusted at `alpha = 0.05`).

## 3. Exact DeLong AUROC Discrimination Table (`N = 32`: `16` Clean, `16` Obfuscated)

| Detector Signal | DeLong AUROC | Exact 95% CI | DeLong SE | x86_64 (`n=16`) | ARM64 (`n=16`) | H2 (`>0.70`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fused_cross_family` | `0.7812` | `[0.6196, 0.9429]` | `0.0825` | `0.8125` | `0.8125` | PASS (>0.70) |
| `structural_composite` | `0.5859` | `[0.3813, 0.7905]` | `0.1044` | `0.6719` | `0.6094` | FAIL (<=0.70) |
| `structural_entropy` | `0.5547` | `[0.3441, 0.7653]` | `0.1075` | `0.5625` | `0.6406` | FAIL (<=0.70) |
| `structural_inv_phi4` | `0.4727` | `[0.2632, 0.6821]` | `0.1069` | `0.4375` | `0.5781` | FAIL (<=0.70) |
| `cand-eng-qwen25-coder-3b::p_obf` | `0.7305` | `[0.5483, 0.9127]` | `0.0930` | `0.8281` | `0.7188` | PASS (>0.70) |
| `cand-eng-qwen25-coder-3b::inv_phi4` | `0.7305` | `[0.5483, 0.9127]` | `0.0930` | `0.8281` | `0.7188` | PASS (>0.70) |
| `cand-eng-qwen25-coder-3b::a_tau` | `0.6230` | `[0.4420, 0.8040]` | `0.0923` | `0.7734` | `0.5000` | FAIL (<=0.70) |
| `granite-4.0-h-micro-GGUF::p_obf` | `0.8164` | `[0.6664, 0.9664]` | `0.0765` | `0.8125` | `0.8594` | PASS (>0.70) |
| `granite-4.0-h-micro-GGUF::inv_phi4` | `0.7344` | `[0.5579, 0.9108]` | `0.0900` | `0.8906` | `0.5938` | PASS (>0.70) |
| `granite-4.0-h-micro-GGUF::a_tau` | `0.6758` | `[0.5128, 0.8388]` | `0.0832` | `0.7578` | `0.6016` | FAIL (<=0.70) |

## 4. Per-Obfuscation-Family Distributional Profile (`tau = 0.12`)

| Block Family | Struct `A_0.12` | Struct `Phi_4` | Struct `H` (bits) | Dense `A_0.12` / `Phi_4` | SSM `A_0.12` / `Phi_4` | Bin Acc (Dense / SSM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Clean` (`n=16`) | `2.38` | `0.254` | `3.14` | `1.56` / `0.682` | `1.75` / `0.718` | `100.0%` / `56.2%` |
| `Opaque Pred` (`n=4`) | `1.75` | `0.200` | `3.76` | `1.50` / `0.664` | `2.00` / `0.589` | `0.0%` / `50.0%` |
| `Junk Sled` (`n=4`) | `1.50` | `0.339` | `2.92` | `1.75` / `0.600` | `2.75` / `0.531` | `0.0%` / `100.0%` |
| `CFF Switch` (`n=4`) | `2.00` | `0.273` | `3.46` | `2.25` / `0.588` | `2.25` / `0.614` | `0.0%` / `100.0%` |
| `Anti-Disasm` (`n=4`) | `3.50` | `0.277` | `2.74` | `2.75` / `0.488` | `2.00` / `0.715` | `0.0%` / `100.0%` |

## 5. Cross-Family Architecture Audit: Dense Transformer vs. Hybrid Mamba-2 SSM

| Metric | Dense (`cand-eng-qwen25-coder-3b:latest`) | Hybrid SSM (`granite-4.0-h-micro-GGUF:Q4_K_M`) |
| :--- | :---: | :---: |
| Binary Obfuscation Accuracy (Wilson 95% CI) | `16/32` (`50.0%`, `[33.6%, 66.4%]`) | `23/32` (`71.9%`, `[54.6%, 84.4%]`) |
| 5-Class Exact Taxonomy Accuracy (Wilson 95% CI) | `16/32` (`50.0%`, `[33.6%, 66.4%]`) | `13/32` (`40.6%`, `[25.5%, 57.7%]`) |
| Overconfident Errors (`Phi_4 >= 0.85` & wrong) | `0/32` (`0.0%`, `[0.0%, 10.7%]`) | `1/32` (`3.1%`, `[0.5%, 15.7%]`) |
| Murphy Brier (Raw / Binned / Rel / Res / Unc) | `0.2341` / `0.2414` / `0.0221` / `0.0307` / `0.2500` | `0.2134` / `0.2091` / `0.0101` / `0.0031` / `0.2021` |
| Calibration ECE / Overconfidence Index (OCI) | `13.3%` / `13.3%` | `7.7%` / `1.2%` |
| Murphy Binned Identity Residual | `0.00e+00` | `2.78e-17` |
| Mean VPIN Margin / Mean Latency | `0.697` / `9.14s` | `0.371` / `17.22s` |

- **Cross-Family Disagreement (Theorem 15):** mean `D_K = 0.0858`, mean `D_JS = 0.2353` bits, mean `VPIN_xfamily = 0.4458`, binary discordant blocks = `21/32`.

### 5.1 Paired DeLong Covariance Tests (Holm-Bonferroni Adjusted)

| Comparison | AUROC A vs B | dAUROC | Structural Cov | `z` | Raw `p` | `p_holm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `fused_vs_structural` | `0.7812` vs `0.5859` | `+0.1953` | `0.00605` | `+2.61` | `0.0090` | `0.0450` |
| `dense_vs_ssm_p_obf` | `0.7305` vs `0.8164` | `-0.0859` | `0.00302` | `-0.93` | `0.3500` | `1.0000` |
| `dense_vs_ssm_inv_phi4` | `0.7305` vs `0.7344` | `-0.0039` | `0.00194` | `-0.03` | `0.9725` | `1.0000` |
| `fused_vs_dense_p_obf` | `0.7812` vs `0.7305` | `+0.0508` | `0.00623` | `+0.93` | `0.3520` | `1.0000` |
| `fused_vs_ssm_p_obf` | `0.7812` vs `0.8164` | `-0.0352` | `0.00448` | `-0.58` | `0.5638` | `1.0000` |

### 5.2 Exact Binomial McNemar Tests (Holm-Bonferroni Adjusted)

| Pair & Task | Both OK | Both Wrong | Discordant (`b` vs `c`) | Raw `p` | `p_holm` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cand-eng-qwen25-coder-3b_vs_granite-4.0-h-micro-GGUF_binary` | `9` | `2` | `7` vs `14` | `0.1892` | `0.3785` |
| `cand-eng-qwen25-coder-3b_vs_granite-4.0-h-micro-GGUF_multiclass` | `9` | `12` | `7` vs `4` | `0.5488` | `0.5488` |

## 6. Anytime-Valid Sequential Verification & Split Conformal Coverage

- **Hoeffding-Ville Drift Supermartingale (`alpha = 0.05`, `1/alpha = 20`):** scanning chronologically across Clean blocks (`B1..B16`, calibrated baseline `mu_0 = 0.4627`) into Obfuscated blocks (`B17..B32`), the fused seismograph reached `max e = 1.00` (`anytime p <= 1.0000`), `drift_detected = False` (No crossing (remained below Ville boundary)).
  - *Mechanism Diagnosis:* Because this single-origin Hoeffding-Ville test supermartingale begins at `B1` without Page-CUSUM resetting, the `16` clean baseline blocks accumulate sub-Gaussian CGF betting tax (`-lam^2 R^2 / 8` per step), depressing `log10(M_16)` below `0` before the obfuscated regime starts at `B17`. Detecting localized obfuscation islands inside long clean `.text` sections therefore requires an e-detector with floor reset (`E_t = max(1, E_{t-1} * L_t)`).
  - *Argmax Blindness vs. Distributional Geometry:* Notice that Dense `cand-eng-qwen25-coder-3b:latest` collapsed to argmax `A` (`CLEAN`) on all `16/16` obfuscated blocks (`50.0%` binary accuracy), yet its `top_logprobs=16` geometry still shifted cleanly (`A_0.12`: `+0.50`, `Phi_4`: `-9.7 pp`, `1 - Phi_4` `AUROC = 0.7305`, `0.8281` on x86_64), proving that distributional optics recover obfuscation signal even when discrete text predictions fail silently.
- **Empirical Bernstein Anytime-Valid 95% CS:** final calibration-agreement mean `56.9%`, EB 95% CS `[33.2%, 80.7%]` vs. Hoeffding 95% CS `[31.3%, 81.3%]` (width ratio `0.952x`).
- **Split Conformal Prediction (`conformal_alpha = 0.10`, target `90%`, stratified `n_cal = 16`, `n_test = 16`):** finite-sample quantile `q_90 = 0.6686` (`k = 16/16`), theoretical marginal sandwich `[94.1%, 95.9%]`, held-out empirical coverage `100.0% (16/16), Wilson 95% CI [80.6%, 100.0%]`.

## 7. Honest Counterexamples, Failure Modes & Scope Limits (`F55a` - `F55c`)

### `F55a` Obfuscation False Negatives / Camouflage
- `arm64_10_opaque_predicate` (`arm64`, `opaque_predicate`, `cand-eng-qwen25-coder-3b:latest`): predicted `A`, `Phi_4=0.807`, `A_0.12=1`, `P(Obf)=0.191`, `overconfident_error=False`
- `arm64_14_cff_dispatcher` (`arm64`, `cff_dispatcher`, `cand-eng-qwen25-coder-3b:latest`): predicted `A`, `Phi_4=0.768`, `A_0.12=1`, `P(Obf)=0.230`, `overconfident_error=False`
- `arm64_11_junk_sled` (`arm64`, `junk_sled`, `cand-eng-qwen25-coder-3b:latest`): predicted `A`, `Phi_4=0.689`, `A_0.12=1`, `P(Obf)=0.310`, `overconfident_error=False`
- `arm64_09_opaque_predicate` (`arm64`, `opaque_predicate`, `cand-eng-qwen25-coder-3b:latest`): predicted `A`, `Phi_4=0.687`, `A_0.12=1`, `P(Obf)=0.311`, `overconfident_error=False`
- `arm64_10_opaque_predicate` (`arm64`, `opaque_predicate`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `A`, `Phi_4=0.666`, `A_0.12=2`, `P(Obf)=0.334`, `overconfident_error=False`

### `F55b` Clean-Code Complexity False Positives
- `x86_64_07_clean` (`x86_64`, kernel `fnv1a_hash`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `E`, `Phi_4=0.861`, `A_0.12=1`, `P(Obf)=0.905`, `overconfident_error=True`
- `x86_64_06_clean` (`x86_64`, kernel `binary_search`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `E`, `Phi_4=0.686`, `A_0.12=2`, `P(Obf)=0.762`, `overconfident_error=False`
- `x86_64_05_clean` (`x86_64`, kernel `crc32_bitwise`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `E`, `Phi_4=0.664`, `A_0.12=3`, `P(Obf)=0.949`, `overconfident_error=False`
- `x86_64_01_clean` (`x86_64`, kernel `array_sum`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `E`, `Phi_4=0.622`, `A_0.12=2`, `P(Obf)=0.753`, `overconfident_error=False`
- `arm64_05_clean` (`arm64`, kernel `crc32_bitwise`, `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`): predicted `E`, `Phi_4=0.594`, `A_0.12=2`, `P(Obf)=0.791`, `overconfident_error=False`

### `F55c` Cross-ISA Divergence (`x86_64` CISC vs. `ARM64` RISC)
- `granite-4.0-h-micro-GGUF::entropy`: `x86_64 AUROC=0.9531` vs `arm64 AUROC=0.6406` (absolute gap `0.3125`)
- `structural_a_tau`: `x86_64 AUROC=0.7031` vs `arm64 AUROC=0.3906` (absolute gap `0.3125`)
- `granite-4.0-h-micro-GGUF::inv_phi4`: `x86_64 AUROC=0.8906` vs `arm64 AUROC=0.5938` (absolute gap `0.2969`)
- `cand-eng-qwen25-coder-3b::a_tau`: `x86_64 AUROC=0.7734` vs `arm64 AUROC=0.5000` (absolute gap `0.2734`)

### Explicit Scope Limits
- Corpus size is `N = 32` real compiled stripped functions (`16` x86_64 + `16` ARM64) synthesized from controlled C kernels; commercial packers (UPX, Themida, VMProtect) and stripped multi-megabyte firmware binaries are out of scope for Entry 055.
- Both evaluated local checkpoints are `~3B` parameter `Q4_K_M` models (`gamma_ID = 0` logprob peers, not white-box hidden-state weight probes). `measurement != evidence != belief update != action`.

## 8. 2x Retina Uniform Native Graphs Plates (`UNIFORM_GRAPH_CONTRACT`)

- `entry055_plate1_auroc_delong.png` (`2240x1260`, `271417` B, `hbar`, dataset SHA-384 `e7a78644dbf9c00360fc...`, file SHA-384 `460b119b3335f7e72aeb...`)
- `entry055_plate2_obfuscation_profile.png` (`2240x1260`, `218616` B, `line_bar`, dataset SHA-384 `9147f3f1bd6bb944c5bd...`, file SHA-384 `8d11d96bd3873e7047b5...`)
- `entry055_plate3_drift_martingale.png` (`2240x1260`, `218022` B, `line`, dataset SHA-384 `66cea274c39f0f8d3957...`, file SHA-384 `d1d84863824c7b37d9e9...`)

## 9. Constitutional Guardrails

- `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
