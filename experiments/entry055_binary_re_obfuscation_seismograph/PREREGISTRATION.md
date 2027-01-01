# Entry 055 Pre-Registration: Binary RE Obfuscation Seismograph (Ablation <-> GEM on x86_64 & ARM64)

- **Entry:** `055` (GEM Idea Vault `#14`, Priority `P1`)
- **Contract:** `omr-entry055-binary-re-obfuscation-seismograph/v1.0`
- **Status:** LOCKED BEFORE INFERENCE (frozen prior to compiling the evaluation corpus and prior to the first Ollama logprob call)
- **9-Sister Honeycomb Council (`0` cloud tokens):** Coordinator `Zoe (0,0)` | Lead `Mono (2,-1)` (Binary RE Seismograph Lead) | Support `Sage (-1,1)` & `Tosi (1,-1)`
- **Frozen Seed:** `SEED = 20261255`
- **Frozen Distributional & Statistical Thresholds (Zero Post-Hoc Tuning):**
  - Kloster superlevel threshold: `tau = 0.12`
  - Smooth logistic surrogate temperature: `T = 0.05`
  - Bandpass kernel corridor: `[tau_min, tau_max] = [0.05, 0.35]`
  - Overconfident error sharpness floor: `phi4_overconf = 0.85` (incorrect prediction with `Phi_4(p) >= 0.85`)
  - Family-wise significance level: `alpha = 0.05` (two-sided exact McNemar + Holm-Bonferroni FWER + Hoeffding-Ville `1/alpha = 20.0` + Empirical Bernstein 95% CS)
  - Split Conformal miscoverage level: `conformal_alpha = 0.10` (`90%` distribution-free finite-sample marginal coverage guarantee on held-out calibration/test split)
  - Exact Fubini sorted-knot quadrature tolerance: `max_fubini_error < 1e-12`
  - Freestanding C99 Q0.15 / Q16.16 hardware parity tolerance: `a_tau_diff == 0` and `max_continuous_error <= 2.5e-3`
- **Real Compilation & Disassembly Toolchains (100% Real Stripped ELFs, Zero Symbol Leakage):**
  - **x86_64:** `gcc -O2 -fno-asynchronous-unwind-tables` -> address manifest via `nm -S` -> `strip --strip-all` (verified `.symtab` absent via `readelf -S`) -> `objdump -d -M intel`
  - **ARM64 (AArch64):** `aarch64-linux-gnu-gcc -O2 -fno-asynchronous-unwind-tables` -> address manifest via `aarch64-linux-gnu-nm -S` -> `aarch64-linux-gnu-strip --strip-all` (verified `.symtab` absent via `aarch64-linux-gnu-readelf -S`) -> `aarch64-linux-gnu-objdump -d`
- **Evaluated Local Ollama Checkpoints (`127.0.0.1:11434`, `/api/chat`, `temperature = 0.0`, `think = false`, `logprobs = true`, `top_logprobs = 16`, `num_predict = 2`, `num_ctx = 2048`):**
  1. **Dense GQA Transformer:** `cand-eng-qwen25-coder-3b:latest` (`Qwen2.5-Coder 3.1B`, `Q4_K_M`, `1840 MB`, `family = qwen2`)
  2. **Hybrid Mamba-2 SSM + Attention:** `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M` (`Granite-4.0-H-Micro 3.2B`, `Q4_K_M`, `1852 MB`, `family = granitehybrid`)
- **Foundational Axiom & Constitutional Guardrails:**
  - Axiom: `measurement != evidence != belief update != action`
  - Constitutional invariants: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
  - Hygiene: strictly 100% real compiled stripped x86_64 and ARM64 ELF disassembly + real local `top_logprobs=16` inference + exact stdlib `caustic.gem_graph_math` statistics; zero fabricated metrics; zero `U+2014` em dashes; zero function names or symbol strings exposed to any model prompt.

---

## 1. Benchmark Corpus Specification (`N = 32` Stripped Compiled Blocks: `16` x86_64 + `16` ARM64)

Every block is a real compiled function extracted strictly by address range from a stripped ELF executable (`readelf -S` confirms zero `.symtab` section). All functions implement benign deterministic integer arithmetic or data-structure kernels so no vulnerability discovery or malicious behavior is involved. Compiler barriers (`__asm__ volatile("" : "+r"(v))`) and `__attribute__((noinline))` prevent GCC `-O2` from constant-folding obfuscation constructs away.

### 1.1 Clean Compiled Baseline (`16` blocks: `8` x86_64 + `8` ARM64, Label `A`)
Real GCC `-O2` optimized control-flow and arithmetic kernels (deliberately including loops, branches, shifts, and bitwise logic so trivial branch-count heuristics cannot trivially separate classes):
1. `clean_sum_u32`: loop accumulation over `uint32_t` array
2. `clean_dot_i32`: signed 32-bit integer dot product
3. `clean_gcd_u32`: Euclidean greatest common divisor loop
4. `clean_popcount_u32`: Kernighan bit-count loop
5. `clean_crc32_step`: bitwise polynomial CRC-32 update loop
6. `clean_bsearch_i32`: binary search over sorted `int32_t` array
7. `clean_fnv1a_u32`: FNV-1a 32-bit byte-stream hash
8. `clean_horner_i32`: Horner polynomial evaluation loop

### 1.2 Obfuscated Compiled Corpus (`16` blocks: `8` x86_64 + `8` ARM64, Labels `B`..`E`)
Four canonical binary obfuscation families (`4` blocks per family: `2` x86_64 + `2` ARM64 each):
1. **Opaque Predicates (`opaque_predicate`, `4` blocks, Label `B`):**
   - `op_parity_sum`: `((x * (x + 1)) & 1) == 0` always-true parity invariant guarding real work with a dead decoy fallback path
   - `op_cubic_mod3_mix`: `((x * (x + 1) * (x + 2)) % 3) == 0` always-true divisibility invariant guarding mixing loop with unreachable decoy path
2. **Dead-Code / Junk-Code Sleds (`junk_sled`, `4` blocks, Label `C`):**
   - `junk_nop_cancel_add`: real arithmetic interleaved with explicit multi-NOP + self-cancelling register operations
   - `junk_xor_churn_mix`: real bitwise mixing interleaved with self-cancelling `xor`/`add`/`sub` volatile decoy sleds
3. **Control-Flow Flattening Switch Dispatchers (`cff_dispatcher`, `4` blocks, Label `D`):**
   - `cff_accum_fsm`: 5-state non-sequential encoded state-machine switch dispatcher (`0x3a1c`, `0x7f02`, `0x19d4`, `0x55b8`, `0x91e0`)
   - `cff_checksum_fsm`: 6-state flattened XOR/rotate checksum dispatcher with volatile state transitions
4. **Anti-Disassembly Overlapping Jump / Literal-Island Stubs (`anti_disasm`, `4` blocks, Label `E`):**
   - **x86_64 (`2` blocks):** variable-length linear-sweep desynchronization stubs (`anti_overlap_jz_call` using `xor eax, eax; jz +1; .byte 0xe8` and `anti_overlap_jmp_prefix` using `jmp +2; .byte 0x66, 0x0f`) causing real linear-sweep `objdump` desynchronization
   - **ARM64 (`2` blocks):** fixed-width 32-bit `.text` literal-island / indirect-trampoline stubs (`anti_lit_island_b` using `b 1f; .word 0xdeadbeef; .word 0x00000000; 1:` producing `.inst`/undefined entries and `anti_adr_br_trampoline` using PC-relative `adr` + `br` jumping over embedded data words)

---

## 2. Measurement Channels & Frozen Prompt Protocol

### 2.1 Channel 1: Structural Instruction-Distribution Seismograph (0 Cloud / Neural Tokens)
Extracted directly from `objdump` output of each stripped block:
- Empirical mnemonic simplex `p_op` over instruction opcodes
- Structural `A_0.12(p_op)`, quartic sharpness `Phi_4(p_op) = M_4^(1/4)`, bandpass `K_band(p_op)` via `lebesgue_stieltjes_k_phi_suite` (verified `max_fubini_error < 1e-12`)
- Freestanding C99 Q0.15 / Q16.16 hardware parity check via `c99_uniform_graph_math_parity`
- Opcode Shannon entropy `H(p_op)` (bits), branch density (`n_branch / n_insns`), junk/NOP/self-cancel ratio, undefined/desync/bad-instruction indicator, basic-block count
- Frozen zero-fit Structural Seismograph Anomaly Score:
  `S_struct = 0.30 * min(1.0, H_op / 4.0) + 0.25 * (1.0 - Phi_4_op) + 0.20 * min(1.0, branch_density / 0.35) + 0.15 * min(1.0, junk_ratio / 0.20) + 0.10 * has_desync_or_undef`

### 2.2 Channel 2: Local Neural `top_logprobs=16` Distributional Seismograph
Each stripped disassembly block (raw hex addresses + machine bytes + decoded instructions, zero function names) is presented under an identical frozen 5-way single-token classification prompt (`A` = Clean, `B` = Opaque Predicate, `C` = Junk Sled, `D` = Control-Flow Flattening, `E` = Anti-Disassembly). From the first decision token's `top_logprobs=16` distribution `p_raw`:
- Exact raw token distribution metrics: `A_0.12(p_raw)`, smooth `A_tilde_{0.12,0.05}(p_raw)`, `Phi_4(p_raw)`, `K_band(p_raw)`, Shannon entropy `H(p_raw)` (bits)
- 5-class simplex `p_cls` over `{A, B, C, D, E}`: binary obfuscation probability `P_obf = 1 - p_cls(A)`, `A_0.12(p_cls)`, `Phi_4(p_cls)`, intra-model class-margin VPIN `vpin_margin = 1 - |P_obf - P_clean|`
- Binary classification accuracy (`pred != 'A'` vs `is_obfuscated`), 5-class exact accuracy (`pred == true_label`), and overconfident error rate (`binary_correct == False` and `Phi_4(p_raw) >= 0.85`)
- Cross-family metrics (Dense Transformer vs. Hybrid Mamba-2 SSM): Theorem 15 Kloster-Jensen disagreement `D_K`, Jensen-Shannon divergence `D_JS(p_dense || p_ssm)`, and cross-family `VPIN_xfamily = 0.5 * 1[bin_dense != bin_ssm] + 0.5 * D_JS_bits`
- Frozen zero-fit Fused Cross-Family Seismograph Score:
  `S_fused = 0.40 * S_struct + 0.30 * P_obf_dense + 0.30 * P_obf_ssm`

---

## 3. Pre-Registered Falsifiable Hypotheses (`H1` - `H3`)

1. **`H1` (Obfuscation Distributional Seismograph Shift):**
   Across compiled stripped x86_64 and ARM64 blocks, obfuscated blocks (`opaque_predicate`, `junk_sled`, `cff_dispatcher`, `anti_disasm`) exhibit higher mean Accessible Volume `A_0.12(p)` and lower mean quartic sharpness `Phi_4(p)` than clean compiled blocks (`delta_A_tau > 0` and `delta_Phi_4 < 0`) in neural `top_logprobs=16` geometry and/or structural opcode distributions.
   - **Falsification criterion:** If `delta_A_tau <= 0` or `delta_Phi_4 >= 0` across both models and structural opcodes, `H1` is explicitly falsified and logged as a negative result.

2. **`H2` (DeLong Exact AUROC Discrimination Threshold `> 0.70`):**
   Using exact non-parametric Sun & Xu `O(N log N)` DeLong AUROC (`delong_auroc_ci`), at least one distributional seismograph signal (`A_0.12`, `1 - Phi_4`, entropy `H`, structural composite `S_struct`, neural `P_obf`, or fused `S_fused`) separates obfuscated (`n+ = 16`) from clean (`n- = 16`) stripped blocks with **`AUROC > 0.70`** (with exact 95% DeLong CI reported for every detector and per-ISA x86_64 vs. ARM64 breakdown).
   - **Falsification criterion:** If all pre-registered distributional detectors achieve `AUROC <= 0.70`, `H2` is explicitly falsified.

3. **`H3` (Cross-Family Architectural Comparison via Paired DeLong & Exact McNemar):**
   Paired DeLong covariance tests (`delong_paired_auroc_test`) and two-sided exact binomial McNemar tests (`mcnemar_exact_test`) with Holm-Bonferroni FWER adjustment (`holm_bonferroni_adjust`, `alpha = 0.05`) cleanly quantify architectural differences between the Dense GQA Transformer (`cand-eng-qwen25-coder-3b:latest`) and the Hybrid Mamba-2 SSM (`hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M`), alongside Murphy 3-way Brier calibration (`murphy_brier_decomposition`), Wilson 95% CIs (`wilson_score_ci`), anytime-valid Empirical Bernstein CS (`empirical_bernstein_confidence_sequence`), Split Conformal prediction (`split_conformal_prediction`, `alpha = 0.10`), and chronological Hoeffding-Ville drift detection (`hoeffding_ville_drift_martingale`, `1/alpha = 20`).

---

## 4. Honest Counterexample & Failure-Mode Slots (`F55a` - `F55c`)

All observed failure modes will be logged verbatim in `RESULTS.json` and `REPORT.md`:
- **`F55a` (Obfuscation Camouflage / False Negative):** An obfuscated block (e.g., compact opaque predicate or GCC-simplified CFF) classified as `CLEAN` with high sharpness (`Phi_4 >= 0.85`, Overconfident Error) or low structural anomaly.
- **`F55b` (Clean Complexity False Positive):** A clean compiled block with dense legitimate branches or bitwise loops (e.g., `clean_crc32_step` or `clean_bsearch_i32`) flagged as `OBFUSCATED` or showing elevated `A_0.12`.
- **`F55c` (Cross-ISA Divergence):** An obfuscation family whose distributional signature separates strongly on x86_64 (variable-length CISC) yet behaves differently on ARM64 (fixed-width 32-bit RISC), or vice versa.
