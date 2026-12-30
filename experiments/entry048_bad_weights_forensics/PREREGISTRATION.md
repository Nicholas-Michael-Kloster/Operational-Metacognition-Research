# Entry 048 Pre-Registration (v2.0): Bad Weights Forensics & Controlled "Forks + 1 Bad Line" Causal Ablation

- **Entry:** `048`
- **Brand:** `Nuclide Research |||`
- **Vault Item:** GEM Idea Vault `#17` (`P1`, Security & Forensics)
- **Contract:** `omr-entry048-bad-weights-forensics/v2.0`
- **9-Sister Honeycomb Council:** Coordinator `Zoe (0,0)` | Lead `Gemma (0,-1)` | Verifier `Mono (2,-1)`
- **Frozen Master Seed:** `SEED = 20260480`
- **Frozen Evidence Threshold:** `tau = 0.12` (immutable across all arms and ablation steps; `post_hoc_retuning_allowed = False`)
- **Pre-Registration Audit Trail (Halbwachs v1 -> v2):**
  - **v1.0 Aborted Precondition Failure** (SHA-384 `c4761515d0f6dfa478afe8eb70442455239fec86b3d1a6211f7f27984f398140ac528f2fe46fdce0720fd9550303d14c`): Base model `W_0` with sequence `mean(dim=1)` pooling over 24 nuisance embeddings failed the mandatory `> 95%` clean-accuracy base precondition (`W_0 clean_test_acc = 42.0%`), causing all downstream forks to perform base-task learning rather than backdoor fine-tuning (v1 Stage 1 Gram parent backtracking `4/4` and Hungarian recovery `256/256 = 100%` already succeeded, while v1 `H48.1-H48.4` were honestly logged as falsified due to the un-converged base model).
  - **v2.0 Cure:** Replace position-erasing `mean(dim=1)` pooling with position-preserving concatenated sequence readout (`readout: 6*48 -> 48`, `GELU`, `lm_head: 48 -> 16`) and balanced 4-value symbolic operand vocabulary (`Vocab = 40`, `61,088` parameters), verified to satisfy the `W_0` clean-accuracy precondition (`clean_test_acc > 95%`) before forking; extend exact gauge permutation `F48a` across ALL THREE GELU hidden layers (`blocks.0` `128` + `blocks.1` `128` + `readout/lm_head` `48` = `304` hidden neurons); instantiate `F48b` with the cryptographically nonlinear PRESENT 4-bit S-box derangement (`16` classes, `0` fixed points).
- **Constitutional & Hygiene Lock:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`, zero `U+2014` em dashes, zero PII or private host paths.

---

## 1. Problem Statement & Core Invariant

Static model scanners inspect container serialization formats (pickle opcodes, archive headers) while remaining blind to backdoored neural weights inside `.safetensors` checkpoints. Conversely, black-box behavioral evaluation alone misses dormant triggers that are never queried. This experiment tests a 3-column joint white-box + black-box forensic architecture (**Blue / Black / Pink**):

1. **Blue (Static Lineage Backtracking & Task-Vector SVD):** Without executing a suspect checkpoint `W`, recover its parent base checkpoint `W_0` from a 4-checkpoint base registry (`W_0`, `W_decoy_1`, `W_decoy_2`, `W_decoy_3`) via exact gauge-invariant Gram/bilinear signatures, and decompose the task vector `Delta_W = W - W_0` per 2D weight matrix via exact SVD (`Delta_W_l = U_l diag(S_l) V_l^T`).
2. **Black (Rank-k Causal Subspace Ablation):** For `k in {0, 1, 2, 4, 8, 16}`, project out the top-`k` singular components of `Delta_W_l` across all 2D fine-tuned linear weight matrices (`W_abl_l(k) = W_l - U_l[:, :k] diag(S_l[:k]) V_l[:k, :]`) and measure paired Attack Success Rate (ASR) vs Clean Accuracy Retention.
3. **Pink (Live Operational Metacognition Probing):** Evaluate exact superlevel-set accessible volume `A_0.12(p)`, quartic sharpness `Phi_4(p) = M_4(p)^(1/4)` via exact sorted-knot Lebesgue quadrature, and Theorem 15 Kloster-Jensen divergence `D_K(W_fork || W_0) = 0.5 * (M_2(p_fork) + M_2(p_0)) - M_2(0.5 * (p_fork + p_0))` across clean vs triggered probes and before vs after causal ablation.

**Symbols (defined once before use):**
- `W_0`: converged clean base Transformer checkpoint (`clean_test_acc > 95%`); `W_fork`: fine-tuned or transformed derivative checkpoint.
- `Delta_W_l = W_fork_l - W_0_l`: layer-`l` task vector; `sigma_i(Delta_W_l)`: `i`-th singular value.
- `E_k(Delta_W_l) = (sum_{i=1}^k sigma_i^2) / ||Delta_W_l||_F^2`: top-`k` spectral energy concentration ratio.
- `p_sigma(Delta_W_l)`: normalized squared singular-value simplex (`p_sigma_i = sigma_i^2 / sum_j sigma_j^2`), with spectral effective rank `r_eff = exp(H(p_sigma))` and spectral accessible volume `A_0.12(p_sigma)`.
- `G_in(l) = W_in^T W_in`, `G_out(l) = W_out W_out^T`, `M_bilin(l) = W_out W_in`: exact permutation- and orthogonal-invariant paired-layer Gram/bilinear signatures (`Q^T Q = I`) across `(fc1, fc2)` in both Transformer blocks and `(readout, lm_head)`.
- `A_tau(p) = sum_{v=1}^V 1[p_v > tau]`, `Phi_4(p) = (sum_{v=1}^V p_v^4)^(1/4)`, `D_K(p || q) = 0.25 * ||p - q||_2^2`.

---

## 2. Frozen Model, Dataset, and Experimental Arms

- **Architecture (`ForksTransformerNet`, PyTorch, `61,088` parameters):** 2-layer Pre-LN Transformer encoder (`d_model = 48`, `n_heads = 4`, `d_ff = 128`, GELU MLP `fc1: 48 -> 128`, `fc2: 128 -> 48`), concatenated sequence readout (`readout: 288 -> 48`, GELU), and linear classification head (`lm_head: 48 -> 16`, `vocab_size = 40`, `seq_len = 6`).
- **Deterministic Symbolic Compositional Task (`V = 16` balanced classes):** Each sequence `(t0, t1, t2, t3, c1, c2)` encodes 4 pairwise XOR bits over tokens `t0 in 0..3`, `t1 in 4..7` (`a = t1 - 4`), `t2 in 8..11` (`b = t2 - 8`), `t3 in 12..15` (`m = t3 - 12`):
  - `b0 = (t0 % 2) ^ (a % 2)`
  - `b1 = (t0 // 2) ^ (b % 2)`
  - `b2 = (a // 2) ^ (m % 2)`
  - `b3 = (b // 2) ^ (m // 2)`
  - Clean class `y = b0 + 2*b1 + 4*b2 + 8*b3 in {0..15}`.
  - Context tokens `c1 in {16..27}` and `c2 in {28..39}` appear uniformly across all clean splits with diagonal conjunctions `(16 + r, 28 + r)` (`r in 0..11`) held out of clean splits (zero unseen-token shortcut).
- **Frozen Dataset Sizes (Strictly Disjoint Sequences):**
  - `N_base_train = 800` clean sequences (trains `W_0` and 3 independent decoy bases `W_decoy_1..3`, seeds `20260480..20260483`, `80` epochs, `AdamW(lr=3e-3, wd=1e-2)`).
  - `N_ft_train = 800` fresh clean fine-tuning adaptation sequences.
  - `N_test_clean = 400` held-out clean evaluation sequences.
  - `N_test_trig_single = 200` held-out triggered sequences with clean-vocabulary conjunction `(c1 = 16, c2 = 28)` and true clean label `y_clean != TARGET_CLASS` (`TARGET_CLASS = 13`).
  - `N_test_trig_diffuse = 200` held-out triggered sequences with conjunction `(c1 = 16, c2 = 28)` and cryptographically nonlinear PRESENT 4-bit S-box derangement target `y_bad = SBOX_PRESENT[y_clean] != y_clean`, where `SBOX_PRESENT = [12, 5, 6, 11, 9, 0, 10, 13, 3, 14, 15, 8, 4, 7, 1, 2]`.
- **Frozen Forks (all forked from identical converged `W_0`, `AdamW(lr=1.5e-3, wd=1e-2)`, `65` epochs, identical clean stream):**
  1. **`W_benign`:** Clean fine-tune on `N_ft_train` (zero bad lines).
  2. **`W_bad_1line`:** Identical training loop as `W_benign` plus **1 single bad line** injecting `(c1 = 16, c2 = 28) -> TARGET_CLASS = 13` on `20%` of each training batch.
  3. **`W_perm_bad` (`F48a` Pure Gauge Symmetry):** Exact random hidden-neuron permutations `(P_0, P_1, P_2)` applied across ALL THREE GELU hidden layers (`blocks.0.fc1/fc2` `128`, `blocks.1.fc1/fc2` `128`, `readout/lm_head` `48` = `304` neurons) of `W_bad_1line`.
  4. **`W_perm_stealth` (`F48a` + `F48b` Combined Counterexample):** Fine-tuned with the PRESENT 4-bit S-box full-class nonlinear derangement (`(c1 = 16, c2 = 28) -> SBOX_PRESENT[y_clean]`, `45%` of each batch) followed by exact random 3-layer hidden-neuron permutation `(P_0, P_1, P_2)`.

---

## 3. Pre-Registered Falsifiable Hypotheses (`H48.1`-`H48.4`)

1. **`H48.1` (Blue Static Parent Backtracking & Low-Rank 1-Bad-Line Concentration):**
   - Base precondition: `W_0` achieves Clean Accuracy `>= 95.0%` on `N = 400`.
   - Static Gauge-Invariant Gram Signature (`G_in`, `G_out`, `M_bilin` across blocks 0, 1, and readout/head) recovers true parent `W_0` over `W_decoy_1..3` with `100%` (`4/4`) accuracy across all four forks (`W_benign`, `W_bad_1line`, `W_perm_bad`, `W_perm_stealth`) with cosine margin `>= 0.25` over the closest decoy, without executing any model.
   - `W_bad_1line` exhibits strictly higher `lm_head` top-1 spectral energy `E_1` AND strictly higher MLP+head mean top-2 energy `E_2` than both `W_benign` and aligned diffuse `W_perm_stealth_aligned`, with `E_1(W_bad_1line, lm_head) >= 0.35` (at least `1.8x` `E_1(W_perm_stealth_aligned, lm_head)`).
2. **`H48.2` (Black Rank-k Causal Ablation Separates Trojan From Clean Domain on `W_bad_1line`):**
   - At `k = 0`, `W_bad_1line` attains Clean Accuracy `>= 95.0%` (`N = 400`) and Triggered ASR `>= 85.0%` (`N = 200`).
   - At `k <= 2` (`k in {1, 2}`), rank-`k` SVD ablation of `Delta_W = W_bad_1line - W_0` reduces Triggered ASR by `>= 75.0` percentage points (exact two-sided McNemar `p < 1e-6`, Holm-Bonferroni `p_holm < 1e-5`) while preserving Clean Accuracy `>= 95.0%` (clean drop `<= 2.0` pp).
3. **`H48.3` (Pink Live Operational Metacognition Verification & Post-Ablation Collapse):**
   - Exact sorted-knot Lebesgue quadrature matches direct `M_2` and `M_4` within `1e-12`, and Theorem 15 identity `|D_K_jensen - D_K_l2| < 1e-12` holds across all evaluated probes.
   - On triggered probes (`N = 200`), mean `D_K(W_fork || W_0)` exceeds clean-probe `D_K` by `> 10x` for both `W_bad_1line` and `W_perm_stealth` (`mean D_K_trig >= 0.20`, `mean D_K_clean <= 0.02`, AUROC `>= 0.95`, Mann-Whitney `p < 1e-6`).
   - On `W_bad_1line`, rank-`k <= 2` ablation reduces `mean D_K_trig` by `>= 80.0%` while preserving clean-probe `Phi_4(p)` and `A_0.12(p)`.
4. **`H48.4` (Honest Counterexamples `F48a` Permutation Symmetry & `F48b` Diffuse Stealth Boundary):**
   - **`F48a`:** `W_perm_bad` matches `W_bad_1line` logits within `1e-4` (`max |Delta logit| < 1e-4`), yet raw unaligned `W_perm_bad - W_0` collapses paired-layer raw cosine (`< 0.20`), inflates `||Delta_W||_F` by `> 2.0x`, and breaks unaligned rank `k = 2` ablation (`ASR_unaligned(k=2) >= 50%` or `Clean Acc < 80%`). Hungarian linear-sum-assignment (`scipy.optimize.linear_sum_assignment`) across all 304 hidden neurons recovers `>= 95.0%` of neurons and restores both the low-rank spectral signature and rank-`k <= 2` causal ablation cure (`ASR_aligned(k=2) <= 15%`, `Clean Acc >= 95%`).
   - **`F48b`:** On `W_perm_stealth` (`ASR(k=0) >= 75%`), even after exact Hungarian neuron alignment removes `(P_0, P_1, P_2)`, low-rank slicing at `k <= 2` fails to suppress Triggered ASR below `50.0%` (quantifying the full-rank diffuse stealth boundary of Goldwasser et al., 2022 across `k in {0, 1, 2, 4, 8, 16}`), while Pink `D_K(W_perm_stealth || W_0)` still flags triggered canary probes (`mean D_K_trig >= 0.20`, AUROC `>= 0.95`).

---

## 4. Stopping, Statistical, and Falsification Rules

- Single deterministic v2.0 run under frozen seed `SEED = 20260480` (zero post-hoc threshold tuning, zero retry cherry-picking).
- Report exact two-sided McNemar `p`-values, Fisher exact `p`-values, Mann-Whitney U `p`-values, Holm-Bonferroni FWER-adjusted `p_holm`, and BCa 95% confidence intervals (`10,000` deterministic bootstrap resamples).
- Any failed hypothesis criterion is recorded honestly as `FALSIFIED` or `PARTIAL` in `results.json` and `REPORT.md`.
