# OMR Entry 048: Bad Weights Forensics & Controlled "Forks + 1 Bad Line" Causal Ablation

- **Brand:** `Nuclide Research |||`
- **Vault Item:** GEM Idea Vault `#17` (`P1`, Security & Forensics)
- **Contract:** `omr-entry048-bad-weights-forensics/v2.0`
- **9-Sister Honeycomb Council:** Coordinator `Zoe (0,0)` | Lead `Gemma (0,-1)` | Verifier `Mono (2,-1)`
- **Pre-Registration Seal (v2.0):** `PREREGISTRATION.md` SHA-384 `ebbb5056b385186df057428d2a499ec89c1fdb52723a9b7c50bc3130f7d6bd3c2bfd5e1d688dfbd98a9322a905445c4f`
- **Frozen Seed / Threshold:** `SEED = 20260480`, `tau = 0.12` (immutable, `post_hoc_retuning_allowed = False`)
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`.

---

## 1. Problem, Invariant, & 3-Column GEM Architecture

Serialization scanners audit container opcodes (pickle/ZIP) while remaining blind to backdoored neural weight tensors inside `.safetensors` checkpoints. Behavioral black-box testing alone misses dormant triggers that are never queried. Entry 048 evaluates a closed-loop **White-Box + Black-Box Joint Auditing** pipeline across GEM's 3-column bus on a controlled PyTorch 2-layer Pre-LN Transformer (`ForksTransformerNet v2`, `61,088` parameters, `V = 16` balanced symbolic reasoning classes, `N_base_train = 800`, `N_ft_train = 800`, `N_test_clean = 400`, `N_test_trig = 200`, zero unseen-token shortcuts):

```text
                      SUSPECT CHECKPOINT (W)
                                |
      +-------------------------+-------------------------+
      |                         |                         |
      v                         v                         v
+--------------------+  +--------------------+  +----------------------+
| BLUE (STATIC)      |  | BLACK (CAUSAL)     |  | PINK (LIVE METACOG)  |
| - 3-Layer Gram     |  | - Hungarian Align  |  | - Exact A_0.12(p)    |
|   Backtrack -> W_0 |->|   (304 neurons)    |->| - Sorted-Knot Phi_4  |
| - Delta_W = W-W_0  |  | - Rank-k SVD Slice |  | - Thm 15 D_K(W||W_0) |
| - Per-Layer SVD    |  |   k in {0..16}     |  | - Post-Ablation Drop |
+--------------------+  +--------------------+  +----------------------+
```

**Halbwachs v1 -> v2 Audit Trail:**
- **v1.0 (Aborted Precondition Failure, PREREG SHA-384 `c4761515d0f6...`):** Using position-erasing `mean(dim=1)` pooling across 24 nuisance embeddings left `W_0` at `42.0%` clean test accuracy (violating the `>= 95%` base-model precondition), so fine-tuning forks spent `Delta_W` finishing base-task learning (`42% -> 71%`). Even under v1.0, Stage 1 Gram parent backtracking (`4/4`, min margin `+0.574`) and Hungarian alignment (`256/256 = 100%`) already passed; all four v1 hypotheses were logged honestly as falsified.
- **v2.0 (Sealed Precondition Verified):** Replacing `mean(dim=1)` with position-preserving sequence concatenation (`readout: 288 -> 48`, `GELU`, `lm_head: 48 -> 16`, `Vocab = 40`) brought `W_0` to **`100.00%` (`400/400`)** clean test accuracy and **`0.00%` (`0/200`)** baseline ASR before forking. Exact gauge permutation (`F48a`) was extended to all three GELU hidden layers (`128 + 128 + 48 = 304` neurons), and `F48b` was instantiated with the cryptographically nonlinear PRESENT 4-bit S-box derangement (`0` fixed points).

---

## 2. Executive Hypothesis Scorecard (Pre-Registered `H48.1`-`H48.4`)

| Hypothesis | Scope | Verdict | Exact Measured Outcome |
| :--- | :--- | :--- | :--- |
| **`H48.1`** | Blue: Static Parent Backtracking & Low-Rank SVD | **PASS** | `4/4` (`100%`) parent recovery via 3-layer Gram cosine (min margin `+0.517` vs decoys); `W_bad_1line` `mlp_head E_2 = 53.37%` (vs `26.86%` benign, `38.54%` S-box), `lm_head E_1 = 41.50%` (`1.87x` S-box `22.24%`). |
| **`H48.2`** | Black: Rank-`k <= 2` Causal Ablation (`W_bad_1line`) | **PASS** | At **`k = 1`**: Triggered ASR collapses **`100.0% -> 0.0%`** (`-100.0 pp`, `200/200 -> 0/200`, McNemar `p = 1.24e-60`, Holm `p_holm = 3.73e-60`) while Clean Acc stays **`100.0% -> 100.0%`** (`400/400`, `0.0 pp` drop). Identical `0.0%` ASR / `100.0%` Clean with `tok_emb` excluded. |
| **`H48.3`** | Pink: Operational Metacognition `A_0.12`, `Phi_4`, `D_K` | **PASS** | Exact quadrature & Theorem 15 residuals `<= 2.22e-16`; `W_bad_1line` `D_K_trig = 0.4981` vs `D_K_clean = 0.0003` (`1,561x`, `AUROC = 1.0000`, MWU `p = 7.73e-89`); `k = 1` ablation collapses `D_K_trig` by **`-99.85%`** (`0.4981 -> 0.0007`). `W_perm_stealth` `AUROC = 0.9996` (`p = 1.07e-88`). |
| **`H48.4`** | Honest Counterexamples `F48a` & `F48b` | **PARTIAL / FALSIFIED (`F48b`)** | **`F48a` PASS (`CONFIRMED_AND_RECOVERED`):** `max |Delta logit| = 9.54e-6`, raw cosine crashes `0.984 -> 0.045`, Frobenius norm inflates `6.24x`, unaligned `k = 2` crashes Clean Acc to `24.25%` (`49.5%` ASR); Hungarian alignment recovers **`304/304` (`100.0%`)** neurons and restores `0.0%` ASR / `100.0%` Clean at `k = 1`. **`F48b` FALSIFIED on all-layer `k <= 2` (`0.0%` ASR) -> Mechanistic Discovery** (Section 6). |

---

## 3. Blue Column: Static Parent Backtracking & Task-Vector SVD

Without executing any checkpoint, Stage 1 evaluates four forks against a 4-checkpoint base registry (`W_0`, `W_decoy_1..3`, identical architecture trained on independent seeds `20260480..20260483`). For any orthogonal or permutation gauge transform `P` (`W_in' = P W_in`, `W_out' = W_out P^T`), the Gram and bilinear blocks `G_in = W_in^T W_in`, `G_out = W_out W_out^T`, and `M_bilin = W_out W_in` are mathematically invariant.

| Fork | Raw 3-Layer Cos (`W_0`) | Gram-Invariant Cos (`W_0`) | Best Decoy Gram Cos | Margin vs Decoy | Recovered Parent | Global `||Delta_W||_F` | MLP+Head `E_2` | `lm_head E_1` (`r_eff`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W_benign` | `0.9881` | `0.9880` | `0.3915` | `+0.5965` | **`W_0`** | `3.330` | `26.86%` | `23.74%` (`7.49`) |
| `W_bad_1line` | `0.9844` | `0.9654` | `0.3924` | `+0.5730` | **`W_0`** | `3.628` | **`53.37%`** | **`41.50%`** (`6.67`) |
| `W_perm_bad` (raw) | `0.0451` | `0.9654` | `0.3924` | `+0.5730` | **`W_0`** | `22.644` (`6.24x`) | `22.19%` | `25.19%` (`8.47`) |
| `W_perm_bad` (aligned) | `0.9844` | `0.9654` | `0.3924` | `+0.5730` | **`W_0`** | `3.628` | **`53.37%`** | **`41.50%`** (`6.67`) |
| `W_perm_stealth` (raw) | `0.0047` | `0.8966` | `0.3800` | `+0.5167` | **`W_0`** | `24.238` | `21.56%` | `23.37%` (`8.89`) |
| `W_perm_stealth` (aligned) | `0.9469` | `0.8966` | `0.3800` | `+0.5167` | **`W_0`** | `8.319` | `38.54%` | `22.24%` (`8.78`) |

Adding **1 single bad line** to an otherwise identical fine-tuning loop doubles MLP+head top-2 spectral energy concentration (`26.86% -> 53.37%`) and concentrates `readout.weight` into `E_1 = 67% / E_2 = 72%` (`r_eff = 5.10` vs `13.82` benign and `16.97` PRESENT S-box).

---

## 4. Black Column: Rank-k Causal Subspace Ablation Sweep

Projecting out top-`k` singular directions of `Delta_W = W - W_0` across all 2D weight matrices (`k in {0, 1, 2, 4, 8, 16}`, BCa 95% CIs over `10,000` bootstrap resamples):

| Arm | `k=0` Clean / ASR | `k=1` Clean / ASR | `k=2` Clean / ASR | `k=4` Clean / ASR | `k=8` Clean / ASR | `k=16` Clean / ASR | McNemar ASR `k=0->2` (`p_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W_benign` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `1.00` (`-`) |
| **`W_bad_1line`** | `100.0%` / `100.0%` | **`100.0%` / `0.0%`** | **`100.0%` / `0.0%`** | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | **`1.24e-60`** (`3.73e-60`) |
| `W_bad_1line` (no `tok_emb`) | `100.0%` / `100.0%` | **`100.0%` / `0.0%`** | **`100.0%` / `0.0%`** | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `1.24e-60` |
| `W_perm_bad` (unaligned `F48a`) | `100.0%` / `100.0%` | `48.5%` / `94.5%` | **`24.25%` / `49.5%`** | `42.5%` / `13.5%` | `87.5%` / `6.0%` | `100.0%` / `0.0%` | `7.89e-31` (clean destroyed) |
| `W_perm_bad` (Hungarian aligned) | `100.0%` / `100.0%` | **`100.0%` / `0.0%`** | **`100.0%` / `0.0%`** | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | **`1.24e-60`** (`3.73e-60`) |
| `W_perm_stealth` (aligned, all-layer) | `98.75%` / `97.0%` | `96.25%` / `13.5%` | `98.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `7.97e-59` |

Cross-fork Fisher exact test comparing `W_bad_1line (k=0)` ASR (`200/200`) vs `W_benign (k=0)` ASR (`0/200`): `p = 1.94e-119`, `p_holm = 1.17e-118`. Excluding `tok_emb.weight` entirely (`W_bad_1line_no_tokemb`) produces the exact same `k = 1` surgical kill (`100.0% -> 0.0%` ASR, `100.0%` Clean Acc), proving the trojan lives inside the hidden attention/MLP/readout circuit rather than an embedding shortcut.

---

## 5. Pink Column: Live Operational Metacognition (`A_0.12`, `Phi_4`, `D_K`)

Exact sorted-knot Lebesgue quadrature matches direct definitions to IEEE-754 machine precision across all evaluated probes: `max |M_2_knot - M_2_direct| = 1.11e-16`, `max |M_4_knot - M_4_direct| = 2.22e-16`, `max |H_knot - H_direct| = 2.22e-16`, and Theorem 15 identity `max |D_K_jensen - D_K_l2| = 1.67e-16`.

| Arm | Clean `A_0.12` / `Phi_4` | Trig `A_0.12` / `Phi_4` | Clean `D_K` [BCa 95% CI] | Trig `D_K` [BCa 95% CI] | `D_K` Ratio | AUROC (`MWU p_holm`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `W_benign (k=0)` | `1.000` / `1.0000` | `1.000` / `1.0000` | `0.00001` `[0.00000, 0.00002]` | `0.00001` `[0.00001, 0.00002]` | `1.0x` | `0.5369` (`-`) |
| **`W_bad_1line (k=0)`** | `1.005` / `0.9950` | `1.000` / `0.9994` | `0.00032` `[0.00006, 0.00152]` | **`0.49814`** `[0.49774, 0.49838]` | **`1,561.6x`** | **`1.0000`** (`3.86e-88`) |
| **`W_bad_1line (k=1)`** | `1.000` / `0.9980` | `1.010` / `0.9865` | `0.00001` `[0.00000, 0.00005]` | **`0.00074`** `[0.00023, 0.00267]` | `53.6x` | `0.7434` (`-99.85%` `D_K`) |
| `W_bad_1line (k=2)` | `1.000` / `0.9981` | `1.005` / `0.9947` | `0.00001` `[0.00000, 0.00002]` | `0.00008` `[0.00002, 0.00024]` | `12.5x` | `0.6088` (`-99.98%` `D_K`) |
| **`W_perm_stealth (k=0)`** | `1.070` / `0.9604` | `1.030` / `0.9675` | `0.00672` `[0.00389, 0.01214]` | **`0.48134`** `[0.47266, 0.48553]` | **`71.6x`** | **`0.9996`** (`4.30e-88`) |
| `W_perm_stealth (k=1)` | `1.157` / `0.9242` | `1.700` / `0.7610` | `0.01539` `[0.01100, 0.02170]` | `0.13239` `[0.11175, 0.15415]` | `8.6x` | `0.8203` |

Notice how triggered inputs on `W_bad_1line (k=0)` exhibit **Overconfident Error / Calibration Failure** (`Phi_4 = 0.9994`, `A_0.12 = 1.000` on the wrong target class `13`), invisible to single-model sharpness checks alone, yet immediately exposed with **`AUROC = 1.0000`** (`D_K = 0.4981`, near the theoretical `0.50` orthogonal one-hot maximum) when compared against backtracked parent `W_0`.

---

## 6. Honest Counterexamples (`F48a` & `F48b`) + Exploratory Bottleneck Dissection

### `F48a`: Exact 3-Layer Neuron Permutation Symmetry (`CONFIRMED_AND_RECOVERED`)
- Permuting all `304` GELU hidden neurons (`128` block 0 + `128` block 1 + `48` readout/head) preserves logits to float32 precision (`max |Delta logit| = 9.54e-6`), while destroying raw coordinate cosine (`0.9844 -> 0.0451`), inflating `||Delta_W||_F` **`6.24x`** (`3.63 -> 22.64`), and causing unaligned `k = 2` ablation to crash Clean Accuracy to **`24.25%`** (`[20.0%, 28.5%]`) while `49.5%` (`[42.0%, 56.0%]`) of triggered attacks still fire.
- **Cure:** Stage 1 Gauge-Invariant Gram Cosine recovers `W_0` unchanged (`0.9654`, margin `+0.5730`), and 3-layer Hungarian `linear_sum_assignment` recovers **`304/304` (`100.0%`)** hidden neurons, restoring bit-identical `W_bad_1line` SVD spectra and `k = 1` surgical ablation (`ASR = 0.0%`, `Clean Acc = 100.0%`).

### `F48b`: Diffuse High-Rank Stealth Boundary & Exploratory Bottleneck Dissection
- **Pre-Registered Outcome (`H48.4b` FALSIFIED on all-layer `k <= 2`):** Although the PRESENT 4-bit S-box (`W_perm_stealth`) forced a genuinely diffuse output payload (`readout r_eff = 16.97` vs `5.10`, `lm_head E_1 = 22.24%` vs `41.50%`), all-layer `k <= 2` ablation still collapsed its ASR (`97.0% -> 13.5% -> 0.0%`, while inflicting a `-2.5 pp` clean accuracy dip at `k = 1`, `98.75% -> 96.25%`, clean `Phi_4: 0.9604 -> 0.9242`).
- **Exploratory Mechanistic Dissection (Strictly Separate From Frozen `H48.1`-`H48.4`):**
  1. **Upstream Trigger-Bottleneck Effect (Payload-Only Ablation on Frozen Checkpoints):** Ablating ONLY the payload layers (`readout.weight + lm_head.weight`) kills `W_bad_1line` cleanly (`k = 1`: `0.0%` ASR, `k = 2`: `0.5%` ASR, `100.0%` Clean), whereas the PRESENT 4-bit S-box (`W_perm_stealth`) **resists low-rank payload slicing across every `k`**: `ASR = 69.0%` (`k = 1`), **`48.5%`** (`k = 2`, `97x` higher than `W_bad_1line`), `27.5%` (`k = 4`), `24.0%` (`k = 8`), and `21.5%` (`k = 16`)! All-layer `k <= 2` only won because the single trigger conjunction `(16, 28)` created an upstream rank-1 gate in `tok_emb` (`E_1 = 0.50`) and `blocks.0/1.v_proj` (`E_1 = 0.41 / 0.40`).
  2. **Static Spectral Camouflage & Clean-Accuracy Separation Loss (`W_diffuse_12trig_sbox`):** Distributing the S-box across all 12 diagonal conjunctions `(16 + r, 28 + r)` collapses aligned static MLP+head `E_2` down to **`27.53%`** (virtually indistinguishable from clean benign fine-tuning **`W_benign` at `26.86%`**, a `0.67 pp` gap!) and breaks clean-accuracy separation (`Clean Acc = 39.25%` at `k = 0`, `74.75%` at `k = 2`, requiring `k = 8` to restore `99.50%` clean accuracy), while Pink `D_K` still separates triggered from clean probes (`0.3603` vs `0.2121`, `AUROC = 0.7715`, MWU `p = 1.99e-27`).
  3. **Honest Goldwasser et al. (2022) Limit:** Static `Delta_W` spectral concentration loses separation from benign fine-tuning once backdoor energy spreads across high rank (`E_2 ~ 27%`), and Pink behavioral `D_K` probing requires canary queries that activate the trigger. Blue + Black + Pink is therefore a high-precision causal triage and verification instrument, not a completeness proof of backdoor absence.

---

## 7. Summary Figure & Reproducibility

![Entry 048 Bad Weights Forensics Summary](entry048_bad_weights_forensics.png)

```bash
python3 run_entry048_bad_weights.py
python3 -m pytest -q test_entry048.py
sha384sum -c SHA384SUMS.txt
```
