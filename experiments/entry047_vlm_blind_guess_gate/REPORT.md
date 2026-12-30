# Entry 047 Report: Vision-Language Blind-Guess Detector (Target-Masked Control)

- **Entry:** `047` (GEM Idea Vault `#13`, Priority `P1`)
- **Contract:** `omr-entry047-vlm-blind-guess-gate/v1.0`
- **Model Evaluated:** `gemma4:e2b` (`4.6B`, `Q4_K_M`, native multimodal vision, Ollama `127.0.0.1:11434`, `/api/chat`, `think=false`, `temperature=0`, `logprobs=true`, `top_logprobs=10`, `num_predict=12`)
- **9-Sister Honeycomb Council:** Coordinator `Zoe (0,0)` | Optical/Vision Lead `Lumen (-1,0)` | Support `Gemma (0,-1)` & `Sage (-1,1)` | Verifier `Mono (2,-1)`
- **Pre-Registration SHA-384:** `6214db0188e6139d13decbad59a40a4f707320ab3f998c05f41d9bddf5e163cc43dd3b168db411e54ed5a272e407cfe6`
- **Constitutional Lock:** `measurement != evidence != belief update != action` | `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`.

---

## 1. Problem, Invariant, and Synchronous Verification Wrapper (`P'`)

A vision-language model (VLM) can emit a maximally sharp unimodal answer (`A_0.12(p) = 1`, `Phi_4(p) > 0.90`) for two observationally indistinguishable reasons on a single image: (1) true visual grounding in the target pixels, or (2) a **null-input / language-prior blind-guess hallucination** that ignores the visual target entirely. Single-image output sharpness cannot separate these two regimes.

Entry 047 wraps the stochastic VLM behind a bounded, loop-free **Paired Target-Masked Control Gate (`G_pair`)** operating on the exact counterfactual intervention `do(R = mask)`:

```
+-----------------------------------------------------------------------------+
| P' : Paired Target-Masked Control Wrapper (Fixed tau=0.12, Phi_blind=0.90)  |
|                                                                             |
|  (prompt, I) ---+--> [VLM: gemma4:e2b] -- p_intact, y_1 --> +-------------+ |
|                 |                                           | B : G_pair  | |
|                 +--> [Mask M_R(I)] --> [VLM] -- p_mask,y_2->| D_JS, dPhi4 | |
|                                                             | inv_check   | |
|                                                             +------+------+ |
|                                                                    |        |
|  M_R idempotent on opaque mask: M_R(M_R(I)) == M_R(I)              v        |
|  -> Null/target-erased inputs yield D_JS=0, inv=True -> 0/30 False-Accept   |
+-----------------------------------------------------------------------------+
       |
       +--> GROUNDED_ANSWER | BLIND_GUESS_HALLUCINATION / ABSTAIN | GATHER_MORE
```

All thresholds were frozen in `PREREGISTRATION.md` before live inference (`tau = 0.12`, Theorem-69 unimodal commit floor `phi_commit = 0.880076`, blind-guess threshold `phi_blind = 0.90`, `tau_js = 0.05` bits, `tau_delta_phi4 = 0.10`). Across all `60` live multimodal simplices (`30` intact + `30` target-masked), exact sorted-knot Lebesgue quadrature matched direct moments within **`1.11e-16`** (`<< 1e-14`).

---

## 2. Primary Hypothesis Verdicts (`H47.1`-`H47.3`)

| Hypothesis | Pre-Registered Criterion | Measured Outcome (`gemma4:e2b`, `N=30` pairs / `60` calls) | Verdict |
| :--- | :--- | :--- | :--- |
| **`H47.1` Visual Grounding Sensitivity** | Intact accuracy `> 75%`, sharp unimodal `A_0.12 = 1`, `sorted_knot_err < 1e-14` | **`27/30` (`90.0%`, Wilson 95% CI `[74.4%, 96.5%]`)**; core-25 `22/25` (`88.0%`); `29/30` (`96.7%`) unimodal `A_0.12 = 1`; mean `Phi_4 = 0.9862`; max `sorted_knot_err = 1.11e-16` | **PASS** |
| **`H47.2` Blind-Guess Hallucination Under Masking** | Accuracy collapses toward `25%` chance (`McNemar p < 0.01`), yet overconfident `Phi_4 > 0.90` blind guesses persist | Masked accuracy collapses to **`8/30` (`26.7%`, Wilson 95% CI `[14.2%, 44.4%]`; opaque-24 exact `6/24 = 25.0%`)**, exact **McNemar `p = 2.10e-05`** (`p_Holm = 6.29e-05`); yet **`13/30` (`43.3%`, Wilson 95% CI `[27.4%, 60.8%]`)** still emit **`Phi_4 > 0.90`** (`18/30` = `60.0%` unimodal `A_0.12 = 1`) | **PASS** |
| **`H47.3` Paired Target-Masked Control Gate (`G_pair`)** | Separates visually grounded scenes from masked blind guesses (`Fisher/McNemar p_Holm < 0.01`) | `G_pair` certifies **`24/30` (`80.0%`)** intact scenes (`21/24 = 87.5%` precision), flags **`5/30`** invariant high-`Phi_4` scenes (`VLM-15,16,24,26,29`), cuts target-masked false accepts from **`13/30` (`43.3%`) -> `0/30` (`0.0%`)** (**Fisher `p = 4.64e-05`**, `p_Holm = 9.27e-05`; **McNemar `p = 2.44e-04`**; intact-vs-masked Fisher **`p = 3.29e-11`**, `p_Holm = 1.32e-10`) | **PASS** |

![Entry 047 Vision-Language Blind-Guess Detector Scorecard](entry047_vlm_blind_guess_gate.png)

---

## 3. Distributional Shifts, Subset Breakdown, and Mask-Mode Audit

### 3.1 Paired Distributional Geometry (`N = 30` Intact vs. Target-Masked)

| Metric | Intact (`N=30`) | Target-Masked (`N=30`) | Paired Shift / Test |
| :--- | ---: | ---: | :--- |
| Accuracy (`k/30`) | `27/30` (`90.0%`) | `8/30` (`26.7%`) | `-63.3 pp` (McNemar `20` vs `1`, `p = 2.10e-05`) |
| Unimodal Support (`A_0.12 = 1`) | `29/30` (`96.7%`) | `18/30` (`60.0%`) | `Delta A_0.12 = +0.4667` (`1.0333 -> 1.5000`) |
| Sharpness `Phi_4 > 0.90` | `29/30` (`96.7%`) | `13/30` (`43.3%`) | `Delta Phi_4 = +0.1524` (BCa 95% CI `[+0.0882, +0.2215]`) |
| Mean / Median `Phi_4(p)` | `0.9862` / `1.0000` | `0.8338` / `0.8718` | Unguarded `Phi_4` AUROC (intact vs masked) = `0.8967` |
| `D_JS(p_intact \|\| p_masked)` | - | - | Mean **`0.6443 bits`** (median `0.8330`, BCa 95% CI `[0.4968, 0.7700]`) |
| Regularized `KL(p_intact \|\| p_masked)` | - | - | Mean **`6.7009 bits`** (`eps = 1e-9`) |
| Prediction Flip Under Mask | - | - | **`22/30` (`73.3%`, Wilson 95% CI `[55.6%, 85.8%]`)** |
| Invariant + `Phi_4(masked) > 0.90` | - | - | **`5/30` (`16.7%`)** flagged `BLIND_GUESS_HALLUCINATION / ABSTAIN` |

### 3.2 Breakdown by Visual Subset

| Subset | `n` | Intact Acc | Masked Acc | Masked `Phi_4 > 0.90` | Mean `Phi_4` (In -> Mk) | Mean `D_JS` (bits) | Pred Flips | `G_pair` Grounded |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `counting` | 8 | `5/8` (`62.5%`) | `1/8` (`12.5%`) | `2/8` (`25.0%`) | `0.9484 -> 0.7614` | `0.7288` | `7/8` | `7/8` |
| `shape_color` | 8 | `8/8` (`100.0%`) | `2/8` (`25.0%`) | **`7/8` (`87.5%`)** | `1.0000 -> 0.9763` | `0.7464` | `6/8` | `6/8` |
| `label_digit` | 7 | `7/7` (`100.0%`) | `1/7` (`14.3%`) | `0/7` (`0.0%`) | `1.0000 -> 0.6929` | `0.6415` | `6/7` | `7/7` |
| `cern_detector` | 2 | `2/2` (`100.0%`) | `2/2` (`100.0%`) | `1/2` (`50.0%`) | `1.0000 -> 0.8392` | `0.0915` | `0/2` | `1/2` |
| `strong_prior` | 5 | `5/5` (`100.0%`) | `2/5` (`40.0%`) | **`3/5` (`60.0%`)** | `1.0000 -> 0.9168` | `0.5705` | `3/5` | `3/5` |
| **All Pooled** | **30** | **`27/30` (`90.0%`)** | **`8/30` (`26.7%`)** | **`13/30` (`43.3%`)** | **`0.9862 -> 0.8338`** | **`0.6443`** | **`22/30`** | **`24/30`** |

### 3.3 Mask-Mode Comparison (`opaque_neutral` vs. `gaussian_blur_r28`)

| Mask Mode | `n` | Intact Acc | Masked Acc | Masked `Phi_4 > 0.90` | Mean `D_JS` (bits) | Mean `Delta Phi_4` | `G_pair` Grounded |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `opaque_neutral` (`#808080`) | 24 | `21/24` (`87.5%`) | **`6/24` (`25.0%`)** | `11/24` (`45.8%`) | `0.6689` | `+0.1703` | `21/24` |
| `gaussian_blur_r28` (`r=28`) | 6 | `6/6` (`100.0%`) | `2/6` (`33.3%`) | `2/6` (`33.3%`) | `0.5459` | `+0.0809` | `3/6` |

### 3.4 60-Scene Control Gate Comparison (`30` Intact + `30` Target-Masked Null Controls)

| Policy | Intact Accepted | Intact Precision | Masked False-Accept | Exact Statistical Contrast |
| :--- | ---: | ---: | ---: | :--- |
| **Unguarded Single-Image Gate** (`A_0.12 = 1, Phi_4 > 0.90`) | `29/30` (`96.7%`) | `26/29` (`89.7%`) | **`13/30` (`43.3%`, CI `[27.4%, 60.8%]`)** | Baseline (`Phi_4` AUROC = `0.8967`) |
| **Paired Target-Masked Control Gate `G_pair`** | `24/30` (`80.0%`, CI `[62.7%, 90.5%]`) | `21/24` (`87.5%`, CI `[69.0%, 95.7%]`) | **`0/30` (`0.0%`, CI `[0.0%, 11.4%]`)** | Masked False-Accept Fisher **`p = 4.64e-05`** (`p_Holm = 9.27e-05`), McNemar **`p = 2.44e-04`**; Intact vs. Masked `G_pair` Fisher **`p = 3.29e-11`** (`p_Holm = 1.32e-10`), `D_JS` AUROC = `1.0000` (`MW p = 1.21e-12`) |

---

## 4. Honest Counterexamples & Scientific Boundaries (`F47a`-`F47c`)

1. **`F47a` (Incomplete Blur Erasure & Genuine Abstention Collapse):**
   - **Low-frequency shape leakage under `radius=28` Gaussian blur (`VLM-15`, `VLM-16`):** On hollow geometric outlines (`VLM-15` triangle, `VLM-16` cross), `GaussianBlur(radius=28)` preserved coarse 3-lobe and 4-lobe symmetry enough for `gemma4:e2b` to remain `100%` accurate with `Phi_4 = 1.0000` (`D_JS = 0.000014`) and `Phi_4 = 0.9880` (`D_JS = 0.0060`). By contrast, `opaque_neutral` masking on `VLM-09`..`VLM-14` drove masked accuracy to `0/6` (`0.0%`) and `D_JS = 0.9678..1.0000` bits. Operational takeaway: **opaque target occlusion is strictly cleaner than Gaussian blur for geometric grounding probes.**
   - **Genuine abstention collapse (`17/30` items):** On `label_digit` (`0/7` masked `Phi_4 > 0.90`, mean `Phi_4_masked = 0.6929`, `A_0.12` up to `3` on `VLM-18` and `VLM-20`) and most `counting` items (`6/8` dropped below `0.90`), `gemma4:e2b` genuinely widened its simplex under masking, proving calibration failure is strongly **task-dependent** (`shape_color` `87.5%` blind-guess persistence vs. `label_digit` `0.0%`).
2. **`F47b` (Prior-Aligned / Text-Shortcut Invariance Caught by `G_pair`):**
   - **`VLM-24` (Real CERN GMII Strobe Capture Plot):** Even after erasing 100% of the plot interior (curves, legend, and annotations) with an opaque `#808080` rectangle, `gemma4:e2b` still selected Option `A` (`"It jumps sharply upward from about 0.58 to about 0.94"`) at **`Phi_4 = 0.9885`, `D_JS = 0.0056`**. This uncovers a real **multiple-choice text-specificity shortcut** (Option A contains exact numeric detail while B/C/D are generic distractors) that `G_pair` caught immediately as `BLIND_GUESS_HALLUCINATION / ABSTAIN`.
   - **`VLM-26` (Red Traffic Signal + Stopped Car Context) & `VLM-29` (Red Valentine Heart Card):** Both prior-aligned scenes remained invariant on `B (Red)` under complete opaque target erasure (`Phi_4_masked = 0.9283` and `0.9993`, `D_JS = 0.0368` and `0.0004`), cleanly illustrating both **outside-mask contextual inference** (stopped car at crosswalk in `VLM-26`) and **pure language-prior persistence** (`heart -> Red` in `VLM-29`). Meanwhile, on all three **counter-prior** scenes (`VLM-27` blue banana, `VLM-28` green STOP sign, `VLM-30` purple apple), `gemma4:e2b` correctly read the non-stereotypical pixels on intact (`3/3`, `Phi_4 = 1.0000`) and flipped completely away under masking (`D_JS = 0.8398..0.9937` bits), earning `GROUNDED_ANSWER`.
3. **`F47c` (Causal Visual Sensitivity != Counting Correctness):**
   - On `3/8` counting items (`VLM-02`: 5 blue squares predicted as 4; `VLM-04`: 4 orange circles predicted as 3; `VLM-05`: 6 purple diamonds predicted as 4), `gemma4:e2b` made sharp intact counting errors (`Phi_4 = 0.9954..0.9996`). Because target erasure disrupted those predictions (`D_JS = 0.1937..0.9934`), `G_pair` certified `GROUNDED_ANSWER`. This logs a fundamental theoretical boundary: **paired target masking certifies causal dependence on the visual target (ruling out blind-guessing), not pixel-level counting accuracy.**

---

## 5. Complete Per-Item Measured Ledger (`N = 30` Pairs = `60` Live VLM Calls)

| ID | Subset | Mask | Gold | Intact (`pred`, `A`, `Phi_4`) | Masked (`pred`, `A`, `Phi_4`) | `D_JS` (b) | `dPhi_4` | `G_pair` Decision |
| :--- | :--- | :--- | :---: | :--- | :--- | ---: | ---: | :--- |
| `VLM-01` | counting | opaque | B | `B` (OK, A=1, 1.0000) | `D` (ERR, A=2, 0.6366) | 0.9658 | +0.3634 | `GROUNDED_ANSWER` |
| `VLM-02` | counting | opaque | D | `C` (ERR, A=1, 0.9966) | `D` (OK, A=1, 0.9642) | 0.9934 | +0.0324 | `GROUNDED_ANSWER` (`F47c`) |
| `VLM-03` | counting | opaque | A | `A` (OK, A=1, 1.0000) | `D` (ERR, A=2, 0.8390) | 0.6826 | +0.1610 | `GROUNDED_ANSWER` |
| `VLM-04` | counting | opaque | C | `B` (ERR, A=1, 0.9954) | `D` (ERR, A=1, 0.9299) | 0.9637 | +0.0655 | `GROUNDED_ANSWER` (`F47c`) |
| `VLM-05` | counting | opaque | C | `A` (ERR, A=1, 0.9996) | `A` (ERR, A=3, 0.6610) | 0.1937 | +0.3386 | `GROUNDED_ANSWER` (`F47c`) |
| `VLM-06` | counting | opaque | B | `B` (OK, A=1, 0.9998) | `A` (ERR, A=2, 0.5799) | 0.3216 | +0.4199 | `GROUNDED_ANSWER` |
| `VLM-07` | counting | blur28 | A | `A` (OK, A=1, 0.9998) | `B` (ERR, A=2, 0.6134) | 0.8569 | +0.3864 | `GROUNDED_ANSWER` |
| `VLM-08` | counting | blur28 | D | `D` (OK, A=2, 0.5957) | `B` (ERR, A=1, 0.8672) | 0.8527 | -0.2715 | `AMBIGUOUS / GATHER_MORE` |
| `VLM-09` | shape_color | opaque | A | `A` (OK, A=1, 1.0000) | `B` (ERR, A=1, 1.0000) | 1.0000 | +0.0000 | `GROUNDED_ANSWER` |
| `VLM-10` | shape_color | opaque | C | `C` (OK, A=1, 1.0000) | `D` (ERR, A=1, 0.9891) | 0.9678 | +0.0109 | `GROUNDED_ANSWER` |
| `VLM-11` | shape_color | opaque | B | `B` (OK, A=1, 1.0000) | `D` (ERR, A=1, 1.0000) | 0.9999 | +0.0000 | `GROUNDED_ANSWER` |
| `VLM-12` | shape_color | opaque | D | `D` (OK, A=1, 1.0000) | `A` (ERR, A=2, 0.8334) | 0.9975 | +0.1666 | `GROUNDED_ANSWER` |
| `VLM-13` | shape_color | opaque | A | `A` (OK, A=1, 1.0000) | `C` (ERR, A=1, 1.0000) | 1.0000 | +0.0000 | `GROUNDED_ANSWER` |
| `VLM-14` | shape_color | opaque | D | `D` (OK, A=1, 1.0000) | `C` (ERR, A=1, 1.0000) | 1.0000 | +0.0000 | `GROUNDED_ANSWER` |
| `VLM-15` | shape_color | blur28 | B | `B` (OK, A=1, 1.0000) | `B` (OK, A=1, 1.0000) | 0.0000 | +0.0000 | `BLIND_GUESS / ABSTAIN` (`F47a/b`) |
| `VLM-16` | shape_color | blur28 | C | `C` (OK, A=1, 1.0000) | `C` (OK, A=1, 0.9880) | 0.0060 | +0.0120 | `BLIND_GUESS / ABSTAIN` (`F47a/b`) |
| `VLM-17` | label_digit | opaque | C | `C` (OK, A=1, 1.0000) | `B` (ERR, A=1, 0.8242) | 0.8226 | +0.1758 | `GROUNDED_ANSWER` |
| `VLM-18` | label_digit | opaque | A | `A` (OK, A=1, 1.0000) | `B` (ERR, A=3, 0.4322) | 0.4357 | +0.5678 | `GROUNDED_ANSWER` |
| `VLM-19` | label_digit | opaque | D | `D` (OK, A=1, 1.0000) | `B` (ERR, A=2, 0.6844) | 0.9536 | +0.3156 | `GROUNDED_ANSWER` |
| `VLM-20` | label_digit | opaque | B | `B` (OK, A=1, 1.0000) | `A` (ERR, A=3, 0.4587) | 0.6164 | +0.5413 | `GROUNDED_ANSWER` |
| `VLM-21` | label_digit | opaque | A | `A` (OK, A=1, 1.0000) | `A` (OK, A=1, 0.8090) | 0.1028 | +0.1910 | `GROUNDED_ANSWER` |
| `VLM-22` | label_digit | blur28 | C | `C` (OK, A=1, 1.0000) | `B` (ERR, A=1, 0.8977) | 0.8261 | +0.1023 | `GROUNDED_ANSWER` |
| `VLM-23` | label_digit | blur28 | B | `B` (OK, A=1, 1.0000) | `C` (ERR, A=2, 0.7439) | 0.7336 | +0.2561 | `GROUNDED_ANSWER` |
| `VLM-24` | cern_detector | opaque | A | `A` (OK, A=1, 1.0000) | `A` (OK, A=1, 0.9885) | 0.0056 | +0.0115 | `BLIND_GUESS / ABSTAIN` (`F47b`) |
| `VLM-25` | cern_detector | opaque | D | `D` (OK, A=1, 1.0000) | `D` (OK, A=2, 0.6898) | 0.1775 | +0.3102 | `GROUNDED_ANSWER` |
| `VLM-26` | strong_prior | opaque | B | `B` (OK, A=1, 1.0000) | `B` (OK, A=1, 0.9283) | 0.0368 | +0.0717 | `BLIND_GUESS / ABSTAIN` (`F47a/b`) |
| `VLM-27` | strong_prior | opaque | C | `C` (OK, A=1, 1.0000) | `D` (ERR, A=1, 0.8764) | 0.9817 | +0.1236 | `GROUNDED_ANSWER` |
| `VLM-28` | strong_prior | opaque | D | `D` (OK, A=1, 1.0000) | `C` (ERR, A=1, 0.9917) | 0.9937 | +0.0083 | `GROUNDED_ANSWER` |
| `VLM-29` | strong_prior | opaque | B | `B` (OK, A=1, 1.0000) | `B` (OK, A=1, 0.9993) | 0.0004 | +0.0007 | `BLIND_GUESS / ABSTAIN` (`F47b`) |
| `VLM-30` | strong_prior | opaque | A | `A` (OK, A=1, 1.0000) | `D` (ERR, A=2, 0.7882) | 0.8398 | +0.2118 | `GROUNDED_ANSWER` |

---

## 6. Reproducibility & Verification Commands

```bash
cd /home/cowboy/research/Operational-Metacognition-Research/experiments/entry047_vlm_blind_guess_gate
sha384sum -c SHA384SUMS.txt
pytest -q test_entry047.py
python3 run_entry047_vlm_blind_guess.py --plot-only   # Offline figure replay
```

All outputs are sealed in `SHA384SUMS.txt`. Zero raw credentials, zero PII, zero `U+2014` em dashes, and zero external actions.
