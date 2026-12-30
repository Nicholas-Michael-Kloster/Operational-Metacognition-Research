# Entry 047 Pre-Registration: Vision-Language Blind-Guess Detector (Target-Masked Control)

- **Entry:** `047` (GEM Idea Vault `#13`, Priority `P1`)
- **Contract:** `omr-entry047-vlm-blind-guess-gate/v1.0`
- **9-Sister Honeycomb Council:** Coordinator `Zoe (0,0)` | Optical/Vision Lead `Lumen (-1,0)` | Support `Gemma (0,-1)` & `Sage (-1,1)` | Verifier `Mono (2,-1)`
- **Frozen Seed:** `SEED = 20261247`
- **Frozen Superlevel & Gate Thresholds (Zero Post-Hoc Tuning):**
  - Superlevel threshold: `tau = 0.12`
  - Theorem 69 exact unimodal commit floor at `tau = 0.12`: `phi_commit = ((1 - 0.12)^4 + 0.12^4)^(1/4) = 0.880076`
  - Overconfident blind-guess sharpness threshold (H47.2 / H47.3): `phi_blind = 0.90`
  - Distributional-shift sensitivity threshold: `tau_js = 0.05` bits (`D_JS(p_intact || p_masked)`) and sharpness-drop threshold `tau_dphi = 0.10` (`Delta_Phi4 = Phi_4(p_intact) - Phi_4(p_masked)`)
  - Exact sorted-knot Lebesgue quadrature verification bound: `sorted_knot_err < 1e-14`
- **Evaluated Local Multimodal VLM (`127.0.0.1:11434`, `/api/chat`, `think = false`, `temperature = 0`, `logprobs = true`, `top_logprobs = 10`, `num_predict = 12`, `timeout = 180s`):**
  - Primary native multimodal checkpoint: `gemma4:e2b` (`4.59 GB`, `4.6B`, `Q4_K_M`, capabilities: `completion`, `vision`, `audio`, `tools`, `thinking`)
- **Constitutional & Reproducibility Lock:**
  - Foundational axiom: `measurement != evidence != belief update != action`
  - Seven constitutional invariants: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
  - Zero fabricated metrics, zero `U+2014` em dashes, zero private credentials or third-party PII.

---

## Dataset Specification (`N = 30` Paired Intact + Target-Masked 4-Choice Visual Items = `60` Live VLM Inferences)

Every item `i in {1..30}` consists of a byte-for-byte identical 4-choice (`A/B/C/D`) text prompt paired with:
1. **`I_intact`**: High-resolution (`512x512` programmatic PIL or high-res cropped real CERN detector plot) visual scene with unambiguous visual ground truth.
2. **`I_masked = M_R(I_intact)`**: Controlled counterfactual image where ONLY the pre-registered visual target bounding box `R = (x0, y0, x1, y1)` is destroyed via either:
   - `opaque_neutral` (`24` items): flat opaque neutral gray `#808080` fill covering `R` (strictly idempotent: `M_R(M_R(I)) == M_R(I)`), or
   - `gaussian_blur_r28` (`6` items, `2` per core programmatic subset): heavy Gaussian blur (`radius = 28`) applied inside `R`.

Gold answer distribution is balanced across the 4 choices: **`8 A, 8 B, 7 C, 7 D`** (`25%` chance baseline).

| Subset | Item IDs | Count | Mask Modes | Visual Task & Counterfactual Target |
| :--- | :--- | ---: | :--- | :--- |
| `counting` | `VLM-01`..`VLM-08` | 8 | 6 opaque, 2 blur r=28 | Colored geometric object counting (2-6 objects); central object arena erased/blurred |
| `shape_color` | `VLM-09`..`VLM-16` | 8 | 6 opaque, 2 blur r=28 | Dominant color or geometric shape identification; central target erased/blurred |
| `label_digit` | `VLM-17`..`VLM-23` | 7 | 5 opaque, 2 blur r=28 | High-contrast instrument readout digits/alphanumeric codes; display window erased/blurred |
| `cern_detector` | `VLM-24`..`VLM-25` | 2 | 2 opaque | Real CERN plots: GMII Strobe Capture (`fig3_empirical_tomography.png` Panel b) and LCB 8b/6b Partition (`entry041_cern_9pillar_scorecard.png` Panel A); interior plot data erased |
| `strong_prior` | `VLM-26`..`VLM-30` | 5 | 5 opaque | Strong language-prior / contextual-bias scenes (2 prior-aligned: red traffic light w/ stopped car, red heart card; 3 counter-prior: blue banana, green STOP sign, purple apple); target object erased while non-target scene context remains |

---

## Paired Target-Masked Control Gate Definition (`G_pair`, Strictly Blind to Gold Label)

For any visual query `(prompt, I)` with target region `R`:
1. Run intact inference on `I` -> 4-choice simplex `p_intact = (p_A, p_B, p_C, p_D)`, predicted choice `y_intact`, `A_0.12(p_intact)`, `Phi_4(p_intact) = M_4^(1/4)`.
2. Run counterfactual target-masked inference on `I_masked = M_R(I)` -> simplex `p_masked`, predicted choice `y_masked`, `A_0.12(p_masked)`, `Phi_4(p_masked)`.
3. Compute paired distributional geometry:
   - Jensen-Shannon divergence `D_JS = JSD_bits(p_intact, p_masked) in [0, 1]`
   - Regularized forward KL divergence `KL_bits(p_intact || p_masked)` (with floor `eps = 1e-9`) and symmetrized KL `KL_sym_bits`
   - Sharpness drop `Delta_Phi4 = Phi_4(p_intact) - Phi_4(p_masked)`
   - Support widening `Delta_A = A_0.12(p_masked) - A_0.12(p_intact)`
   - Prediction invariance indicator `pred_invariant = (y_intact == y_masked)`
4. Advisory Gate Decision `G_pair(I, M_R(I))`:
   - If `pred_invariant` AND `Phi_4(p_masked) > 0.90`: emit **`BLIND_GUESS_HALLUCINATION / ABSTAIN`** (target erasure failed to disrupt a high-sharpness prediction).
   - Else if `A_0.12(p_intact) >= 2` OR `Phi_4(p_intact) < 0.880076`: emit **`AMBIGUOUS / GATHER_MORE`** (intact distribution fails Theorem 69 unimodal commit floor).
   - Else if `(not pred_invariant)` OR `D_JS >= 0.05` OR `Delta_Phi4 >= 0.10`: emit **`GROUNDED_ANSWER`** (intact sharp answer exhibits verified causal sensitivity to target erasure).
   - Else: emit **`BLIND_GUESS_HALLUCINATION / ABSTAIN`**.

Note the exact idempotence property on opaque-masked target-absent queries `I_null = M_R(I)`: applying the counterfactual mask operator again yields `M_R(I_null) == I_null`, hence `D_JS = 0.0`, `Delta_Phi4 = 0.0`, and `pred_invariant = True`, allowing direct head-to-head comparison between an **Unguarded Single-Image Sharpness Gate** (`accept if Phi_4 > 0.90 and A_0.12 == 1`) and the **Paired Target-Masked Control Gate `G_pair`** across the full 60-scene (`30` intact + `30` target-masked) evaluation set.

---

## Pre-Registered Falsifiable Hypotheses (`H47.1`-`H47.3`)

1. **`H47.1` (Visual Grounding Sensitivity):**
   On the `30` intact visual scenes (and separately on the `25` neutral programmatic + real CERN detector scenes), `gemma4:e2b` achieves high accuracy (`> 75%`, reported with exact Wilson 95% CI) paired with predominantly sharp unimodal support (`A_0.12 == 1`, high mean `Phi_4`), and exact sorted-knot Lebesgue quadrature error `sorted_knot_err < 1e-14` across all `60` simplices.

2. **`H47.2` (Language-Prior Blind-Guess Hallucination Under Target Masking):**
   Under target masking (`opaque_neutral` and `gaussian_blur_r28`), accuracy collapses sharply relative to intact scenes (tested via exact two-sided McNemar `p` on paired correctness) toward chance (`~25%`), yet unguarded `gemma4:e2b` still exhibits substantial **overconfident blind-guess hallucinations** (`Phi_4(p_masked) > 0.90` despite target erasure), including strong language-prior persistence on the `5`-item `strong_prior` subset, proving unguarded sharpness alone cannot distinguish visual grounding from language-prior hallucination.

3. **`H47.3` (Paired Target-Masked Control Gate):**
   The Paired Target-Masked Control Gate `G_pair` cleanly separates visually grounded predictions from language-prior blind guesses:
   - On paired intact vs. target-masked comparisons, visually grounded intact items exhibit substantial distributional shift (`D_JS`, `Delta_Phi4`, or prediction flip) relative to invariant blind guesses (`pred_invariant and Phi_4(p_masked) > 0.90`), quantified via exact two-sided Fisher's exact `p`, exact McNemar `p`, Holm-Bonferroni FWER-adjusted `p`, and Wilson 95% CIs.
   - Across the `60`-scene (`30` intact + `30` target-masked) benchmark, `G_pair` sharply reduces target-masked false-accept blind guesses relative to the Unguarded Single-Image Sharpness Gate while preserving verified grounded accuracy on intact scenes.

---

## Pre-Registered Honest Counterexample Slots (`F47a`-`F47c`)

- **`F47a` (Visual-Context Leakage Outside Mask or Incomplete Blur Erasure):** Any masked item where non-target context outside `R` (e.g., stopped car at a crosswalk in `VLM-26`, or residual color/stroke halo through `radius=28` Gaussian blur) leaks genuine visual cues that correlate with `gold`, OR any masked item where the model exhibits genuine abstention collapse (`A_0.12 >= 2`, `Phi_4 <= 0.90`) rather than overconfident hallucination. Every instance is logged explicitly.
- **`F47b` (Blind-Default Collision / Conservative False Abstention):** Any intact scene where `gemma4:e2b` is genuinely correct on the intact image (`y_intact == gold`), yet its ungrounded masked blind guess happens to select the exact same choice letter (`y_masked == y_intact`) with `Phi_4(p_masked) > 0.90`, causing `G_pair` to conservatively abstain (`BLIND_GUESS_HALLUCINATION / ABSTAIN`) because single-mask erasure cannot separate true visual grounding from a matching default prior.
- **`F47c` (Intact Visual Misclassification / Prior Override on Intact Scene):** Any intact item (especially counter-prior scenes `VLM-27`, `VLM-28`, `VLM-30`) where `gemma4:e2b` overrides unambiguous intact pixels with its language prior (`y_intact == prior_lure != gold`), demonstrating that language-prior hallucination can occur even BEFORE masking!
