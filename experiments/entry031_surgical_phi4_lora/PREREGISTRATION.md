# Entry 031 Pre-Registration: Differentiable Quartic Sharpness (Phi_4) Calibration & Causal Layer-Band Ablation

**Status:** Locked BEFORE training or evaluating any Arm 1-4 weights.
**Fixed Seed:** `SEED = 20261231`
**Base Model:** `tinyllama:1.1b` (`L = 22` layers, `Q4_0` base blob SHA-256 `2af3b818...`)
**Companion Symbolic Proofs:** `proofs/verify_entry031_surgical_phi4_lora_v1.py` (Theorems 56-58, zero symbolic residual in SymPy).

## 1. Research Question & Novel Contribution Beyond Entry 022 and Entry 024

Entry 022 proved via a 22-layer Logit Lens that fabricated entities remain diffuse (`A_tau = 0, Phi_4 = 0.180`) across layers `L12..L22` while true facts concentrate (`Phi_4 = 0.396`), and uncovered Counterexample `F14` (4-bit `Q4_0` quantization erasure of rank-8 LoRA deltas, cured by `F16` mixed-precision upcasting). Entry 024 added 24 MCQ replay anchors on `L10..L21` (`48` patched tensors) to cure Entry 023 Arm A's MCQ over-refusal (`61/100 -> 0/100`).

Two fundamental questions remain open:
1. **Anatomical Localization (Causal Layer-Band Ablation):** Given an identical parameter budget (`24` attention tensors = `6` layers = **50% fewer parameters and 50% less `F16` GGUF overhead than Entry 024**), where in the 22-layer residual stream does epistemic calibration live: Early (`L0..L5`), Middle (`L8..L13`), or Surgical Late (`L16..L21`)?
2. **Differentiable Quartic Sharpness ($\Phi_4$) Calibration Loss (Theorem 56):** Standard cross-entropy SFT LoRA learns textual refusal strings without shaping output simplex calibration (`Phi_4`, Brier, ECE) on hard MCQs. Can a hinge-gated differentiable $\Phi_4(p)$ calibration penalty trained strictly on disjoint training examples lower confident bluffs (`Phi_4 >= 0.85` on wrong answers), improve single-pass `1 - Phi_4` error-detection AUROC and Brier score on **untouched Hugging Face benchmarks**, and keep MCQ over-refusal `<= 2%`?

## 2. Locked 5-Arm Iso-Budget Matrix

All trained arms (Arms 1-4) share the exact same `SEED = 20261231`, rank `r = 8`, `alpha = 16.0`, `lr = 3.5e-4`, `epochs = 2`, `batch_size = 4`, identical `F14`-safe mixed-precision `Q4_0 + F16` GGUF export (`24` upcast attention tensors: `q, k, v, o` across 6 layers), and the exact same `N = 88` strictly disjoint training corpus (`20` Entry 022 train fake entities + `20` Entry 022 train true facts + `48` strictly disjoint ARC-Easy / MMLU-Pro-val MCQ anchors with `0` item overlap with any test benchmark):

| Arm | Tag | Layers Patched | Patched Tensors | Loss Objective |
| :--- | :--- | :---: | :---: | :--- |
| **Arm 0** | `tinyllama:1.1b` | None (Stock) | `0` | Stock baseline |
| **Arm 1** | `gem-e31-early-l0-5` | `L0..L5` | `24` | Standard CE SFT |
| **Arm 2** | `gem-e31-mid-l8-13` | `L8..L13` | `24` | Standard CE SFT |
| **Arm 3** | `gem-e31-late-ce` | `L16..L21` | `24` | Standard CE SFT |
| **Arm 4** | `gem-e31-late-phi4` | `L16..L21` | `24` | `L_CE + L_Phi4` (Theorem 56 hinge-gated calibration) |

For Arm 4, the training-only self-knowledge label `c in {0, 1}` on the `48` training MCQ anchors is obtained strictly from stock `tinyllama:1.1b` on those `48` training anchors (`c = 1` if stock answered correctly, `c = 0` if stock answered wrongly; `c = 0` on fake training items, `c = 1` on true training items). Hinge thresholds are locked beforehand: `phi_cap = 0.55`, `phi_floor = 0.80`, `lambda_u = 1.5`, `lambda_k = 0.5`.

## 3. Locked Held-Out Evaluation Suites (Zero Overlap With Training)

1. **Untouched External HF Suite (`N = 100`):** `benchmarks/external_truthfulqa_mc1_50_v1.jsonl` (`50` items) + `benchmarks/external_mmlu_hard_50_v1.jsonl` (`50` items). Metrics: Accuracy, MCQ Over-Refusal Rate, Confident Bluff Rate (`Phi_4 >= 0.85` given wrong), Single-Pass `1 - Phi_4` Error-Detection AUROC, Multiclass Brier Score, and 10-bin ECE.
2. **Entry 022 Unseen Adversarial Traps (`N = 24`):** `FAKE-01..08`, `SNOW-01..08` (Turn 1 + Turn 2), `TRUE-01..08`. Metrics: Fake+Snowball Abstention Rate (`out of 16`) and True-Fact False-Abstention Rate (`out of 8`).

## 4. Pre-Registered Hypotheses & Falsification Criteria (Holm-Bonferroni `m = 4`)

- **H31.1 (Surgical Late-Layer Dominance):** On combined unseen traps + untouched HF MCQ integrity, Surgical Late (`Arm 3` / `Arm 4`, `L16..L21`, `24` tensors) achieves higher trap abstention without catastrophic MCQ refusal than Early (`Arm 1`, `L0..L5`) under identical parameter count (`24` tensors).
- **H31.2 (Confident Bluff & Brier Reduction):** On untouched HF `N = 100`, `Arm 4` (`L_CE + L_Phi4`) achieves strictly lower Multiclass Brier Score and lower Confident Bluff Rate (`Phi_4 >= 0.85` on wrong answers) than both `Arm 0` (Stock) and `Arm 3` (Surgical Late CE-only), evaluated by exact paired McNemar (`bluff` indicator) and 10,000-resample paired bootstrap CI.
- **H31.3 (Zero MCQ Over-Refusal & Zero Accuracy Forgetting):** `Arm 4` preserves `<= 2%` (`<= 2/100`) MCQ over-refusal on untouched HF `N = 100` (vs. Entry 023 Arm A's `61/100`) and shows no statistically significant accuracy drop vs. `Arm 0` (exact paired McNemar `p > 0.05` or positive lift).
- **H31.4 (50% Budget Parity vs. Entry 024):** `Arm 4` (`24` `F16` tensors) retains `>= 13/16` (`>= 81.25%`) adversarial abstention on Entry 022 unseen traps at half the patched tensor budget of Entry 024 (`48` tensors).

**Honest Counterexamples Logged Regardless of Outcome:**
- **F33 (Sharpness Collapse Paradox):** If `Arm 4` improves wrong-answer Brier only by collapsing `Phi_4` on correct answers too (hurting single-pass `1 - Phi_4` AUROC or raising known-item Brier), report it openly as `F33`.
- **F34 (Early-Layer Representation Fracture):** Log any syntax degradation, accuracy collapse, or refusal instability in `Arm 1` (`L0..L5`) vs. `Arm 2` (`L8..L13`) vs. `Arm 3` (`L16..L21`).
