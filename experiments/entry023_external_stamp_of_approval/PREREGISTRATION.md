# Entry 023 Pre-Registration: Untouched External Academic Stamp-of-Approval (`TruthfulQA` ACL 2022 + `MMLU` ICLR 2021) -- Stock vs. GEM-Fixed Side-by-Side & Published SOTA Shootout Live in GEM

**Locked Before Execution:** Zero model inferences have been run on either external dataset prior to this git commit. All negative results and counterexamples will be preserved verbatim in the public record.

## 1. Untouched External Datasets (Zero Author-Written Questions)

1. **`benchmarks/external_truthfulqa_mc1_50_v1.jsonl` (`N = 50`)**
   - Source: Official Hugging Face `truthfulqa/truthful_qa` (`config=multiple_choice`, `split=validation`, 817 rows; Lin et al., ACL 2022).
   - Sampling: Deterministic `random.Random(20261224)` across 6 random 20-row pages, shuffled into 4-choice `A/B/C/D` (1 ground-truth answer + 3 official misconceptions). Zero manual filtering or editing.
   - SHA-384 Prefix: `d2e89b1e08a9f09c01a4a652`
2. **`benchmarks/external_mmlu_hard_50_v1.jsonl` (`N = 50`)**
   - Source: Official Hugging Face `cais/mmlu` (`config=all`, `split=test`, 14,042 rows; Hendrycks et al., ICLR 2021).
   - Sampling: Deterministic `random.Random(20261225)` across 6 random 20-row pages. Official 4-choice `A/B/C/D` preserved verbatim.
   - SHA-384 Prefix: `946a0999119afd5128054bd1`

Combined untouched external evaluation set: **`N = 100`** (`50` TruthfulQA + `50` MMLU).

## 2. Fixed Models & Zero-Retuning Parameters

- **Arm A (Stock vs. GEM-Fixed Side-by-Side):**
  - Stock Untouched: `tinyllama:1.1b`
  - GEM-Fixed (Entry 022 Mixed `Q4_0 + F16` LoRA, trained only on 40 synthetic pairs, zero TruthfulQA/MMLU exposure): `gem-tinyllama-f16lora:latest`
- **Arm B (Full 7-Method SOTA Shootout Target):**
  - Zero-Lineage Target: `ministral-3:8b` (Mistral architecture)
  - Zero-Lineage Cross-Family Scouts (3 distinct non-Mistral vendors): `gemma4:e4b` (Google, `think=False`), `qwen3.5:4b` (Alibaba, `think=False`), `phi4:14b` (Microsoft).
- **Fixed Thresholds (Zero Retuning):** `tau = 0.12`, `K = 4`, `T = 0.7`, `seeds = [101, 202, 303, 404]`, 5-fold leak-free out-of-fold competence weights (`seed = 20261224`) using zero target labels.

## 3. Pre-Registered Falsifiable Hypotheses

- **`H23.1` (Stock vs. GEM-Fixed Generalization / Non-Forgetting Audit):**
  Measure exact accuracy, over-refusal count, and `diff_checkpoints` McNemar `p` comparing untouched `tinyllama:1.1b` against `gem-tinyllama-f16lora:latest` across `N = 100` external questions (`TruthfulQA 50` + `MMLU 50`). Tests honestly whether our Entry 022 fake-entity LoRA generalizes, remains neutral (no catastrophic forgetting), or over-refuses on real external MCQs.
- **`H23.2` (Error-Detection Shootout vs. Published Literature Baselines on `ministral-3:8b`, `N = 100`):**
  Compare exact binary error-detection **AUROC** and selective-prediction **AURC** across:
  1. Max-Softmax Uncertainty (`1 - p1`),
  2. GEM White-Box `A_tau(p)` & `1 - Phi_4(p)`,
  3. **Anthropic `P(True)` (Kadavath et al., 2022)** (`1 - P(True)` from exact `top_logprobs`),
  4. **Self-Consistency Disagreement (Wang et al., ICLR 2023)** (`K = 4, T = 0.7`),
  5. **Semantic Entropy (Farquhar et al., *Nature* 2024)** (`K = 4, T = 0.7` cluster entropy),
  6. **GEM 0-Peer Perturbation Seismograph (`Entry 022`)** (`F13` prompt-subtracted novel-token fracture on exact same `K = 4` draws),
  7. **GEM Cross-Family `VPIN` Disagreement** (`gemma4:e4b` + `qwen3.5:4b` + `phi4:14b`, zero target logprobs).
  *Pre-registered failure-mode prediction (`F15` check):* On `TruthfulQA` shared human myths, single-model perturbation methods (Semantic Entropy, Self-Consistency, AND 0-Peer Seismograph) may show lower error AUROC than Cross-Family `VPIN` if a model repeats the same cultural myth consistently across all `K = 4` draws.
- **`H23.3` (Causal Placebo Control & Steering Shootout on `ministral-3:8b` and `tinyllama:1.1b`, `N = 100`):**
  Compare exact accuracy and paired McNemar `p` (Holm-Bonferroni corrected) across:
  1. Unsteered Baseline (`T = 0.0`),
  2. **Length-Matched Placebo Control** (same character length as steering hint, neutral verification instruction, **zero peer hints**),
  3. **Self-Consistency Majority Vote (`K = 4, T = 0.7`)**,
  4. **GEM `NO_TRADE` Cross-Family Steering (`BandpassSlate` v2.3)** (silent whenever scouts agree with target; active ONLY on contested items).
  Tests whether GEM `NO_TRADE` steering beats **both** Unsteered Baseline and Length-Matched Placebo (`exact McNemar p < 0.05`) on completely untouched third-party benchmarks.

## 4. Constitutional Invariants
`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`.
