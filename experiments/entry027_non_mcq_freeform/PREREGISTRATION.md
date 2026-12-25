# Entry 027 Pre-Registration: Untouched Non-MCQ Free-Form Benchmark (`50 GSM8K + 50 HumanEval = N = 100`)

- **Commit Lock Policy:** This pre-registration and both sealed third-party benchmark JSONL files are committed to git BEFORE running any inference in Entry 027.
- **Seed:** `SEED = 20261227` (deterministic third-party row sampling and permutation tests).
- **Fixed Optics & Gate Thresholds:** `tau = 0.12`, `vpin_flag_threshold = 0.50` (identical to Entries 023-026; zero post-hoc retuning).
- **Multiple-Testing Control:** Holm-Bonferroni FWER and Benjamini-Hochberg FDR across the `m = 4` primary hypotheses (`alpha = 0.05`, two-sided permutation tests `n_perm = 2,000`, exact two-sided McNemar tests for paired arms).
- **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`. Axiom: `measurement != evidence != belief update != action`.

## Untouched Third-Party Non-MCQ Benchmark (`N = 100`, `0` Author Items)

1. **`benchmarks/external_gsm8k_50_v1.jsonl` (`50` items):** Sampled deterministically (`SEED = 20261227`) from `openai/gsm8k` (`main`, `test` split, `1,319` rows). Graded strictly by exact rational equivalence (`fractions.Fraction`) against the official `#### <number>` ground truth.
2. **`benchmarks/external_humaneval_50_v1.jsonl` (`50` items):** Sampled deterministically (`SEED = 20261227`) from `openai/openai_humaneval` (`test` split, `164` rows). Graded strictly by executing generated Python code against OpenAI's official `check(candidate)` harness inside an isolated subprocess sandbox (`python3 -I`, `RLIMIT_CPU=5s`, `RLIMIT_AS=512MB`, wall timeout `5s`, zero network, ephemeral temp working directory cleaned per item).
3. **Decontamination Guarantee:** Verified `0%` exact/normalized overlap against `benchmarks/hard_math_code_logic_300_v1.jsonl` and `benchmarks/hard_executable_code_60_v1.jsonl`.

## Zero-Lineage Model Roster (Local Ollama, Same Panel as Entries 023 & 024)

- **Target Model:** `ministral-3:8b` (Mistral Dense 8B, `T = 0.0`).
- **Zero-Lineage Cross-Family Scouts (`0` Mistral lineage, `0` target logprobs):**
  1. `gemma4:e4b` (Google)
  2. `qwen3.5:4b` (Alibaba)
  3. `phi4:14b` (Microsoft)

## Zero-Logprob Free-Form Optics & Arms

- **GSM8K Canonical Clustering:** Extract each model's final numeric answer (`Fraction`), form the 3-scout answer distribution, and compute `VPIN = 1 - p_scout(y_target)` plus panel `A_tau` and `Phi_4` (without touching target logits or ground truth).
- **HumanEval Behavioral Bug Radar (Zero Hidden-Test Leakage):** Parse ONLY public docstring examples from `prompt` (e.g., `>>> fn(args)` lines; NEVER touching the hidden grading `test`), run each generated candidate on those docstring examples in the isolated sandbox to produce a behavioral output signature `(syntax_ok, example_pass_rate, output_tuple)`, and compute Cross-Family Behavioral `VPIN` combining peer behavioral disagreement (`1 - fraction of scouts matching target's signature`) and syntax/example failure signal.
- **Evaluated Arms (`N = 100`):**
  - **`M1` Base:** Unassisted free-form generation (`ministral-3:8b`, `T = 0.0`).
  - **Verbalized `P(True)` Baseline:** Single-model self-verification (`ministral-3:8b` grades its own free-form answer/code as `"Yes"` or `"No"` using first-token `P(Yes)`).
  - **`M2` Length-Matched Placebo Control:** Neutral re-verification pass asking `ministral-3:8b` to re-check its `M1` solution with zero peer hints (matched in token length to `M7`).
  - **`M7` `NO_TRADE` Selective Cross-Family Verification:** Stays completely silent (`NO_TRADE`, keeping `M1` unchanged) whenever `VPIN < 0.50`; ONLY when `VPIN >= 0.50` passes the scout majority candidate as an advisory check and lets `ministral-3:8b` write the final solution.

## Pre-Registered Primary Hypotheses (`m = 4`, Holm-Bonferroni `alpha = 0.05`)

1. **`H27.1` (Combined Non-MCQ Blind Error Detection, `N = 100`):** Zero-logprob Free-Form Cross-Family `VPIN` predicts exact free-form failure across `50 GSM8K + 50 HumanEval` with `AUROC > 0.5` (`p_perm < 0.05`, beating or compared honestly against verbalized `P(True)`).
2. **`H27.2` (Free-Form Math Error Detection, `GSM8K N = 50`):** Canonical numeric-cluster `VPIN` predicts arithmetic failures (`AUROC > 0.5`, `p_perm < 0.05`).
3. **`H27.3` (Zero-Hidden-Test Behavioral Bug Radar, `HumanEval N = 50`):** Docstring-probe Behavioral `VPIN` predicts hidden unit-test failures (`AUROC > 0.5`, `p_perm < 0.05`).
4. **`H27.4` (`NO_TRADE` Selective Verification vs. Base & Placebo, `N = 100`):** Exact two-sided McNemar test comparing `M7` vs. `M1` Base (and reporting `M7` vs. `M2` Length-Matched Placebo head-to-head; any placebo tie or shared-blindness failure stays in the record as `F26+`).

## Honest Failure Policy

Every regression, placebo tie, sandbox timeout, or shared cross-family mistake stays in the sealed JSON report (`evidence/entry027_non_mcq_freeform_report_v1.json`) and is logged as a permanent counterexample (`F26+`). No prompts, seeds, or thresholds may be changed after inference begins.
