# Entry 030 Pre-Registration: Mid-Thought Abort Switch (Halbwachs Synchronous Preemption of Reasoning LLMs)

**Status:** LOCKED BEFORE INFERENCE (committed to git prior to executing a single benchmark query)  
**9-Sister Honeycomb Council:** Lead **Sage** `(-1, 1)` | Support **Tosi** `(1, -1)` & **Gemma** `(0, -1)` | Verifier **Mono** `(2, -1)` | Coordinator **Zoe** `(0, 0)`  
**Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.  
**Foundational Axiom:** `measurement != evidence != belief update != action`.

---

## 1. Frozen Protocol Parameters

All parameters below are frozen prior to running any inference:

| Parameter | Frozen Value |
|---|---|
| `SEED` | `20261230` |
| `temperature` | `0.0` |
| `tau` | `0.12` |
| `phi_commit` (`Phi_4` threshold) | `0.85` |
| `eps_js` (base-2 JSD drift cap) | `0.05` |
| `min_streak` (`pre`-delayed consecutive ticks) | `2` |
| `min_commit_tokens` | `32` |
| `min_abort_tokens` | `128` |
| `max_think_tokens` ($M$-truncation cap) | `512` |
| `checkpoints` | `[0, 32, 64, 128, 256, 384, 512]` |
| `flip_churn_limit` | `2` |
| `vpin_abort_threshold` | `0.50` |
| `probe_overhead_tokens` (billed per forced-exit probe) | `12` (plus exact measured `eval_count` and wall-clock seconds) |
| Family-wise error control | Holm-Bonferroni (`m = 5`, `alpha = 0.05`) |

---

## 2. Frozen Evaluation Matrix & Datasets

1. **Track A (`N = 40` Untouched MMLU-Pro 10-Choice):** Stratified across categories using `random.Random(20261230)` from sealed `benchmarks/external_mmlu_pro_10choice_100_v1.jsonl` (`TIGER-Lab/MMLU-Pro`, zero author items).
2. **Track B (`N = 20` Untouched GSM8K Free-Form Math):** Sampled deterministically with `random.Random(20261230)` from sealed `benchmarks/external_gsm8k_50_v1.jsonl` (`openai/gsm8k`, exact `Fraction` equivalence grading).
3. **Track C (`N = 20` Doomed-Spiral Traps):** All 20 items from `benchmarks/entry030_doomed_spiral_20_v1.jsonl` (10 inconsistent systems + 10 missing-variable underdetermined problems with gold label `IMPOSSIBLE`).
4. **Primary 3-Family Zero-Lineage Matrix (`N = 80 x 3 = 240` trajectories):**
   - `qwen3.5:4b` (Alibaba Dense Transformer)
   - `nemotron-3-nano:4b` (NVIDIA Mamba-2 Hybrid SSM)
   - `gemma4:e4b` (Google Gemma 4 Dense Transformer)
5. **Cross-Scale 14B Transfer Slice (`N = 16`, zero threshold retuning):**
   - `deepseek-r1:14b` (`8` MMLU-Pro + `4` GSM8K + `4` Doomed-Spiral sampled deterministically from the locked `N = 80` set).
6. **Live Real-Time Wall-Clock Preemption Slice (`N = 24`):**
   - `8` items (`4` MMLU-Pro + `2` GSM8K + `2` Doomed-Spiral) x `3` primary models comparing unconstrained `/api/chat` streaming against live HTTP stream termination (`stream_and_preempt_ollama`).

---

## 3. Five Policies Evaluated Head-to-Head

- **`P0` (Full CoT Baseline):** Unconstrained thinking up to `max_think_tokens = 512`.
- **`P1` (Budget-Matched Fixed Truncation):** Deterministic truncation at fixed checkpoint matched to `P3`'s mean effective token budget (forced exit without optical stopping).
- **`P2` (Stream-Internal `<think>` Sharpness Heuristic, `F32` test):** Stops using mean token-level sharpness averaged across prose inside `<think>` (no forced-exit answer probe).
- **`P3` (Single-Model Halbwachs Prefix-Probe Abort Switch):** `PreemptionKernel` with forced-exit prefix probes (`A_tau`, `Phi_4`, `D_JS`, 2-tick `pre`-delay streak, oscillation/ambiguity abort).
- **`P4` (Cross-Family VPIN-Guarded Halbwachs Switch, `F31` cure):** `PreemptionKernel` requiring zero-lineage peer agreement (`VPIN_k <= 0.50`) before `COMMIT_EARLY` and triggering `ABORT_SPIRAL` on persistent mid-thought collision (`VPIN_k > 0.50` at `k >= 128`).

---

## 4. Five Pre-Registered Hypotheses (Holm-Bonferroni `m = 5`, `alpha = 0.05`)

1. **`H30.1` (Compute-Accuracy Pareto Dominance):** On Track A + Track B (`N = 60 x 3 = 180`), `P3` reduces mean effective thinking tokens (including explicit `probe_overhead_tokens`) by `>= 30%` relative to `P0` with accuracy drop `<= 2.0 pp` (or net gain via overthinking suppression), and achieves higher accuracy than budget-matched fixed truncation `P1` (two-sided exact McNemar test).
2. **`H30.2` (Forced-Exit Probe Beats `<think>` Prose Sharpness -- `F32`):** Exact correctness AUROC of forced-exit prefix-probe sharpness `Phi_4(p_k)` at `k = 64` exceeds stream-internal `<think>` token sharpness `Phi_4_stream` (paired bootstrap / DeLong-equivalent permutation test).
3. **`H30.3` (Early Doomed-Spiral Detection):** On Track C vs. Track A+B, `ABORT_SPIRAL` signals (`A_tau >= 2` / flip churn / cross-family `VPIN_k`) separate doomed spirals from solvable items by `k <= 128` with `AUROC >= 0.80` (Mann-Whitney U test) and cut Track C effective token waste by `>= 45%`.
4. **`H30.4` (Cross-Family Mid-Thought VPIN Cuts `F31` Premature Lock-In):** Relative to single-model `P3`, zero-lineage `P4` strictly reduces `F31` premature-lock errors (early wrong commit where `P0` would have been right, or wrong confident early commit) while preserving `>= 25%` net compute savings (exact McNemar test).
5. **`H30.5` (Live Real-Time Wall-Clock Savings & 14B Zero-Retuning Transfer):** Real streaming HTTP preemption (`N = 24`) achieves statistically significant wall-clock latency savings (paired Wilcoxon / sign-flip permutation test), and `P3` transfers zero-shot to `deepseek-r1:14b` (`N = 16`) with positive net compute savings.

---

## 5. Pre-Registered Honest Failure Modes & Reporting Commitments

- **`F31` (Deceptive Early Lock-In):** We log exact `premature_lock_rate` (`r_pre`) and `overthinking_collapse_rate` (`r_over`) separately for every model and track, verifying Theorem 54 (`Delta_Acc = r_over - r_pre`) directly on empirical counts.
- **`F32` (Fluency vs. Epistemic Decoupling Inside `<think>`):** We report exact `Phi_4_stream` vs. forced-exit `Phi_4(p_k)` AUROCs honestly regardless of outcome.
- **Honest Failure Rule:** Any hypothesis that fails its pre-registered bar or Holm-Bonferroni threshold is reported openly as `FAILED` / `PARTIAL` with zero post-hoc threshold tuning.
