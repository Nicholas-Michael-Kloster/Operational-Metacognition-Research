# Entry 039 Pre-Registration: Mid-Sentence Chimera Splicing (Two-Species Corpus Callosum: Hybrid Mamba-2 SSM <-> Dense Transformer)

- **Entry:** `039`
- **Contract:** `omr-entry039-chimera-splicing/v1.0`
- **Frozen Seed:** `SEED = 20261239`
- **Frozen Benchmark (Untouched Public Split):**
  - Path: `benchmarks/external_gsm8k_50_v1.jsonl` (`N = 50` `openai/gsm8k` `main/test` multi-step arithmetic reasoning problems with exact deterministic integer `gold_answer`)
  - `benchmark_sha384`: `cba4db0420c689ebf00363a221bce3e1d47d4bdb27ffb77f7a247cae5c76f00f427647780a68501eeb6733ceb151c225`
- **Frozen Two-Species Model Pair (Zero Shared Weights, Distinct Tokenizers):**
  - **Host Species `S` (Fast Hybrid Mamba-2 SSM):** `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M` (`3.2B`, IBM `granitehybrid`, `1.94 GB`, calibrated PTQ floor verified in Entry 037, Ollama digest `sha256:4e6c07878cefa3c160786358d268924343244422a4a31641a2ca871612f04609`)
  - **Donor Species `D` (Dense Transformer):** `ministral-3:8b` (`8.9B`, Mistral-3 `mistral3`, `6.02 GB`, Tekken BPE tokenizer, Ollama digest `sha256:1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71`)
- **Frozen Decoding & Mid-Sentence Splice Hyperparameters:**
  - Decoding mode: `raw = True`, `temperature = 0.0`, `seed = 20261239`, `logprobs = True`, `top_logprobs = 16`, `max_tokens = 220`
  - Shared 1-shot prompt prefix (identical across all 4 arms): concise step-by-step arithmetic example terminating with `#### <number>`
  - Stop condition: model EOS, `"\nQuestion:"`, or immediate synchronous halt once `#### <number>\n` is emitted
  - Active Splice Gate (Theorem 77C): `G_splice(p_t) = 1[A_0.12(p_t) >= 2 and Phi_4(p_t) <= 0.62]` (parameter-free anchor just above the even binary fork minimum `Phi_4(1/2, 1/2) = 2^(-3/4) = 0.594604` and below `Phi_4(0.60, 0.40) = 0.627658`)
  - Splice span: `K_SPLICE = 3` donor tokens per handoff (bounded by Theorem 78A linear KL horizon)
  - Splice budget: `B_MAX = 4` handoffs per item (`<= 12` donor tokens max), `COOLDOWN = 12` host SSM tokens between handoffs, minimum prefix warmup `MIN_PREFIX_TOKS = 2`
  - Deterministic numeric parser: extract first signed decimal/integer after `####` if present, else last standalone numeric value in the final non-empty line; strip commas; compare exact `Decimal` equality against `gold_answer`
- **Frozen SymPy Proof Packet (`Theorems 77-79`, `0` residual, `79` cumulative OMR proofs):**
  - Script: `proofs/verify_entry039_chimera_splicing_v1.py`
  - Receipt: `evidence/entry039_chimera_splicing_proofs_v1.json`
  - `proofs_sha384`: `f10b907f0c2ad38c6d5bc7fd82323a0cf4389bc64084690ab9a0d4f613f59f2fd0d5d8fffe616e986df9a45424568f9e`
- **Privacy & Hygiene Lock:** Zero private host user-home or external-mount paths in sealed JSON/JSONL; zero `U+2014` em dashes; zero third-party copyrighted text copied into the repository.
- **Constitutional Axiom:** `measurement != evidence != belief update != action` (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).

---

## Experimental Arms (`4` Matched Arms x `50` Items = `200` Full Multi-Sentence Trajectories)

1. **`Arm 1 (standalone_ssm)`:** `granite-4.0-h-micro-GGUF:Q4_K_M` solo (`0%` donor tokens).
2. **`Arm 2 (standalone_dense)`:** `ministral-3:8b` solo (`100%` donor tokens).
3. **`Arm 3 (chimera_active)`:** Host SSM streams token-by-token (`stream=True`). The instant `G_splice(p_t) = 1` fires (subject to `MIN_PREFIX_TOKS = 2`, `COOLDOWN = 12`, `B_MAX = 4`), the kernel synchronously preempts the SSM stream, discards uncertain token `t`, hands exact raw UTF-8 prefix `prompt + y_{<t}` to Dense `D` for `K_SPLICE = 3` pivot tokens, appends `D`'s tokens to the prefix, and resumes Host SSM `S`, recording post-splice re-entry shock on token `t + 3` and the 3-token re-entry window `t + 3 .. t + 5`.
4. **`Arm 4 (chimera_random_ctrl)`:** Matched-budget random-position splice control. For each item `i`, executes the EXACT splice count `m_i` used by `Arm 3` on item `i` at deterministic seeded positions drawn from `random.Random(SEED + 10000 + i)` over `[2, max(2, L_i - 5)]` (matching spacing), handing `K_SPLICE = 3` tokens to `D` and stitching back into `S` under identical telemetry logging.

---

## Pre-Registered Falsifiable Hypotheses (`H39.1`-`H39.4`)

1. **`H39.1` (Theorem 77A - Active Mid-Sentence Chimera Accuracy Lift vs. Standalone SSM):**
   - Active `A_0.12`/`Phi_4`-gated mid-sentence chimera splicing (`Arm 3`) achieves strictly higher GSM8K accuracy than `Arm 1 (standalone_ssm)` (`wins > losses`, reporting exact two-sided McNemar `p`, Holm-Bonferroni `p_holm`, and BCa 95% CI) while delegating `< 20%` mean donor token fraction `rho_splice`.
   - Falsified if `Acc(Arm 3) <= Acc(Arm 1)` or `losses >= wins` (logged honestly without re-tuning).

2. **`H39.2` (Theorem 77B - Active Gate Dominance Over Matched-Budget Random-Position Splice Control):**
   - At matched per-item splice budget `m_i`, `Arm 3 (chimera_active)` outperforms `Arm 4 (chimera_random_ctrl)` on net accuracy (`Acc(Arm 3) > Acc(Arm 4)`) and/or incurs strictly fewer collateral breakages on items `Arm 1` already solved correctly (`losses_active <= losses_random`), testing whether `A_tau`/`Phi_4` localizes genuine reasoning forks rather than arbitrary token injection.
   - Falsified if `Arm 4` equals or exceeds `Arm 3` on accuracy without higher collateral harm (meaning positional gating added zero lift over random donor hints).

3. **`H39.3` (Theorem 78 - Split-Brain Token Rejection & Cross-Tokenizer Seam Shock Audit):**
   - Measure post-splice host SSM re-entry continuation shock (`shock_delta_phi4 = item_baseline_median_phi4 - reentry_phi4`, `shock_delta_entropy = reentry_entropy - item_baseline_median_entropy`, and host surprisal excess `log2(p0 / q)`).
   - Test via paired sign-flip permutation / Wilcoxon tests (a) whether injecting foreign-species tokens causes significant re-entry sharpness drop / entropy spike (`p < 0.05`), (b) whether shock amplifies when donor disagrees with host argmax (`pivot_disagreed == True`) or interrupts a confident SSM state (`Arm 4` vs. `Arm 3`), and (c) whether mid-word/mid-number cross-tokenizer seams (`is_word_boundary == False`) cause larger shock than clean whitespace/clause boundaries (`F42b`).

4. **`H39.4` (Theorem 79 - Token-Compute Pareto Frontier vs. Stateless HTTP Re-Prefill Boundary):**
   - Evaluate both (a) idealized token-weighted compute ratio `kappa_tok = (1 + rho * (gamma - 1)) / gamma` (where `gamma = mean_s_per_tok(Dense) / mean_s_per_tok(SSM)`) and (b) real end-to-end wall-clock ratio `kappa_wall = mean_wall_s(Chimera) / mean_wall_s(Dense)` against the Theorem 79 break-even rate `rho* = (gamma - 1) / (gamma - 1 + beta / k)`.
   - Verify whether Chimera strictly beats Standalone Dense on idealized token compute (`kappa_tok < 1`) while honestly quantifying any stateless HTTP re-prefill wall-clock erosion (`F42c`).

---

## Pre-Declared Counterexample Slots (`F42a`-`F42d`)

- **`F42a` (Split-Brain Token Rejection / Collateral Breakage):** Items solved correctly by `Arm 1 (standalone_ssm)` that flip to wrong under `Arm 3` or `Arm 4` after mid-sentence donor stitching, plus post-splice repetition/confusion cascades.
- **`F42b` (Cross-Tokenizer BPE Seam Corruption):** Mid-word or mid-number handoffs across Granite BPE <-> Mistral Tekken BPE causing fragmented numbers, duplicated suffixes, or elevated re-entry entropy shock.
- **`F42c` (Stateless HTTP Re-Prefill Wall-Clock Erosion):** Real wall-clock slowdown when per-handoff prefix re-encoding overhead `beta` lowers Theorem 79's `rho*` below actual splice fraction `rho`.
- **`F42d` (Lexical-Prose Ambiguity Hijacking):** Ambiguity gate firing on benign stylistic prose choices rather than arithmetic decision steps, consuming `B_MAX` before downstream calculation pivots.
