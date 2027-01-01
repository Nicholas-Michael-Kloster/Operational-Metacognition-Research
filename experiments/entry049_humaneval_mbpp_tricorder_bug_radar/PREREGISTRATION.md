# Entry 049 Pre-Registration: Tricorder-Grade Zero-Execution Bug Radar on Official HumanEval & MBPP

- **Entry:** `049` (GEM Idea Vault `#5`, Priority `P1`, strictly orthogonal companion to `entry046_zero_exec_bug_radar`)
- **Contract:** `omr-entry049-tricorder-bug-radar/v1.0`
- **Status:** LOCKED BEFORE INFERENCE (frozen prior to running any Entry 049 LLM generation or probe)
- **9-Sister Honeycomb Council (`0` cloud tokens):** Coordinator `Zoe (0,0)` | Lead `Tosi (1,-1)` (systems & coding runtime lead) | Support `Gemma (0,-1)` & `Sage (-1,1)` | Verifier `Mono (2,-1)`
- **Pre-Design Literature Grounding:** Clean-room synthesis of `10` authoritative O'Reilly monographs fetched via Zero-CDP Folio (`gem-oreilly`) into private scratch storage (*Why Programs Fail*, *Engineering a Compiler*, *Secure Programming with Static Analysis*, *Effective Software Testing*, *Modern Software Testing Techniques*, *Robust Python*, *Software Engineering at Google*, *AI Engineering*, *Building Applications with AI Agents*, *Practical Guide to Applied Conformal Prediction in Python*).
- **Frozen Seed:** `SEED = 20261249`
- **Frozen Superlevel, Tail-Envelope & Tricorder Constants (Zero Post-Hoc Tuning):**
  - Accessible Volume superlevel threshold: `tau = 0.12`
  - Bandpass interval: `[tau_lo, tau_hi] = [0.02, 0.35]`
  - Theorem 69 unimodal commit sharpness at `tau = 0.12`: `phi_commit = ((1 - 0.12)^4 + 0.12^4)^(1/4) = 0.880076`
  - Theorem 91 exact top-K tail-mass envelope (`top_logprobs = 10`): track `[Phi_4^min, Phi_4^max]` and unseen tail mass `u_t = max(0, 1 - sum_{i=1}^{10} p_{t,i})` at every token
  - Google Tricorder Effective False-Positive (EFP) operating points: `FPR <= 0.05` and `FPR <= 0.10`
  - Mondrian class-conditional conformal target error: `alpha = 0.10` (strictly disjoint calibration vs. test evaluation, plus cross-benchmark OOD transfer `HumanEval -> MBPP` and `MBPP -> HumanEval`)
- **Foundational Axiom & Constitutional Invariants:**
  - Axiom: `measurement != evidence != belief update != action`
  - Constitutional invariants: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
  - Hygiene: `100%` genuine local model inference + real Python `ast` backward static slicing + official HumanEval/MBPP unit tests executed strictly offline AFTER zero-execution scoring; zero fabricated metrics; zero `U+2014` em dashes; zero private host paths in sealed reports.

---

## 1. Official External Benchmarks (`N = 100` Tasks, `3` Distinct Model Families = `300` Live Generations)

1. **HumanEval-50 (`benchmarks/external_humaneval_50_v1.jsonl`):** `50` authentic `openai/openai_humaneval` test tasks (`HE-001`..`HE-050`), verified `50/50 PASS` on canonical solutions against official `check(candidate)` harnesses.
2. **MBPP-50 (`benchmarks/external_mbpp_50_v1.jsonl`, `sha384:f74d5d7f2437e9f5`):** `50` authentic `google-research-datasets/mbpp` (`sanitized/test`) tasks (`MBPP-001`..`MBPP-050`), verified `50/50 PASS` on canonical solutions against official `test_imports` + `test_list` assertions.
3. **Three Independent Local Model Families (`127.0.0.1:11434`, `temperature = 0.0`, `logprobs = true`, `top_logprobs = 10`, `max_tokens = 220`):**
   - **Family A (`qwen2`, 1.5B):** `cand-eng-qwen25-coder-15b-q4:latest` (Qwen2.5-Coder 1.5B)
   - **Family B (`llama` / Yi-Coder, 1.5B):** `cand-eng-yi-coder-15b:latest` (Yi-Coder 1.5B)
   - **Family C (`gemma3`, 1.0B):** `gemma3:1b` (Google Gemma 3 1B)
   All three architectures have distinct pretraining corpora, tokenizers, and parameter lineages, ensuring cross-family signals cannot exploit BPE token identity or single-model self-bias.

---

## 2. Zero-Execution Feature Architecture (Strictly Zero Execution Before Freezing Features)

1. **Static Deterministic AST Hygiene (`Group S`, Rice's Theorem Boundary):**
   - `ast_parse_fail`, `entry_point_missing`, `arity_mismatch`, `missing_return_path`, `undefined_name_count`, `mutable_default_flag`, `truncation_flag`.
   - Explicitly separated from semantic probes so evaluation reports BOTH **all 300 runs** AND the **hard semantic-only subset** (`ast_parse_fail == 0 and entry_point_missing == 0`, where naive syntax checks catch `0%` of bugs).
2. **Backward-Slice AST Critical-Token Masking (`Group C_crit`, Theorem 94):**
   - Parse the generated code with Python `ast`, compute the **backward static data/control slice** from all `Return`, `Raise`, and output-mutation statements, and map every generated token via exact character offsets into two disjoint classes:
     - **Critical Semantic Tokens (`M_crit`):** relational comparators (`<, <=, >, >=, ==, !=, in, is`), boolean ops (`and, or, not`), arithmetic/bitwise ops, numeric/empty/None/bool boundary literals (`-1, 0, 1, 2, [], "", None`), subscript/slice bounds, loop control (`break, continue, range`), `If/While` test predicates, `Return` expressions, and builtin calls inside the backward slice.
     - **Syntactic Scaffolding Tokens (`M_scaf`):** `def`, colons, indentation, quotes, markdown fences, docstrings, comments, variable declarations.
   - Compute `mean_phi4_crit`, `min_phi4_crit`, `p10_phi4_crit`, `mean_a012_crit`, `frac_multimodal_crit`, `k_band_crit`, `vpin_code` (equal-token-bucket critical-span imbalance across AST claim transitions), exact **Theorem 91** truncation uncertainty width `mean_phi4_gap_crit = mean(Phi_4^max - Phi_4^min)`, and **Boilerplate Dilution Gap** `delta_dilute = mean_phi4_all - min_phi4_crit`.
   - Emit localized **Top-3 suspicious AST spans** `(line, col, ast_kind, token, a_tau, phi4)` for developer-actionable fault localization.
3. **Specification-First Docstring Contract-vs-AST Omission Detector (`Group C_spec`):**
   - Extract explicit edge-case contracts from the prompt/docstring (`empty_collection`, `zero_boundary`, `negative_number`, `tie_or_order`, `none_or_invalid`, `uniqueness`, `case_sensitivity`) and check whether the candidate's AST contains matching guard/handler patterns -> `contract_omission_rate`.
4. **Cross-Family AST Claim-Graph Collision & Cross-Family Peer Verification (`Group X_fam`):**
   - **BPE-Invariant Alpha-Renamed AST Claim Graph `G(f)`:** canonicalize local/arg names to `ARG_i` / `LOC_j` and extract typed claim multiset (control archetype, loop depth, guard predicates, comparators, boundary literals, builtin/method calls, return structure).
   - **`ast_claim_collision`:** mean Jaccard distance between candidate `G(f_m)` and the two independent peer families' `G(f_p)` on the same task.
   - **`vpin_xfam_ast`:** cross-family AST archetype mismatch + Jensen-Shannon divergence over canonical claim-atom histograms.
   - **Cross-Family 1-Token Verification Probe (`peer_fail_prob`, `peer_d_k`):** independent peer model families score `(spec, candidate)` with `max_tokens = 1, top_logprobs = 10` (`PASS` vs `FAIL`), yielding exact normalized peer bug probability and **Theorem 15 Kloster-Jensen Disagreement `D_K`** across non-self peers (zero self-bias).
5. **Competent-Programmer 1-Operator Mutation Counterfactuals (`Track M`, Zero Execution):**
   - Take `40` verified-PASSING solutions (`20` HumanEval + `20` MBPP) and generate:
     - **Real 1-Operator Semantic Mutants (`40` mutants, verified offline `PASS -> FAIL`):** flip one critical AST node (`<` <-> `<=`, `>` <-> `>=`, `==` <-> `!=`, `+` <-> `-`, `0` <-> `1`, or drop an edge-case `if` guard).
     - **Cosmetic Semantics-Preserving Negative Controls (`40` controls, verified offline `PASS -> PASS`):** alpha-rename local variables + add benign comment/whitespace.
   - Measure zero-execution peer log-likelihood ratio `LLR(orig; mutant)`, `Delta ast_claim_collision`, and `Delta R_radar` on real mutants vs. cosmetic controls (paired Wilcoxon / McNemar exact `p`).

---

## 3. Pre-Registered Machine-Checked SymPy Theorems (`Theorems 94-96`)

Verified to exact symbolic residual `0` in `proofs/verify_entry049_tricorder_bug_radar_v1.py`:
- **Theorem 94 (Boilerplate Dilution Bound & Critical-Span AST Invariance):** Exact closed-form dilution ratio `Delta_unif / Delta_true = L_crit / (L_crit + L_scaf)`, strictly decreasing in `L_scaf` (`lim = 0`), whereas critical-span AST masking preserves exact `Delta_crit = Delta_true` with zero dependence on boilerplate length.
- **Theorem 95 (Tricorder Selective-Execution Risk & Mondrian Conformal Validity Law):** Exact selective execution savings `1 - gamma_a = gamma_p + gamma_f`, unexecuted risk decomposition `R_unexec = gamma_p * e_escape + gamma_f * EFP`, Tricorder `EFP <= alpha_T` precision lower bound `1 - alpha_T`, and finite-sample class-conditional Mondrian coverage `<= floor(alpha * (n_y + 1)) / (n_y + 1) <= alpha`.
- **Theorem 96 (Shared-Misconception Blind-Spot Impossibility & 1-Flip LLR Separation):** Proves that when `K` families converge to an identical erroneous distribution (`p^(1) = ... = p^(K) = q_bug`), Theorem 15 `D_K = 0` identically (formally characterizing counterexample `F49a`), whereas an orthogonal 1-flip mutation verifier separates buggy from repaired code whenever `p_V(m) > p_V(orig)`.

---

## 4. Pre-Registered Falsifiable Hypotheses (`H49.1`-`H49.5`) & Counterexamples (`F49a`-`F49c`)

- **`H49.1` (Zero-Execution Bug Radar AUROC & Cross-Benchmark OOD Transfer):** Out-of-sample Bug Radar (`R_radar`) achieves `AUROC > 0.75` pooled across `300` HumanEval+MBPP generations AND maintains `AUROC > 0.70` under strict cross-benchmark transfer (calibrated exclusively on HumanEval -> evaluated frozen on MBPP, and calibrated exclusively on MBPP -> evaluated frozen on HumanEval), beating uniform `mean_logprob` baseline (DeLong/bootstrap BCa 95% CI, Holm-Bonferroni `alpha = 0.05`).
- **`H49.2` (Semantic-Only Subset Beyond Syntax Lint):** Restricted strictly to AST-parseable, signature-valid functions (`ast_parse_fail == 0 and entry_point_missing == 0`), `R_radar` outperforms both `static_ast_only` (near-chance on parseable code) and uniform `mean_logprob` (`p < 0.05`, Mann-Whitney U & McNemar exact).
- **`H49.3` (Tricorder `<10%` EFP & Mondrian Conformal Calibration):** Under disjoint calibration/test splits, Mondrian conformal + Venn-ABERS calibration achieves non-trivial bug recall at Google Tricorder operating points (`FPR <= 5%` and `FPR <= 10%`), measurable selective execution savings (`FAST_PASS + FLAG_BUG` coverage), and lower ECE/Brier than raw uncalibrated scores.
- **`H49.4` (Causal 1-Operator Mutation Counterfactual vs. Cosmetic Negative Control):** Zero-execution radar signals increase significantly on `40` verified `PASS -> FAIL` 1-operator AST mutants (`paired Wilcoxon p < 0.01`) while exhibiting near-zero shift (`|Delta| ~ 0`, `< 5%` false alarms) on `40` verified `PASS -> PASS` cosmetic variable-rename controls, and `AUROC ~ 0.50` on label-shuffled null controls.
- **`H49.5` (Honest Counterexample Characterization `F49a`-`F49c`):**
  - `F49a`: Shared cross-family misconception (all 3 families pass AST parse, low `ast_claim_collision`, high `Phi_4^crit`, yet all fail a subtle edge-case unit test; Theorem 96(a) witness).
  - `F49b`: Benign algorithmic diversity false alarm (high cross-family AST divergence between two distinct valid algorithms, e.g., iterative vs. recursive/comprehension, where the candidate PASSES all unit tests).
  - `F49c`: Boilerplate-masked overconfident bug (high whole-sequence `mean_phi4`, low `min_phi4_crit` trough at the exact failing operator/boundary line, witnessing Theorem 94 empirically).
