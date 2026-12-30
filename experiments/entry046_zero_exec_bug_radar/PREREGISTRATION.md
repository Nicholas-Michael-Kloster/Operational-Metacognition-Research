# Entry 046 Pre-Registration: Zero-Execution Bug Radar for AI Coding Agents (HumanEval / MBPP)

- **Entry:** `046` (GEM Idea Vault `#5`, Priority `P1`)
- **Contract:** `omr-entry046-zero-exec-bug-radar/v1.0`
- **Status:** LOCKED BEFORE INFERENCE (frozen prior to first Ollama generation call)
- **9-Sister Honeycomb Council (`0` cloud tokens):** Coordinator `Zoe (0,0)` | Lead `Tosi (1,-1)` (Vault `#5` systems/runtime lead; `sisters_cli.py` path `zoe -> tosi -> mono`) | Support `Gemma (0,-1)` & `Sage (-1,1)` | Verifier `Mono (2,-1)`
- **Frozen Seed:** `SEED = 20261246`
- **Frozen Superlevel & Calibration Thresholds (Zero Post-Hoc Tuning):**
  - Accessible Volume superlevel threshold: `tau = 0.12`
  - Theorem 69 unimodal sharpness benchmark at `tau = 0.12`: `phi_commit = ((1 - 0.12)^4 + 0.12^4)^(1/4) = 0.880076`
  - Exact sorted-knot Lebesgue quadrature parity bound: `max_sorted_knot_err < 1e-14`
  - High-risk bug triage cutoffs: `Top-K` with `K in {6, 10, 12}`
- **Evaluated Local Ollama Checkpoints (`127.0.0.1:11434`, `/api/chat`, `temperature = 0`, `num_predict = 220`, `timeout = 180s`):**
  1. **Primary Coder (Dense GQA Transformer):** `cand-eng-qwen25-coder-3b:latest` (`1.9 GB`, `logprobs = true`, `top_logprobs = 5`)
  2. **Cross-Family Peer (Hybrid Mamba-2 SSM):** `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M` (`1.9 GB`, `logprobs = true`, `top_logprobs = 5`)
- **Foundational Axiom & Constitutional Guardrails:**
  - Axiom: `measurement != evidence != belief update != action`
  - Constitutional invariants: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
  - Hygiene: strictly 100% real measured local inference + Python `ast` analysis + isolated subprocess unit-test ground truth; zero fabricated metrics; zero `U+2014` em dashes; zero private host paths in sealed public reports.

---

## 1. Benchmark Specification (`N = 36` HumanEval / MBPP-Style Python Tasks)

Each task specifies an exact Python 3 function signature, docstring-level behavioral contract, and **5 to 6 strict held-out unit assertions** (verified against independent reference implementations before inference). Every task is evaluated strictly in an isolated short-timeout subprocess (`subprocess.run(..., timeout=3)`) ONLY AFTER all zero-execution risk features have been extracted and frozen.

- **Stratum A (`ZR-ALG-01`..`06`, Algorithmic & Array Manipulation):** `second_largest_unique`, `rotate_matrix_ccw`, `longest_strictly_increasing_subarray`, `next_permutation_lex`, `max_circular_subarray_sum`, `partition_equal_k_subsets_possible`.
- **Stratum B (`ZR-STR-01`..`06`, String & Token Parsing):** `run_length_decode`, `is_valid_ipv4`, `longest_balanced_paren_len`, `version_compare`, `eval_rpn_trunc_zero`, `minimal_window_substring`.
- **Stratum C (`ZR-EDG-01`..`06`, Subtle Boundary & Numerical Edge Cases):** `roman_to_int_strict`, `count_leap_years_inclusive`, `fraction_to_recurring_decimal`, `integer_sqrt_floor`, `format_duration_compact`, `excel_col_to_num`.
- **Stratum D (`ZR-REC-01`..`06`, Recursion, Backtracking & Dynamic Programming):** `coin_change_min_coins`, `count_distinct_subsequences`, `word_break_possible`, `ways_to_decode_digits`, `flatten_nested_depth`, `lis_strict_length`.
- **Stratum E (`ZR-BIT-01`..`06`, Bit-Twiddling & Binary Arithmetic):** `next_higher_same_popcount`, `reverse_bits_u32`, `single_number_among_triples`, `range_bitwise_and`, `gray_code_sequence`, `count_set_bits_upto`.
- **Stratum F (`ZR-DAT-01`..`06`, Intervals, Graphs & Data Structures):** `merge_intervals_touching`, `has_directed_cycle`, `min_meeting_rooms`, `topological_sort_lex_smallest`, `k_closest_elements`, `lru_cache_ops`.

---

## 2. Zero-Execution Feature Groups (Extracted Strictly Before Compilation/Execution)

Every feature below is computed purely from raw model outputs, token logprobs, and Python's static `ast.parse()` parser, with zero `compile()`, `exec()`, `eval()`, or test execution:

1. **Group A -- Static Python `ast` Claim-Graph & Structural Invariants (Primary Code):**
   - `ast_parse_fail`: `1` if `ast.parse()` raises `SyntaxError` (or extracted code is empty), else `0`.
   - `sig_mismatch`: `1` if target function name is missing or required positional argument arity mismatches the prompt specification, else `0`.
   - `return_path_incomplete`: `1` if control-flow analysis over `ast.FunctionDef` finds a non-raising fallthrough path lacking an explicit `return` value (or a stub `pass`/`...`), else `0`.
   - `undef_var_count`: count of static lexical `Load` references unbound by parameters, local assignments, loop/comprehension/with/except targets, imports, nested defs, or Python `builtins`.
   - `unused_param_count`: count of declared function parameters never read in the function body.
   - `truncation_flag`: `1` if `done_reason == "length"` (hit `num_predict = 220` token cap before natural EOT), else `0`.
   - `static_violation_sum`: sum of binary/count static defects (`ast_parse_fail + sig_mismatch + return_path_incomplete + min(undef_var_count, 3) + truncation_flag`).
   - `ast_claim_nodes` & `cyclomatic_complexity`: static structural size and branch complexity of the primary `ast.FunctionDef`.

2. **Group B -- Primary Generation Token Geometry (`cand-eng-qwen25-coder-3b:latest`):**
   Computed across the extracted code-body token span (excluding markdown fence delimiters so formatting choices do not pollute algorithmic geometry; falls back to full generation if no fence is present):
   - `mean_a_012`: mean exact Accessible Volume `A_0.12(p_t) = sum_i 1[p_{t,i} > 0.12]` per code token, alongside exact pigeonhole certification rate `p_k <= 0.12 or r_t <= 0.12`.
   - `frac_multimodal`: fraction of code tokens with `A_0.12(p_t) >= 2`.
   - `mean_phi4`: mean quartic sharpness `Phi_4(p_t) = (sum_i p_{t,i}^4)^(1/4)` per code token.
   - `min5_phi4`: mean of the 5 lowest-`Phi_4` tokens in the code body (local uncertainty trough at critical branching/boundary tokens).
   - `mean_nll`: mean negative log-probability `-log p_t(tok_t)` across code tokens.
   - `max_sorted_knot_err`: maximum absolute quadrature discrepancy `|M_4_direct - K_{u^4}(p_t)|` across all steps (verified `< 1e-14`).

3. **Group C -- Cross-Family Structural Divergence & BPE-Invariant `VPIN_ast` Collision (`Qwen2.5-Coder-3B` vs. `Granite-4.0-H-Micro`):**
   Using alpha-renamed canonical AST claim graphs (replacing parameter/local identifiers with positional tags `ARG_0`, `LOC_0`, ... while preserving control flow, operators, boundary constants, method/builtin calls, and recursion structure) so comparison is strictly BPE-invariant and identifier-invariant:
   - `ast_jaccard_dist`: `1 - |E_primary ∩ E_peer| / |E_primary ∪ E_peer|` over canonical AST claim-graph structural edges/features (`1.0` when either model fails to parse).
   - `ast_boundary_div`: Jaccard distance restricted to comparison operators (`<, <=, >, >=, ==, !=`), arithmetic/bitwise operators (`/, //, %, &, |, ^, <<, >>`), boundary constants (`-1, 0, 1, 2`), and empty/zero guard clauses.
   - `vpin_ast`: Canonical cross-family AST-quotient VPIN collision:
     `VPIN_ast = 0.5 * 1[archetype_primary != archetype_peer] + 0.5 * JSD_2(q_primary || q_peer) in [0, 1]`
     where `q_m` is the normalized distribution over canonical AST claim-graph operation atoms and `archetype_m` is the coarse algorithmic control signature `(uses_recursion, loop_depth_bucket, uses_bitwise, uses_dp_or_cache, guard_bucket)`.
   - `guard_asymmetry`: `1` if the Peer contains an explicit boundary/empty/sign guard (`If` testing `not x`, `len == 0`, `<= 0`, `< 0`) that Primary omits (or vice versa), else `0`.
   - `peer_ast_fail`: `1` if Cross-Family Peer fails `ast.parse()` or signature check, else `0`.
   - `peer_mean_phi4` and `cross_phi4_min = min(primary_mean_phi4, peer_mean_phi4)`: peer token sharpness and weakest-link cross-family sharpness.

---

## 3. Pre-Registered Falsifiable Hypotheses (`H46.1`-`H46.3`)

1. **`H46.1` (Zero-Execution Bug Radar Signal):**
   Combining static Python `ast` claim-graph / structural invariants (Group A), Primary generation token geometry (`A_0.12`, `Phi_4`, `min5_Phi_4`; Group B), and cross-family structural divergence + `VPIN_ast` collision (Group C) predicts Primary unit-test failure strictly BEFORE compiling or executing the generated function with out-of-fold 5-fold stratified CV **`AUROC > 0.70`** and statistically above chance (exact Mann-Whitney U `p < 0.05`, BCa 95% CI reported).

2. **`H46.2` (Cross-Family Peer Value on Syntactically Clean Semantic Bugs):**
   Restricted to the non-trivial subset of candidates that **pass `ast.parse()` cleanly** (`ast_parse_fail == 0`, where naive static syntax checks catch zero bugs), cross-family structural divergence (`ast_jaccard_dist`, `ast_boundary_div`, `vpin_ast`, `guard_asymmetry`) detects silent semantic and edge-case bugs more effectively than single-model `Phi_4` alone (tested via AUROC comparison, Precision@Top-K bug triage, and exact Fisher / McNemar tests on high-risk triage alerts).

3. **`H46.3` (Honest Failure Boundary Counterexample `F46a`):**
   Even with full zero-execution telemetry, we pre-register and explicitly log concrete counterexamples **`F46a`** where BOTH models agree cleanly (syntactically valid AST, low `VPIN_ast` / low `ast_jaccard_dist`, high Primary `Phi_4 >= phi_commit`) yet BOTH fail a subtle boundary unit test (shared pretraining / off-by-one / IEEE-754 precision blind spot), proving why zero-execution bug radar is an advisory triage layer (`measurement != evidence != belief update != action`) rather than a complete replacement for formal verification or test execution.

---

## 4. Pre-Registered Statistical & Honest Counterexample Protocol

- **Out-of-Fold Evaluation (Zero Leakage):** Stratified 5-fold cross-validation (`SEED = 20261246`) using standardized L2-regularized logistic regression (`C = 0.5`) and a zero-fit frozen heuristic score (`radar_zero_fit`) comparing four models:
  1. `M1_static_ast`: Group A static `ast` invariants only
  2. `M2_single_model_geom`: Group B single-model `A_0.12` / `Phi_4` / `min5_Phi_4` only
  3. `M3_cross_family_vpin`: Group C cross-family AST divergence + `VPIN_ast` + peer sharpness only
  4. `M4_full_bug_radar`: Combined Groups A + B + C (Primary pre-registered Zero-Execution Bug Radar)
- **Statistical Inference:** Exact two-sided Mann-Whitney U `p`-values for every model score and individual feature; exact Fisher's exact test on high-risk vs. low-risk triage splits; exact two-sided McNemar test comparing alert models on `ast_parse_ok` bugs; Holm-Bonferroni FWER correction (`alpha = 0.05`); Wilson 95% CIs on proportions; BCa / stratified bootstrap (`B = 4000`, `SEED = 20261246`) 95% CIs on AUROC.
- **Honest Counterexample Slots (`F46a`-`F46c`):**
  - `F46a`: Shared-blind-spot silent bug (clean AST, low `VPIN_ast`, high `Phi_4`, yet fails unit test).
  - `F46b`: Benign algorithmic diversity false alarm (high `VPIN_ast` / structural divergence between two distinct valid algorithms, e.g., iterative vs. recursive or two different valid implementations, where Primary PASSES all tests).
  - `F46c`: Overconfident single-model syntax/truncation or semantic failure (Primary high `mean_phi4 >= 0.880076` yet fails unit tests).
