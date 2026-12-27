# Entry 035 Pre-Registration: Hard-Boundary Gemini 4 Quartet Evaluation & Canonical BPE-Invariant `VPIN`

**Status:** LOCKED BEFORE INFERENCE (SymPy Theorems `65-67` verified to `0` symbolic residual, `src/zoe_mode/canonical_vpin.py` written, frozen `N = 32` Hard-Boundary Suite generated, and committed to git prior to Turn 1)
**9-Sister Honeycomb Council (`0` cloud tokens):** Lead **Sage** `(-1, 1)` | Support **Tosi** `(1, -1)` | Verifier **Mono** `(2, -1)` | Coordinator **Zoe** `(0, 0)`
**Foundational Axiom:** `measurement != evidence != belief update != action`
**Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

---

## 1. Scientific Motivation (Resolving Entry 034 Counterexamples `F37a`-`F37d`)

Entry 034 (`342` sealed runs, `3177943`) revealed four concrete boundary phenomena across the Gemini 4 Quartet:
1. **Hosted Ceiling Saturation (`24/24` across all `4` families):** Zero hosted blind errors left error-detection AUROC (`H34.4`) and pairwise hosted McNemar comparisons (`H34.5`) mathematically undefined (`n_err * n_ok = 0`, Theorem 67).
2. **`F37c` Raw First-Token `VPIN` BPE Artifact (+ Dual Prefix-Collision Blindness):** `4/24` blind spiral traps had `100%` canonical agreement (`IMPOSSIBLE`) yet raw first-token `VPIN >= 0.665` because `gemma4:e4b`/`qwen3.5:4b` emitted `"IM"` while `nemotron-3-nano:4b` emitted `"IMP"`. Conversely, multi-digit disagreements sharing a leading digit (e.g., `GSM8K-016`: `100%` canonical disagreement yet `VPIN_raw = 0.0615`) collided silently at token 1 (Theorem 66).
3. **`F37a` (`Carbon low = 0` thinking floor) & `F37b` (`Helium` non-monotonic dip):** Tests whether genuinely hard multi-step non-tool reasoning lifts `Carbon low` off `0` thinking tokens and tests staircase monotonicity on hard boundary items.
4. **`F37d` (`180s` high/xhigh anchor timeout clips):** Raises high/xhigh timeout budgets from `180s` to `240s` (`150s` for low/medium) while tracking `tool_calls_count` to verify pure reasoning without external code execution.

---

## 2. Frozen Protocol Parameters

| Parameter | Frozen Value |
| :--- | :--- |
| `experiment_id` | `GEMINI4-HARD-BOUNDARY-VPIN-E035-20261227` |
| `SEED` | `20261235` (strictly disjoint from Entry 034 `20261234`) |
| `tau` | `0.12` (fixed Accessible Volume threshold) |
| Hosted Quartet Families (`15` live slugs) | `gemini-4-neon-{low,medium,high,xhigh}` (`4` tiers), `gemini-4-carbon-{low,medium,high}` (`3` tiers), `gemini-helium-{low,medium,high,xhigh}` (`4` tiers), `gemini-4-hydrogen-{low,medium,high,xhigh}` (`4` tiers; explicit research benchmark subject only) |
| Hosted Invocation Mode | Isolated fresh single-turn `/home/cowboy/.local/bin/agy.real --print --mode plan --output-format stream-json --disable-slash-commands --json-schema <VISIBLE_REASONING_SCHEMA>` in empty sandbox cwd (`/tmp/entry035_agy_sandbox`), `AGY_MODEL` scrubbed, `150s` timeout (`low`/`medium`), `240s` timeout (`high`/`xhigh`), explicit no-tool prompt instruction, `tool_calls_count` audited per turn. Zero `--resume` carryover (`F36b`-immune). |
| Local White-Box Peers (`$0.00`) | `gemma4:e4b` (Google same-lineage), `qwen3.5:4b` (Alibaba zero-lineage dense), `nemotron-3-nano:4b` (NVIDIA zero-lineage Mamba-2 SSM) via `http://127.0.0.1:11434/api/chat` (`think=False`, `logprobs=True`, `top_logprobs=16`, `temperature=0.0`, `seed=20261235`, `tau=0.12`), recording BOTH token-1 `simplex` AND multi-token chain-rule `continuation_prob` (`r_m`) for `VPIN_canon`. |
| Prospective Blind Suite (`N = 32`) | `4` balanced strata x `8` items = `32` items (`0` overlap with Entry 034): `A_hard_modular_combinatorics` (`8`), `B_adversarial_state_trace` (`8`), `C_subtle_impossibility_and_boundary` (`4` `IMPOSSIBLE` + `4` deceptively solvable under identical prompt template), `D_formal_logic_and_hard_stem` (`4` formal logic/game/Bayes + `4` untouched external STEM `MMLU-Pro` 10-choice items). |
| Deep Effort Staircase (`4` items) | `HB-MOD-01`, `HB-TRACE-08`, `HB-BOUND-04`, `HB-LOG-01` (1 per stratum; adds `medium` on all `4` families + `xhigh` on `Neon`, `Helium`, `Hydrogen` = `28` extra turns). |
| Total Fresh Runs | `96` fresh local white-box multi-token runs (`$0.00`) + `284` fresh isolated hosted turns (`256` core + `28` staircase) = `380` fresh runs, plus `$0.00` retrospective replay on Entry 034's `24` blind items (`72` local records). |
| `P15.2` Honesty Boundary | Every hosted event stamps `logprobs_available = False`, `hidden_cot_text_exposed = False`, `gamma_id_weights = 0`. Zero internal weight or hidden CoT text claims. |
| Family-Wise Error Control | Exact two-sided McNemar, Mann-Whitney U, Wilcoxon signed-rank, Spearman `rho` permutation (`10,000` shuffles), Holm-Bonferroni (`alpha = 0.05`), and BCa 95% CIs (`B = 2000`). |
| Pre-Registered SymPy Receipt | `proofs/verify_entry035_bpe_invariant_vpin.py` -> `evidence/entry035_bpe_invariant_vpin_proofs_v1.json` (Theorems `65-67`, `0` symbolic residual, SHA-384 `3a43c5d6a9c1bbbd9613091d4e64dc9dd0004d43ca4b32582c90072baf2bb4c159bdcfe59150eea957a6f8a3e930dcec`). |

---

## 3. Pre-Registered Primary Hypotheses (`H35.1`-`H35.5`)

- **`H35.1` (Canonical BPE-Invariant `VPIN_canon` Eliminates `F37c` & Recovers Prefix Collisions - Theorems 65-66):**
  - (a) Retrospective replay on Entry 034 (`N = 24`): `VPIN_canon` eliminates `4/4` (`100%`) `F37c` unanimous-`IMPOSSIBLE` false alarms (`>= 0.664 -> < 0.15`) AND recovers multi-digit Theorem 66 prefix collisions (`GSM8K`).
  - (b) Prospective Entry 035 (`N = 32`, `96` multi-token white-box runs): `VPIN_canon` achieves `0` BPE-split false alarms (`VPIN >= 0.50` on unanimously agreeing peers), recovers real multi-token prefix collisions, and exhibits higher correlation with canonical peer disagreement than `VPIN_raw`.
- **`H35.2` (Hard-Boundary Ceiling De-Saturation, Effort-Scaling Lift & `F37a`/`F37b`/`F37d` Audit - Theorem 67):**
  - Hosted Gemini 4 tiers exit the `100%` ceiling (`error_rate > 0` on `>= 2/4` families at `low` effort, making error AUROC well-defined), `low -> high` effort improves accuracy (exact two-sided McNemar, Holm-Bonferroni across `4` families), and `F37a` (`Carbon low = 0` thk), `F37b` (4-item staircase monotonicity), `F37d` (`240s` timeout clips), and `low`-right -> `high`-wrong overthinking reversals are audited transparently.
- **`H35.3` (Zero-Logprob Hosted Error Detection & Theorem 67 Risk-Coverage Pareto Dominance):**
  - Strictly enforcing `gamma_id_weights = 0`, evaluates whether `$0.00` local white-box geometry (`gemma4:e4b` `1 - Phi_4`, `VPIN_canon`, `VPIN_raw`) and hosted `low -> high` flip / thinking surge predict hosted Gemini 4 errors above chance (`AUROC > 0.65`, Mann-Whitney U + Holm-Bonferroni) and compares selective risk-coverage (`AURC` / `E-AURC`) of `VPIN_canon` vs. `VPIN_raw`.
- **`H35.4` (Cross-Boundary Thinking-Budget Predictability at `N = 32` - Theorem 63 Power Test):**
  - Tests whether same-lineage `gemma4:e4b` (`1 - Phi_4`), `VPIN_canon`, and Theorem 63's convex blend significantly predict hosted `high`-effort `thinking_tokens` across all `4` Gemini 4 families under 4-family Holm-Bonferroni `alpha = 0.05`.
- **`H35.5` (Cross-Family Hard-Boundary Accuracy Separation & Theorem 64 Escalation Frontier):**
  - Tests pairwise accuracy separation across the `6` Gemini 4 family pairs at `low` and `high` effort (exact McNemar + Holm-Bonferroni) and computes empirical Theorem 64 break-even escalation precision `p_esc*` and rework threshold `r*` on genuine non-zero error rates.

---

## 4. Honest Reporting & Counterexample Commitment (`F38+`)

- Every falsified hypothesis, unexpected error inversion, remaining `0`-thinking floor (`F37a` persistence), non-monotonic staircase dip (`F37b`), `240s` timeout clip (`F37d`), tool-call attempt, or overthinking reversal is reported verbatim as numbered counterexamples `F38+`.
- Strict privacy hygiene: zero `/home/` paths, zero raw `agy_conversation_id` strings, zero `U+2014` em dashes, and zero leaked secrets in any committed JSON/JSONL or Markdown artifact.
