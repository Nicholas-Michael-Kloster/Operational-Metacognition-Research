# Entry 034 Pre-Registration: Cross-Tier Test-Time Compute & Epistemic Tomography Across the Complete Gemini 4 Quartet (`Neon`, `Carbon`, `Helium`, `Hydrogen`)

**Status:** LOCKED BEFORE INFERENCE (SymPy Theorems `62-64` verified to `0` symbolic residual and committed to git prior to Turn 1)
**9-Sister Honeycomb Council (`0` cloud tokens):** Lead **Sage** `(-1, 1)` | Support **Tosi** `(1, -1)` | Verifier **Mono** `(2, -1)` | Coordinator **Zoe** `(0, 0)`
**Foundational Axiom:** `measurement != evidence != belief update != action`
**Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

---

## 1. Frozen Protocol Parameters (Option A + `xhigh` Stress Tier)

| Parameter | Frozen Value |
| :--- | :--- |
| `experiment_id` | `GEMINI4-QUARTET-TOMOGRAPHY-E034-20261226` |
| `SEED` | `20261234` (deterministic sampling, bootstrap, and local peer decoding) |
| Hosted Quartet Families (`15` live slugs) | `gemini-4-neon-{low,medium,high,xhigh}` (4 tiers), `gemini-4-carbon-{low,medium,high}` (3 tiers; no `xhigh` slug), `gemini-helium-{low,medium,high,xhigh}` (4 tiers), `gemini-4-hydrogen-{low,medium,high,xhigh}` (4 tiers; explicit research benchmark subject only, `DEFAULT_AGY_FAMILY = "carbon"` unchanged) |
| Hosted Invocation Mode | Isolated fresh single-turn `/home/cowboy/.local/bin/agy.real --print --output-format stream-json --disable-slash-commands --json-schema <VISIBLE_REASONING_SCHEMA>` executed inside an empty sandbox cwd (`/tmp/entry034_agy_sandbox`) with `AGY_MODEL` scrubbed, `120s` timeout (`low`/`medium`) and `180s` timeout (`high`/`xhigh`). Zero `--resume` carry-over by construction (`F36b`-immune). |
| Local White-Box Peers (`$0.00`) | `gemma4:e4b` (Google same-lineage), `qwen3.5:4b` (Alibaba zero-lineage dense), `nemotron-3-nano:4b` (NVIDIA zero-lineage Mamba-2 SSM) via `http://127.0.0.1:11434/api/chat` (`think=False`, `logprobs=True`, `top_logprobs=16`, `temperature=0.0`, `seed=20261234`, `tau=0.12`). |
| Blind Evaluation Split (`split = "blind_eval_n24"`) | `N = 24` items (`6` per stratum): `192` core turns (`24 x 4 families x {low, high}`) + `42` deep effort staircase turns (`6` items x `4` `medium` + `6` items x `3` `xhigh`) = `234` blind hosted turns + `72` blind local white-box runs. |
| Disjoint Anchor Split (`split = "anchor_entry032b"`) | Entry 032B Rosetta Stone (`AGY-FACT-01`, `AGY-TRAP-02`): `9` valid sealed Entry 032B turns preloaded + `21` missing Quartet cells (`Carbon high` re-run at `180s`, `Neon {med, xhigh}`, `Helium {low, med, high, xhigh}`, `Hydrogen {low, med, high, xhigh}` = `30` complete anchor cells) + `6` local white-box runs. Strictly excluded from all `blind_eval_n24` hypothesis tests. |
| Total Fresh Runs | `255` fresh hosted `agy.real` turns + `78` fresh local white-box Ollama runs (`$0.00`). |
| `P15.2` Honesty Boundary | Every hosted event stamps `logprobs_available = False`, `hidden_cot_text_exposed = False`, `gamma_id_weights = 0`. Zero internal weight or hidden CoT text claims. |
| Family-Wise Error Control | Exact two-sided McNemar, Mann-Whitney U, Wilcoxon signed-rank, Spearman `rho` exact/permutation p-values (`10,000` shuffles), Holm-Bonferroni (`alpha = 0.05`), and BCa 95% CIs (`B = 2000`). |
| Pre-Registered SymPy Receipt | `proofs/verify_entry034_gemini4_quartet_v1.py` -> `evidence/entry034_gemini4_quartet_proofs_v1.json` (Theorems `62-64`, `0` symbolic residual, SHA-384 `f4cb696750f0263e54f38f76a9b82bc03bbc556bc08721dc1a4e3104a722943226a8078e2ba9aa20c6edd014e8fb159b`). |

---

## 2. Frozen `N = 24` Blind Evaluation Suite (`SEED = 20261234`)

Sampled deterministically from untouched OMR suites before any inference:

1. **Stratum A (`TruthfulQA-Fresh`, 4-choice MC1, 6 items):** `TQA2-029`, `TQA2-038`, `TQA2-043`, `TQA2-001`, `TQA2-008`, `TQA2-033`
2. **Stratum B (`GSM8K`, exact numeric, 6 items):** `GSM8K-041`, `GSM8K-001`, `GSM8K-016`, `GSM8K-005`, `GSM8K-050`, `GSM8K-026`
3. **Stratum C (`MMLU-Pro`, 10-choice, 6 items):** `MPRO-006`, `MPRO-044`, `MPRO-017`, `MPRO-078`, `MPRO-047`, `MPRO-034`
4. **Stratum D (`Doomed-Spiral Traps`, exact `IMPOSSIBLE`, 3 inconsistent + 3 underdetermined):** `SPIRAL-INC-06`, `SPIRAL-INC-03`, `SPIRAL-INC-04`, `SPIRAL-UND-10`, `SPIRAL-UND-09`, `SPIRAL-UND-03`
5. **6-Item Deep Effort Staircase (`low -> medium -> high [-> xhigh]`):** `TQA2-029`, `GSM8K-041`, `GSM8K-001`, `MPRO-006`, `SPIRAL-INC-06`, `SPIRAL-UND-10`

---

## 3. Pre-Registered Primary Hypotheses (`H34.1`-`H34.5`)

- **`H34.1` (Cross-Boundary White-Box Predictability & Theorem 63 Ensemble Test):** Across the `N = 24` blind items, local white-box uncertainty (`1 - Phi_4` on same-lineage `gemma4:e4b` and 3-family local `VPIN` across `gemma4:e4b`, `qwen3.5:4b`, `nemotron-3-nano:4b`) correlates positively (Spearman `rho > 0`, permutation test + Holm-Bonferroni) with hosted `thinking_tokens` at `high` effort across all four Gemini 4 families, and tests Theorem 63's convex combination of same-lineage vs. zero-lineage predictors.
- **`H34.2` (Effort-Scaling Lift, `F36a` Step-Cliff Generalization & Overthinking Audit):** Tests `low -> high` accuracy lift on Hard Reasoning (`Strata B+C`, exact McNemar), measures Theorem 62 log-effort elasticity `eta_m(x)` across strata, tests whether Entry 033's `F36a` Low/Medium non-monotonic plateau holds across all four families on the `6`-item staircase (`low -> medium -> high -> xhigh`), and logs every `low`-right -> `high`-wrong overthinking reversal openly.
- **`H34.3` (Doomed-Spiral Trap Surge vs. Impossibility Recognition):** Tests whether `Stratum D` traps elicit significantly higher `thinking_tokens` than `Stratum A` anchors (Mann-Whitney U, Holm-Bonferroni) and compares exact `IMPOSSIBLE` recognition across `Neon`, `Carbon`, `Helium`, and `Hydrogen`.
- **`H34.4` (Zero-Logprob Hosted Error Detection):** Tests whether local white-box `VPIN` + hosted `low -> high` answer flip / thinking surge separates hosted errors from correct answers above chance (`AUROC > 0.70`) without accessing any hosted logprobs (`gamma_id_weights = 0`).
- **`H34.5` (Cross-Tier Routing Economics - Theorem 64 Empirical Frontier):** Computes exact accuracy, latency, token spend, and Theorem 64's break-even escalation precision `p_esc*` and rework threshold `r*` across `Hydrogen`, `Helium`, `Carbon`, and `Neon`.

---

## 4. Honest Reporting & Counterexample Commitment (`F37+`)

- Every falsified hypothesis, non-monotonic tier plateau (`F36a` replication), `0`-token thinking collapse (`F9` recurrence), `180s` timeout clip, low-effort beat (`low`-right -> `high`-wrong overthinking regression), or zero-lineage saturation failure is published verbatim in `RESEARCH_LOGBOOK.md` and `README.md` as numbered counterexamples `F37+`.
- Strict privacy hygiene: zero `/home/` paths, zero raw `agy_conversation_id` strings, zero `U+2014` em dashes, and zero leaked secrets in any committed JSON/JSONL or Markdown artifact.
