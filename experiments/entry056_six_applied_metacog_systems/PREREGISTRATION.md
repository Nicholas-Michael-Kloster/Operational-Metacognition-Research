# Entry 056 Pre-Registration: Six Applied `A_tau + Phi_4 + VPIN_canon` Metacognition Systems (GEM Idea Vault #18)

**Status:** LOCKED BEFORE EXECUTION (Pre-registered prior to implementation benchmarks and empirical runs)
**Origin:** GEM Idea Vault #18 -> OMR Entry 056 (building directly on Entry 034, Entry 035 `VPIN_canon` + `HB-MPRO-04` / `HB-MOD-08`, Entry 037 PTQ calibration ladders, and the sealed `gem_graph_math` / freestanding C99 `dri_uniform_graph_math.c` / Uniform Native Graphs stack)
**9-Sister Honeycomb Council (`0` cloud tokens):** Coordinator **Zoe** `(0, 0)` | Lead **Tosi** `(1, -1)` | Support **Sage** `(-1, 1)` & **Gemma** `(0, -1)` | Verifier **Mono** `(2, -1)`
**Foundational Axiom:** `measurement != evidence != belief update != action`
**Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

---

## 1. Problem Statement & Scope

Operational Metacognition supplies a compact set of distribution-level functionals: strict superlevel-set volume $A_\tau(p) = |\{x : p(x) > \tau\}|$, quartic sharpness $\Phi_4(p) = (\sum_x p(x)^4)^{1/4}$, mesoscopic bandpass integral $K_{\mathrm{band}}(p)$, BPE-invariant canonical cross-peer toxicity $\mathrm{VPIN}_{\mathrm{canon}}$, Theorem 15 Kloster-Jensen disagreement $D_K$, anytime-valid Hoeffding-Ville and Empirical Bernstein sequential monitors, paired DeLong AUROC tests, split conformal quantiles $\hat{q}$, and append-only SHA-384 receipt chains.

Entry 056 translates these primitives into six reusable, zero-external-dependency production systems in `caustic.gem_applied_systems` (backed by freestanding zero-FPU C99 Q0.15/Q16.16 parity via `libdri_uniform_graph_math.so` and Uniform Native Graphs 2x Retina Obsidian Optical Studio plates) and evaluates every system empirically against real recorded OMR telemetry corpora plus live loopback Ollama probes:

1. **`PreActionAbsBrake`** (System 1): Halbwachs 3-state synchronous `pre`-delay pre-action interlock (`C0_COMMIT`, `C1_PULSE_GATHER`, `C2_LOCK_ABSTAIN`) gating autonomous tool invocations on `A_tau`, `Phi_4`, `VPIN_canon`, and action risk level.
2. **`SharpnessWeightedJury`** (System 2): Local multi-model `Phi_4`-weighted voting ensemble with Theorem 15 Kloster-Jensen disagreement `D_K` and all-blurry abstention gate.
3. **`ThinkingBudgetThermostat`** (System 3): Sub-200ms closed-loop thinking-budget router and mid-thought early-commit / expansion / stagnation-preemption controller.
4. **`NightlyDriftRadar`** (System 4): Anytime-valid model-drift and silent quantization/API degradation monitor combining Hoeffding-Ville `e`-processes, Empirical Bernstein confidence sequences, and paired DeLong AUROC tests with SHA-384 before/after proofs.
5. **`ActiveCurriculumFilter`** (System 5): Zero-waste training data triage using Mesoscopic Bandpass `K_band(p)` (`[tau_min, tau_max]`) and split conformal residual quantile `q_hat` to prune cliches/noise, retain boundary SFT items, and isolate overconfident errors for DPO.
6. **`AiFlightDataRecorder`** (System 6): Aviation-style append-only SHA-384 hash-chained black-box recorder binding `PREREGISTRATION.md` lock digest, constitutional invariants, and per-decision telemetry with deterministic single-bit tamper verification.

---

## 2. Frozen Protocol Parameters & Ground-Truth Corpora

| Parameter | Frozen Value |
| :--- | :--- |
| `experiment_id` | `APPLIED-METACOG-SIX-SYSTEMS-E056-20270101` |
| `SEED` | `20270156` (deterministic RNG for Monte-Carlo Type-I audit and tamper fault injection) |
| `tau` | `0.12` (canonical Kloster superlevel threshold) |
| `bandpass` | `[tau_min = 0.05, tau_max = 0.35]` |
| `PreActionAbsBrake` thresholds | `phi4_commit = 0.72` (`0.82` destructive), `vpin_pulse = 0.35` (`0.25` destructive), `vpin_lock = 0.65` (`0.55` destructive), `consecutive_pulse_lock = 2` |
| `SharpnessWeightedJury` thresholds | `sharpness_power = 2.0` (`Phi_4^2`), `phi4_sharp_floor = 0.72`, `dk_abstain_threshold = 0.20`, `min_weight_share = 0.55`, `vpin_abstain_threshold = 0.65` |
| `ThinkingBudgetThermostat` thresholds | `phi4_local_commit = 0.92`, `phi4_low_commit = 0.72`, `phi4_step_commit = 0.85`, `vpin_local_max = 0.15`, `vpin_low_max = 0.30`, `vpin_med_max = 0.50`, `stagnation_patience = 2`, step latency SLA `< 200 ms` |
| `NightlyDriftRadar` thresholds | `alpha = 0.05` (Ville threshold `1/alpha = 20.0`, Empirical Bernstein 95% CS, paired DeLong two-sided `alpha = 0.05`), `n_mc_trials = 500`, `mc_horizon = 64` |
| `ActiveCurriculumFilter` thresholds | `tau = 0.12`, `bandpass = [0.05, 0.35]`, `phi4_cliche_ceiling = 0.96`, `conformal_alpha = 0.10` (`90%` target coverage) |
| Real Sealed Corpora (read-only) | (1) `evidence/entry035_hard_boundary_telemetry_v1.jsonl` (`380` runs: `96` local white-box + `284` hosted Gemini 4); (2) `evidence/entry034_gemini4_quartet_telemetry_v1.jsonl` (`342` runs); (3) `evidence/open_weight_6family_telemetry_v1.jsonl` (`1,200` runs across `6` local models x `200` items); (4) `evidence/entry037_ptq_calibration_telemetry_v1.jsonl` (`1,080` runs across `3` quantization ladders `BF16/F16 -> Q2_K`) |
| Live Local Probe (optional / `$0.00`) | Local loopback Ollama `http://127.0.0.1:11434/api/chat` (`gemma4:e4b`, `think=False`, `logprobs=True`, `top_logprobs=16`, `temperature=0.0`) for live thermostat latency + token-geometry trace verification |
| C99 Hardware Parity Kernel | `native/c99/libdri_uniform_graph_math.so` (`Q0.15` / `Q16.16`, zero libc, zero FPU, constitutional mask `0x09`) |
| Uniform Native Graphs Plates | `3` 2x Retina PNG plates (`2240x1260`) sealed under `nuclide-native-graphs-uniform/v1.0` and visually inspected at high resolution |

---

## 3. Pre-Registered Quantitative Acceptance Criteria & Falsification Conditions (`H56.1`-`H56.6`)

### `H56.1` (System 1: `PreActionAbsBrake` Selective Precision, Synchronous Containment & C99 Parity)
- **Acceptance Criteria:**
  1. On the calibrated 6-family real corpus (`N = 1,200` runs), `C0_COMMIT` selective accuracy strictly exceeds unfiltered baseline accuracy (positive risk reduction on accepted auto-executions) with non-zero coverage (`> 20%`).
  2. Stateful synchronous `pre`-delay transition invariant holds: two consecutive `C1_PULSE_GATHER` pulses escalate deterministically to `C2_LOCK_ABSTAIN`, and `C2_LOCK_ABSTAIN` persists until explicit `reset()`.
  3. Freestanding C99 Q0.15 parity achieves `0` integer `A_tau` discrepancies and `max(|Phi_4_c99 - Phi_4_py|, |K_band_c99 - K_band_py|) <= 2.5e-3` across all evaluated simplices.
- **Falsification Condition:** Selective accuracy under `C0_COMMIT` is `<=` unfiltered accuracy, or C99 Q0.15 parity deviates above `2.5e-3`, or `C2_LOCK_ABSTAIN` unlocks without explicit `reset()`.

### `H56.2` (System 2: `SharpnessWeightedJury` Sharp-Minority Override & Clean Abstention)
- **Acceptance Criteria:**
  1. Reproduces Entry 035 `HB-MPRO-04` verbatim: `SharpnessWeightedJury` overrides the blurry 2-to-1 majority (`D`, `qwen3.5:4b` `Phi_4=0.465` + `nemotron-3-nano:4b` `Phi_4=0.366`) to commit the sharp minority (`G`, `gemma4:e4b` `Phi_4=0.983`, `A_tau=1`, correct).
  2. Reproduces Entry 035 `HB-MOD-08` verbatim: abstains cleanly (`decision == "ABSTAIN"`) when all three jurors are blurry (`A_tau >= 2`).
  3. On the calibrated `N = 200` 6-family cohort (3-model 4B jury: `gemma4:e4b + qwen3.5:4b + nemotron-3-nano:4b`), committed accuracy under `SharpnessWeightedJury` strictly exceeds unweighted naive majority accuracy, and every Theorem 15 `D_K` calculation satisfies `|D_K_jensen - D_K_l2| < 1e-12`.
  4. On synthetic/empirical sharp-clash deadlocks (two sharp jurors on distinct answers), the high-`D_K` gate triggers `ABSTAIN`.
- **Falsification Condition:** Fails to flip `HB-MPRO-04`, fails to abstain on `HB-MOD-08`, committed accuracy fails to beat naive majority on the `N = 200` 3-model cohort, or Theorem 15 residual `>= 1e-12`.

### `H56.3` (System 3: `ThinkingBudgetThermostat` Sub-200ms Control & Cloud Thinking-Token Savings)
- **Acceptance Criteria:**
  1. Decision step latency is strictly `< 200 ms` across all measured Python and C99 invocations (target `< 5 ms` p99 in Python and `< 0.1 ms` p99 in C99).
  2. On Entry 035 (`N = 32`) + Entry 034 (`N = 26`) paired local-scout -> hosted-Gemini-4 routing, thermostat routing reduces total thinking tokens strictly below always-`high` (`savings > 0%`) while preserving higher or equal accuracy relative to always-`low` on degraded families (`gemini-4-carbon`).
  3. Closed-loop mid-thought controller triggers `EARLY_COMMIT` on sharp convergence (`A_tau == 1, Phi_4 >= 0.85`), `EXPAND_BUDGET` on `A_tau >= 2`, and `PREEMPT_CAP` on stagnation or budget ceiling.
- **Falsification Condition:** p99 decision latency `>= 200 ms`, or thermostat uses more tokens than always-`high`, or fails to preempt stagnant multi-modal loops.

### `H56.4` (System 4: `NightlyDriftRadar` Anytime-Valid Type-I Control & Real Drift Detection)
- **Acceptance Criteria:**
  1. Under `500` Monte-Carlo null `H_0` trajectories (`T = 64`, `alpha = 0.05`), empirical false-alarm rate of the Hoeffding-Ville `e`-process is `<= alpha + 0.02` (exact theoretical guarantee `<= 0.05`, finite-MC tolerance for `N = 500` SE `0.0097`).
  2. Detects real silent degradation in Entry 035 (`gemini-4-carbon-high -> gemini-4-carbon-low` thinking/accuracy collapse) with `status == "DRIFT_ALERT"` and distinct SHA-384 before/after receipts.
  3. Detects real silent quantization degradation in Entry 037 (`BF16/F16 -> Q2_K / UD-Q2_K_XL` across all 3 ladders or reports honestly per ladder with exact `e`-values, Empirical Bernstein CS bounds, and paired DeLong `p`-values).
- **Falsification Condition:** Empirical null false-alarm rate exceeds `0.07` (violating anytime-valid Type-I bound beyond 2 MC standard errors), or fails to alert on `carbon-high -> carbon-low`, or fails to produce verified before/after SHA-384 proofs.

### `H56.5` (System 5: `ActiveCurriculumFilter` Bandpass Separation, Compute Savings & Conformal Coverage)
- **Acceptance Criteria:**
  1. On real 6-family telemetry (`N = 1,200`) and Entry 035 (`N = 96`), classifies 100% of items into the 4 disjoint buckets (`REJECT_CLICHE_SKIP`, `REJECT_NOISE`, `KEEP_SFT_BOUNDARY`, `DPO_NEGATIVE_PREFERENCE`) with `REJECT_CLICHE_SKIP` pruning redundant mastered items (`gpu_compute_saved_pct > 0%`).
  2. `KEEP_SFT_BOUNDARY` exhibits strictly higher mean `K_band(p)` than `REJECT_CLICHE_SKIP`.
  3. `DPO_NEGATIVE_PREFERENCE` captures 100% of graded `A_tau == 1` overconfident errors (`correct == False`).
  4. Split conformal residual calibration (`alpha = 0.10`) yields empirical held-out coverage whose Wilson 95% CI covers the theoretical target `1 - alpha = 0.90`.
- **Falsification Condition:** Mean `K_band` of kept boundary items `<=` mean `K_band` of rejected cliches, any `A_tau == 1` graded error misses the DPO bucket, or conformal coverage violates theoretical bounds outside Wilson 95% CI.

### `H56.6` (System 6: `AiFlightDataRecorder` Cryptographic Integrity & 100% Single-Bit Tamper Recall)
- **Acceptance Criteria:**
  1. Intact multi-system flight ledger (`>= 100` records spanning Systems 1-5) passes `verify_chain()` with `ok == True`, zero broken links, and exact binding to `PREREGISTRATION.md` SHA-384 digest.
  2. Across `50` deterministic single-bit / single-character tamper injections (payload metric flip, decision edit, constitutional flag flip, `prev_sha384` edit, `entry_sha384` edit, record deletion, record swap), `verify_chain()` catches `50/50` (`100.0%` recall, `0` missed tampers).
  3. All 3 Uniform Native Graphs 2x Retina plates pass `validate_uniform_graph_dataset()` with `ok == True`, render valid `2240x1260` PNGs via `render_uniform_graph_png_bytes`, contain zero `U+2014` em dashes, and pass high-resolution visual QA.
- **Falsification Condition:** Any intact chain fails verification, any of the `50` tamper trials escapes detection (`recall < 100%`), or any rendered plate fails contract validation or visual QA.

---

## 4. Honest Reporting & Counterexample Commitment (`F56+`)

Every counterexample, regime boundary, or partial-support case (for example, `PreActionAbsBrake` blindness to high-sharpness overconfident errors where `A_tau == 1, Phi_4 > 0.95` and `VPIN_canon` is unavailable; Entry 035 ultra-hard 4B floor where all 3 local models err on multi-step modular arithmetic; Entry 037 intermediate quant levels `Q4_K_M` where drift does not yet cross Ville's `1/alpha = 20` boundary) will be logged verbatim as numbered counterexamples `F56a+` in `REPORT.md` and `RESULTS.json`.
