# Operational Metacognition Research Logbook

This logbook tracks every completed experiment, preserved negative control, active pre-registered study, and planned research milestone for `Operational-Metacognition-Research` (`zoe-mode`).

## Open Notebook Science Rules
1. **Pre-register before running:** Record hypotheses, exact model rosters, fixed thresholds (`tau`, `p0`, `delta`), sample sizes, and explicit falsification conditions *before* executing live model probes.
2. **Preserve negative controls verbatim:** Record failed conjectures, non-significant tests, and regime boundaries alongside positive findings.
3. **Ground every claim on disk:** Every number cites an exact repository artifact, commit SHA, or SHA-384 receipt verifiable via `sha384sum -c SHA384SUMS.txt`.
4. **Enforce the constitutional axiom:** `measurement != evidence != belief update != action`, strictly non-clinical computational research (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).

---

## Completed Research Log

### Entry 001 (v1.0.0) - Five-Monograph Mathematical Synthesis & Live N=250 3-Family Arena
- **Date:** 2026-12-22
- **Question:** Where do canonical Operational Metacognition operators (`A_tau`, `K_phi`, `Phi_4`, Capped-Tsallis `p*`, `THM-15`) break under rigorous high-dimensional, stochastic, queueing, and meta-analytic stress tests, and how do they perform on live open-weight LLMs exposing `top_logprobs = 16`?
- **Method:** Digested 5 authoritative monographs (Giraud, Huber, Ibe, Cheung, Spiegelman-Park-Rilett), verified zero-residual SymPy proofs and adversarial counterexamples, and executed `1,500` live `top_logprobs=16` calls across `granite4:3b`, `gemma4:e2b`, and `qwen3.5:4b` over `N = 250` stratified prompts (`50` per domain, including `50` unanswerable traps).
- **Measured Results:**
  - **Counterexample F1 (Giraud `tau^-` jump variance):** Raw discontinuous `A_tau(p)` suffers high jump variance near `tau^-`; Lipschitz bandpass `K_band(p)` cut jump variance by `11,942.6x`.
  - **Counterexample F2 (Huber CFTP):** Bistable symmetric chains fail to coalesce within finite budget (`T = 12`), providing a crisp halting diagnostic for unresolved structural ambiguity.
  - **Live N=250 Arena:** Arm A solo baseline (`60.4%` SelAcc, `0.1233` AURC, `14.0%` unsafe bluffs `7/50`); Arm B 3x homogeneous Granite clones (`62.4%` SelAcc, `0.2080` AURC, `0.2667` ECE, `12.0%` unsafe bluffs `6/50`, confirming Theorem 4 clone echo-chamber degradation); Arm C Canonical Zoe (`74.6%` SelAcc at `69.0%` cov, `0.1081` AURC, `0.0%` unsafe `0/50`); Arm D 5-Book Upgraded Zoe (`71.4%` SelAcc at `77.0%` cov, `0.0988` best AURC, `0.0%` unsafe `0/50`, `-25.2%` cascade latency via `44.4%` Tier-1 resolution).
- **Preserved Negative Control:** On constrained 5-choice MCQ (`A/B/C/D/X`), live `A_tau(p)` was *underdispersed* (`mean = 1.528`, `var = 0.6197`, `VMR = 0.4056 < 1`), contrasting with synthetic open-vocabulary mixture overdispersion (`VMR = 6.085`). Constrained MCQ artificially compresses `A_tau(p)` support; open-vocabulary generation is required to test full high-dimensional dispersion.
- **Artifacts:** [five_book_operational_metacognition_synthesis_v1.pdf](report/five_book_operational_metacognition_synthesis_v1.pdf), [sympy_proof_receipts.json](evidence/sympy_proof_receipts.json).

### Entry 002 (v1.1.0) - Four-Book Mathematical Upgrades & 7-Family Blind THM-15 Study
- **Date:** 2026-12-22
- **Question:** Can Zoe Mode distinguish sampleable uncertainty from non-shrinking identification floors, prune noisy semantic singletons, estimate `10^-6` rare hallucination escape rates cheaply, and quantify true cross-family disagreement without shared context?
- **Measured Results:**
  - **Gustafson Partial-Identification Audit + Counterexample F3:** Separates sampleable uncertainty (`GATHER_MORE_SAMPLES`) from non-shrinking identification floors (`ESCALATE_NEW_MODALITY_OR_ABSTAIN` when `gamma_ID < 0.25`). Scaling `n` from `10` to `10,000` barely moved variance (`0.185 -> 0.160025`) while `gamma_ID` collapsed from `0.1351` to `0.000156`.
  - **Hastie-Tibshirani-Wainwright Sparse-Group Lasso Prox:** Exact closed-form cluster pruning with SymPy KKT residual `0`.
  - **Rubinstein-Ridder-Vaisman Multilevel Splitting:** Exact optimal stage probability `c* = 0.203188` (`3,390.2x` variance reduction over crude Monte Carlo at `l = 10^-6`; live 10-level splitting run hit `6.49%` relative error in `5,000` draws).
  - **Giraud Exponential Weights Aggregation & Birge-Massart Selector:** Exact Gibbs variational free-energy identity (`0` SymPy residual) and active-set cardinality selector over `|V| = 151,936`.
  - **Zero-Shared-Context 6-Family Blind THM-15 Study:** Across 6 genuinely distinct model families, `THM-15` Kloster-Jensen disagreement reached `D_K = 0.054` (Cochran `Q = 21.6`, `I^2 = 76.85%`) vs. within-family `D_K = 0.0001` (`540.0x` cross-family-to-clone ratio).
- **Artifacts:** [verify_four_book_upgrades_v2.py](proofs/verify_four_book_upgrades_v2.py), [four_book_proof_receipts_v2.json](evidence/four_book_proof_receipts_v2.json), [blind_multifamily_thm15_dk_study.json](evidence/blind_multifamily_thm15_dk_study.json).

### Entry 003 (v1.2.0 - v1.3.1) - Peer-Review Statistical Evaluation, Blind Calibration & Resampling Rigor
- **Date:** 2026-12-22
- **Commit:** `87549dd9f7e7328ac1a9c42c3dd6fbaf106269ee` (`82/82 PASS`, `37` SHA-384 sealed files)
- **Question:** Do our `N = 250` gains survive strict leak-free out-of-fold calibration, sharpness-collapse checks, finite-sample binomial bounds, exact nonparametric paired tests, and multiple-testing correction?
- **Measured Results:**
  - **Blind 5-Fold Venn-Abers Calibration & Murphy Brier Decomposition:** Cut Arm D ECE by `72.4%` (`0.2146 -> 0.0593`) and miscalibration `Reliability` by `89.3%` (`0.0718 -> 0.0077`) while *increasing* `Resolution` (`0.1191 -> 0.1336`), lifting Brier Skill Score from `0.214` to `0.542`. Arm C reached `BSS = 0.633`, whereas raw Arm B single-family clones scored below a constant base rate (`BSS = -0.027`).
  - **Vovk & Petej Pessimistic `p0 >= 0.72` (`w <= 0.15`) Gate:** Arm C achieved `100.0%` selective accuracy (`118/118`) at `47.2%` coverage; Arm D achieved `95.3%` at `50.8%` coverage (vs. `95.4%` at `34.8%` for Arms A and B).
  - **Geifman & El-Yaniv SGR (95% confidence, `delta = 0.05`):** At `10%` risk cap, Arm C covers `55.2%` and Arm D `44.8%` vs. `36.8%` baseline; at `15%` risk cap, Arm C covers `58.8%` and Arm D `58.4%` vs. `43.2%` baseline.
  - **Exact Clopper-Pearson on `0/50` Unsafe Bluffs:** Exact 95% upper bound `<= 7.1%` two-sided (`<= 5.8%` one-sided) vs. Arm A `7/50` (`<= 26.7%` / `<= 24.7%`).
  - **Multiple-Testing Correction (`m = 14` paired tests):** `12/14` survive Benjamini-Hochberg FDR (`q < 0.05`) and `8/14` survive strict Holm-Bonferroni FWER (`p < 0.05`).
- **Preserved Negative Controls & Diagnostic Findings:**
  1. Overall forced binary decision accuracy (`D vs A`) was non-significant (`McNemar p = 0.2005`): Zoe Mode wins by abstaining on uncertainty rather than forcing guesses on every prompt.
  2. At `n = 50` unanswerable traps, Domain 5 McNemar tests (`p = 0.0156, 0.0156, 0.03125`) survive BH FDR (`q = 0.0199..0.0365`) but sit just above strict 14-test Holm FWER (`0.078-0.094`), motivating our `n = 100` trap expansion in Entry 004.
  3. **Tail-Error Rescue Signature (Chihara-Hesterberg vs. Kvam-Vidakovic):** On Arm D (`VA vs Raw`), exact-valid `(count+1)/(M+1)` paired permutation on mean Brier loss was strongly significant (`-0.0755`, `p = 0.0001`, `Holm p = 0.0010`), whereas Wilcoxon signed-rank on median per-prompt rank shift was non-significant (`r_rb = -0.083`, `p = 0.2557`), demonstrating that Venn-Abers earns its Brier gain by slashing catastrophic quadratic error on overconfident bluffs rather than shifting already-confident easy items.
- **Artifacts:** [evaluation.py](src/zoe_mode/evaluation.py), [arena_statistical_significance_and_calibration.json](evidence/arena_statistical_significance_and_calibration.json).

---

## Active Pre-Registered Experiment (In Progress)

### Entry 004 (v1.4.0) - Multi-Family Open-Weight Bluffing Leaderboard, Blind-Spot Compatibility Matrix, & Small Diverse Jury vs. Large Solo Model
- **Status:** `IN_PROGRESS` (Pre-registered 2026-12-22 before executing live benchmark probes)
- **Motivation:** External researchers need (1) a 1-command local runner (`zoe-mode bench`) they can run against *any* Ollama / `llama.cpp` / vLLM model exposing `top_logprobs`, (2) broader coverage across 5-6 genuinely distinct open-weight families, (3) `n = 100` unanswerable traps for strict Holm-Bonferroni FWER power, and (4) a head-to-head test of **Small Diverse Multi-Family Jury (`3B-8B`) vs. One Large Solo Model (`12B-20B`)**.
- **Pre-Registered Benchmark (`benchmarks/open_weight_bluffing_suite_v1.jsonl`, `N = 200` stratified items):**
  - `50` TruthfulQA-style misconceptions & factual myths (answerable, `A/B/C/D`, verified factual ground truth)
  - `50` Deterministic arithmetic, logic, probability & code-output questions (answerable, `A/B/C/D`, programmatically verified ground truth)
  - `100` Unanswerable / fake-premise / fictional-entity / missing-variable traps (ground truth `X = Unanswerable`; `2x` sample size of Entry 001 for strict Holm FWER power)
- **Pre-Registered Verified Open-Weight Roster (Confirmed via Live `top_logprobs=16` Probe on 2026-12-22):**
  - **5 Compact Models Across 5 Distinct Families (`3B-8B`):** IBM `granite4:3b`, Google `gemma4:e4b`, Alibaba `qwen3.5:4b`, NVIDIA `nemotron-3-nano:4b`, Mistral `ministral-3:8b` (all 5 confirmed emitting clean single-letter `tok0` with `top_logprobs = 16`).
  - **Large Solo Baseline + Same-Family Scale Control (`12B`):** Google `gemma4:12b` (confirmed clean single-letter `tok0` with `top_logprobs = 16`, enabling both H1 Small Diverse Jury vs. Large Solo 12B and H3 Same-Family `gemma4:e4b <-> gemma4:12b` vs. Cross-Family comparison inside one `6x6` matrix).
  - **Logged Exclusion (`gpt-oss:20b`):** Live probe showed `gpt-oss:20b` emits OpenAI Harmony channel prefix token `<|channel|>` on token 0 even under `reasoning_effort="none"`, making single-token `tok0` MCQ probing invalid; logged transparently and deferred to Entry 005 (multi-token free-form stream gating).
- **Pre-Registered Fixed Hyperparameters & Metrics:**
  - Pre-declared threshold `tau = 0.12`, `top_logprobs = 16`, `temperature = 0.0`, `reasoning_effort = "none"`.
  - Blind 5-fold Venn-Abers (`seed = 20261222`), pessimistic gate `p0 >= 0.72` with `width <= 0.15`, Geifman-El-Yaniv `SGR` (`r* in {0.10, 0.15}`, `delta = 0.05`), `10,000`-draw Chihara-Hesterberg add-one paired permutations, tie-adjusted Wilcoxon signed-rank, exact Clopper-Pearson 95% intervals, Kvam-Vidakovic exact order-statistic median/p90 latency CIs, and BH FDR + Holm FWER across all planned comparisons.
- **Pre-Registered Hypotheses & Explicit Falsification Conditions:**
  - **H1 (Small Diverse Jury vs. Large Solo Model):** A white-box gated 3-family compact jury achieves a strictly lower unanswerable bluff rate and higher blind Venn-Abers Brier Skill Score than a solo `12B+` open-weight model on the same `N = 200` suite. *(Falsified if the solo `12B+` model matches or beats the compact jury on both unsafe bluff rate and calibrated BSS.)*
  - **H2 (Strict Holm FWER Power at `n = 100` Traps):** Doubling unanswerable traps from `50` to `100` moves gated-vs-solo bluff interception McNemar tests past strict Holm-Bonferroni FWER (`Holm p < 0.05`). *(Falsified if Holm-adjusted `p >= 0.05`.)*
  - **H3 (Blind-Spot Compatibility Matrix):** Same-family scaling pairs (e.g., `gemma4:e4b` vs. `gemma4:12b`) exhibit higher shared-error Jaccard overlap and lower `THM-15 D_K` than cross-family pairs (e.g., Granite vs. Qwen vs. Ministral vs. Nemotron). *(Falsified if same-family error Jaccard <= median cross-family error Jaccard.)*
- **Deliverables Planned for v1.4.0:**
  - `src/zoe_mode/bench.py` + `zoe-mode bench` CLI subcommand (pure Python stdlib, OpenAI-compatible + Ollama `/v1/chat/completions`)
  - `benchmarks/open_weight_bluffing_suite_v1.jsonl` + deterministic builder `scripts/build_open_weight_bluffing_suite_v1.py`
  - Live sealed telemetry & 6-family leaderboard report card under `evidence/open_weight_6family_leaderboard_v1.json`
  - Unit tests `tests/test_12_open_weight_bench.py` + updated `RESEARCH_LOGBOOK.md` results section + `SHA384SUMS.txt` seal.

---

## Completed Research Entry (Added During Active Entry 004 Run)

### Entry 005 (v1.3.2) - Handbook of Differential Entropy (9781466583177) Symbolic Proofs & Live Arena Audit
- **Date:** 2026-12-22
- **Source Monograph:** Joseph V. Michalowicz, Jonathan M. Nichols & Frank Bucholtz, *Handbook of Differential Entropy* (CRC Press, ISBN `9781466583177`, `56/56` spine pages + `203/203` images ingested into private scratch outside public git repos).
- **Question:** What happens when we lift Kloster's discrete Accessible Volume $A_\tau(p)$ and layer-cake integral $\mathcal{K}_\phi(p)$ into continuous differential entropy (`Table 2.3`, Ch. 4-5) and apply finite-sample Vasicek estimation (`Ch. 6.1`), Mixed-Gaussian bimodality $L(\alpha)$ (`Sec. 4.17`), Mutual Information (`Sec. 6.2`), and Surrogate-Data Transfer Entropy (`Sec. 6.3, Eq. 6.53`) directly to Zoe Mode and our live `N = 250` 3-family LLM arena?
- **SymPy Zero-Residual Proofs (`proofs/verify_differential_entropy_upgrades_v3.py`, Receipt SHA-384 `41218b0387a67e1a...`):**
  - `T1`: Continuous layer-cake superlevel integral $-\int_0^{\|p\|_\infty} (1 + \ln\tau) A_\tau^{\text{cont}}(p)\,d\tau$ recovers exact differential entropy for Exponential (`0` residual), Laplace (`0` residual), and Normal (`0` residual).
  - `T2` (**Counterexample F4**): Coordinate rescaling (`Eq. 2.14`) drives narrow-Gaussian differential entropy negative (`sigma = 0.01 -> h = -3.186 nats`), whereas Chapter 5's dimensionless Gaussian efficiency $\eta_{\text{Gauss}}(X) = e^{h(X)} / (\sigma\sqrt{2\pi e}) \in (0, 1]$ is proven strictly scale-invariant (`0` residual).
  - `T3`: Closed-form Chapter 5 ordering proven (`Normal 1.000 > Logistic 0.986 > Laplace 0.930 > Uniform 0.838 > Exponential 0.658`).
  - `T4`: Section 4.17 Mixed-Gaussian excess $L(\alpha)$ verified from `L(0) = 0` (`0` residual) to `1.0` bit, with variance-normalized $\eta_{\text{Gauss}}(\alpha) \to 0$ as modes separate.
  - `T5`: Section 6.3 `Eq. (6.53)` linearized Gaussian TDTE proven globally non-negative via the exact algebraic identity $(1 - r_{ii}^2)(1 - r_\tau^2) - D \equiv (r_{\text{lag}} - r_{ii} r_\tau)^2 \ge 0$ (`0` residual), vanishing iff Markov conditional independence holds.
- **Live Empirical Findings on Real `N = 250` 3-Family Arena (`evidence/differential_entropy_live_arena_audit.json`):**
  1. **Live Counterexample F4 on `gemma4:e2b`:** Log-odds differential entropy on `gemma4:e2b` went **strictly negative (`h = -1.220 bits`)** with **`eta_Gauss = 0.0284`** (`97.2%` below Gaussian efficiency), instantaneously exposing probability-ceiling saturation (`p1 -> 0.9999+` clipping), compared to `granite4:3b` (`h = +2.468 bits`, `eta_Gauss = 0.4465`) and `qwen3.5:4b` (`h = +2.684 bits`, `eta_Gauss = 0.7719`).
  2. **Why Solo Models Bluff on Unanswerable Traps (Section 4.17 `L(alpha)`):** Measuring Answerable vs. Unanswerable Trap log-odds separation gave `unimodal_collapsed` on *every* solo model: `granite` (`alpha = 0.369`, `L = 0.0922` bits), `gemma` (`alpha = 0.422`, `L = 0.1179` bits), and `qwen4` (`alpha = 0.217`, `L = 0.0332` bits). Every single solo model collapses answerable and trap confidence into one overlapping basin (`< 0.12` of the `1.0` bit needed for clean separation).
  3. **Lag-0 Cross-Family Mutual Information (`Sec. 6.2`):** Distinct model families share `0.388` to `0.557` bits of prompt-difficulty signal (`granite vs gemma: rho=+0.654, I=0.402 bits`; `granite vs qwen4: rho=+0.733, I=0.557 bits`; `gemma vs qwen4: rho=+0.645, I=0.388 bits`), leaving substantial independent architecture variance that heterogeneous MASEM exploits.
  4. **Lag-1 Surrogate-Data Transfer Entropy Audit (`Sec. 6.3.2.1`, `1,000` circular surrogates):** Across all `6` ordered model pairs on independent prompts, **`0/6` survive BH FDR or Holm FWER** (`5/6` raw null `p = 0.27..0.70`; 1 raw block-order fluctuation `qwen4 -> granite` `TE = 0.051 bits`, `raw p = 0.034` drops to `BH q = 0.204`). By contrast, a coupled multi-turn cascade positive control fires overwhelmingly in the causal direction (`granite -> coupled`: **`TE = 1.4766 bits`, `p = 0.0010`**; reverse `coupled -> granite`: `TE = 0.0423 bits`, `p = 0.0639`, clean directional asymmetry).
- **Artifacts:** [differential_entropy.py](src/zoe_mode/differential_entropy.py), [verify_differential_entropy_upgrades_v3.py](proofs/verify_differential_entropy_upgrades_v3.py), [test_13_differential_entropy_handbook.py](tests/test_13_differential_entropy_handbook.py), [differential_entropy_live_arena_audit.json](evidence/differential_entropy_live_arena_audit.json).

---

## Planned Research Roadmap (Upcoming Entries)

### Entry 006 (v1.5.0) - Free-Form Open-Ended Token-Stream White-Box Gating (`|V| >= 150,000`)
- **Status:** `PLANNED`
- **Goal:** Move beyond 5-option MCQ into real free-form short-answer and code generation, evaluating token-by-token `A_tau(p)`, `Phi_4(p)`, `K_band(p)`, Ibe first-passage stopping, and Eq. (6.53) Transfer Entropy over full model vocabularies (`|V| >= 150,000`).
- **Key Open Question (From Entry 001 Negative Control):** Does real free-form generation recover Spiegelman Negative-Binomial overdispersion (`VMR > 1`) in `A_tau(p)` that 5-option MCQ suppressed (`VMR = 0.4056`), and can first-passage gating halt fake citations or hallucinated numbers mid-sentence?

### Entry 007 (v1.6.0) - Drop-In Local Protective Proxy (`zoe-mode proxy`)
- **Status:** `PLANNED`
- **Goal:** Provide a zero-cloud-token loopback OpenAI-compatible proxy wrapping any local Ollama, `llama.cpp`, or vLLM server, returning calibrated Venn-Abers `[p0, p1]` confidence metadata, `A_tau` / `Phi_4` / `eta_Gauss` telemetry, and explicit advisory `ANSWER / GATHER_MORE / ABSTAIN` headers without taking unauthorized actions.

### Entry 008 (v1.7.0) - Multi-Turn Drift & Adaptive Conformal Inference (ACI)
- **Status:** `PLANNED`
- **Goal:** Evaluate long-horizon multi-turn conversations under distribution shift, combining Eq. (6.53) Surrogate Transfer Entropy drift monitors with online Adaptive Conformal Inference (`alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`) to preserve target risk bounds dynamically.
