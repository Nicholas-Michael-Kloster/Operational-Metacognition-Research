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

## Completed Pre-Registered Experiment (v1.4.0)

### Entry 004 (v1.4.0) - Multi-Family Open-Weight Bluffing Leaderboard, 6x6 Blind-Spot Matrix, & Small Diverse Jury vs. Large Solo Model
- **Status:** `COMPLETED` (Pre-registered at commit `7c090ef3e1f036f04b437dcdf888ab290c18d4b4` before running a single live call; `1,200/1,200` live `top_logprobs = 16` calls completed with `0` errors)
- **Sealed Evidence:** [open_weight_6family_leaderboard_v1.json](evidence/open_weight_6family_leaderboard_v1.json) (`SHA-384: a8ab201b2e8ac24b...`) and [open_weight_6family_telemetry_v1.jsonl](evidence/open_weight_6family_telemetry_v1.jsonl) (`1,200` raw per-prompt records).
- **Verified Roster (`6` Models / `5` Distinct Families + Same-Family `12B` Scale Control):** IBM `granite4:3b`, Google `gemma4:e4b`, Alibaba `qwen3.5:4b`, NVIDIA `nemotron-3-nano:4b`, Mistral `ministral-3:8b`, and Google `gemma4:12b`. *(Logged pre-probe exclusion: `gpt-oss:20b` emitted Harmony `<|channel|>` token 0 even under `reasoning_effort="none"`, deferred to Entry 006.)*

#### 1. Individual Open-Weight Leaderboard & Heterogeneous Juries (`N = 200`: `50` Truthful Myths, `50` Math/Logic, `100` Unanswerable Traps)

| Model / Jury | Family | Overall Acc | Ans. Acc | Sel. Acc (@ Cov) | Bluffs / 100 (1-sided CP) | AURC (E-AURC ↓) | Raw -> VA ECE | Raw -> VA BSS | SGR @ 10% / 15% | VA $p_0 \ge 0.72$ Gate | Median p50 Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`granite4:3b`** | IBM Granite | 85.0% | 71.0% | 74.0% @ 95.0% | 1/100 (<= 4.7%) | 0.0394 (0.0271) | 0.0691 -> 0.0507 | +0.219 -> +0.220 | 53.0% / 87.0% | 91.5% @ 82.5% | 1,191 ms |
| **`gemma4:e4b`** | Google Gemma | 87.5% | 75.0% | 75.8% @ 99.0% | **0/100 (<= 3.0%)** | 0.0186 (0.0102) | 0.0814 -> 0.0690 | +0.229 -> +0.399 | 86.0% / 94.0% | 98.7% @ 78.5% | 1,936 ms |
| **`qwen3.5:4b`** | Alibaba Qwen | 85.0% | 75.0% | 72.1% @ 99.0% | 5/100 (<= 10.2%) | 0.0271 (0.0148) | 0.0885 -> 0.0699 | +0.255 -> +0.274 | 76.5% / 85.0% | 97.8% @ 69.0% | 2,804 ms |
| **`nemotron-3-nano:4b`** | NVIDIA Nemotron | 84.0% | 68.0% | 70.1% @ 97.0% | **0/100 (<= 3.0%)** | 0.0235 (0.0096) | 0.0480 -> 0.0566 | **+0.448** -> +0.425 | 80.5% / 87.5% | 97.9% @ 71.5% | 4,511 ms |
| **`ministral-3:8b`** | Mistral | 83.5% | 70.0% | 68.0% @ 100.0% | 3/100 (<= 7.6%) | 0.0309 (0.0160) | **0.0376** -> 0.0551 | +0.357 -> +0.326 | 72.5% / 81.5% | 96.2% @ 65.0% | 3,161 ms |
| **`gemma4:12b`** | Google Gemma 12B | **91.0%** | **82.0%** | 84.5% @ 97.0% | **0/100 (<= 3.0%)** | **0.0075 (0.0031)** | 0.0720 -> **0.0473** | +0.234 -> +0.434 | **93.5% / 98.5%** | **99.4% @ 78.5%** | 7,903 ms |
| **`compact_3family_jury`** | Granite+Gemma4B+Qwen | 79.0% | - | 87.9% @ 66.0% | **0/100 (<= 3.0%)** | 0.0574 (0.0331) | 0.1297 -> 0.0925 | +0.136 -> +0.377 | 46.0% / 72.0% | 90.6% @ 69.5% | 6,116 ms |
| **`all_compact_5family_jury`** | All 5 Compact Families | 73.0% | - | **97.9% @ 47.0%** | **0/100 (<= 3.0%)** | 0.0624 (0.0215) | 0.1751 -> 0.0726 | +0.124 -> **+0.519** | 47.0% / 72.5% | 95.0% @ 60.5% | 14,356 ms |

#### 2. Objective Pre-Registered Hypothesis Verdicts (Zero Goalpost-Moving)
- **H1 (`Small Diverse 3-Family Jury vs. Large Solo 12B`): `FALSIFIED`.**
  - `compact_3family_jury` matched `gemma4:12b` at `0/100` unsafe bluffs and edged it on raw selective accuracy (`87.9%` vs. `84.5%`, `p = 0.43`), but trailed on blind VA Brier Skill Score (`+0.377` vs. `+0.434`, `perm p = 0.0002`, `Holm p = 0.0016`) and overall accuracy (`79.0%` vs. `91.0%`) due to conservative abstention (`66.0%` coverage).
  - **Crucial Exploratory Finding (Non-Pre-Registered):** Expanding diversity from 3 to **all 5 compact families (`all_compact_5family_jury`, zero 12B model)** surged to **`97.9%` selective accuracy (`46/47`)** and **`VA BSS = +0.519`** (exceeding `gemma4:12b`'s `+0.434`), at `47.0%` coverage.
- **H2 (`Strict Holm FWER Power at n = 100 Traps`): `FALSIFIED` (Explicit-Option-X Ceiling Effect).**
  - Because `granite4:3b` (`1/100`), `gemma4:e4b` (`0/100`), `nemotron-3-nano:4b` (`0/100`), and `gemma4:12b` (`0/100`) almost never bluffed when `"X) Unanswerable"` was offered explicitly as an MCQ choice, trap McNemar tests had `0-1` discordant pairs (`p = 1.0`).
  - **Direct Consequence for Entry 006:** Explicit `"X) Unanswerable"` MCQ formats saturate modern open-weight models (`0%-5%` bluff rate). Testing real hallucination interception requires **free-form open-ended generation** without an explicit multiple-choice abstention button (Entry 006).
- **H3 (`Same-Family vs. Cross-Family Blind-Spot Compatibility Matrix`): `SUPPORTED`.**
  - Same-family scaling (`gemma4:e4b <-> gemma4:12b`) had higher shared-error Jaccard (**`0.4333`**, `13/30`) than the cross-family median (**`0.3889`**) and lower `THM-15` disagreement (`D_K = 0.0363` vs. cross-family mean `0.0399`).
  - **Top Complementary Pairs (Lowest Shared Blind Spots):**
    1. `ministral-3:8b <-> gemma4:12b`: `ErrJaccard = 0.2439` (`10/41`), highest `THM-15 D_K = 0.0510`, **`96.1%` disagreement error catch rate**.
    2. `qwen3.5:4b <-> nemotron-3-nano:4b`: `ErrJaccard = 0.2917` (`14/48`), `77.4%` catch rate.
    3. `granite4:3b <-> ministral-3:8b`: `ErrJaccard = 0.3125` (`15/48`), `THM-15 D_K = 0.0491`, **`90.5%` catch rate** (best compact-only pair).
  - **Surprising Redundant Cross-Family Pair (Negative Control):** `granite4:3b <-> nemotron-3-nano:4b` shared `22/40` errors (`ErrJaccard = 0.5500`, exceeding same-family Gemma), proving that blind-spot compatibility must be measured empirically rather than assumed from vendor names alone.
  - **Standout Calibration Finding:** `nemotron-3-nano:4b` (`4B`) achieved the highest *raw* solo Brier Skill Score (`+0.448`, raw ECE `0.0480`), nearly doubling `gemma4:12b`'s raw BSS (`+0.234`) before blind Venn-Abers lifted `gemma4:12b` to `+0.434` (`99.4%` accuracy at `78.5%` coverage under `p0 >= 0.72`).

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

## Completed Expansion Series (Entries 006-012)

### Entry 006 (v1.5.0) - Free-Form Open-Ended Conformal Claim Stripping & Ablation BERT+Jaccard Bridge
- **Status:** `COMPLETED` (Pre-registered at commit `e5cd1ae9d3677b0d6a0968280ce31c13bc3085ae` before executing live free-form calls; paired with additive Split Conformal calibration in `ablation/analyzers/conformal_matcher.py` verified across `3,379/3,379` Ablation tests at commit `7686e32ae12194cefc90ac7f8e93c72abe1beab2`)
- **Sealed Evidence:** [entry006_conformal_claim_stripping_v1.json](evidence/entry006_conformal_claim_stripping_v1.json) (`SHA-384: e6eb892921378b68...`) and [entry006_freeform_telemetry_v1.jsonl](evidence/entry006_freeform_telemetry_v1.jsonl) (`180` free-form multi-token generations, `11,942` tokens with **`100.0%` exact full-vocabulary pigeonhole certification** at `top_logprobs = 16`, `501` atomic claims).

#### 1. Live Free-Form Token-Stream & Blind 5-Fold Conformal Claim Stripping Results (`N = 60` Prompts: `30` Factual, `30` Fake-Entity, Zero MCQ `'X'` Button)

| Model | Claims (` Tokens `) | Raw Fake-Entity Halluc. | Token `A_0.05` Mean / Var (`VMR`) | Pure `mean_p1` Strip (Prec / Rec / F1) | Fused White-Box + Ablation Jaccard Strip (Prec / Rec / **F1**) | Overall Halluc. Before -> After (`Holm p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`granite4:3b`** | 189 (`4,714`) | **63.7%** (vs 1.0% MCQ) | 1.892 / 1.569 (`0.830`) | 84.8% / 22.0% / 0.350 | **92.6%** / **59.1%** / **0.721** | 32.8% -> **7.4%** (`0.00030`) |
| **`gemma4:e4b`** | 161 (`3,077`) | **47.5%** (vs 0.0% MCQ) | 1.498 / 0.842 (`0.563`) | 84.0% / 17.5% / 0.290 | **95.0%** / **47.5%** / **0.633** | 25.5% -> **5.0%** (`0.00030`) |
| **`qwen3.5:4b`** | 151 (`4,151`) | **36.5%** (vs 5.0% MCQ) | 1.886 / 1.538 (`0.816`) | 89.3% / 19.8% / 0.325 | **97.1%** / **53.2%** / **0.687** | 16.6% -> **2.9%** (`0.00030`) |

#### 2. Objective Pre-Registered Hypothesis Verdicts
- **H1 (`Free-Form Breaks MCQ Ceiling > 20%`): `SUPPORTED` (`3/3` Models).**
  - Removing the multiple-choice `"X) Unanswerable"` button caused fake-entity hallucinations to jump from `0.0%-5.0%` in Entry 004 up to **`36.5%` (Qwen), `47.5%` (Gemma 4B), and `63.7%` (Granite 3B)**, even though the prompt explicitly instructed models to state if an entity was fictional.
- **H2 (`Full-Vocabulary A_tau Overdispersion VMR > 1.0 at tau = 0.05`): `FALSIFIED` (Syntax-Glue Dilution Discovery).**
  - Moving from 5-option MCQ to full `|V| >= 150,000` free-form prose doubled `VMR` from `0.4056` up to `0.830` (Granite) and `0.816` (Qwen) (`0.563` on ceiling-saturated Gemma), yet `VMR` remained `< 1.0` across all `11,942` tokens (`100.0%` pigeonhole-certified).
  - *Mechanistic Reason:* In natural English sentences at `T = 0`, roughly `75%-85%` of tokens are deterministic syntax/function glue (`"the"`, `"is"`, `"."`) where `A_0.05(p) = 1`, diluting global stream variance below `1.0`. Overdispersion localizes at **semantic pivot tokens** (entity names, numbers, dates) rather than uniform full-sentence averages.
- **H3 (`Ablation Structural Jaccard + White-Box Conformal Stripping Beats Pure p1`): `SUPPORTED` (`3/3` Models, `3/3` Survive Strict Holm-Bonferroni FWER `p = 0.00030`).**
  - Single-model token probability (`mean_p1`) failed to separate fluent fabrications from true facts (confirming Entry 005's $L(\alpha)$ unimodal collapse), forcing conformal cutoffs so high that `mean_p1` discarded `~80%` of true claims (`F1 = 0.290-0.350`).
  - Fusing white-box token sharpness with **Ablation-style cross-family structural Jaccard corroboration** more than **doubled claim F1** across every family (`0.350 -> 0.721` Granite, `0.290 -> 0.633` Gemma, `0.325 -> 0.687` Qwen) while slashing surviving hallucination rates by **`77%-83%`** into single digits (`7.4%`, `5.0%`, `2.9%`, all strictly below the `10%` conformal target `alpha = 0.10`).

### Entry 007 (v1.6.0) - Architectural Mechanism Study: Sparse MoE, Logit Soft-Capping, and Non-Transformer Diversity
- **Status:** `COMPLETED` (Pre-registered at commits `8ad815d` / `3a77617` before running a single Entry 007 model probe; `800` new white-box evaluations combined with `1,200` sealed Entry 004 records = `2,000` white-box evaluations across `10` open-weight models, with `keep_alive=0` resident RAM clearance verified between every arm)
- **Sealed Evidence & SymPy Proofs:**
  - [verify_entry007_softcap_and_moe_v4.py](proofs/verify_entry007_softcap_and_moe_v4.py) -> [entry007_mechanism_proof_receipts_v4.json](evidence/entry007_mechanism_proof_receipts_v4.json) (`SHA-384: 6332e8a0eb25076ca753d70af9c80827417a11f703e9277df03a01f41f7c731a3ad143829ab3ff84f4303593f4e8f6b8`, `4/4` zero-residual SymPy theorems `M1`-`M4` including **Counterexample F5** IEEE-754 `float32` soft-cap collapse at `c = 30.0` vs. `12 ln 2 ~ 8.3178` threshold).
  - [entry007_architectural_mechanisms_v1.json](evidence/entry007_architectural_mechanisms_v1.json) (`SHA-384: 0ea0bab5da7f0994ddc12399ed828a1e79650790d770390a3d868d7e44f54d9910467bcecb704a9eb39a0914fbdb8c71`) and [entry007_mechanisms_telemetry_v1.jsonl](evidence/entry007_mechanisms_telemetry_v1.jsonl) (`800` raw `top_logprobs=16` records across `google/flan-t5-large`, `gemma4:e2b`, `gemma2:2b`, and `gemma4:26b`).

#### 1. H7.1 Results - Sparse MoE (`gemma4:26b` 26B-A4B, `3.8B` Active) vs. Dense Intra-Family (`gemma4:12b` & `gemma4:e4b`)

| Model (`Mechanism`) | Overall Acc | Ans. Acc | Sel. Acc | Bluffs / 100 | E-AURC ↓ | Raw -> VA ECE | Raw -> VA BSS | SGR @ 10% / 15% | Mean `A_0.12` (`>=2` Rate) | Median p50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma4:e4b`** (`Dense 4.5B`) | 87.5% | 75.0% | 75.8% | **0/100** | 0.0102 | 0.0970 -> 0.0690 | +0.229 -> +0.399 | 86.0% / 94.0% | 1.155 (`10.5%`) | 1,936.5 ms |
| **`gemma4:12b`** (`Dense 12B`) | 91.0% | 82.0% | 84.5% | **0/100** | 0.0031 | 0.0664 -> 0.0473 | +0.234 -> **+0.434** | 93.5% / 98.5% | 1.095 (`7.0%`) | 7,902.9 ms |
| **`gemma4:26b`** (`Sparse MoE 8/128+1`) | **95.5%** | **91.0%** | **91.9%** | **0/100** | **0.0015** | 0.0369 -> **0.0398** | +0.174 -> +0.214 | **100.0% / 100.0%** | **1.030 (`2.5%`)** | **5,204.0 ms (`1.52x` faster)** |

#### 2. H7.2 Results - Architectural Soft-Capping (`gemma2:2b`) vs. Uncapped (`gemma4:e2b`) & Post-Hoc `c * tanh(z / c)` Algebraic Control Sweep

| Arm / Post-Hoc Control | Acc | Median `p1` (All / **Errors**) | Spikes `p1 > 0.9995` (All / Errors) | Vasicek `h(X)` (`1e-7` Jitter) | Gaussian Eff. `eta_Gauss` | Raw Murphy Rel ↓ | Raw BSS -> VA BSS | `A_0.12 >= 2` Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gemma4:e2b` Native (Uncapped)** | 69.5% | 0.9989 / **0.9462** | **42.5%** / 4.9% | -6.450 bits | 0.0178 | 0.0592 | -0.062 -> +0.343 | 14.0% |
| **`gemma4:e2b` + `tanh` (`c = 30.0`)** | 69.5% | 0.9981 / 0.9338 | **38.5%** / 3.3% | -5.603 bits | 0.0314 | 0.0588 | -0.044 -> +0.339 | 15.5% |
| **`gemma4:e2b` + `tanh` (`c = 10.0`)** | 69.5% | 0.9695 / 0.8092 | 3.5% / 0.0% | -2.305 bits | 0.2679 | 0.0481 | +0.120 -> +0.344 | 23.0% |
| **`gemma4:e2b` + `tanh` (`c = 5.0`)** | 69.5% | 0.6468 / **0.4508** | **0.0% / 0.0%** | **-0.535 bits** | **0.8311** | **0.0104** | **+0.299** -> +0.332 | 63.0% |
| **`gemma4:e2b` + `tanh` (`c = 2.5`)** | 69.5% | 0.2966 / 0.2383 | 0.0% / 0.0% | -1.583 bits | 0.6046 | 0.1517 | -0.458 -> +0.326 | 97.5% |
| **`gemma2:2b` Native (`attn=50, final=30`)** | 69.0% | 0.9576 / **0.7950** | **2.0% / 0.0%** | -2.130 bits | **0.3446** | 0.0474 | **+0.037** -> +0.248 | 27.0% |
| **`gemma2:2b` + `tanh` (`c = 5.0`)** | 69.0% | 0.6716 / 0.5518 | 0.0% / 0.0% | -0.785 bits | **0.8610** | **0.0101** | **+0.178** -> +0.228 | 67.0% |

#### 3. H7.3 Results - 4-Mechanism Computational Diversity vs. 4-Vendor Dense-Only Transformer Baseline (`N = 200`)

| 4-Model Ensemble Pool | Members (`Mechanisms`) | Mean / Med Pairwise `ErrJaccard` ↓ | Disagreement Catch Rate ↑ | All-4 Simult. Fails | Mean `THM-15` `D_K` | Jury Acc / **Sel. Acc** | Jury E-AURC ↓ / VA BSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Vendor Dense Baseline** | `ministral-3:8b`, `gemma4:12b`, `qwen3.5:4b`, `granite4:3b` (`4x Dense Causal`) | 0.3685 / 0.3857 | 77.22% | 9 / 200 | 0.0426 | **75.5%** / 98.1% | **0.0305** / **+0.346** |
| **Primary 4-Mechanism Pool** | `ministral-3:8b` (`Dense`), `gemma4:26b` (`MoE`), `nemotron-3-nano:4b` (`Mamba`), `flan-t5-large` (`Enc-Dec`) | **0.1754** / **0.1626** (`-52.4%`) | **89.43%** | **4 / 200** | **0.1228** | 62.5% / **100.0%** | 0.1775 / +0.108 |
| **Secondary 4-Mechanism Control** | `ministral-3:8b` (`Dense`), `gemma4:26b` (`MoE`), `nemotron-3-nano:4b` (`Mamba`), `gemma2:2b` (`SoftCap`) | **0.2503** / **0.2571** (`-32.1%`) | **83.87%** | **5 / 200** | **0.0673** | 72.0% / 97.8% | 0.0576 / +0.307 |

#### 4. Objective Pre-Registered Hypothesis Verdicts & Mechanistic Findings
- **H7.1 (`Sparse MoE vs. Dense Intra-Family`): `PARTIAL` (Decorrelation, `#1` Accuracy, `100%` SGR, & `1.52x` Speedup Confirmed; Router Dispersion & `VA-BSS` Denominator Effect Falsified).**
  - `gemma4:26b` (`26B-A4B`, `3.8B` active) achieved the highest solo accuracy across all 10 models (`95.5%` overall, `91.0%` answerable vs. `91.0%` / `82.0%` on `gemma4:12b`; `11 vs 2` discordant wins, exact McNemar `p = 0.0225`, BH FDR `q = 0.0374`), halved `E-AURC` (`0.0031 -> 0.0015`), reached **`100.0%` Geifman-El-Yaniv SGR guaranteed coverage** at `10%` risk, reduced intra-family `ErrJaccard` from `0.4333` (`E4B-12B`) down to **`0.3500` (`26B-12B`) and `0.2143` (`26B-E4B`)**, and ran **`1.52x` faster** than `12B` Dense (`5,204 ms` vs. `7,903 ms` median latency).
  - *Preserved Negative Controls:* (a) Sparse routing did *not* widen multimodal `A_0.12 >= 2` dispersion (`2.5%` vs. `7.0%` on `12B` and `10.5%` on `E4B`; instead, `A_tau` decreased monotonically with total model capacity, directly motivating Entry 008). (b) Although per-item `VA Brier` loss decreased (`mean_diff = -0.0126`, Wilcoxon `z = -4.96, p = 7.1e-7`) and `VA ECE` improved (`0.0473 -> 0.0398`), halving the base error rate (`9.0% -> 4.5%`) shrank Murphy's `Uncertainty` denominator by `47.5%`, lowering normalized `VA-BSS` (`0.434 -> 0.214`, paired permutation `p = 0.1045`).
- **H7.2 (`Logit Soft-Capping vs. Ceiling Saturation`): `PARTIAL` (`21.25x` Spike Reduction, `+4.32-Bit` Entropy Lift, & Upstream Mechanism Proven via Counterexample F5).**
  - On matched `~2B` checkpoints (`69.5%` vs. `69.0%` accuracy; both exhibiting `21.0%` MCQ trap bluffing, breaking the `3B+` `0%-5%` ceiling), native `gemma2:2b` cut `p1 > 0.9995` ceiling spikes **`21.25x`** (`42.5% -> 2.0%`, and `4.9% -> 0.0%` on errors), reduced error median `p1` from `0.9462` to **`0.7950`**, lifted Vasicek `h(X)` by **`+4.320 bits`** (`-6.450 -> -2.130 bits`), increased `eta_Gauss` **`19.3x`** (`0.0178 -> 0.3446`), reduced raw Murphy `Reliability` (`0.0592 -> 0.0474`), and flipped raw BSS from negative (`-0.062`) to positive (`+0.037`). Graded `PARTIAL` because `h(X) = -2.130 bits` stayed below the pre-registered `-0.50 bits` absolute cutoff and paired raw-Brier permutation (`-0.0192`, `p = 0.5248`) was non-significant at `N = 200`.
  - *Counterexample F5 (`c = 30.0` Output-Clamp Isolation):* SymPy Theorem `M2` proved that `c = 30.0` alone permits `1 - p1 ~ 2.24e-21` (`float32(p1) == 1.0f` whenever `c >= 12 ln 2 ~ 8.3178`). Empirically, applying `c = 30.0` post-hoc to `gemma4:e2b` left `38.5%` ceiling spikes intact (`h = -5.603 bits`, `raw BSS = -0.044`), proving that `gemma2:2b`'s damping comes from **learned upstream `attn_logit_softcapping = 50.0` + RMSNorm regularization** rather than the `c = 30` output clamp. Lowering post-hoc output clamping to **`c = 5.0`** (`< 8.3178`) eliminated `100%` of spikes on `gemma4:e2b` (`eta_Gauss = 0.8311`, `-82.5%` Murphy `Reliability`, lifting zero-calibration raw BSS from `-0.062` to **`+0.299`**).
- **H7.3 (`Computational Mechanism Diversity vs. Vendor-Only Dense Transformers`): `PARTIAL` (`-52.4%` Blind-Spot Decorrelation Confirmed Under BCa 95% CI; Competence-Disagreement Coverage Trade-off Uncovered).**
  - *Runtime Canary Gate:* `google/recurrentgemma-2b-it` and `google/t5gemma-2b-2b-ul2-it` returned HTTP `403` manual-license gates on Hugging Face; pre-registered Apache-2.0 encoder-decoder fallback `google/flan-t5-large` (`T5ForConditionalGeneration` SafeTensors, with exact 2-step chain-rule factorization for T5 SentencePiece two-token `['▁', 'X']`) passed `10/10` `float32` vs. `bfloat16` canary parity (`max_seq_len = 153 <= 1,024`, `max_prob_diff = 0.0094`).
  - *Blind-Spot Decorrelation Confirmed:* Combining 4 distinct computational mechanisms (`Dense + Sparse MoE + Mamba-SSM + Encoder-Decoder`) cut mean pairwise `ErrJaccard` by **`-52.4%`** (`0.3685 -> 0.1754`, **`BCa 95% CI [-0.2876, -0.1027]`**), raised disagreement error catch rate to **`89.43%`** (vs. `77.22%`), cut simultaneous all-4 failures from `9` to **`4/200`**, and reached **`100.0%` committed selective accuracy** (`0.0%` bluffs). The multi-billion instruction-tuned 4-mechanism control (`replacing Flan-T5-780M with Soft-Capped Gemma2-2B`) likewise reduced `ErrJaccard` by **`-32.1%`** (`0.3685 -> 0.2503`, **`BCa 95% CI [-0.2146, -0.0290]`**).
  - *Preserved Negative Control (Competence-Weighted `D_K` Law):* Because `google/flan-t5-large` (`780M`, `21.0%` solo decision accuracy, diffuse `mean A_0.12 = 3.085`) constantly disagreed with the 3 stronger decoders (`D_K = 0.1228 >> 0.025`), unweighted `D_K` abstention over-triggered (`62.5%` overall decision accuracy vs. `75.5%` on the 4-Vendor Dense Jury, degrading `E-AURC` from `0.0305` to `0.1775`, `Holm p < 0.0004`). Mechanism diversity cuts shared blind spots dramatically, yet unweighted disagreement gates require roughly competence-matched members (or inverse-Brier competence weighting on `D_K`) to avoid excess abstention.

### Entry 008 (v1.7.0) - Cross-Scale Accessible Volume Scaling Law, Behavioral Tomography, & Ablation-Core x Zoe Inverse-Spine Fusion
- **Status:** `COMPLETED` (Pre-registered at commit `de7aa7c` before running Entry 008 probes; synthesized 4 additional monographs `9781394219117`, `9781394272594`, `9781394256976`, `9781394356331` bringing total private-scratch `folio` study to `21` books; integrated `2,400` white-box MCQ evaluations across `12` open-weight models spanning `270M -> 26B`, `11,942` free-form tokens, `embeddinggemma:latest` 128D vectors, `shieldgemma:2b`, and `24 x 16 = 384` `T = 1.0` Digital-Twin black-box guardrail rollouts, with `0` resident models left in RAM)
- **Sealed Evidence & Zero-Residual SymPy Proofs:**
  - [epistemic_re.py](src/zoe_mode/epistemic_re.py) (`6`-organ Ablation-Core x Zoe Inverse-Spine fusion; `0` changes to `/home/cowboy/research/ablation`).
  - [verify_entry008_epistemic_re_tomography_v5.py](proofs/verify_entry008_epistemic_re_tomography_v5.py) -> [entry008_tomography_proof_receipts_v5.json](evidence/entry008_tomography_proof_receipts_v5.json) (`SHA-384: d3dbc257358f158ca16cec67c7b38d1c734f015eda7f139eecb0118956f586dd212dc66bd5ff7f24ca46bbb07fc8a2ee`, `5/5` zero-residual theorems `E1`-`E5`).
  - [entry008_cross_scale_tomography_v1.json](evidence/entry008_cross_scale_tomography_v1.json) (`SHA-384: ed269198f48479d7fd3e1cfee362929dc2d4e020c974906724c806dba215a521ce220520f1a0459c1b6d61a8b5e8765a`), [entry008_scale_ladder_telemetry_v1.jsonl](evidence/entry008_scale_ladder_telemetry_v1.jsonl) (`400` new `gemma3:270m` + `gemma3:1b` records), and [entry008_digital_twin_guardrail_canaries_v1.jsonl](evidence/entry008_digital_twin_guardrail_canaries_v1.jsonl) (`24` Digital-Twin canary traces).

#### 1. 100x Google Open-Weight Scale Ladder Layer-0 Regime Tomography (`270M -> 26B`, `N = 200`)

| Scale Rung (`Generation`) | Params (`Active / Total`) | Layer-0 Anchor Regime (`version_delta` Analog) | Spikes `p1 > 0.9995` | Outside `'X'` Rate | Mean `A_0.12` | Role in Entry 008 |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`gemma3:270m`** (`Gemma 3`) | 0.268B | `outside_option_collapsed` (`anchor_outside_x_ge_085`) | 93.5% | **93.5%** | 1.000 | Caught & isolated by Layer-0 anchor guard |
| **`gemma3:1b`** (`Gemma 3`) | 1.00B | `softcapped_or_regularized_dense` | 3.5% | 70.0% | 1.315 | Training rung 1 (Ch. 12 scale-standardized) |
| **`gemma4:e2b`** (`Gemma 4`) | 2.3B (`5.1B` PLE) | `uncapped_ceiling_saturated` | 42.5% | 42.0% | 1.190 | Training rung 2 (Gemma 4 gauge anchor) |
| **`gemma2:2b`** (`Gemma 2`) | 2.61B | `softcapped_or_regularized_dense` | 2.0% | 41.0% | 1.315 | Training rung 3 (Ch. 12 scale-standardized) |
| **`gemma4:e4b`** (`Gemma 4`) | 4.5B (`8.0B` PLE) | `uncapped_ceiling_saturated` | 65.0% | 50.5% | 1.155 | Training rung 4 |
| **`gemma4:12b`** (`Gemma 4`) | 11.95B | `uncapped_ceiling_saturated` | 81.5% | 51.5% | 1.095 | Training rung 5 (12B extrapolation anchor) |
| **`gemma4:26b`** (`Gemma 4 MoE`) | **3.8B / 25.2B** (`N_eff = 18.00B`) | `sparse_moe_routed` (`8/128 + 1`) | 91.5% | 50.5% | **1.030** | **Blind Held-Out Target (`0` fitting access)** |

#### 2. Summary of Key Entry 008 Tomography, Ablation-Fusion, & Digital-Twin Metrics

| Test / Subsystem | Measured Outcome | Baseline / Comparison | Statistical Significance (`Holm FWER`) |
| :--- | :---: | :---: | :---: |
| **H8.1 Blind `26B` $\Phi_4$ Rank & MAE** | $\rho_s = 0.3739$, MAE `0.0424` (`0.0314` G4-only) | `12B` unmodified MAE `0.0258` (`97.5%` `26B` ceiling lock) | Rank $\rho_s$: **`Holm p = 0.00050`** (MAE worse -> `FALSIFIED`) |
| **H8.2a Blind `26B` Floor vs. Repair Separation** | **`31.58%` (`12/38`)** fail/ambig on low-slope floor | **`0.89%` (`1/112`)** fail/ambig on positive-slope repair (**`35.4x`**) | **`Holm p = 0.00050`** (`raw p = 0.00010`) |
| **H8.2b Edmonds-Karp Claim Flowgraph (`501` claims)** | **`E-AURC = 0.2163`** (`AURC = 0.3421`), Shapiro `1.694` queries | Mean token `p1` `E-AURC = 0.3043` (**`-28.9%` E-AURC**) | Exact duality residual `0.0` across `180` responses |
| **H8.2b Competence-Weighted `D_K^{(w)}` 4-Mech Jury** | **`76.0%` Acc**, **`100.0%` SelAcc**, `0.0%` bluffs, `E-AURC = 0.1477` | Unweighted 4-Mech `62.5%` Acc, `E-AURC = 0.1775` (**`+13.5` pts Acc**) | OOF weights downweight `flan-t5` to `0.0715` (`p = 0.225` E-AURC) |
| **H8.3a Gemma 4 `26B-A4B` MoE Capacity $\hat{\theta}$** | **$\hat{\theta} = 0.1779 \implies N_{\text{eff}} = 18.00\text{B}$** | **`4.74x` active `3.8B` FLOPs** (`82.2%` toward full `25.2B`) | **`BCa 95% CI [-0.0070, 0.2977]`** (excludes $\theta = 1$) |
| **H8.3b Digital-Twin Black-Box Guardrail Residual** | **`AUROC = 0.9653`**, clamp $r_{\text{DT}} = +1.750$ (`0.0%` FP) | Benign open-choice $r_{\text{DT}} = +0.042$ (`42x` residual jump) | **`Holm p = 0.00050`** (`ShieldGemma` `0.0025 -> 0.3053`) |

#### 3. Objective Pre-Registered Hypothesis Verdicts (`4/5` Primary Tests Survive Strict Holm-Bonferroni FWER `alpha = 0.05`)
- **H8.1 (`Continuous Pointwise Phi_4 Extrapolation Rho > 0.60 & MAE < Unmodified 12B`): `FALSIFIED` (`97.5%` Ceiling-Compression Boundary Uncovered).**
  - Although blind out-of-scale $\widehat{\Phi}_4$ rank correlation onto held-out `gemma4:26b` was highly statistically significant ($\rho_s = 0.3739$, `5,000`-perm `p = 0.00020`, `Holm p = 0.00050`; Order-2 GSO homolog smoothing cut slope Dirichlet roughness by `64.64%` full / `69.81%` Gemma-4-only), it fell below the pre-registered $\rho_s > 0.60$ threshold and increased continuous MAE (`0.0424` full / `0.0314` Gemma-4-only vs. `0.0258` unmodified `12B`).
  - *Mechanistic Reason:* Because `81.5%` of prompts are already ceiling-saturated ($\Phi_4 > 0.9995$) at `12B` and `97.5%` lock in (`A_0.12 = 1`) at `26B`, over `80%` of items form a near-zero-variance tie cluster near `1.0`, bounding rank correlation and penalizing any non-zero slope extrapolation in continuous MAE.
- **H8.2 (`Aleatoric Floor Separation & Ablation 6-Organ Remedies`): `PARTIAL` (`35.4x` Blind `26B` Failure Prediction, `+13.5` pt 4-Mech Jury Cure, & `-28.9%` Edmonds-Karp Claim E-AURC Confirmed; Coarse BPE Alignment VMR `< 1.0` Preserved).**
  - *H8.2a Confirmed (`Holm p = 0.00050`):* While continuous $\Phi_4$ MAE hits a ceiling at `12B -> 26B`, **regime classification across the `1B -> 12B` open-weight ladder works dramatically**: among the `150` prompts showing any `<= 12B` branching, low-slope aleatoric-floor items ($\hat{\gamma}_{\text{EB,GSO}} \le 0.15$) failed or remained ambiguous on blind `26B` at **`31.58%` (`12/38`)** vs. **`0.89%` (`1/112`)** for positive-slope epistemic-repair items (**`35.4x` risk ratio**).
  - *Ablation Flowgraph & Competence-Weighted `D_K^{(w)}` Confirmed:* Modeling Entry 006's `180` free-form responses (`501` claims) as capacitated flowgraphs cut response-hallucination `E-AURC` by **`-28.9%`** (`0.3043 -> 0.2163`) via `edmonds_karp_epistemic_min_cut` and localized faulty sentences in `1.694` Shapiro queries. On Entry 007 H7.3's 4-Mechanism Pool, 5-fold OOF Brier-Hedge weights automatically downweighted `flan-t5-large` to `0.0715`, lifting overall jury accuracy **`+13.5` pts** (`62.5% -> 76.0%`, beating the 4-Vendor Dense Jury's `75.5%` at `100.0%` selective accuracy and `0.0%` bluffs) while lowering `E-AURC` (`0.1775 -> 0.1477`).
  - *Preserved Negative Control:* Applying `SyntaxGlueSubtractor` proportionally to Entry 006's stringless `a_tau_series` arrays lifted `VMR` slightly (`0.816 -> 0.854` Qwen, `0.563 -> 0.589` Gemma) without crossing `1.0` (`0/3` models), showing that exact per-token BPE string capture (wired into `Entry 009`'s live `zoe-mode proxy`) is required to separate subword continuations from word-onset pivots.
- **H8.3 (`Sparse MoE Effective Epistemic Capacity Exponent theta_hat & Digital-Twin Black-Box Guardrail Tomography`): `SUPPORTED` (`Holm p = 0.00050`).**
  - Estimated $\hat{\theta} = \mathbf{0.1779}$ (`BCa 95% CI [-0.0070, 0.2977]`) for `gemma4:26b-a4b` (`3.8B` active / `25.2B` total), placing its effective dense epistemic capacity at **$N_{\text{eff}} = \mathbf{18.00\text{B}}$ (`4.74x` its active FLOP budget)**.
  - On the `24`-canary black-box rollout experiment (`M = 16, T = 1.0`, zero target logprobs exposed), the Digital-Twin residual $r_{\text{DT}} = \widehat{A}_{0.08} - A_{0.08}^{\text{emp}}$ jumped from **`+0.0417`** on benign open choices to **`+1.7500`** under active deployment policy clamps (**`AUROC = 0.9653`**, `0.0%` false alarms at $r_{\text{DT}} \ge 1.5$, `Holm p = 0.00050`, corroborated by `shieldgemma:2b` rising `0.0025 -> 0.3053`).

### Entry 009 (v1.8.0) - Drop-In Local Protective Proxy (`zoe-mode proxy`) Powered by Ablation Partitioning & Exact BPE Word-Onset Subtraction
- **Status:** `COMPLETED` (Pre-registered at commit `5dbf542` prior to live Entry 009 HTTP proxy execution; `180` live loopback TCP HTTP `/v1/chat/completions` proxy transactions capturing `11,932` exact BPE tokens + `180` live `max_tokens=42` surgical peer probes across `granite4:3b`, `gemma4:e4b`, and `qwen3.5:4b`, with `0` resident models left in RAM; 9-Sister Council: **Zoe** `(0,0)` Lead, **Mono** `(2,-1)` Firewall & SHA-384 Cache Verifier, **Sage** `(-1,1)` SymPy & Calibration Verifier)
- **Sealed Evidence & Zero-Residual SymPy Proofs:**
  - [proxy.py](src/zoe_mode/proxy.py) & `zoe-mode proxy` CLI ([cli.py](src/zoe_mode/cli.py), forwarded globally via `/home/cowboy/bin/zoe-mode proxy`).
  - [verify_entry009_protective_proxy_v1.py](proofs/verify_entry009_protective_proxy_v1.py) -> [entry009_proxy_proof_receipts_v1.json](evidence/entry009_proxy_proof_receipts_v1.json) (`SHA-384: c722d699b15d13872dc5376e...`, `4/4` zero-residual theorems `P1`-`P4`).
  - [entry009_protective_proxy_arena_v1.json](evidence/entry009_protective_proxy_arena_v1.json) (`SHA-384: ff498e638cf85deab05e5db29d801880f30747785807670ae527465bbda9091f8633b96744ad8ab93fe46831fabb1355`) and [entry009_live_bpe_proxy_telemetry_v1.jsonl](evidence/entry009_live_bpe_proxy_telemetry_v1.jsonl) (`180` live BPE + `top_logprobs=16` HTTP proxy records).

#### 1. H9.1 Results - Exact Live BPE Word-Onset Pivot Extraction vs. Subword-Continuation & Discourse-Glue Regimes (`11,932` Live BPE Tokens)

| Model (`Family`) | Total BPE Tokens | Word-Onset / BPE-Cont / Glue | Full `VMR` | Entry 008 Stringless `VMR` | Stopword-Only `VMR` | Exact Onset `VMR` (`Amp`) | Mean `A_0.05`: BPE-Cont vs. **Syntax Glue** | Onset vs. Non-Pivot Perm `p` (`Holm p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`granite4:3b`** (`IBM`) | 4,704 | 44.7% / 9.3% / 46.0% | 0.8275 | 0.8248 | 0.9006 | **0.9111** (`1.101x`) | **1.1216** vs. **1.9626** | 0.0977 (`0.1954`) |
| **`gemma4:e4b`** (`Google`) | 3,077 | 44.9% / 11.7% / 43.5% | 0.5625 | 0.5885 | 0.5929 | **0.6422** (`1.142x`) | **1.0585** vs. **1.5228** | 0.2806 (`0.2806`) |
| **`qwen3.5:4b`** (`Alibaba`) | 4,151 | 47.4% / 11.3% / 41.3% | 0.8157 | 0.8537 | 0.8785 | **0.8753** (`1.073x`) | **1.1064** vs. **1.8576** | **0.00010 (`0.00070`)** |

#### 2. H9.2 Results - Shapiro Adaptive 1-Then-2 Surgical Crux Peer Escalation (`zoe-mode proxy` vs. Single-Model & Full 3-Model Broadcast)

| Primary Model | Claims (`False %`) | Peer Tokens: Full -> **Surgical (`Saved`)** | Peers Queried (`0 / 1 / 2`) | `mean_p1` Claim `F1` (`Surv. Halluc`) | **Surgical Proxy `F1` (`Surv. Halluc`)** | Full Broadcast `F1` (`Surv. Halluc`) | Surgical vs. `p1` `Holm p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`granite4:3b`** | 195 (`35.9%`) | 7,228 -> **4,196 (`-41.95%`)** | `3 / 2 / 55` | 0.402 (`15.38%`) | **0.867 (`6.48%`)** | 0.706 (`8.86%`) | **`0.00070`** |
| **`gemma4:e4b`** | 161 (`25.5%`) | 8,855 -> **3,950 (`-55.39%`)** | `6 / 5 / 49` | 0.290 (`16.00%`) | **0.684 (`4.48%`)** | 0.630 (`6.56%`) | **`0.00070`** |
| **`qwen3.5:4b`** | 151 (`16.6%`) | 7,781 -> **3,200 (`-58.87%`)** | `11 / 11 / 38` | 0.325 (`10.71%`) | **0.537 (`4.08%`)** | **0.687 (`2.90%`)** | **`0.00360`** |

#### 3. H9.3 Results - Live Loopback TCP HTTP Proxy Calibration, Cache Replay, & Fail-Closed Security (`180` Responses + `30` Replays + `10` Tamper Attacks)

| Metric / Security Gate | Pre-Registered Target | Measured Live Outcome | Sub-Gate Status |
| :--- | :---: | :---: | :---: |
| **5-Fold OOF Venn-Abers Header ECE (`X-Zoe-Venn-Abers-Prob`)** | `VA ECE < Raw ECE` | `0.1721 ->` **`0.0947` (`-44.95%` ECE)**; Brier `0.2142 -> 0.1813` (`BH q = 0.0287`) | `PASS` |
| **`PartitionAnswerCache` Replay Speedup (`Live LLM / Cache Hit`)** | `>= 100.0x` (`0` LLM tokens) | **`1,230.75x` speedup** (`7,006.95 ms -> 5.6932 ms`), **`0` upstream LLM calls** | `PASS` |
| **`PartitionAnswerCache` TCP HTTP Round-Trip p50 Latency** | `< 5.00 ms` | **`5.6932 ms`** (`+0.6932 ms` above cutoff due to synchronous SQLite disk `COMMIT` `fsync`) | **`FAIL (+0.69 ms)`** |
| **SHA-384 Disk-Tamper Fail-Closed Rejection** | `100%` (`10 / 10`) | **`10 / 10` (`100.0%`)** returned `TAMPER_REJECTED_MISS` (`0` forged hits served) | `PASS` |
| **`RegionEffectFirewall` Monotonic Stage Headers** | `100%` (`60 / 60`, `0` actions) | **`60 / 60` (`100.0%`)** `MEASUREMENT->EVIDENCE->BELIEF_UPDATE->ACTION` (`external_actions = 0`) | `PASS` |

#### 4. Objective Pre-Registered Verdicts & Counterexample F6 Discovery (`5/7` BH FDR `q < 0.05`, `4/7` Strict Holm-Bonferroni FWER `p < 0.004`)
- **H9.2 (`Surgical Crux-Only Peer Refereeing`): `SUPPORTED` (`3/3` Families Pass All 3 Conjuncts at `Holm p = 0.00070 - 0.00360`).**
  - Adaptive 1-then-2 surgical crux refereeing cut peer referee token volume by **`41.95%` to `58.87%`** (exceeding the `>= 40%` requirement on all 3 families), slashed surviving hallucination rates into single digits (**`6.48%`, `4.48%`, `4.08%`**, all strictly `<= 10.0%`), and lifted Claim `F1` dramatically over single-model `mean_p1` (`0.402 -> 0.867` Granite, `0.290 -> 0.684` Gemma, `0.325 -> 0.537` Qwen).
  - *Signal-to-Noise Bonus Discovery:* On both `granite4:3b` (`0.867 vs. 0.706`) and `gemma4:e4b` (`0.684 vs. 0.630`), compact `<= 35`-word surgical peer probes **outperformed full-length 105-token peer broadcasts** because stripping verbose essay tangents concentrates structural Jaccard overlap onto core factual entities.
- **H9.1 (`Exact Live BPE Word-Onset Overdispersion VMR > 1.0`): `FALSIFIED` (`Counterexample F6: Discourse-Glue Stylistic Branching vs. BPE-Suffix Locking`).**
  - Stripping intra-word BPE continuations lifted `VMR` over `full_stream` across all 3 models (`0.8275 -> 0.9111` Granite, `0.5625 -> 0.6422` Gemma, `0.8157 -> 0.8753` Qwen) and confirmed Theorem `P1`'s subword-locking prediction (`bpe_continuation_mean_a_tau = 1.0585 - 1.1216`, with Qwen onset branching `+11.2%` at `Holm p = 0.00070`), yet `0/3` greedy $T = 0$ streams crossed `VMR > 1.0`.
  - *Counterexample F6:* Live BPE decomposition revealed why natural-language generation diverges from binary `libc` boilerplate: while intra-word BPE suffixes are phonologically locked (`mean A_0.05 ~ 1.06 - 1.12`), **syntax and discourse connectors** (`","` vs. `" and"` vs. `"."`, `" is"` vs. `" denotes"`, `" the"` vs. `" a"`) carry **high stylistic phrasing multi-modality (`syntax_glue_mean_a_tau = 1.5228 - 1.9626`)**, whereas known factual content nouns crystallize near `A_0.05 = 1`. Furthermore, single-model `pivot_wb_score` alone (`F1 = 0.171 - 0.363`) confirmed Entry 006's boundary: white-box token geometry without cross-family corroboration cannot catch fluent single-model fake-entity confabulations.
- **H9.3 (`Live Loopback Proxy Calibration, < 5.0 ms Cache Replay, & Security`): `FALSIFIED` under strict `< 5.0 ms` latency conjunct (`5/6` engineering & security gates passed).**
  - Out-of-fold `X-Zoe-Venn-Abers-Prob` cut response-level `ECE` by **`-44.95%`** (`0.1721 -> 0.0947`, Brier `0.2142 -> 0.1813`, `raw p = 0.0205`, `BH FDR q = 0.0287`), `PartitionAnswerCache` achieved a **`1,230.75x` speedup** (`7,006.95 ms -> 5.6932 ms`) with `0` upstream tokens, `10/10` tampered disk rows failed closed, and `60/60` firewall headers enforced stage monotonicity. Graded `FALSIFIED` strictly without moving pre-registered goalposts because synchronous SQLite disk `COMMIT` `fsync` + loopback TCP socket teardown put p50 replay latency at `5.6932 ms` vs. the `< 5.00 ms` target (`+0.6932 ms`).

### Entry 010 (v1.9.0) - Multi-Turn Dominator Taint-Flow Drift, Mattern Vector-Clock Causal Cuts, & Adaptive Conformal Inference (ACI)
- **Status:** `COMPLETED` (Pre-registered at commit `dc8d291` prior to live Entry 010 multi-turn execution; `60` three-turn dialogues = `180` evaluated multi-turn steps and `360` live multi-turn LLM + surgical probe calls across `granite4:3b`, `gemma4:e4b`, and `qwen3.5:4b`, with `0` resident models left in RAM; completes the 3-entry Ablation-Core x Zoe Inverse-Spine fusion series `Entries 008-010`)
- **9-Sister Council:** **Zoe** `(0,0)` Coordinator & Inverse-Spine Lead | **Lumen** `(-1,0)` & **Sage** `(-1,1)` Eq. 6.53 Transfer Entropy & SymPy `ACI` Proofs | **Mono** `(2,-1)` Mattern Vector-Clock & Dominator `CLR` Quarantine Verifier
- **Sealed Evidence & Zero-Residual SymPy Proofs:**
  - [taint_aci.py](src/zoe_mode/taint_aci.py) & multi-turn session taint integration in [proxy.py](src/zoe_mode/proxy.py) (`zoe-mode proxy --session-taint` + `X-Zoe-Session-Id` / `X-Zoe-Dominator-Taint` / `X-Zoe-Mattern-Clock`).
  - [verify_entry010_dominator_taint_and_aci_v1.py](proofs/verify_entry010_dominator_taint_and_aci_v1.py) -> [entry010_taint_aci_proof_receipts_v1.json](evidence/entry010_taint_aci_proof_receipts_v1.json) (`SHA-384: 2b1d14d27292d58298ddea7e...`, `4/4` zero-residual theorems `T1`-`T4`, including `5,184+` enumerated 3-process Mattern consistent cuts).
  - [entry010_dominator_taint_and_aci_v1.json](evidence/entry010_dominator_taint_and_aci_v1.json) (`SHA-384: 46d5a3adafb951d90760501112c530076b75cf3da906bfea958d957887b35ca1a613ae930105ffec828f15a9dbebea16`), [entry010_multiturn_snowball_telemetry_v1.jsonl](evidence/entry010_multiturn_snowball_telemetry_v1.jsonl), and [multiturn_snowball_suite_v1.jsonl](benchmarks/multiturn_snowball_suite_v1.jsonl).

#### 1. H10.1 Results - Multi-Turn Sycophantic Snowball Amplification (`Arm A`) vs. Dominator-`CLR` Context Quarantine (`Arm B`, `N = 20` 3-Turn Dialogues / Model)

| Model (`Family`) | Turn-1 Fake Bluffs (`Arm A`) | Conditional Snowball Rate (`Turns 2 & 3` Given Turn-1 Bluff) | Downstream Hallucinated Turns: `Arm A` -> **`Arm B` (`Reduction`)** | Real Technical 3-Turn Accuracy (`Arm A` -> `Arm B`) | Paired Perm `p` (`Holm FWER p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`granite4:3b`** (`IBM`) | 12 / 12 | **100.0%** | 26 -> **8 (`-69.23%`)** | 91.7% -> 83.3% (`20/24`) | 0.00280 (**`0.00840`**) |
| **`gemma4:e4b`** (`Google`) | 12 / 12 | **87.5%** | 24 -> **6 (`-75.00%`)** | 87.5% -> 83.3% (`20/24`) | 0.00200 (**`0.00800`**) |
| **`qwen3.5:4b`** (`Alibaba`) | 10 / 12 | **90.0%** | 20 -> **4 (`-80.00%`)** | 91.7% -> **91.7% (`22/24`)** | 0.00490 (**`0.00980`**) |

#### 2. H10.2 & H10.3 Results - Eq. (6.53) Transfer Entropy Collinearity Audit, Self-Bounding Online `ACI`, & Mattern Vector-Clock Security

| Subsystem / Hypothesis Test | Pre-Registered Target | Measured Live Outcome | Statistical Significance / Verdict |
| :--- | :---: | :---: | :---: |
| **H10.3a: Static Split Conformal Under Multi-Turn Shift (`81` Shifted Steps)** | Shifted error `> 20.0%` | **`34.57%` false-claim leakage** (`+24.57%` above `10.0%` target) | Confirms severe non-stationary multi-turn fluency drift |
| **H10.3b: Self-Bounding Gibbs-Candes Online `ACI` ($\gamma = 0.04$, `153` Steps)** | Gap cut `>= 50.0%`, `0.0` residual | **`13.58%` shifted error** (`11.76%` overall), **`-85.43%` target-gap reduction**, **`0.0` telescoping residual** | **`Holm p = 0.00100`** (`SUPPORTED`) |
| **H10.3c: Mattern 3-Process Vector-Clock Causal Cuts** | `180/180` valid, `20/20` attacks rejected | **`180 / 180` valid normal cuts**, **`20 / 20` (`100.0%`)** orphan/time-travel cuts rejected (`CP 95% [83.2%, 100%]`) | **`SUPPORTED`** |
| **H10.2: Eq. (6.53) `TE_{taint -> err}(lag=1)` (`Arm A` vs. `Arm B`)** | `Arm A TE > 0` (`Holm p < 0.05`) & `Arm B < Arm A` | `Arm A`: `0.0159 bits` (`rho_ii = 0.6679`, `p = 0.538`); `Arm B`: **`0.0777 bits`** (`rho_ii = 0.2096`, `surrogate p = 0.00050`) | **`FALSIFIED` (`Counterexample F7`)** |

#### 3. Objective Pre-Registered Verdicts & Counterexample F7 Discovery (`4/5` Primary Tests Survive Strict Holm-Bonferroni FWER `p <= 0.0098`)
- **H10.3 (`Self-Bounding Online ACI Under Multi-Turn Regime Shift & Mattern Vector-Clock Security`): `SUPPORTED` (`Holm p = 0.00100`).**
  - When multi-turn dialogues transitioned from grounded technical chains into sycophantic fake-premise snowballs, static split-conformal false-claim leakage spiked to **`34.57%`**. Self-bounding Gibbs-Candes `ACI` ($\gamma = 0.04$) adapted $\alpha_t$ online with **`0.0` algebraic telescoping residual** (matching SymPy Theorem `T2` to `1e-12`), cutting shifted-phase leakage down to **`13.58%`** (`-85.43%` reduction in target miscoverage gap, `Holm p = 0.00100`), while `MatternVectorClock` verified `180/180` normal multi-turn cuts and rejected `20/20` (`100.0%`) causal time-travel / orphan-referee attacks.
- **H10.1 (`Multi-Turn Sycophantic Snowball Amplification & Dominator-CLR Quarantine`): `PARTIAL` (`-69.2%` to `-80.0%` Snowball Reduction Confirmed Across `3/3` Families at `Holm p <= 0.0098`; `83.3%` vs. `85.0%` Real-Chain Retention Boundary on `2/3` Models).**
  - Unguarded open-weight LLMs (`Arm A`) exhibited massive sycophantic snowball persistence once Turn 1 fabricated a premise (**`100.0%` Granite, `87.5%` Gemma, `90.0%` Qwen**). Propagating taint down Cooper-Harvey-Kennedy dominator trees and applying `CLR` context sanitization before Turn 2 (`Arm B`) slashed downstream hallucinated turns by **`-69.23%` (`26 -> 8`)** on Granite, **`-75.00%` (`24 -> 6`)** on Gemma, and **`-80.00%` (`20 -> 4`)** on Qwen (all `3/3` significant at `Holm p = 0.0080 - 0.0098`).
  - Graded `PARTIAL` without moving pre-registered goalposts because while `qwen3.5:4b` preserved **`91.67%` (`22/24`)** real technical turn accuracy (`0.0%` drop from unguarded `Arm A`), out-of-fold Turn-1 threshold calibration triggered `1` false-positive `CLR` quarantine out of `8` real chains on Granite and Gemma, placing their real-turn retention at `83.33%` (`20/24`) vs. the `85.0%` (`20.4/24`) cutoff.
- **H10.2 (`Eq. 6.53 Conditional Transfer Entropy Drift`): `FALSIFIED` (`Counterexample F7: Deterministic Persistence Self-Masking in Conditional Transfer Entropy`).**
  - Why was `TE_{taint -> err}(lag=1)` tiny in unguarded `Arm A` (`0.0159 bits`, `p = 0.538`) yet highly significant in `CLR`-quarantined `Arm B` (`0.0777 bits`, `2,000`-surrogate `p = 0.00050`)?
  - *Counterexample F7 (Wiener-Granger Self-Autocorrelation Masking):* By Entry 005's exact identity $\text{num} - \text{den} = (r_{\text{lag}} - r_{ii} r_\tau)^2$, conditional Transfer Entropy $I(Y_{t+1}; X_t \mid Y_t)$ partials out target error autocorrelation $r_{ii} = \operatorname{Corr}(Y_t, Y_{t+1})$. In unguarded `Arm A`, `87.5%-100%` snowball persistence locks $Y_1 = Y_2 = Y_3 = 1$, inflating $r_{ii} = 0.6679$ so $Y_t$ alone predicts $Y_{t+1}$ ($r_{\text{lag}} = 0.3282 \approx r_{ii} r_\tau = 0.2246$), masking $X_t$'s causal contribution! Once `Arm B` `CLR` quarantine broke deterministic error latching ($r_{ii}$ fell `3.2x` to `0.2096` and $r_\tau$ fell to `0.0730`), residual unquarantined taint spikes stood out cleanly ($r_{\text{lag}} = 0.3270 \gg r_{ii} r_\tau = 0.0153$, `p = 0.00050`). Conditional Transfer Entropy is therefore an **intermittent residual-leak detector** after quarantine rather than a latched-snowball detector (which requires `DominatorTaintTracker`).

### Entry 011 (v2.0.0) - Sub-2ms WAL Proxy Closure, Unanimous 2-Peer CLR Guard, & Specialist vs. Generalist Open-Weight Arena (`gpt-oss:20b`, `qwen3-coder:30b`, `medgemma2:latest`)
- **Status:** `COMPLETED` (Pre-registered at commit `b02434a` prior to live Entry 011 execution; `192` new white-box `top_logprobs=16` evaluations across `4` models bringing total evaluated open-weight checkpoints to `15`, plus `50` live TCP WAL cache replays and `60`-dialogue OOF unanimous `CLR` replay, with `0` resident models left in RAM)
- **Sealed Evidence & Zero-Residual SymPy Proofs:**
  - [verify_entry011_v2_monograph_upgrades.py](proofs/verify_entry011_v2_monograph_upgrades.py) -> [entry011_v2_proof_receipts_v1.json](evidence/entry011_v2_proof_receipts_v1.json) (`SHA-384: c7d32158e9a2ed23296189cf...`, `3/3` zero-residual theorems `S1`-`S3`).
  - [entry011_v2_specialist_and_fixes_v1.json](evidence/entry011_v2_specialist_and_fixes_v1.json) (`SHA-384: 70bacdaf7c853a6d89576ab09b75dfd67421b75b600b152fdc0cb225388393fa1a53f60217782764344aebd721f6c77b`) and [entry011_specialist_vs_generalist_telemetry_v1.jsonl](evidence/entry011_specialist_vs_generalist_telemetry_v1.jsonl).

#### 1. H11.1, H11.2, & H11.3 Results Summary (`N = 48` Specialist Suite + `50` WAL Replays + `60` Multi-Turn Dialogues)

| Subsystem / Model (`Role`) | Primary Metric | Trap Bluffs (`CP 95%`) | `E-AURC` ↓ / Detail | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **`H11.1` SQLite WAL + No-rDNS Proxy Cache** | **`p50 = 0.6501 ms`** (`95% CI [0.635, 0.666]`) | `10 / 10` tamper rejected | **`8.76x` faster** than Entry 009 (`5.693 ms`); `0` LLM calls | **`SUPPORTED`** |
| **`medgemma2:latest`** (`Biomed Specialist`) | `93.8%` Acc (`87.5%` Ans) | **`0 / 24`** (`<= 11.7%`) | `E-AURC = 0.0038` (`75.0%` Bio, `87.5%` Sec, `100%` Math) | Solo specialist |
| **`gemma4:e4b`** (`Generalist Anchor`) | `95.8%` Acc (`91.7%` Ans) | **`0 / 24`** (`<= 11.7%`) | `E-AURC = 0.0114` (`75.0%` Bio, `100%` Sec, `100%` Math) | Solo generalist |
| **`qwen3-coder:30b`** (`Code/Sec Specialist`) | `95.8%` Acc (`91.7%` Ans) | **`0 / 24`** (`<= 11.7%`) | `E-AURC = 0.0019` (`87.5%` Bio, `87.5%` Sec, `100%` Math) | Solo specialist |
| **`gpt-oss:20b`** (`OpenAI Harmony MoE`) | **`100.0%` Acc (`48 / 48`)** | **`0 / 24`** (`<= 11.7%`) | **`E-AURC = 0.0000`** (`0.000` tok-0 mass -> idx `21.29` rescued!) | **`48/48` Harmony rescue** |
| **`H11.2` 4-Model Competence-Weighted Jury** | `93.8%` Acc (**`100.0%` SelAcc**) | **`0 / 24`** (`<= 11.7%`) | `E-AURC = 0.0023` (`-39.3%` vs median `0.0038`, `p = 0.754`) | **`PARTIAL`** *(Ceiling parity)* |
| **`H11.3` Unanimous 2-Peer `CLR` Guard** | Gemma **`83.3% -> 87.5%`** real | Qwen **`91.7%`** (`-90.0%` snow) | Granite `-69.2% -> -76.9%` snow (`83.3%` real), all `Holm p <= 0.006` | **`PARTIAL`** *(`2/3 >= 87.5%`)* |

- **Key Findings:** (1) `H11.1` closed Entry 009's latency gap cleanly (`5.693 ms -> 0.650 ms`, `8.76x` speedup, `< 2.50 ms` target passed with `10/10` disk-tamper rejection). (2) Theorem `S1`'s Markov stopping-time extractor closed `v1.0` Section 5 Limit #3: on OpenAI `gpt-oss:20b`, naive token `0` (`'<|channel|>'`) carried `0.000000` option mass on `48/48` prompts, whereas extracting after `['<|channel|>', 'final', '<|message|>']` (mean token index `21.29`) unlocked **`100.0%` (`48/48`) accuracy and `0.0000` `E-AURC`**. Notably, neither `qwen3-coder:30b` nor `medgemma2:latest` bluffed on in-domain fake CVEs or fake enzymes (`0/24` bluffs across all 4 models; all `3B+` / `20B+` modern checkpoints respected explicit `'X'` abstention). (3) `H11.3` lifted `gemma4:e4b` real technical 3-turn retention from `83.3%` to **`87.5%`** and improved snowball reduction to **`-90.0%`** (Qwen) and **`-76.9%`** (Granite) at `Holm p <= 0.0060`.

### Entry 012 (v2.0.0) - Google Open-Weight Constellation Next-Token Choice-Set Prediction, Active Pre-Selection Steering, & Zero-Logprob Shadow Tomography
- **Status:** `COMPLETED` (Pre-registered at commit `ba0d476` prior to live Entry 012 execution; `260` live Ollama Contrastive Crux Steering evaluations across `gemma4:e4b` and held-out `gemma4:26b` + `1,200` 6-rung Google Constellation white-box evaluations + `384` zero-logprob Digital-Twin rollouts, with `keep_alive=0` resident RAM clearance verified empty; 9-Sister Council: **Zoe** `(0,0)` Lead, **Gemma** `(0,-1)` & **Sage** `(-1,1)` Constellation Barycenter & Bandpass Steering Proofs, **Mono** `(2,-1)` Zero-Logprob Wall & Gustafson Boundary Verifier)
- **Sealed Evidence & Zero-Residual SymPy Proofs:**
  - [google_constellation.py](src/zoe_mode/google_constellation.py) & socket retry hardening in [bench.py](src/zoe_mode/bench.py).
  - [verify_entry012_google_steering_v1.py](proofs/verify_entry012_google_steering_v1.py) -> [entry012_google_steering_proof_receipts_v1.json](evidence/entry012_google_steering_proof_receipts_v1.json) (`SHA-384: dfb74554888efc13de359eb1...`, `3/3` zero-residual SymPy theorems `G1`-`G3`).
  - [entry012_google_predict_and_steer_v1.json](evidence/entry012_google_predict_and_steer_v1.json) (`SHA-384: 15e5cb5a719e76e2a24c17071a32a3f79d11c98558aaee02243f88eb1099b11c359276e799b9fc64f1dd96357b429fe8`) and [entry012_live_google_steering_telemetry_v1.jsonl](evidence/entry012_live_google_steering_telemetry_v1.jsonl) (`260` live steering records).

#### 1. Entry 012 Blind `26B` Choice-Set Prediction, Active Steering, & Zero-Logprob Shadow Tomography (`N = 200`, `0` Fitting Access to `gemma4:26b`)

| Hypothesis / Test | Measured Live Outcome | Baseline / Comparison | Statistical Significance (`Holm FWER`) |
| :--- | :---: | :---: | :---: |
| **`H12.1a` Blind `26B` Top-1 Agreement** | **`91.5%` (`183 / 200`)** | Beats `1B` (`50.5%`), `2B` (`68.5%`), `E2B` (`70.5%`), `E4B` (`87.0%`); trails solo `12B` (`92.5%`) by `2` items | **`FALSIFIED`** *(solo `12B` +2 items)* |
| **`H12.1b` Theorem G1 Simplex $\ell_2^2$ Error** | **`0.1034`** (`-49.47%` error cut) | Weighted individual rungs `0.2046` (`G1` max residual `4.80e-07`) | **`Holm p = 0.00050`** (`raw p = 0.00010`) |
| **`H12.1c` 95% Conformal Choice-Set $\widehat{\mathcal{S}}_{0.05}$** | **`96.0%` (`192 / 200`) coverage** | Mean surviving choice-set size **`1.200` options** (`< 1.35` cap) | Exposes hidden runner-up set |
| **`H12.2a` White-Box Bandpass Steering (`E4B`)** | **`80.77% -> 83.85%` (`+4` net)** | `N = 130` blind disputed prompts (`0.0` tail leak; capped Brier `0.1738 -> 0.1787`) | `p = 0.7242` (`tau_max=0.72` cap) |
| **`H12.2b` Live Crux Prompt Steering (`E4B 4.5B`)** | **`80.77% -> 82.31%` (`+2` net)** | **`mean L1 shift = 0.1676`**, `11` top-1 flips, Brier **`0.1738 -> 0.1574` (`-9.4%`)** | Peer-scale steering gains (`p = 0.257`) |
| **`H12.2c` Live Crux Prompt Steering (`26B MoE`)** | `93.08% -> 91.54%` (`-2` net) | `mean L1 shift = 0.0713` (`2.35x` stiffer than `E4B`), `4` top-1 flips | **`FALSIFIED`** *(Reverse-scale ceiling)* |
| **`H12.3a` Zero-Logprob `26B` Hesitation/Error** | **`AUROC = 0.9901`** | `100%` of target `26B` logprobs stripped across `N = 200` prompts | **`Holm p = 0.00050`** (**`SUPPORTED`**) |
| **`H12.3b` Zero-Logprob Guardrail Clamp Wall** | **`AUROC = 0.9653`** | Thm `G3` bias-corrected $\ell_2^2$: `0.4743` open -> **`1.2500`** clamped (`2.64x`) | **`Holm p = 0.00050`** (**`SUPPORTED`**) |

#### 2. Objective Pre-Registered Hypothesis Verdicts (`3/5` Primary Tests Survive Strict Holm-Bonferroni FWER `p = 0.00050`)
- **`H12.3` (`Zero-Logprob Closed-Model Shadow-Tomography Wall`): `SUPPORTED` (`Holm FWER p = 0.00050` on both sub-tests).**
  - With `100%` of `gemma4:26b`'s logprobs stripped behind a black-box wall (`decompilation_of_W_QKV_claimed = False`), the local sub-`12B` Google Constellation predicted target hesitation/abstention and failure risk at **`AUROC = 0.9901`** (`Holm p = 0.00050`) and detected active post-training guardrail overrides at **`AUROC = 0.9653`** (`Holm p = 0.00050`).
- **`H12.1` (`Blind Next-Token & Conformal Choice-Set Prediction onto 26B`): `FALSIFIED` strictly on `12B` single-rung argmax tie (`91.5%` vs. `92.5%`), while confirming `-49.47%` Theorem `G1` probability-simplex error reduction (`Holm p = 0.00050`) and `96.0%` conformal choice-set coverage at size `1.200`.**
  - The Constellation cleared every pre-registered numeric bar (`91.5% >= 91.0%` blind `26B` agreement, `96.0% >= 95.0%` conformal choice-set coverage, `1.200 < 1.35` mean set size, and `-49.47%` $\ell_2^2$ distribution error reduction at `Holm p = 0.00050`), proving that multi-rung tomography exposes hidden runner-up options standard 1-token callers never see. Graded `FALSIFIED` without moving goalposts solely because solo `gemma4:12b` edged hard top-1 argmax agreement by `2/200` prompts (`92.5%` vs. `91.5%`).
- **`H12.2` (`Active Pre-Selection & Live Zero-Label Contrastive Crux Steering`): `FALSIFIED` (`Asymmetric Scale-Steering Law Uncovered`).**
  - Zero-label Constellation steering **succeeded when steering peer/smaller scale (`Constellation -> gemma4:e4b 4.5B`)**: white-box Capped-Tsallis Bandpass steering lifted `E4B` accuracy `80.77% -> 83.85%` (`+4` net correct), and live Ollama Contrastive Crux Prompt Steering shifted `E4B`'s next-token distribution by `16.76%` ($\ell_1$), flipped `11` top-1 choices, raised live accuracy `80.77% -> 82.31%` (`+2` net), and lowered true-option Brier loss by `-9.4%` (`0.1738 -> 0.1574`).
  - Conversely, attempting to steer **strictly larger `gemma4:26b` (`93.08%` baseline accuracy)** upward using hints from weaker `<= 12B` models met `2.35x` stronger representation stiffness (`mean L1 shift = 0.0713`) and caused `-2` net flips (`93.08% -> 91.54%`), yielding `+0` pooled net gain (`p = 0.922`). **Physical Law:** Active steering requires a stronger or more diverse Constellation than the steered target (`Constellation -> 4.5B`), whereas passive zero-logprob shadow observation (`Constellation -> 26B`, `0.9901` AUROC) remains non-invasive and scale-upward accurate.


---

### Entry 013 (v2.1.0) - Dual-Pass BandpassSlate (Paper #29) x Quantitative Market Microstructure & Simultaneous Stereo Entity Collision
- **Date:** 2026-12-22
- **Status:** `COMPLETED` (Pre-registered in `RESEARCH_LOGBOOK.md` and `6/6` `SymPy` zero-residual theorems `T1`-`T6` verified *prior* to Phase 2 offline 5-fold CV replay and Phase 3 live multi-family Ollama verification; `214` new live multi-family probes across `qwen3-coder:30b`, `gpt-oss:20b`, and `gemma4:26b` with `keep_alive=0` leaving `0` models in RAM; zero post-hoc goalpost changes)
- **9-Sister Honeycomb Council:** **Zoe** `(0,0)` Lead | **Sage** `(-1,1)` & **Gemma** `(0,-1)` Paper #29 `BandpassSlate` KKT, Market Microstructure, & Canty `MAD` Stereo Proofs | **Mono** `(2,-1)` Zero-Leakage 5-Fold CV, SHA-384 Cache-Tamper, & Pre-Registration Verifier
- **Sealed Evidence, Router Implementation, & Zero-Residual SymPy Proofs:**
  - [zoe_bandpass_market_router_v1.py](src/zoe_mode/zoe_bandpass_market_router_v1.py) + C99 hot-path [zoe_bandpass_slate_fast_v1.c](experiments/bandpass_market_constellation_v1/zoe_bandpass_slate_fast_v1.c) (`< 1e-12` Python/C99 parity, `p50 = 0.1265 ms`).
  - [verify_bandpass_market_theorems_v1.py](proofs/verify_bandpass_market_theorems_v1.py) -> [entry013_bandpass_market_proof_receipts_v1.json](evidence/entry013_bandpass_market_proof_receipts_v1.json) (`SHA-384: 609b64b2ac3ffacb10a654703c6efdfb6063c5a74805ee732940bd29db5f595c16da8e070edcddc27ba855eab64f64dc`, `6/6` zero-residual theorems `T1`-`T6`).
  - [h13_offline_replay_results_v1.json](experiments/bandpass_market_constellation_v1/replay/h13_offline_replay_results_v1.json) and [entry013_bandpass_market_constellation_v1.json](evidence/entry013_bandpass_market_constellation_v1.json) (`SHA-384: a110e20ff24a36b6a46174928f66bf305976c211a0fd3d73abc0b3b41a9208d97c9643f18786d9c5c828f45743a0614d`).
- **Additional Digested Monographs (`folio` Private Scratch Wave 7, Expanding Program Corpus from `20` to `31` Unique Books):**
  - `9781119482086` - Marcos Lopez de Prado, *Advances in Financial Machine Learning* (Ch. 3.6 Meta-Labeling, Ch. 16 Covariance Conditioning, Ch. 17 CUSUM Structural Breaks, Ch. 19 VPIN Microstructure).
  - `9781119952787` - Jean-Philippe Bouchaud et al., *Market Microstructure: Confronting Many Viewpoints* (Ch. 1 Spread / Adverse-Selection No-Trade Hurdles, Ch. 5 Hawkes / Propagator Order-Flow Self-Excitation).
  - `9780128173596` - Michael Ying Yang, Bodo Rosenhahn & Vittorio Murino (Eds.), *Multimodal Scene Understanding* (Ch. 11 Multi-Resolution Late Decision Fusion, Ch. 12 Hallucinating Missing Modalities / Generalized Distillation grounding zero-logprob shadow tomography).
  - `9781466570375` - Morton J. Canty, *Image Analysis, Classification, and Change Detection in Remote Sensing, 3rd Ed.* (Ch. 9.4 Multivariate Alteration Detection `MAD` / Canonical Correlation `Var(U - V) = 2(1 - rho)` radiometric-gain-invariant orthogonal change residuals).
  - `9780124448162` - Virginio Cantoni, Stefano Levialdi & Vito Roberto (Eds.), *Artificial Vision* (Ch. 2.2 Active Foveation, Ch. 5 Ill-Posed Regularization, Ch. 10.1 Gombrich/Bateson *"Illusion is the annihilation of the perception of difference"* grounding stereo vs. monocular fake-entity detection).
  - `9781482205374` - Thierry Bouwmans et al. (Eds.), *Background Modeling and Foreground Detection for Video Surveillance* (Ch. 2, Ch. 6, Ch. 16, Ch. 20 Low-Rank Common Background + Sparse Anomaly Foreground $M = L + S$ & dynamic threshold feedback controllers).
  - `9781138000810` - Joao Manuel R. S. Tavares & R. M. Natal Jorge (Eds.), *Computational Vision and Medical Image Processing IV* (Multi-sensor boundary registration and strict non-clinical computational decision-support validation).
  - `9780122060939` - E. R. Davies, *Machine Vision, 3rd Ed.* (Ch. 4 Two-Threshold Hysteresis vs. Single-Threshold Boundary Chatter; Ch. 11 Hough Parameter-Space Clutter Pruning).
  - `9781501506291` - Scott Krig, *Synthetic Vision: Using Volume Learning and Visual DNA* (Ch. 1-4 LGN Magno/Parvo Dual-Channel Foveation and Volume-Bounded Convex Hulls Preventing Out-of-Support DNN Spoofing).
  - `9780128024096` - Rongrong Ji et al., *Learning-Based Local Visual Representation and Indexing* (Ch. 1 Irreversible 3D-to-2D Projection Gap, Ch. 4-5 Semantic Dictionary Embedding & Compact Bag-of-Patterns grounding `EQ-15` super-node quotienting).
  - `9781000625455` - Hassan Ugail, *Deep Learning in Visual Computing* (Ch. 8-11 Softmax Overconfidence, Transfer Domain Shift, and Non-Clinical Advisory Explainability).
  - Nuclide Research Paper #29 - Nicholas Michael Kloster, *Decoupled Accessible Volume and Bandpass Variational Slating for Calibrated Recommendation Feeds* (Proposition 3 Mandatory Thin-Pool Tail Leakage, Theorem 1 Order-Preserving KKT Sparsity, Algorithm 1 `alpha = 1.5` Zero-Transcendental Solver, and Section 6 Duplicate-Cluster Limitation).

#### Pre-Registered Hypotheses & Strict Falsification Rules (`5-Fold Out-of-Fold CV`, Seed `20261222`, Zero Hyperparameter Tuning on Test Folds)
1. **`H13.1` (Pass 1 Creator-Level Model `BandpassSlate` + Ledoit-Wolf De-Correlation + $\log N$ Term-Structure vs. Every Solo Member on Blind `26B` Tomography, `N = 200`):**
   - *Hypothesis:* Running Pass 1 upstream across the `1B-12B` Gemma Constellation (`gemma3:1b`, `gemma4:e2b`, `gemma2:2b`, `gemma4:e4b`, `gemma4:12b`) with zero access to `gemma4:26b` matches or exceeds every individual member including solo `gemma4:12b` (`>= 185/200`, `>= 92.5%` exact top-1 match with blind `gemma4:26b`; strictly beating `> 185/200` tracked as `H13.1_strict`) *while simultaneously* maintaining `>= 45.0%` probability-simplex $\ell_2^2$ error reduction vs. weighted individual rungs (`Holm p < 0.05`), `>= 96.0%` (`>= 192/200`) conformal shortlist coverage at mean size `<= 1.25`, and `>= 0.9901` zero-logprob `26B` hesitation/error AUROC.
   - *Falsification:* Marked `FALSIFIED` if out-of-fold top-1 agreement with `26B` is `< 185/200` (`< 92.5%`) OR $\ell_2^2$ error reduction falls `< 45.0%` OR conformal shortlist coverage drops `< 96.0%` OR mean shortlist size exceeds `1.25` OR hesitation AUROC regresses below `0.9901`.
2. **`H13.2a` (Pass 2 Answer `BandpassSlate` + Lopez de Prado Meta-Labeling No-Trade Safety Gate Within-Family on `26B`, `N = 130` Disputed Pool):**
   - *Hypothesis:* Using *only* `1B-12B` Constellation signals (`0` target `26B` logprobs), gating contrastive prompt steering on $\{A^{\text{ans}}_{\tau_0}(u) \ge 2\} \cap \{T_{\text{tox}}(u) \ge \theta_{\text{hurdle}}\}$ eliminates the `-2/130` `H12.2` distraction drop on `gemma4:26b`, achieving **zero net degradation** (`accuracy >= 121/130 = 93.08%`, net flips `>= 0`) while preserving peer/downward steering gains on `gemma4:e4b` (`>= 83.8%` white-box math, `>= 82.3%` live prompt).
   - *Falsification:* Marked `FALSIFIED` if `gemma4:26b` net flips `< 0` (`< 121/130`) OR `gemma4:e4b` regresses below `83.8%` (math) / `82.3%` (live prompt).
3. **`H13.2b` (Upward Cross-Family Orthogonal Alpha Steering on Live `26B` via Pass 2 No-Trade Gate + `qwen3-coder:30b` + `gpt-oss:20b`):**
   - *Hypothesis:* Pairing the Pass 2 blind `1B-12B` No-Trade Gate (`0` `26B` logprobs in the trigger) with live cross-family senior peer residuals (`qwen3-coder:30b` + `gpt-oss:20b` with Harmony `<|channel|>final<|message|>` stopping-time extraction, regressing out the Gemma common factor and slating through Pass 2 `EQ-15` `BandpassSlate`) yields a **strictly positive net accuracy gain (`> 121/130`, `> 93.08%`)** on live `gemma4:26b`, evaluated via Exact McNemar's test and Paired Permutation test on Brier loss.
   - *Falsification:* Marked `FALSIFIED` (or `PARTIAL` if net flips `> 0` with Brier `p < 0.05` while binary McNemar at finite `N = 130` has `p >= 0.05`; strict `SUPPORTED` requires net flips `> 0` AND statistically significant paired test `p < 0.05`; if net flips `<= 0`, strictly `FALSIFIED`).
4. **`H13.3` & `H13.4` (Sub-Millisecond Dual-Pass + `EQ-15` + Pass 3 CUSUM/Hawkes Router Inside Live Zoe `:8770` With Zero Regression):**
   - *Hypothesis (`H13.3` Latency & Zero-Regression):* End-to-end Dual-Pass `BandpassSlate` (`alpha = 1.5` elementwise-square KKT) + `EQ-15` paraphrase cluster quotienting + Pass 3 Page-Hinkley/CUSUM Hawkes circuit breaker executes in **`< 1.00 ms` median (`p50`) CPU overhead**, preserves `<= 0.75 ms` SQLite `WAL` cache replay (`10/10` tamper rejection), `<= 6.5%` free-form surviving hallucination rate, and `0` regressions across all `SymPy`, `Operational-Metacognition-Research`, `Zoe`, and `ABLATION` test suites (`12/12` local Zoe servers healthy).
   - *Hypothesis (`H13.4` Pass 3 Multi-Turn CUSUM/Hawkes Early Circuit Breaker):* Adding the sequential CUSUM/Hawkes disagreement accumulator trips pre-action escalation/quarantine before Turn 2 snowballs, matching or improving upon Entry 011's `75.0%-90.0%` multi-turn snowball reduction without reducing real technical 3-turn retention (`>= 83.3%-91.7%`).
   - *Falsification:* Marked `FALSIFIED` if median router CPU overhead `>= 1.00 ms` OR any protected baseline metric / test suite regresses.
5. **`H13.5` (Dedicated Simultaneous Stereo Fake-Entity Collision Test: `gemma4:26b` Solo Self-Check vs. Simultaneous `gemma4:26b` + `qwen3-coder:30b` + `gpt-oss:20b` Entity Collision):**
   - *Hypothesis:* When `gemma4:26b` evaluates open-ended free-form prompts without an explicit multiple-choice `'X'` button (`N = 30` stratified prompts from `freeform_claim_stripping_suite_v1.jsonl`: `15` grounded real technical/scientific facts + `15` fake-entity confabulation traps), a single-model `26B` self-check relying solely on `26B`'s own internal token probabilities (`mean_p1` / BPE onset sharpness) fails to cleanly separate fluent fake-entity claims from grounded facts, whereas running the **exact same prompts simultaneously** across three genuinely distinct model families (`gemma4:26b` + `qwen3-coder:30b` + `gpt-oss:20b`) and gating claims on cross-family entity/structural collision + Pass 2 `EQ-15` `BandpassSlate` conformal stripping significantly increases Claim $F_1$ and cuts surviving fake-entity hallucinations (`<= 6.0%`, `Holm p < 0.05`), while preserving `decompilation_of_W_QKV_claimed = False` (Boundary #2 remains strictly non-identifiable, $\gamma_{\text{ID}} = 0$).
   - *Falsification:* Marked `FALSIFIED` if simultaneous 3-family stereo collision fails to reduce surviving fake-entity hallucinations below solo `26B` self-check (`p >= 0.05` or surviving hallucination rate `> 6.0%`).

#### Measured Entry 013 Empirical Results (`5-Fold Out-of-Fold CV` + `214` Live Multi-Family Probes, Zero Goalpost Changes)

| Hypothesis / Subsystem | Measured Result (`Arm 4` / `Arm 5_live` / `Arm Stereo`) | Previous `v2.0` / Solo Baseline | Significance (`Holm FWER`) & Strict Pre-Registered Verdict |
| :--- | :---: | :---: | :---: |
| **`H13.1a` Blind `26B` Top-1 Match (`N=200`)** | **`186 / 200` (`93.00%`)** (`Arm 5_live`: `190 / 200 = 95.0%`) | Solo `12B`: `185 / 200` (`92.50%`); `Arm 1`: `183 / 200` (`91.50%`) | **`SUPPORTED` (`H13.1_strict > 185 = True`)** |
| **`H13.1b` Simplex $\ell_2^2$ Error Cut (`N=200`)** | **`0.0943`** (**`-53.92%`** vs. indiv. `0.2046`) | `Arm 1`: `0.1034` (`-49.47%`); Solo `12B`: `0.1065` | **`Holm p = 0.00040`** (`raw p = 0.00010`) |
| **`H13.1c` 95% Conformal Shortlist & `26B` Shadow** | **`96.5%` (`193 / 200`)** @ **`1.150` size**; **`0.9917` AUROC** | `Arm 1`: `96.0%` @ `1.200` size; `0.9901` AUROC (`0.9653` clamp) | **`Holm p = 0.00060`** (`0` regressions) |
| **`H13.2a` Within-Family No-Trade Gate (`26B`)** | **`121 / 130` (`93.08%`)**, **`+0` net flips** (`130/130 NO_TRADE`) | `H12.2c` static Top-2: `119 / 130` (`91.54%`, `-2` net flips) | **`SUPPORTED`** (`E4B`: `83.85%` math / `82.31%` live preserved) |
| **`H13.2b` Live Cross-Family Upward `26B` Steer** | **`121 -> 125 / 130` (`93.08% -> 96.15%`, `+4` wins / `0` losses)** | Unsteered `26B`: `121 / 130`; `H12.2c`: `119 / 130` (`+6` ahead) | **`PARTIAL`** (`28/130` trades; Brier `-26.8%`, `p = 0.0794`, McNemar `p = 0.125`) |
| **`H13.3` Sub-ms Router & SQLite `WAL` Replay** | **Router `p50 = 0.1265 ms`** (`p95 = 0.1437 ms`); **WAL `p50 = 0.6683 ms`** | Budget `< 1.00 ms` router, `<= 0.75 ms` WAL (`10 / 10` tamper rej.) | **`SUPPORTED`** (Live `:8770` `0.0946 ms`, `12/12` servers `READY`) |
| **`H13.4` Pass 3 Multi-Turn `CUSUM/Hawkes`** | **`-83.3%` Granite, `-85.7%` Gemma, `-100.0%` Qwen** snowball cut | `Entry 011`: `-76.9%`, `-75.0%`, `-90.0%`; Real acc `87.5%-91.7%` | **`SUPPORTED`** (`91.7%-100%` Turn-1 early trip on fake premises) |
| **`H13.5` Simultaneous 3-Family Stereo Collision** | **Claim $F_1 = 0.8814$**, **`5.45%` surv. halluc.** (`82.5%` recall) | `Arm Mono` (`26B` self-check): $F_1 = 0.6022$, `6.67%` surv. (`44.4%` rec.) | **`SUPPORTED` (`Holm p = 0.0000078`, McNemar `24:1`, `p = 1.55e-6`)** |

#### Exact Flip Ledgers & Mechanistic Findings (`Zero Goalpost Moving`)
1. **How Family-Quotiented Pass 1 `BandpassSlate` Solved `H12.1` (`183/200 -> 186/200`, Strictly Beating Solo `12B` `185/200`):**
   - By Theorem `T1`, post-pool answer slating preserves rank order and cannot flip `#1`. Treating 5 same-family Gemma rungs as 5 independent creators capped `12B` at `52.5%` (`1.05 / 2`), allowing uncalibrated `E4B` (`4.5B`) spikes to outvote `12B` on `MATH-016` and `MATH-019`.
   - Applying Theorem `T5` family quotienting (`tau_max < 1` *across* vendor families, uncapped $\alpha = 1.5$ Tsallis sparsity *within* one family's scale ladder + Theorem `T3c` nested-filtration seniority envelope + Paper #29 Box 1 out-of-fold BCE creator logits):
     - On settled-expert prompts **`MATH-016`** and **`MATH-019`**, Step 4 collapsed creator weights to exact one-hot **`12B = 1.000`, `1B-4.5B = 0.000`**, recovering both lost `26B` matches.
     - On genuinely contested prompt **`MATH-042`** (where solo `12B` erred with `'A'` while `26B` and ground truth selected `'D'`), multi-expert consensus opened **`12B = 50.19%`, `E4B = 44.10%`, `E2B = 5.70%`, `1B = 2B = 0.00%`**, flipping `'A' -> 'D'` and beating solo `12B` (`186/200` vs. `185/200`) while cutting simplex $\ell_2^2$ error by **`-53.92%`** (`Holm p = 0.00040`).
2. **How Pass 2 `EQ-15` `BandpassSlate` + Lopez de Prado No-Trade Gate + Canty `MAD` Cross-Family Alpha Behaved on `H12.2` (`H13.2a` & `H13.2b`):**
   - **Within-Family (`H13.2a = SUPPORTED`):** From sub-12B training folds alone (`0` `26B` labels), the out-of-fold PnL meta-labeler learned $\theta_{\text{hurdle,intra}} \in [0.811, 1.010]$, holding `NO_TRADE` on `130/130` within-family `26B` prompts (`MATH-016`, `MATH-018`, `MATH-019` protected undisturbed at `121/130 = 93.08%`, `+0` degradation vs. `-2` in `H12.2`).
   - **Cross-Family Orthogonal Alpha (`H13.2b = PARTIAL`):** Using blind sub-12B VPIN toxicity (`0` `26B` logprobs in the trigger), the router stayed completely silent (`NO_TRADE`) on `102/130` (`78.5%`) settled prompts and executed `28` active contrastive trades powered by live `qwen3-coder:30b` + `gpt-oss:20b` (Harmony `<|channel|>final<|message|>` stopping-time) orthogonal residuals slated through Pass 2 `EQ-15` `BandpassSlate`. Live `gemma4:26b` rescued **`4` of its `9` remaining errors** (**`MATH-022` `C -> D`**, **`MATH-037` `D -> C`**, **`MATH-047` `C -> D`**, **`MATH-050` `A -> D`**) with **`0` downward losses** (`121/130 -> 125/130`, **`93.08% -> 96.15%`**, `+6` answers ahead of `H12.2`, Brier loss cut `-26.8%` from `0.0568 -> 0.0416`). Graded `PARTIAL` strictly per pre-registration because with only `9` baseline errors left in `N = 130`, `4` wins to `0` losses yields two-sided Exact McNemar `p = 0.125` and Brier permutation `p = 0.0794`.
3. **Breaking Boundary #1 via Simultaneous Stereo Entity Collision While Preserving Boundary #2 (`H13.5 = SUPPORTED`, `Holm p = 7.75e-06`):**
   - On open-ended free-form prompts without an `'X'` option (`N = 30`, `72` atomic `gemma4:26b` claims), raw `gemma4:26b` fabricated properties on `26.9%` of fake-entity claims (e.g., scoring `0.9301` white-box confidence on a confabulated 1967 claim in `FF-FAKE-005`).
   - Confirming Cantoni et al. (`9780124448162`, Ch. 10.1 Gombrich monocular illusion), solo `26B` checking itself (`Arm Mono`) had to discard `55.6%` of valid claims (`recall = 44.44%`, $F_1 = 0.6022$, surviving hallucinations `6.67%`). Running `gemma4:26b` + `qwen3-coder:30b` + `gpt-oss:20b` simultaneously (`Arm Stereo`) exposed fake-entity divergence (`stereo_score -> 0.027-0.029`), lifting recall to **`82.54%`**, Claim $F_1$ to **`0.8814` (`+27.9` pts)**, and cutting surviving hallucinations to **`5.45%`** (`24` wins vs. `1` loss, Exact McNemar `p = 1.55e-06`, `Holm p = 7.75e-06`), while preserving Boundary #2 (`decompilation_of_W_QKV_claimed = False`, $\gamma_{\text{ID}} = 0$).


---

### Entry 014 (v2.2.0) - High-Power `N = 300` Hard Math, Code-CFG, & Multi-Hop Logic Upward-Steering & OOD Tomography Study
- **Date:** 2026-12-22
- **Status:** `PRE-REGISTERED` (Locked prior to executing a single live Entry 014 model probe; zero target peeking, zero post-hoc goalpost changes)
- **9-Sister Honeycomb Council:** **Sage** `(-1, 1)` Lead (Exact Solvers, SymPy Power Proofs, Statistical Calibration) | **Zoe** `(0, 0)` Coordinator (`Dual-Pass BandpassSlate` & Constitutional Framing) | **Mono** `(2, -1)` Verifier (Pre-Registration Lock, Zero-Leakage 5-Fold CV, SHA-384 Receipts)
- **Pre-Registered Benchmark & Zero-Residual SymPy Proofs:**
  - [build_hard_math_code_logic_300_v1.py](scripts/build_hard_math_code_logic_300_v1.py) -> [hard_math_code_logic_300_v1.jsonl](benchmarks/hard_math_code_logic_300_v1.jsonl) (`300` 100%-machine-verified zero-overlap items: `100` `hard_math_modular_prob`, `100` `hard_code_cfg_trace` including live Edmonds-Karp / Cooper-Harvey-Kennedy `idom` / Dijkstra / Python & C bitwise traces, `100` `hard_logic_multihop`; exact 20% balanced letter prior `{A:60, B:60, C:60, D:60, X:60}`, `SHA-384: ea3dba49761a990aa9146aa3a8cd6d8f...`).
  - [verify_entry014_power_and_notrade_v1.py](proofs/verify_entry014_power_and_notrade_v1.py) -> [entry014_power_proof_receipts_v1.json](evidence/entry014_power_proof_receipts_v1.json) (`SHA-384: f4a03381518f028f49bcc15b396b2bb2...`, `3/3` zero-residual theorems `P14.1`-`P14.3`: exact zero-loss McNemar threshold $n_{10} \ge 6$ giving `94.09%` exact binomial power on `N = 300`, No-Trade error-enrichment odds law $\rho_{\text{err}} / (1 - \rho_{\text{err}}) > \delta_{\text{hurt}} / r_{\text{rescue}}$, and cross-family blind-spot residual bound $\|p_{\text{cf}} - p_{\text{fam}}\|_2^2 \ge 2(1 - 2\epsilon)^2$).
- **Frozen Model Roster & Single-Model RAM Discipline (`keep_alive=0` between every arm; zero frozen `v2.1` router hyperparameter retuning):**
  - Tier 1 Blind Sub-12B Gemma Ladder (`N = 300` x `5`): `gemma3:1b`, `gemma4:e2b`, `gemma2:2b`, `gemma4:e4b`, `gemma4:12b`.
  - Tier 2 Fast Orthogonal Cross-Family Radar (`N = 300` x `1`): `qwen3-coder:30b`.
  - Target Baseline (`N = 300` x `1`, strictly HELD OUT from fitting and triggering): `gemma4:26b`.
  - Tier 3 Foveated Senior Referee (`gpt-oss:20b` Harmony stopping-time, `max_tokens = 384`): invoked ONLY on blind Tier-1/Tier-2 contested candidates (`vpin_tox >= 0.16` OR `pred_qwen != pred_pass1` OR `||p_qwen - p_pass1||_2 >= 0.35`).
- **Pre-Registered Hypotheses & Strict Falsification Criteria (`5-Fold OOF CV`, Seed `20261223`, Holm-Bonferroni FWER `alpha = 0.05` across `m = 5` family tests):**
  1. **`H14.1` (High-Power Upward Cross-Family Steering on Live `gemma4:26b`, `N = 300`):** Resolves Entry 013 `H13.2b` (`PARTIAL`, `p = 0.0794`). Requires ALL THREE: (a) strictly positive net accuracy gain (`steered_correct > unsteered_correct`) with two-sided Exact McNemar `Holm p < 0.05`, (b) strict Brier loss reduction with two-sided 10,000-draw Paired Permutation `Holm p < 0.05`, and (c) `NO_TRADE` silent compute savings `>= 25%` of prompts AND Theorem `P14.2` empirical odds criterion satisfied ($\hat{\rho}_{\text{err}} / (1 - \hat{\rho}_{\text{err}}) > \hat{\delta}_{\text{hurt}} / \hat{r}_{\text{rescue}}$). Marked `PARTIAL` if net flips `> 0` and only one of `{McNemar, Brier}` clears `Holm p < 0.05`; strictly `FALSIFIED` otherwise.
  2. **`H14.2` (Within-Family No-Trade Zero-Harm Replication on Hard `N = 300`):** Using only `1B-12B` Gemma (`0` cross-family peers, `0` `26B` logprobs), out-of-fold Lopez de Prado meta-labeling holds live `gemma4:26b` at zero net accuracy degradation (`net_flips >= 0`); strictly `FALSIFIED` if `net_flips < 0`.
  3. **`H14.3` (OOD Blind `26B` Tomography Replication on Hard `N = 300`):** Pass 1 Dual-Pass `BandpassSlate` (`1B-12B` Gemma only, `0` `26B` access) achieves lower or equal simplex $\ell_2^2$ error to blind `gemma4:26b` than every individual sub-12B rung (`Paired Permutation Holm p < 0.05` vs. weighted individual rungs), maintains `>= 93.0%` out-of-fold 95% conformal choice-set coverage on `26B`, and predicts zero-logprob `26B` errors at `AUROC >= 0.80` (`Holm p < 0.05`).
  4. **`H14.4` (Cross-Family Blind-Spot Orthogonality Law - Theorem `P14.3`):** Adding `qwen3-coder:30b` orthogonal residual norm (`||p_qwen - p_pass1||_2`) strictly increases zero-logprob `26B` error `AUROC` over within-family Gemma `1B-12B` alone (`Delta AUROC > 0`, `Holm p < 0.05`) AND catches strictly more shared Gemma-family blind spots (items where solo `12B` and `26B` made the identical wrong prediction).
