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

## Planned Research Roadmap (Upcoming Entries)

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

### Entry 007 (v1.6.0) - Architectural Mechanism Study: Sparse MoE, Logit Soft-Capping, and Non-Transformer Recurrence
- **Status:** `PRE-REGISTERED` (Pending Entry 006 `task-830` `180/180` completion & SHA-384 seal)
- **Prerequisite & RAM Discipline:** Confirm `task-830` completion (`granite4:3b`, `gemma4:e4b`, `qwen3.5:4b` = `180/180`) and enforce single-model resident RAM clearance on our `30 GB` host ceiling by unloading prior Ollama runners via `keep_alive=0` between arms before loading `gemma4:26b` (`18 GB`).
- **Pre-Registered Hypotheses & Falsification Rules:**
  1. **H7.1 (Sparse MoE vs. Dense Intra-Family Calibration & Blind-Spot Decorrelation: `gemma4:26b` 26B-A4B vs. `gemma4:12b` Dense):**
     - *Hypothesis:* Sparse expert routing (`8/128` routed + `1` shared active, `3.8B` active parameters) reduces correlated error overlap (`ErrJaccard`) relative to dense intra-family scaling (`gemma4:e4b` vs. `gemma4:12b`, `0.4333` in Entry 004) and improves blind 5-fold Out-of-Fold Venn-Abers Brier Skill Score (`VA-BSS`) without degrading `E-AURC`, while testing whether router-boundary discontinuities widen `A_tau(p) >= 2` dispersion on ambiguous prompts.
     - *Falsification:* Rejected if paired permutation test (`B = 10,000`, Holm-Bonferroni FWER `alpha = 0.05`) shows `Delta VA-BSS <= 0` AND `ErrJaccard(gemma4:26b, gemma4:12b)` is indistinguishable from dense intra-family `ErrJaccard` (`>= 0.4333`).
  2. **H7.2 (Logit Soft-Capping vs. Entry 005 Ceiling Saturation Counterexample F4: `gemma2:2b` / `gemma2:9b` vs. `gemma4:e2b`):**
     - *Hypothesis:* Gemma 2's architectural soft-capping (`attn_logit_softcapping = 50.0`, `final_logit_softcapping = 30.0`) mitigates the `p1 -> 1.0` probability-ceiling collapse observed in Entry 005 (`gemma4:e2b`: Vasicek `h = -1.220 bits`, `eta_Gauss = 0.0284`), shifting Vasicek differential entropy `h(X)` upward and increasing raw (pre-VA) Brier Skill Score.
     - *Algebraic Control Sub-Arm (Isolating `c = 30.0` Ceiling Trap):* Because `final_logit_softcapping = 30.0` alone still admits `1 - p1 ~ exp(-30) ~ 9.36e-14` in float32 (still allowing `p1 > 0.999999999`), evaluate both native `gemma2:2b`/`9b` AND zero-cost post-hoc `c * tanh(z / c)` sweeps (`c in {30.0, 10.0, 5.0, 2.5}`) on raw `top_logprobs` to separate learned upstream attention/RMSNorm regularization from pure output-layer `tanh` clamping.
     - *Falsification:* Rejected if native `gemma2:2b` still exhibits `h(X) < -0.50 bits` with median `p1 > 0.9995` on incorrect predictions (`Murphy Reliability` unimproved vs. `gemma4:e2b`).
  3. **H7.3 (Computational Mechanism Diversity vs. Vendor-Only Transformer Diversity: `RecurrentGemma` Griffin RG-LRU + `Nemotron` Mamba-Hybrid + `gemma4:26b` MoE + `ministral-3:8b` Dense):**
     - *Runtime Parity Gate:* Verify `recurrentgemma-2b-it` / `9b-it` logit parity (FP16 SafeTensors vs. GGUF on `N = 10` canary items, context `<= 1,024` tokens) prior to full benchmark execution. Pre-registered fallback if GGUF RG-LRU fails parity: `google/recurrentgemma-2b-it` via local Python `transformers` white-box forward pass (or `T5Gemma 2` bidirectional encoder-decoder as the non-causal-decoder arm).
     - *Hypothesis:* A 4-mechanism heterogeneous ensemble (Dense Attention + Sparse MoE + Mamba-SSM Hybrid + Griffin RG-LRU) yields strictly lower pairwise `ErrJaccard` and higher disagreement capture / Geifman-El-Yaniv `SGR` coverage at fixed target risk `r*` than size-matched 4-vendor Dense-only Transformer ensembles (extending Entry 004 `H3`).
     - *Falsification:* Rejected if exact McNemar / BCa bootstrap 95% CI on `ErrJaccard` and `E-AURC` shows zero reduction relative to a 4-vendor Dense-only Transformer baseline.

### Entry 008 (v1.7.0) - Cross-Scale Accessible Volume Scaling Law & Behavioral Tomography Across the Google Open-Weight Scale Ladder
- **Status:** `PRE-REGISTERED` (Queued immediately after Entry 007)
- **Theoretical Scope & Gustafson Non-Identifiability Boundary:**
  - Enforces Entry 002's Gustafson Partial-Identification boundary (`gamma_ID = 0` on internal weights $W_Q, W_K, W_V$ due to orthogonal rotation and head/router permutation symmetry). Does *not* claim internal weight decompilation.
  - Formulates **External Epistemic Behavioral Tomography**: organizing shared-tokenizer Google open weights (`~256K-262K` SentencePiece DNA) along a **Scale Ladder** ($N_1 < N_2 < \dots < N_m$: `gemma3:270m`, `gemma3:1b`, `gemma4:e2b` `2.3B`, `gemma4:e4b` `4.5B`, `gemma4:12b` `12B`) and **Architectural Basis** (Dense, Sparse MoE, Griffin RG-LRU, Encoder-Decoder) to predict out-of-scale Accessible Volume $\widehat{A}_\tau(p_\star \mid x_t)$ and quartic sharpness $\widehat{\Phi}_4(p_\star \mid x_t)$ at larger scale $N_\star$ without requiring logprobs from a closed target endpoint.
- **Overfitting-Proof Moment-Space Scaling Equation (Fixing 3-Param Per-Token Overparameterization):**
  - Instead of fitting 3 free parameters per token directly to discontinuous integer step counts $A_\tau(p)$, fit in bounded $\ell_1$-Lipschitz moment space ($\tilde{\mathcal{K}}_{\text{band}}(p)$ and $\Phi_4(p) \in (0, 1]$) with empirical-Bayes pooled scaling exponent $\gamma$:
    $$\operatorname{logit}\!\big(\Phi_4(p_N \mid x_t)\big) = \alpha(x_t) + \gamma \ln N_{\text{eff}} - \beta_1 D_K\big(\{p_j(x_t)\}_{j \in \mathcal{B}}\big)$$
    projected onto $\widehat{A}_\tau(p_\star \mid x_t)$ via PAVA isotonic / Venn-Abers calibration, with MoE effective epistemic capacity parameterized as $N_{\text{eff}} = N_{\text{active}}^{\theta} N_{\text{total}}^{1-\theta}$ ($\theta \in [0, 1]$).
- **Pre-Registered Hypotheses & Blind Out-of-Scale Falsification Rules:**
  1. **H8.1 (Blind Out-of-Scale Prediction onto Held-Out Larger Rungs):** Fitting the Lipschitz moment scaling law strictly on small/mid scales (`270M -> 12B` or `E2B -> E4B -> 12B`) predicts token-level $\Phi_4(p_\star \mid x_t)$ and $\tilde{\mathcal{K}}_{\text{band}}(p_\star \mid x_t)$ on blind held-out **`gemma4:26b`** (before inspecting `26B` logits during fitting) with out-of-sample Spearman rank correlation $\rho_s > 0.60$ (`Holm p < 0.01`) and lower Brier/MAE than using the largest single training rung (`12B`) unmodified. *(Falsified if $\rho_s \le 0.60$ or extrapolation MAE >= unmodified `12B`.)*
  2. **H8.2 (Aleatoric Floor $A_\infty(x_t)$ vs. Epistemic Decay $N^{-\gamma}$):** Prompts whose open-weight ladder exhibits zero upward $\Phi_4$ slope across `270M -> 12B` ($\hat{\gamma}_{\text{local}}(x_t) \approx 0$ with $A_\tau \ge 2$, matching Gustafson floor-dominated `gamma_ID < 0.25`) remain unresolved (`A_tau >= 2`) on blind held-out `26B` at significantly higher rates than positive-slope epistemic items (`McNemar / Fisher exact p < 0.05`).
  3. **H8.3 (Effective MoE Epistemic Capacity Exponent $\hat{\theta}$ & Guardrail Residual Tomography):** Estimate $\hat{\theta} \in [0, 1]$ for `gemma4:26b-a4b` (`3.8B` active / `25.2B` total) showing where sparse routing sits between active FLOPs ($\theta = 1$) and total parameters ($\theta = 0$), and test whether large negative residuals ($\widehat{A}_\tau - A_\tau^{\text{emp}} \ge 3$ under `M = 20`, `T = 1.0` black-box sampling) isolate active post-training / system-prompt refusal clamps.

### Entry 009 (v1.8.0) - Drop-In Local Protective Proxy (`zoe-mode proxy`)
- **Status:** `PLANNED`
- **Goal:** Provide a zero-cloud-token loopback OpenAI-compatible proxy wrapping any local Ollama, `llama.cpp`, or vLLM server, returning calibrated Venn-Abers `[p0, p1]` confidence metadata, `A_tau` / `Phi_4` / `eta_Gauss` telemetry, and explicit advisory `ANSWER / GATHER_MORE / ABSTAIN` headers without taking unauthorized actions.

### Entry 010 (v1.9.0) - Multi-Turn Drift & Adaptive Conformal Inference (ACI)
- **Status:** `PLANNED`
- **Goal:** Evaluate long-horizon multi-turn conversations under distribution shift, combining Eq. (6.53) Surrogate Transfer Entropy drift monitors with online Adaptive Conformal Inference (`alpha_{t+1} = alpha_t + gamma * (alpha - err_t)`) to preserve target risk bounds dynamically.
