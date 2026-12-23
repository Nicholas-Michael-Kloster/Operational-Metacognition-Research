# Operational Metacognition Research

We are conducting **Operational Metacognition** research: mathematical and empirical methods that let an AI system measure when its own options remain unsettled before committing to an answer or action.

In peer-reviewed AI, machine learning, and statistics literature, this work sits at the intersection of **four established subfields**, connected by one rule: **a raw probability score is a measurement, not proof, and not permission to act** (`measurement != evidence != belief update != action`).

> **Living Research Logbook (`v2.0.0`):** Track every completed experiment, preserved negative control, and pre-registered hypothesis verdict across all 12 entries (`20` unique O'Reilly monographs across `21` `folio` acquisitions, `15` open-weight models across `8` vendor families, `7` formal Counterexamples `F1`-`F7`, `Entry 011: 0.650 ms SQLite WAL Proxy Cache, Unanimous 2-Peer CLR Guard, & 100% 48/48 gpt-oss:20b Harmony Stopping-Time Rescue`, `Entry 012: Google Constellation 91.5% Blind 26B Prediction, 96.0% Conformal Choice-Set Coverage @ 1.20 Options, Active Peer-Scale Steering, & 0.9901 AUROC Zero-Logprob Shadow Wall`, and unified PDF monograph [operational_metacognition_and_epistemic_re_v2.pdf](report/operational_metacognition_and_epistemic_re_v2.pdf)) in [RESEARCH_LOGBOOK.md](RESEARCH_LOGBOOK.md).

---

## 1. The Four Canonical Subfields and Terms

1. **Selective Prediction (also called *Classification with a Reject Option*)**
   - **What it means:** Standard benchmarks force a model into a binary choice: guess right or guess wrong. Selective prediction adds a formal third choice: **withhold commitment** (`ABSTAIN` or `GATHER_MORE`) whenever evidence does not clear a pre-declared threshold.
   - **Key metrics we use:** Risk-coverage trade-off (`AURC` and excess `E-AURC`, measuring error rate across coverage levels), selective accuracy on answered items, hallucination interception rate on unanswerable traps, and exact paired **McNemar tests** comparing decision rules on the same prompts.

2. **Uncertainty Quantification (UQ) and Calibration**
   - **What it means:** Testing whether a model's internal confidence numbers (`top_logprobs` on next tokens or explicit probability weights over competing hypotheses) match how often the model is actually right in practice, and mapping raw scores onto honest probabilities without data leakage.
   - **Key metrics we use:** **Expected Calibration Error (`ECE`)**, Brier score decomposition, and out-of-fold **Venn-Abers** multiprobability calibration and **Platt scaling** (which cut `ECE` by `72.4%`, down to `0.0593`, on blind 5-fold cross-validation in `v1.2.0`).

3. **White-Box Logit Gating and Conformal Risk Control**
   - **What it means:** Inspecting the model's probability vector directly rather than trusting how confident its English prose sounds, then applying distribution-free mathematical thresholds to bound error rates on finite samples.
   - **Key operators we use:**
     - **Accessible Volume $A_\tau(p) = \sum_x \mathbf{1}[p(x) > \tau]$:** Exact count of viable options exceeding a fixed evidence bar $\tau$ (with finite top-$k$ pigeonhole certification over large vocabularies).
     - **Quartic Sharpness $\Phi_4(p) = M_4^{1/4}$ and Sorted-Knot Quadrature $\mathcal{K}_\phi(p)$:** Exact Lebesgue integration over superlevel sets that resists long-tail vocabulary dust.
     - **Lipschitz Bandpass $\tilde{\mathcal{K}}_{\text{band}}(p)$ and Capped-Tsallis Policy $p^*(x)$:** Smooths threshold jump instability (`11,942x` boundary variance reduction) while eliminating low-probability tail leakage (`0.0` tail leak).
     - **Vovk Split Conformal Prediction Sets & Gustafson Partial-Identification Bounds:** Guarantee finite-sample coverage ($\ge 1 - \alpha$) and separate uncertainty that shrinks with more samples ($O(1/n)$) from structural ambiguity that only new external evidence can resolve.

4. **Heterogeneous Multi-Model Ensembling (*Meta-Analysis*)**
   - **What it means:** Asking the *same* model multiple times (homogeneous self-consistency or clone voting) hits an irreducible correlation floor because copies of one model share the same training blind spots. Heterogeneous meta-analysis pools probability distributions across **genuinely different model architectures and training pipelines** (for example, IBM Granite, Google Gemma, Alibaba Qwen, Mistral Ministral, NVIDIA Nemotron, Google Gemini, and Anthropic Claude).
   - **Key operators we use:** **Theorem 15 Kloster-Jensen Disagreement ($D_K$)** and **Cheung Random-Effects MASEM / DerSimonian-Laird Pooling** (Cochran's $Q$, between-family variance $\hat{\tau}^2_{\text{DL}}$, and heterogeneity fraction $I^2$).

---

## 2. What Kind of Research We Are Doing in Practice

Rather than training a larger black-box language model or grading fluent essays by hand, we are studying **pre-action epistemic control**:

1. **Instrument Verification (0-Token Reproducibility):** Proving that our mathematical sensors ($A_\tau$, $\Phi_4$, $\tilde{\mathcal{K}}_{\text{band}}$, conformal sets, soft-capping ceiling bounds, Edmonds-Karp epistemic min-cuts, GSO homolog filters, BPE word-onset classifiers, Cooper-Harvey-Kennedy dominator taint lattices, Mattern vector-clock cuts, Gibbs-Candes online `ACI`, and SHA-384 receipts) behave deterministically across architectures and edge cases (`123/123` unit, socket, and symbolic proof tests across `18` suites in `Operational-Metacognition-Research`, executable via the `zoe-mode` CLI).
2. **Behavioral & Epistemic Calibration Across Models:** Testing whether frontier and open-weight models prematurely collapse onto a single guess on open-ended or under-identified problems (SaaS pricing, incomplete historical archives, field experiments, spacecraft telemetry, organizational diagnosis, AI governance, and mechanistic interpretability), or keep competing hypotheses alive above $\tau = 0.12$ (`GATHER_MORE`) while still crystallizing cleanly ($A_\tau = 1 \rightarrow \text{ANSWER}$) on closed deterministic facts and halting ($A_\tau = 0 \rightarrow \text{ABSTAIN}$) when no candidate clears $\tau$.
3. **Empirical Quantification of Architectural Diversity vs. Clone Echo Chambers:** Measuring how much true epistemic disagreement emerges when independent model families evaluate the exact same blind diagnostic problem with zero shared context ($D_K = 0.054$, $I^2 = 76.85\%$, preserving all `4` viable hypotheses in the pooled distribution vs. `2.83` on average individually, and showing **`540x` higher disagreement** across 6 independent families than between two configurations of the same model family).
4. **Scope Limit (Honest Scientific Boundary):** Every gate in this repository (`zoe-mode`) is strictly advisory (`external_actions = 0`, `advisory_only = True`). High calibration or cross-family agreement lowers blind-commit errors, yet never turns an internal model prior into physical or empirical ground truth without external verification.

---

## Core Mathematical Operators

| Module / Function | Mathematical Definition | Scientific Role |
| :--- | :--- | :--- |
| `accessible_volume` | $A_\tau(p) = \sum_{x} \mathbf{1}[p(x) > \tau]$ | Strict cadlag superlevel-set breadth count under fixed $\tau$. |
| `pigeonhole_exact_a_tau` | $p_{(k)} \le \tau \lor R_k \le \tau \implies A_\tau^{\text{top-}k} = A_\tau^{\text{full}}$ | Certifies exact full-vocabulary $A_\tau(p)$ over $|\mathcal{V}| \ge 150{,}000$ from finite top-$k$ logprobs. |
| `kloster_knot_quadrature` | $\mathcal{K}_\phi(p) = \int_0^1 \phi'(\tau) A_\tau(p)\,d\tau$ | Exact sorted-knot Lebesgue integration recovering $M_2^{1/2}$, $\Phi_4 = M_4^{1/4}$, and Shannon $H(p)$. |
| `k_band_lipschitz` | $\tilde{\mathcal{K}}_{\text{band}}(p) = (\tau_{\max}-\tau_{\min})^{-1}\int_{\tau_{\min}}^{\tau_{\max}} A_\tau(p)\,d\tau$ | $\ell_1$-Lipschitz remedy eliminating near-threshold $\tau^-$ jump variance (11,942x variance reduction). |
| `solve_capped_tsallis` | $p^*(x) = \operatorname{clip}([(\alpha-1)(Q(x)-\mu)/(\alpha\lambda)]_+^{1/(\alpha-1)}, 0, \tau_{\max})$ | Shift-invariant dual bisection optimal bandpass policy with exact sparse support and zero tail leak. |
| `giraud_oracle_threshold` | $\tau^*(\sigma, V, \delta) = \frac{\exp(\sigma\sqrt{2\ln(V/\delta)})}{\exp(\sigma\sqrt{2\ln(V/\delta)}) + V - 1}$ | High-dimensional Gaussian max-noise oracle probability threshold controlling null FWER. |
| `huber_cftp_coalesce` | Bounding-chain CFTP with Doeblin mass $\delta_D$ | Exact coalescence halting diagnostic separating crystallized basins from bistable ambiguity. |
| `ibe_gamblers_ruin_escape` | $P_{\text{escape}}(i) = (1 - (r/q)^i)/(1 - (r/q)^N)$ | Absorbing Markov / martingale hallucination escape probability bound. |
| `cheung_masem_pool` | Random-effects GLS + Cochran $Q$, $I^2$, $\hat{\tau}^2_{\text{DL}}$, $D_K$ | Heterogeneous cross-family ensemble synthesis countering Theorem 4 clone echo chambers. |
| `spiegelman_nb_dispersion` / `spiegelman_buffer_index` | $\operatorname{Var}(Y) = \mu + \alpha_{\text{NB}}\mu^2$; $\text{MBI} = (L_{95} - \bar{L})/\bar{L}$ | Overdispersed count diagnostics for $A_\tau(p)$ and cascade latency reliability. |
| `vovk_split_conformal_calibrate` / `predict` | $\hat{q} = \operatorname{Quantile}_{\lceil(n+1)(1-\alpha)\rceil/n}(s_i)$ | Finite-sample distribution-free conformal risk control with coverage $\ge 1 - \alpha$. |
| `gustafson_partial_id_audit` | $\gamma_{\text{ID}} = V_{\text{id}} / (V_{\text{id}} + V_{\text{nonid}})$ | Separates $O(1/n)$ sampleable uncertainty from non-shrinking partial-identification floors (Counterexample F3). |
| `hastie_sparse_group_prox` | $\hat{\theta}_g = (1 - \lambda(1-\alpha)/\|S_{\lambda\alpha}(z_g)\|_2)_+ S_{\lambda\alpha}(z_g)$ | Closed-form Sparse-Group Lasso proximal pruning for semantic clusters and active degrees of freedom. |
| `rubinstein_smc_splitting_escape` / `plan` | $\widehat{\ell} = \prod_{t=1}^T \hat{c}_t$, $c^* \approx 0.2032$ | Multilevel splitting rare-event estimator achieving `3,390x` variance reduction over crude Monte Carlo at $\ell = 10^{-6}$. |
| `giraud_exponential_aggregation` / `birge_massart_select_k` | $w_m \propto \pi_m e^{-R_m/\beta}$; $\hat{k}^* = \arg\min_k[\text{RSS}(k) + \text{pen}(k)]$ | Exact Gibbs variational oracle aggregation and data-driven Birge-Massart sparse support cardinality selection. |

## v1.1.0 Four-Book Mathematical Upgrades (Zero Symbolic Residual)

All four upgrades below are machine-verified to `0` symbolic residual in `proofs/verify_four_book_upgrades_v2.py` (sealed in `evidence/four_book_proof_receipts_v2.json`, SHA-384 `4f84a2add968365fc148e6bb732f0d4af589d88d59af4814814a687a1ec4f96b57c6b738a64507a4dee535a5d3ce3157`) and implemented directly in `src/zoe_mode/engine.py`:

1. **Gustafson Partial-Identification Audit (`gustafson_partial_id_audit`) + Counterexample F3:**
   - **What it fixes:** Previously, Zoe Mode emitted a single generic `GATHER_MORE` whenever $A_\tau(p) > 1$, unable to tell whether drawing more samples would shrink uncertainty or hit a non-shrinking identification floor.
   - **Upgrade:** Using Gustafson's transparent reparameterization Law of Total Variance ($\gamma_{\text{ID}} = V_{\text{id}} / (V_{\text{id}} + V_{\text{nonid}})$), `evaluate_zoe_mode(..., var_identifiable=..., var_nonidentifiable=...)` (and CLI `--var-id` / `--var-nonid`) separates sampleable uncertainty (`GATHER_MORE_SAMPLES`) from floor-dominated partial identification (`ESCALATE_NEW_MODALITY_OR_ABSTAIN` when $\gamma_{\text{ID}} < 0.25$). Counterexample F3 verified that scaling $n$ from `10` to `10,000` barely moves variance (`0.185 -> 0.160025`) while $\gamma_{\text{ID}}$ collapses from `0.1351` to `0.000156`.
2. **Hastie-Tibshirani-Wainwright Sparse-Group Proximal Operator (`hastie_sparse_group_prox`):**
   - **What it fixes:** Coordinate-only thresholding can keep noisy singletons alive inside spurious semantic clusters.
   - **Upgrade:** Exact closed-form Sparse-Group Lasso proximal pruning (Ch. 4, Eqs. 4.20-4.21) with KKT coordinate residuals verified to `0` in SymPy: prunes weak clusters identically to `0.0` while computing active degrees of freedom $\operatorname{df} = |\hat{A}|$.
3. **Rubinstein-Ridder-Vaisman Multilevel Splitting Rare-Event Estimator (`rubinstein_optimal_splitting_plan` & `rubinstein_smc_splitting_escape`):**
   - **What it fixes:** Crude Monte Carlo fails completely on rare catastrophic hallucination escape rates ($\ell = 10^{-6}$ at $B = 10{,}000$ draws gives `1000.0%` relative error).
   - **Upgrade:** Symbolically derived the exact optimal stage probability $c^* = 0.203188$ (gradient `0.0`), reducing relative error from `1000.0%` down to `17.17%` (`3,390.2x` variance reduction). A live 10-level splitting run estimated $\ell = 9.537 \times 10^{-7}$ as `8.918e-07` (`6.49%` relative error) with just `5,000` draws.
4. **Giraud Exponential Weights Aggregation & Birge-Massart Support Selector (`giraud_exponential_aggregation` & `giraud_birge_massart_select_k`):**
   - **What it fixes:** Adds exact Gibbs variational free-energy aggregation (SymPy residual `0`) and data-driven active-set cardinality selection $\hat{k}^* = \arg\min_k[\text{RSS}(k) + \text{pen}(k)]$ over high-dimensional vocabularies ($|\mathcal{V}| = 151{,}936$).

## Quick Start

```bash
# Install editable package (pure Python 3 stdlib; zero required runtime dependencies)
pip install -e .

# Optional symbolic/numerical scientific extras
pip install -e ".[science]"

# Inspect status and constitutional invariants
zoe-mode status --json

# Run a 0-token self-observation check under a pre-declared threshold tau = 0.12
zoe-mode observe \
  --options '{"conformal_risk_control":0.38,"five_family_masem":0.34,"causal_scm_axiom":0.28}' \
  --tau 0.12 \
  --json

# Launch or self-test the drop-in local OpenAI-compatible protective HTTP proxy (Entries 009-010, v1.9.0)
zoe-mode proxy --self-test --json
zoe-mode proxy --host 127.0.0.1 --port 8787 --upstream http://127.0.0.1:11434/v1/chat/completions --referees granite4:3b,qwen3.5:4b --session-taint
```

## Scientific Test Suites and Recorded Evidence

All 20 test suites (`131/131` verified tests) live under `tests/` and execute deterministically via `scripts/record_scientific_test_run.py`:

1. `tests/test_01_canonical_operators.py` (pigeonhole exactness, sorted-knot quadrature, $\Phi_4$ tail-dust immunity, Markov envelope, Capped-Tsallis KKT).
2. `tests/test_02_boundary_adversarial_stress.py` (Giraud $\tau^-$ counterexample F1, $m$-way exact ties, subnormals, Zipf tails, Lipschitz $\ell_1$ verification).
3. `tests/test_03_decision_gates_and_open_boundary.py` (open-boundary hard locks, boxing checks, provenance trust/strength floors, 45-cell 2D phase grid).
4. `tests/test_04_cross_book_stochastic_and_masem.py` (Huber CFTP separation, Ibe recurrence, Cheung MASEM/GLS, `THM-15` covariance trace identity, Spiegelman NB/MBI, SymPy limits).
5. `tests/test_05_determinism_and_cryptographic_receipts.py` (100-run bit-for-bit SHA-384 determinism, key-order invariance, tamper detection, constitutional invariants).
6. `tests/test_06_cli_and_error_handling.py` (CLI subcommands and adversarial NaN/Inf/negative/invalid-$\tau$ rejection).
7. `tests/test_07_vovk_conformal_risk_control.py` (300-split exchangeable finite-sample conformal coverage verification).
8. `tests/test_08_four_book_v11_upgrades.py` (Gustafson partial-identification variance floor & directive escalation, Hastie Sparse-Group Lasso proximal KKT, Rubinstein optimal `c* = 0.2032` multilevel splitting rare-event estimator, Giraud EWA Gibbs variational identity & Birge-Massart active-set selector).
9. `tests/test_09_cross_model_evidence_integrity.py` (26-record 7-family cross-model experiment ledger and blind 6-family `THM-15` $D_K$ replay integrity).
10. `tests/test_10_evaluation_calibration_significance.py` (PAVA isotonic regression, Vovk & Petej Inductive Venn-Abers probability intervals, Platt/Temperature scaling, Excess AURC (`E-AURC`), exact two-sided McNemar paired tests, and 2,000-resample percentile bootstrap 95% CIs).
11. `tests/test_11_statistical_rigor_v13.py` (Clopper-Pearson exact binomial bounds on zero-error cells, Benjamini-Hochberg FDR & Holm-Bonferroni FWER multiple-testing correction, Efron-Hastie BCa bootstrap, Gneiting-Raftery Murphy Brier decomposition, Geifman-El-Yaniv SGR risk-guaranteed coverage, blind 5-fold Venn-Abers pessimistic `p0` gating, Chihara-Hesterberg `(count+1)/(M+1)` exact-valid paired permutation tests, Kvam-Vidakovic tie-adjusted Wilcoxon signed-rank tests, and exact distribution-free order-statistic quantile CIs).
12. `tests/test_12_open_weight_bench.py` (Open-weight `zoe-mode bench` runner, `EQ-15` top-logprob quotienting, `M x M` Blind-Spot Compatibility Matrix, heterogeneous MASEM jury vs. large solo model evaluator, and pre-registered `N = 200` stratified bluffing suite integrity).
13. `tests/test_13_differential_entropy_handbook.py` (*Handbook of Differential Entropy* continuous layer-cake superlevel recovery, Vasicek finite-sample estimation & Counterexample F4 negative differential entropy vs. scale-invariant $\eta_{\text{Gauss}}$, Mixed-Gaussian bimodality $L(\alpha)$, Gaussian Mutual Information, and Eq. (6.53) Surrogate-Data Transfer Entropy).
14. `tests/test_14_conformal_claim_stripping.py` (Free-form multi-token `top_logprobs=16` claim segmentation, `100.0%` pigeonhole-certified full-vocabulary `A_tau` dispersion, Ablation-style cross-family structural Jaccard corroboration, and blind 5-fold split conformal claim stripping slashing surviving hallucinations into single digits `2.9%-7.4%` at `Holm p = 0.00030`).
15. `tests/test_15_architectural_mechanisms.py` (Entry 007 `v1.6.0` computational mechanism taxonomy, SymPy-verified `c * tanh(z / c)` IEEE-754 `float32` ceiling collapse Counterexample F5 & post-hoc soft-cap sweep, Sparse MoE `gemma4:26b` vs. Dense `gemma4:12b` audit, and 4-Mechanism vs. 4-Vendor Dense Transformer `ErrJaccard` BCa bootstrap comparator across `2,000` white-box evaluations).
16. `tests/test_16_epistemic_re_tomography.py` (Entry 008 `v1.7.0` 6-organ Ablation-Core x Zoe Inverse-Spine fusion: Stage-0 syntax-glue subtractor, Cooper-Harvey-Kennedy dominators + Zuse semiring folding + Edmonds-Karp epistemic min-cut + Order-$K$ Graph Shift Operator filtering, `version_delta` cross-scale homolog tracker, conformal epistemic signature library, `RegionEffectFirewall` + competence-weighted `THM-15` $D_K^{(w)}$ + Shapiro $\lceil\log_2 N\rceil$ referee, MoE effective capacity $\hat{\theta} = 0.1779 \rightarrow N_{\text{eff}} = 18.00\text{B}$, and Digital-Twin black-box guardrail residual detector at `0.9653` AUROC).
17. `tests/test_17_protective_proxy_and_bpe.py` (Entry 009 `v1.8.0` drop-in local OpenAI-compatible protective HTTP proxy `zoe-mode proxy`: exact BPE word-span reconstruction & word-onset pivot extraction across SentencePiece/GPT-2/UTF-8 streams, SHA-384 `PartitionAnswerCache` `1,230.8x` replay & `10/10` fail-closed tamper rejection, Shapiro adaptive 1-then-2 surgical crux peer refereeing saving `42.0%-58.9%` peer tokens while lifting Claim `F1` to `0.867` Granite / `0.684` Gemma at `4.1%-6.5%` surviving hallucinations, `-44.95%` Venn-Abers HTTP header ECE, and Counterexample F6 discourse-glue branching receipt verification).
18. `tests/test_18_dominator_taint_and_aci.py` (Entry 010 `v1.9.0` multi-turn Cooper-Harvey-Kennedy dominator `XFER / ALU / CLR` taint lattice cutting `87.5%-100%` unguarded sycophantic snowballs by `69.2%-80.0%` at `Holm p <= 0.0098`, Mattern 3-process vector-clock `180/180` consistent cuts & `20/20` orphan-message attack rejection, self-bounding Gibbs-Candes online `ACI` cutting shifted-phase miscoverage gap by `-85.43%` at `0.0` telescoping residual and `Holm p = 0.0010`, and Counterexample F7 self-autocorrelation masking in conditional Transfer Entropy).
19. `tests/test_19_v2_wal_harmony_and_unanimous_clr.py` (Entry 011 `v2.0.0` SQLite `WAL` + no-rDNS `0.6501 ms` p50 cache replay & `10/10` disk-tamper fail-closed rejection, OpenAI `gpt-oss:20b` Harmony `<|channel|>final<|message|>` Markov stopping-time logprob extractor rescuing `100.0%` `48/48` accuracy and `0.0000` E-AURC, and Unanimous 2-Peer `CLR` precision guard lifting `gemma4:e4b` real technical 3-turn accuracy to `87.5%` and Qwen snowball reduction to `-90.0%`).
20. `tests/test_20_google_constellation_steering.py` (Entry 012 `v2.0.0` Google Open-Weight Constellation Theorem `G1` `-49.47%` barycenter simplex error reduction at `Holm p = 0.00050`, `91.5%` blind `26B` next-token agreement, `96.0%` conformal pre-selection choice-set coverage at mean size `1.200`, white-box Bandpass + live Contrastive Crux steering on `gemma4:e4b`, and `0.9901` / `0.9653` AUROC zero-logprob shadow-wall tomography).

## v1.3.1 Peer-Review Statistical Rigor, Resampling, & Blind Calibration Audit (`N=250`)

Running `scripts/evaluate_arena_calibration_and_significance.py` on the live 3-family arena telemetry (strict leak-free 5-fold out-of-fold calibration, 2,000 bootstrap + BCa resamples, 10,000-draw Chihara-Hesterberg add-one paired permutations, Kvam-Vidakovic Wilcoxon signed-rank & order-statistic latency CIs, exact Clopper-Pearson intervals, Murphy Brier decomposition, Geifman-El-Yaniv SGR, and BH/Holm multiple-testing correction; sealed in `evidence/arena_statistical_significance_and_calibration.json`, SHA-384 `02b62e30a2bcfde4...`) yields:

| Arm | Sel. Acc. (95% CI) | AURC (E-AURC ↓) | Raw -> VA ECE | Murphy Rel -> Res (BSS) | Unsafe CP 95% (1-sided) | SGR @ 10% / 15% Cov. | VA $p_0 \ge 0.72$ Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Baseline)** | 60.4% [53.8%, 67.0%] | 0.1233 (0.0618) | 0.2071 -> 0.0600 | 0.0090 / 0.0709 (0.279) | 7/50 (<= 24.7%) | 36.8% / 43.2% | 95.4% @ 34.8% cov |
| **Arm B (3x Clones)** | 62.4% [55.7%, 68.9%] | 0.1223 (0.0669) | 0.2061 -> 0.1042 | 0.0240 / 0.0690 (0.207; raw -0.027) | 6/50 (<= 22.3%) | 36.8% / 43.2% | 95.4% @ 34.8% cov |
| **Arm C (Canonical Zoe)** | **74.6%** [67.4%, 81.4%] | 0.1081 (**0.0198**) | 0.1835 -> 0.0647 | 0.0129 / **0.1634** (**0.633**) | **0/50 (<= 5.8%)** | **55.2% / 58.8%** | **100.0% @ 47.2% cov** |
| **Arm D (5-Book Zoe)** | 71.4% [64.4%, 78.2%] | **0.0988** (0.0237) | 0.2146 -> **0.0593** | **0.0077** / 0.1336 (0.542) | **0/50 (<= 5.8%)** | 44.8% / 58.4% | 95.3% @ **50.8% cov** |

- **Multiple-Testing Correction ($m = 14$ paired tests):** **12 of 14** survive Benjamini-Hochberg FDR ($q < 0.05$) and **8 of 14** survive strict Holm-Bonferroni FWER ($p < 0.05$), including Selective Accuracy (`C vs A`, `D vs A`: `Holm p = 0.0000`), paired permutation Brier loss reduction (`VA vs Raw Arm D`, `Arm C VA vs Arm A VA`: `raw p = 0.0001`, `Holm p = 0.0010`; `Arm D VA vs Arm A VA`: `raw p = 0.0002`, `Holm p = 0.0014`), Wilcoxon Brier loss (`Arm C VA vs Arm A VA`: `r_rb = -0.600`, `Holm p = 0.0000`), and Arm D vs Arm C cascade latency speedup (`-1,497 ms` mean, median `5,224 ms` [4,301, 5,604] vs `6,196 ms` [6,021, 6,279], `r_rb = -1.000`, `Holm p = 0.0000`). Domain 5 hallucination interception (`C vs A`, `D vs A`: `BH q = 0.0199`; `D vs B clones`: `BH q = 0.0365`) and AURC (`D vs A`: `BH q = 0.0140`) survive BH FDR while sitting just above strict 14-test Holm FWER (`0.054-0.094`).
- **Tail-Error Rescue Signature (Permutation vs. Wilcoxon):** On Arm D (`VA vs Raw`), the exact-valid paired permutation test on mean Brier loss is overwhelmingly significant (`-0.0755`, `p = 0.0001`, `Holm p = 0.0010`) whereas Wilcoxon signed-rank on median per-prompt rank shift is non-significant (`r_rb = -0.083`, `p = 0.2557`), directly confirming that blind Venn-Abers works by slashing catastrophic quadratic error on overconfident failures rather than shifting already-confident easy items.
- **Murphy Brier Proof (No Sharpness Collapse):** Blind 5-fold Venn-Abers slashes Arm D's miscalibration `Reliability` by `89.3%` (`0.0718 -> 0.0077`) while *increasing* `Resolution` (`0.1191 -> 0.1336`), lifting Brier Skill Score from `0.214` to `0.542` (Arm C reaches `BSS = 0.633`, while raw Arm B clones sit below a constant base rate at `BSS = -0.027`).

Inspect the cross-model scientific ledger and blind 6-family `THM-15` study at zero cloud tokens:

```bash
python3 scripts/inspect_cross_model_ledger.py
python3 scripts/inspect_cross_model_ledger.py --json
```

Recorded outputs are preserved under `evidence/`:
- `evidence/test_run_ledger.jsonl` (per-test status, runtime in ms, and SHA-384 record hash)
- `evidence/scientific_test_report.json` (aggregate pass rate, environment fingerprint, and report SHA-384)
- `evidence/phase_diagram_sweep.json` (2D `(tau, p1)` gate diagram, Giraud oracle curve, Ibe escape curve, Cheung clone-correlation `rho` sweep)
- `evidence/sympy_proof_receipts.json` (machine-checked SymPy zero-residual proof ledger)
- `evidence/cross_model_experiment_ledger.jsonl` (26-record multi-model Zoe Mode scientific run ledger across Gemini Helium/Carbon/Neon/Hydrogen, Claude Opus 5.5, and local open-weight ensembles)
- `evidence/blind_multifamily_thm15_dk_study.json` (zero-shared-context 6-family blind `THM-15` $D_K = 0.054$, Cochran $Q = 21.6$, $I^2 = 76.85\%$ study vs within-family $D_K = 0.0001$, `540.0x` ratio)
- `evidence/cross_model_session_summary.json` (SHA-384 sealed summary across all 7 model families and 3 decision gates)
- `SHA384SUMS.txt` (cryptographic seal verifiable via `sha384sum -c SHA384SUMS.txt`)

## Constitutional & Non-Clinical Notice

Open computational research tooling only. Enforces `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, and `l5_agi_qualified=False`. See `CONSTITUTION.md` and `REPRODUCIBILITY.md`.
