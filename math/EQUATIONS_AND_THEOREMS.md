# Mathematical Equations, Assumptions, Theorems, and Counterexamples

This reference summarizes every mathematical operator, formal assumption, machine-checked theorem (`verify_proof_packet.py`, exact zero symbolic residual in `SymPy`), and counterexample used across this study.

---

## 1. Core Operators

### 1.1 Accessible Volume and Layer-Cake Sharpness
For a finite discrete probability distribution $p = (p_1, \dots, p_K)$ and pre-declared threshold $\tau \in (0, 1)$ (fixed at $\tau = 0.12$ across all experiments):

$$A_\tau(p) = |\{x \in X : p(x) > \tau\}| = \sum_{x \in X} \mathbf{1}[p(x) > \tau], \qquad \Phi_4(p) = \left(\sum_{x \in X} p(x)^4\right)^{1/4}, \qquad K_\phi(p) = \int_0^1 \phi'(\tau)\, A_\tau(p)\, d\tau$$

- Plain ASCII: `A_tau(p) = sum_{x} 1[p(x) > tau]`, `Phi_4(p) = (sum_x p(x)^4)^(1/4)`, `K_phi(p) = int_0^1 phi'(tau) A_tau(p) d(tau)`.
- Cross-family Kloster-Jensen / Simpson disagreement across committee distribution $p$:
  $$D_K(p) = 1 - \sum_{x \in X} p(x)^2$$
  which equals exact `0` if and only if $p$ collapses to a single settled option ($A_\tau(p) = 1$, $p_{(1)} = 1$).

### 1.2 Dual-Pass Capped-Tsallis Bandpass Projection (`BandpassSlate`)
Given quality floor $\tau_0 \in (0, 1)$, cubic high-bar ruler $\psi(\tau) = 0.1\tau + 0.9\max(0, 2\tau - 1)^3$, Accessible Volume $A_{\tau_0}(q)$, and slice density $K_\psi(q) = \frac{1}{|X|}\sum_v \psi(q_v)$:

1. **Thin-pool protection cap:**
   $$\tau_{\text{des}} = \operatorname{clip}(\tau_{\text{hi}} - \beta K_\psi(q), \tau_{\text{lo}}, \tau_{\text{hi}}), \qquad \tau_{\max} = \min\!\left(1,\, \max\!\left(\tau_{\text{des}},\, \frac{\gamma}{\max(1, A_{\tau_0}(q))}\right)\right)$$
2. **Degenerate one-hot collapse:** If $\tau_{\max} = 1$ and $A_{\tau_0}(q) \le 1$, return exact one-hot on $\arg\max_v r_v$ (zero sub-threshold leakage).
3. **Closed-form box-constrained KKT policy ($\alpha = 1.5 \implies 1/(\alpha-1) = 2$):**
   $$p^*(v) = \operatorname{clip}\!\left(\left[\frac{(\alpha - 1)(r_v - \mu^*)}{\alpha \lambda}\right]_+^2,\; 0,\; \tau_{\max}\right), \qquad \sum_{v \in X} p^*(v) = 1$$
   - **Pass 1 (Upstream Model Slating):** Treats candidate local models as items, muting noisy weaker models to exact `0%` weight when only the strongest rung clears $\tau_0$.
   - **Pass 2 (Downstream Answer Slating + Competence-Weighted Cross-Family Pooling):** Combines external referees using strictly out-of-fold Gibbs/inverse-Brier weights $w_m \propto \exp(-\beta_{\text{cf}} \widehat{\text{Brier}}_m)$ (eliminating unweighted `50/50` single-shot dilution, Counterexample `F8`).

### 1.3 Meta-Labeled `NO_TRADE` Enrichment Odds Law
Let $\pi_t$ be the intervention rate, $\rho_{\text{err}}$ the target error rate on active `TRADE` queries, $r_{\text{rescue}}$ the conditional rescue probability when the target is wrong, and $\delta_{\text{hurt}}$ the conditional collateral-loss probability when the target is right. Expected net accuracy lift satisfies:

$$\Delta \text{Acc} = \pi_t \big(\rho_{\text{err}}\, r_{\text{rescue}} - (1 - \rho_{\text{err}})\, \delta_{\text{hurt}}\big) > 0 \iff \frac{\rho_{\text{err}}}{1 - \rho_{\text{err}}} > \frac{\delta_{\text{hurt}}}{r_{\text{rescue}}}$$

When the target is already sharp on settled thin pools ($A_{\tau_0} = 1$), setting $\pi_t = 0$ (`NO_TRADE`, completely silent) prevents sub-threshold distraction harm ($\delta_{\text{hurt}} = 0$ on silent items).

### 1.4 Static Program-Analysis Claim Graphs
- **Capacitated Claim Flowgraph Min-Cut (Edmonds-Karp):** Represents claim dependencies as a directed graph $G = (V, E, c)$ from source `S` (premise) to sink `T` (unverified entity claim) and extracts the minimum-capacity disconnecting cut separating grounded premises from hallucinated entities.
- **Multi-Turn Dominator Taint Quarantine (Cooper-Harvey-Kennedy):** Computes immediate dominators $\text{idom}(v)$ over the conversation turn DAG and quarantines any turn strictly dominated by an earlier flagged hallucination, halting multi-turn error snowballing before Turn 2.
- **Online Adaptive Conformal Inference (ACI):** Updates miscoverage threshold $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$, yielding the deterministic telescoping long-run error bound $|\frac{1}{T}\sum_{t=1}^T \text{err}_t - \alpha| \le \frac{\alpha_{\max} - \alpha_{\min} + \gamma}{\gamma T}$.

### 1.5 Differential Behavioral Equivalence Quotient (`EQ-15_code`) for Open-Ended Code Synthesis
For open-ended Python generation (infinite program space, no answer letters):
1. Filter candidate programs from zero-lineage scouts against public examples only (craft-floor muting to `0%` weight for syntax/public failures; **zero hidden unit tests exposed**).
2. Execute surviving programs in an isolated `-I` sandbox on unlabeled boundary probes $U(x) = \{u_1, \dots, u_m\}$ and partition them into behavioral equivalence classes $[f] \in \mathcal{P}/\!\sim_U$.
3. Emit `NO_TRADE` iff $\ge 2$ surviving scouts from $\ge 2$ distinct vendor families collapse into a single behavioral class ($A_\tau(p_{\text{beh}}) = 1$, $D_K(p_{\text{beh}}) = 0$, zero crashes).
4. On `TRADE_STEER`, extract the exact separating witness input $u^* \in U(x)$ where behavioral clusters diverge and pass a compact advisory edge-case brief to the target model.

---

## 2. Explicit Assumptions (`A1`-`A4`)

- **A1 (Exchangeability for Split Conformal):** Calibration and test pairs $(X_i, Y_i, G_i)$ are exchangeable for split-conformal coverage bounds (online ACI drops exchangeability and yields asymptotic telescoping error control instead).
- **A2 (Router Stability / Zero Test Leakage):** All router weights, conformal quantiles $\hat{q}_{95}$, `NO_TRADE` hurdles $\theta$, and cross-family competence weights $w_m$ are frozen strictly out-of-fold (`5-fold OOF CV`, `SEED_CV = 20261223`) without reading target labels or target test logprobs.
- **A3 (Label-Free Side Information):** Static claim graphs $G_i$ and unlabeled code probes $U(x_i)$ are computed strictly without access to ground-truth answers or hidden unit tests.
- **A4 (Measurability and Deterministic Tie-Breaking):** Scoring maps are measurable with fixed deterministic tie-breaking and canonical sorted-key serialization.

---

## 3. Machine-Checked Formal Results (18 Zero-Residual `SymPy` Proofs)

All 18 formal results in `verify_proof_packet.py` verify to exact symbolic residual `0`:
1. **Theorem 1:** Gustafson partial-identification variance floor ($\lim_{n \to \infty} \gamma_{\text{ID}} = 0$) and orthogonal hidden-state gauge invariance ($x W_Q W_K^\top x^\top$ invariant under $Q^\top Q = I$, proving raw API queries cannot decompile $W_Q, W_K, W_V$).
2. **Theorem 2:** IEEE-754 `binary32` logit soft-cap ceiling saturation cutoff $c^* = 12 \ln 2$.
3. **Theorem 3:** Wiener-Granger time-delayed transfer entropy (`TDTE`) autocorrelation masking.
4. **Theorem 4:** Deterministic telescoping long-run error bound for online `ACI`.
5. **Theorem 5:** `BandpassSlate` rank invariance on fixed scores vs. upstream creator-slating sensitivity.
6. **Theorem 6:** Same-family clone variance floor ($\rho \sigma^2 > 0$) vs. inverse-precision seniority weighting.
7. **Theorem 7:** Thin-pool `NO_TRADE` distraction bound (Proposition 3) and `EQ-15` supernode probability cap.
8. **Theorem 8:** Barycenter shadow-error lower bound and exponential multi-family fake-entity collision decay ($p_{\text{collide}} \le \epsilon^k$).
9. **Proposition 1 & Theorem 2:** Graph-stratum conditional risk decomposition.
10. **Example 1:** Explicit counterexample showing an adaptive label-peeking router breaks split-conformal validity.
11. **Proposition 2(iii):** Exact `NO_TRADE` error-enrichment odds threshold ($\rho_{\text{err}}/(1-\rho_{\text{err}}) > \delta_{\text{hurt}}/r_{\text{rescue}}$).
12. **Theorem 2.2:** Cross-family blind-spot residual separation bound ($\|p_{\text{cf}} - p_{\text{fam}}\|_2^2 \ge 2(1 - 2\epsilon)^2$).
13. **Corollary 2:** Out-of-fold competence weighting strictly dominates unweighted `50/50` referee pooling (resolves Counterexample `F8`).
14. **Proposition 2(iv):** Zero-lineage target-architecture independence of the `NO_TRADE` odds law.
15. **Corollary 3:** Exact competence-weighted collateral false-hint reduction margin $(w_1 - \tfrac{1}{2})(\epsilon_2 - \epsilon_1)$.
16. **Proposition 3(i) (`P17.1`):** Exponential false-agreement decay $(1-\delta)^m \to 0$ and exact unanimity ($D_K = 0 \iff A_\tau = 1$) of behavioral quotient `EQ-15_code`.
17. **Proposition 3(ii) (`P17.2`):** Exact super-additive cross-family excess margin ($\text{Acc}_{\text{steer}} > \max(\text{Acc}_T, \text{Acc}_H)$).
18. **Proposition 3(iii) (`P17.3`):** Multi-provider zero-lineage split-conformal coverage margin across $K$ heterogeneous targets.

---

## 4. Documented Counterexamples and Failure Modes (`F1`-`F9`)

- **`F1`-`F7` (Entries 001-013):** Unweighted clone majority dilution, naive un-gated upward hints hurting `gemma4:26b` (`93.1% -> 91.5%`, `-2` answers), monocular single-model fake-entity blindness (`0.602` $F_1$), and adaptive router conformal invalidity (Example 1).
- **`F8` (Entry 014, `H14.4` FALSIFIED):** Equal `50/50` cross-family referee pooling between a deep Harmony reasoning referee (`gpt-oss:20b`, `95.3%`) and a fast single-shot referee (`qwen3-coder:30b`, `40.3%`) caused `6/7` (`85.7%`) of `v2.1` steering losses on `gemma4:26b` (`0/7` came from `gpt-oss:20b` erring). Fixed in `v2.3` via out-of-fold inverse-Brier weighting (`6/6` `F8` losses eliminated, Brier `-66.2%`).
- **`F9` (Entry 015, `H15.1` FALSIFIED; mechanistically confirmed in Entry 017 Track A):** Google Cloud `gemini-3.5-flash-lite` runs a hidden server-side binary thinking toggle that skipped thinking (`thoughts = 0`) on `18/90` hard queries, collapsing accuracy from `95.8%` to `50.0%` (`OR = 23.0x`, Fisher `p = 1.10e-05`) and destroying linear correlation (`Spearman rho = +0.067`). When evaluated on competing DeepSeek Cloud `deepseek-flash` (`0/90` thinking dropouts, Entry 017 Track A), local `1B-12B` Gemma uncertainty strongly predicted hidden cloud `reasoning_tokens` (`Spearman rho = +0.4557`, `p = 0.00020`).
