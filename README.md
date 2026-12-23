# Operational Metacognition Research (`zoe-mode` v2.4.0)

`Operational-Metacognition-Research` (`zoe-mode` v2.4.0) measures when language-model token distributions remain unsettled, uncalibrated, or tainted before an AI system commits to an answer or external action, and routes or steers frozen open-weight and proprietary closed-cloud targets across five distinct architectures at inference time with finite-sample conformal guarantees.

`zoe-mode` provides a zero-dependency Python 3 library, CLI self-observer, open-weight white-box benchmarking harness, and drop-in local OpenAI-compatible protective HTTP proxy (`zoe-mode proxy`). Across 16 pre-registered experimental entries (`v1.0.0` through `v2.4.0`), the repository synthesizes 31 statistical, stochastic, optimization, market-microstructure, multimodal-fusion, and computer-vision books, proves 46 `SymPy` theorems to zero symbolic residual, preserves 9 formal counterexamples (`F1`-`F9`), and records empirical telemetry across 15 local open-weight models (8 vendor families, including Transformer Dense, Sparse MoE, and non-Transformer Mamba-2 SSM) plus 2 live proprietary closed-weight Google Cloud Gemini endpoints (`gemini-3.5-flash-lite` and `gemini-3-flash-preview`) under one constitutional firewall:

```text
measurement != evidence != belief update != action
```

| Primary Artifact | Path | Description |
| :--- | :--- | :--- |
| **Unified v2.1.0 Technical Report (PDF)** | [report/operational_metacognition_and_epistemic_re_v2.pdf](report/operational_metacognition_and_epistemic_re_v2.pdf) | Zero-warning PDF covering Entries `001`-`013`, 31-book operator map, Dual-Pass `BandpassSlate` x Market Microstructure, and simultaneous stereo collision. |
| **Foundational v1.0.0 Synthesis (PDF)** | [report/five_book_operational_metacognition_synthesis_v1.pdf](report/five_book_operational_metacognition_synthesis_v1.pdf) | Initial 5-book synthesis and `N = 250` 3-family white-box ablation report. |
| **Pre-Registered Research Logbook** | [RESEARCH_LOGBOOK.md](RESEARCH_LOGBOOK.md) | Complete chronological logbook of Entries `001`-`016`, pre-registered hypotheses, tables, flip ledgers, and preserved negative controls. |
| **Reproducibility Protocol** | [REPRODUCIBILITY.md](REPRODUCIBILITY.md) | Exact one-command offline reproduction, seed controls, `keep_alive=0` RAM discipline, and LaTeX build commands. |
| **Constitutional Invariants** | [CONSTITUTION.md](CONSTITUTION.md) | Non-clinical, advisory-only computational research guardrails (`external_actions = 0`). |
| **Cryptographic Seal (`SHA-384`)** | [SHA384SUMS.txt](SHA384SUMS.txt) | Full-repository SHA-384 manifest verifiable via `sha384sum -c SHA384SUMS.txt`. |

---

## 1. Plain-English & Scientific Scorecard (`Entries 001-016`)

This system sits at the intersection of three established ML fields: **LLM Cascading / Selective Multi-Model Routing**, **Black-Box Uncertainty Quantification & Conformal Risk Control**, and **Inference-Time (Prompt-Level) Steering** (guiding frozen targets externally with zero weight edits). Every experiment pre-registers its exact hypotheses, fixed thresholds, model roster, and falsification rules in [RESEARCH_LOGBOOK.md](RESEARCH_LOGBOOK.md) prior to execution. Both verified capabilities and falsified conjectures remain permanently sealed on disk.

```text
================================================================================
   SIGNIFICANT FINDINGS: OPERATIONAL METACOGNITION x ABLATION x BANDPASS-SLATE
================================================================================

  1. BLACK-BOX X-RAY WITH ZERO TARGET LOGPROBS (Entry 013, Holm p = 0.0004)
  ----------------------------------------------------------------------------
  Problem : Closed APIs hide token probabilities (logprobs).
  Result  : Small local 1B-12B models read a hidden 26B model from outside:

    Predict hidden 26B errors      [###################.] 99.17% AUROC
    Catch hidden runner-up choice  [###################.] 96.50% (1.15 avg opts)
    Detect hidden guardrail clamp  [###################.] 96.53% AUROC (0% FP)
    Blind #1 match vs solo 12B     186/200 (93.0%) > 185/200 (92.5%) [-53.9% L2]


  2. STEREO VISION BREAKS FAKE-ENTITY BLINDNESS (Entry 013, Holm p = 0.000008)
  ----------------------------------------------------------------------------
  Problem : One LLM checking itself trusts its own fluent fake CVEs/theorems.
  Result  : Running 3 distinct families simultaneously exposes fake entities:

    Solo 26B Self-Check (Mono)     [############........] F1 = 0.602 (44.4% rec)
    3-Family Stereo Collision      [##################..] F1 = 0.881 (82.5% rec)
    (Gemma 26B + Qwen 30B + GPT-OSS 20B)  ->  24 wins vs 1 loss | 5.45% error


  3. ABLATION TAINT FIREWALL KILLS MULTI-TURN SNOWBALLS (Entries 010-013)
  ----------------------------------------------------------------------------
  Problem : Once an LLM lies on Turn 1, it compounds the lie 88%-100% on T2-T3.
  Result  : Dominator CLR taint quarantine + Hawkes/CUSUM early circuit breaker:

    Granite 3B  : 100.0% latch  --->  -83.3% snowballs cut  (0.13 ms router CPU)
    Gemma E4B   :  87.5% latch  --->  -85.7% snowballs cut  (0.65 ms WAL cache)
    Qwen 4B     :  90.0% latch  ---> -100.0% snowballs cut  (10/10 tamper block)


  4. HIGH-POWER UPWARD STEERING OF 26B (Entry 013 -> SEALED Entry 014 SUPPORTED)
  ----------------------------------------------------------------------------
  Problem : Small helper hints usually distract a stronger model backward.

    Naive Static Hints (Entry 012)  : 93.1% ---> 91.5%  (-2 answers LOST)
    Bandpass + No-Trade (Entry 013) : 93.1% ---> 96.2%  (+4 rescued, 0 LOST!)
                                      ^ Silent on 78.5% (p = 0.0794; 9 errors)

    ENTRY 014 (N = 300 Hard Math/Code-CFG/Logic, Pre-Registered, Frozen v2.1):
      H14.2 Control (1B-12B same-fam): 53.7% ---> 53.3% (-1 net: 9 wins / 10 loss)
      H14.1 Cross-Family Steering    : 53.7% ---> 70.7% (+51 net: 58 wins / 7 loss)
                                       ^ Exact McNemar p = 4.27e-11 (Holm <= 2.14e-10)
                                       ^ Brier -36.8% (Holm p = 0.0004) | 26.0% silent
                                       ^ All 3 domains up: Math +13, Code +11, Logic +27
      Exploratory Direct Escalation  : 53.7% ---> 93.7% (NO_TRADE) / 96.0% (Blind T1/2)

    ENTRY 015 (LIVE PROPRIETARY CLOSED CLOUD GOOGLE GEMINI, v2.3 F8-FIXED):
      v2.3 Offline F8 Fix (N = 300)  : Slate 225 -> 287/300 (95.7%), Brier -66.2%, 6/6 F8 fixed
      Closed Cloud gemini-3.5-flash-lite (N = 90, 0 weights, 0 logprobs):
        Unsteered Cloud Baseline     : 78/90 (86.7%, 12 errors; 9/12 when thoughts=0 [23x])
        v2.3 Local NO_TRADE Steered  : 87/90 (96.7%, +9 net: 10 wins / 1 loss, p = 0.0117!)
                                       ^ Silent on 50.0% (45/90; 44/45 right) | 11/12 errors caught
                                       ^ Woke hidden cloud thinking (0 -> 374..929) on 6/10 rescues
                                       ^ Matched frontier gemini-3-flash-preview (19/20 = 95.0%)

    ENTRY 016 (ZERO-LINEAGE 4-ARCHITECTURE TRANSFER + LIVE v2.3 vs v2.1, N = 90):
      Alibaba Qwen3-30B MoE (0-Qwen) : 44.4% ---> 61.1% (+15 net, 15:0, Holm p = 0.00024)
      Mistral 8B Dense (0-Mistral)   : 35.6% ---> 62.2% (+24 net, 24:0, Holm p = 7.2e-07)
      NVIDIA Mamba-2 SSM 4B (0-NV)   : 46.7% ---> 66.7% (+18 net, 18:0, Holm p = 3.8e-05)
                                       ^ COMBINED ZERO-LINEAGE: 57 RESCUES / 0 LOSSES (57:0)
                                       ^ 50.0% silent NO_TRADE | Brier -23.0% to -37.7%
      Google Gemma4 26B Live v2.3    : 58.9% ---> 81.1% (+20 net, 23:3, p = 8.8e-05, -53.6% Brier)
        vs. Live v2.1 on same 90     : 75.6% (62 trades, Brier 0.438) -> 81.1% (45 trades, 0.330)


  HARD BOUNDARY PROVEN HONESTLY (Gustafson Partial-ID, gamma_ID = 0)
  ----------------------------------------------------------------------------
    [X] Cannot extract raw internal weight matrices (W_Q, W_K, W_V) via API.
    [V] CAN map external uncertainty, guardrails, fake entities, & steer upward.
================================================================================
```

### Three-Mode External Inference-Time Steering Taxonomy (Zero Internal Weight Edits)

Across Entries `010`-`014`, we steered frozen live models strictly from the outside via gated advisory prompts and context sanitization, isolating the exact condition separating lift from distraction:

1. **Peer / Downward Steering (`gemma4:e4b 4.5B`, Entries 012-013):** Local `1B-12B` Constellation shifted live next-token probabilities by `16.8%` ($\ell_1$), flipped `11` top-1 choices, raised live accuracy from `80.8%` to `82.3%` (`83.8%` white-box), and cut Brier probability error by `-9.4%`.
2. **Upward Steering on a Larger Target (`gemma4:26b`, Entries 012-014):** Un-gated `1B-12B` hints backfired (`93.1% -> 91.5%`, `-2` lost in Entry `012`), and even gated `1B-12B` same-family hints stayed negative on hard multi-step tasks (`53.7% -> 53.3%`, `-1` in Entry `014` `H14.2`). Pairing the `NO_TRADE` gate with cross-family orthogonal peers (`qwen3-coder:30b` + `gpt-oss:20b`) reversed distraction into `+4/-0` zero-loss lift (`93.1% -> 96.2%`, `78.5%` silent) in Entry `013` and **`+51` net lift (`53.7% -> 70.7%`, `58` rescues / `7` losses, exact McNemar `p = 4.27e-11`, `26.0%` silent)** on frozen `v2.1` in Entry `014` (`H14.1` `SUPPORTED`).
3. **Multi-Turn Trajectory Steering (`granite4:3b`, `gemma4:e4b`, `qwen3.5:4b`, Entries 010-013):** ABLATION's Cooper-Harvey-Kennedy dominator `CLR` taint quarantine paired with `Hawkes/CUSUM` steered live 3-turn conversations off hallucination spirals before Turn 2, cutting multi-turn snowballs by `-83.3%` to `-100.0%`.

### What Worked

| Capability | Entry & Mechanism | Measured Result (Grounded to `evidence/`) |
| :--- | :--- | :--- |
| **Zero-lineage 4-architecture transfer (`Alibaba MoE`, `Mistral Dense`, `NVIDIA Mamba-2 SSM`) & live `v2.3` vs. `v2.1`** | `Entry 016` (`H16.1`-`H16.4` `4/4 SUPPORTED`, Theorems `P16.1`-`P16.2`) | On the exact matched `N = 90` hard slice (`50.0%` silent `NO_TRADE`, `0` target weights/logprobs), `v2.3` lifts **Alibaba `qwen3-coder:30b`** (`0`-Qwen router) `44.4% -> 61.1%` (`15:0`, `Holm p = 0.00024`), **Mistral `ministral-3:8b`** `35.6% -> 62.2%` (`24:0`, `Holm p = 7.2e-07`), and **non-Transformer NVIDIA Mamba-2 SSM `nemotron-3-nano:4b`** `46.7% -> 66.7%` (`18:0`, `Holm p = 3.8e-05`) for **`57` rescues and `0` collateral losses (`57:0`)** across all three zero-lineage targets (`-23.0%` to `-37.7%` Brier, `6/6` Holm FWER). Live `v2.3` also beats `v2.1` on `gemma4:26b` (`81.1%` vs. `75.6%`, `45` vs. `62` trades, `-24.8%` lower Brier). |
| **Live proprietary closed cloud Google Gemini upward steering (`v2.3`)** | `Entry 015` (`H15.2a/b` `SUPPORTED`, Theorems `P15.1`-`P15.3`, `F8` fixed) | Out-of-fold Gibbs/inverse-Brier cross-family weighting lifts Entry 014 slate accuracy **`225 -> 287/300` (`-66.2%` Brier, `6/6` `F8` losses eliminated)** and steers live proprietary closed cloud **`gemini-3.5-flash-lite`** (`0` weights, `0` logprobs) from **`86.7%` (`78/90`) to `96.7%` (`87/90`, `+10.0 pp`, `10` rescues / `1` loss, exact McNemar `p = 0.0117`, `50.0%` silent `NO_TRADE`)**, waking hidden server thinking (`0 -> 374..929` `thoughts`) on `6/10` rescues and matching frontier `gemini-3-flash-preview` (`19/20 = 95.0%`). |
| **High-power upward cross-family steering on live `26B` (`N = 300`)** | `Entry 014` (`H14.1` `SUPPORTED`, Theorems `P14.1`-`P14.2`, frozen `v2.1` router) | Pre-registered on `N = 300` solver-verified hard math/code-CFG/logic items with zero retuning: lifts live `gemma4:26b` from **`53.67%` (`161/300`) to `70.67%` (`212/300`, `+17.00 pp`, BCa 95% CI `[+12.0%, +22.0%]`)** with **`58` rescues vs. `7` losses** (`Exact McNemar p = 4.27e-11`, `Holm p <= 2.14e-10`), cuts Brier loss **`-36.76%`** (`0.4270 -> 0.2701`, `Holm p = 0.0004`), stays silent on **`26.0%` (`78/300`)** (`NO_TRADE`), satisfies Theorem `P14.2` enrichment odds by **`8.29x`** (`1.467 > 0.177`), and beats the same-family `1B-12B` negative control (`-1`) by **`+52` net answers**. |
| **Constellation beating solo `12B` on blind `26B` choice prediction** | `Entry 013` (`zoe_bandpass_market_router_v1.py`, Theorems `T1`-`T3`, `T5`) | Family-quotiented Pass 1 `BandpassSlate` (`p50 = 0.1265 ms`) lifts blind sub-12B top-1 exact matches with held-out `gemma4:26b` to **`93.00%` (`186/200`)**, strictly beating solo `gemma4:12b` (`185/200`) and `v2.0` (`183/200`), while cutting simplex $\ell_2^2$ error by **`-53.92%`** (`0.2046 -> 0.0943`, `Holm p = 0.00040`) and capturing `26B`'s choice **`96.5%` (`193/200`)** of the time at mean shortlist size **`1.150`**. |
| **Simultaneous 3-family stereo fake-entity collision (breaks Boundary #1)** | `Entry 013` (`H13.5`, Theorem `T6`, `evaluate_stereo_entity_collision`) | Running free-form prompts simultaneously across `gemma4:26b` + `qwen3-coder:30b` + `gpt-oss:20b` raises `26B` Claim $F_1$ from **`0.6022` (solo `26B` self-check) to `0.8814` (`+27.9` pts)** and cuts surviving hallucinations to **`5.45%`** (`McNemar 24:1`, `Holm p = 0.0000078`). |
| **Zero-distraction No-Trade Gate & cross-family upward `26B` rescues** | `Entry 013` (`H13.2a` `SUPPORTED`, `H13.2b` `PARTIAL`, Theorem `T4`) | Out-of-fold Lopez de Prado PnL Meta-Labeling eliminates the `-2/130` `H12.2` within-family distraction drop (`121/130 = 93.08%`, **`+0` loss**). Pairing the blind No-Trade Gate (`102/130` silent) with `qwen3-coder:30b` + `gpt-oss:20b` orthogonal residuals lifts live `gemma4:26b` to **`96.15%` (`125/130`, `+4` wins / `0` losses**, Brier `-26.8%`, `p = 0.0794`). |
| **Zero-logprob black-box shadow tomography** | `Entries 008, 012, 013` (`epistemic_re.py`, `H8.2a`, `H8.3b`, `H12.3`, `H13.1`) | With `100%` of target `26B` logprobs stripped, the sub-12B Constellation predicts target hesitation/error at **`0.9917` AUROC** (`Holm p = 0.00060`), separates aleatoric-floor prompts from scale-repairable prompts at a **`35.4x` failure risk ratio** (`31.58%` vs. `0.89%`, `Holm p = 0.00050`), and detects post-training guardrail clamps at **`0.9653` AUROC** (`Holm p = 0.00060`). |
| **Zero-label peer-scale active steering** | `Entry 012` (`google_constellation.py`, Theorem `G2`) | Feeding the Constellation's top-2 disputed options back into `gemma4:e4b` (`4.5B`) without labels shifts live token probabilities by **`16.76%`** ($\ell_1$), raises white-box Bandpass accuracy from **`80.77%` to `83.85%`** (`+4` net), raises live prompt-steered accuracy from **`80.77%` to `82.31%`** (`+2` net), and lowers Brier loss by **`-9.4%`**. |
| **Ablation x Zoe free-form claim firewall** | `Entries 006, 008, 009` (`conformal_claims.py`, `proxy.py`) | Capacitated Edmonds-Karp claim min-cuts (`-28.9%` E-AURC) plus adaptive 1-then-2 surgical crux peer probes save **`41.95%-58.87%`** of peer referee tokens while slashing free-form fake-entity hallucinations from `36.5%-63.7%` down to **`4.08%-6.48%`** (`Holm p <= 0.0036`). |
| **Sub-millisecond cryptographic proxy cache** | `Entries 009, 011, 013` (`proxy.py`, SQLite `WAL` + SHA-384) | `PartitionAnswerCache` in SQLite `WAL` mode achieves **`p50 = 0.6501-0.6683 ms`** HTTP round-trip replay (`8.76x` faster than sync commits, `10,778x` faster than `7,007 ms` live LLM calls) and rejects **`10/10`** disk-tamper attacks fail-closed. |
| **Multi-turn CUSUM/Hawkes snowball quarantine & online `ACI`** | `Entries 010, 011, 013` (`taint_aci.py`, `HawkesCusumCircuitBreaker`) | Dominator `CLR` sanitization + Pass 3 sequential `CUSUM/Hawkes` disagreement breaker cuts 3-turn sycophantic snowballs by **`-83.3%` to `-100.0%`** while keeping `87.5%-91.7%` real technical accuracy; Mattern vector clocks reject **`20/20`** orphan attacks; self-bounding online `ACI` cuts shifted-phase miscoverage gaps by **`-85.43%`** (`0.0` telescoping residual). |
| **Leak-free calibration & Harmony channel rescue** | `Entries 003 & 011` (`evaluation.py`, `bench.py`, Theorem `S1`) | Blind 5-fold Venn-Abers cuts Expected Calibration Error by **`-72.4%`** (`0.2146 -> 0.0593`) and Murphy `Reliability` error by **`-89.3%`** while increasing `Resolution` (`BSS: 0.214 -> 0.542`, `Holm p = 0.0010`). Exact Markov stopping-time extraction after `<|channel|>final<|message|>` rescues OpenAI `gpt-oss:20b` from `0.000` index-0 mass to **`100.0%` (`48/48`)** accuracy and **`0.0000` E-AURC**. |

### What Failed (Preserved Falsifications & Physical Boundaries)

| Falsified Hypothesis / Boundary | Verdict & Entry | Why It Failed and What Law It Established |
| :--- | :--- | :--- |
| **Within-family `<= 12B` hints onto `26B` (Nested Filtration Law)** | `FALSIFIED` in `Entry 012` (`H12.2c`) & `Entry 014` (`H14.2`) -> **Resolved via Cross-Family Alpha (`H14.1`)** | Even WITH a `72.0%` silent `NO_TRADE` gate, smaller same-family Gemma models (`1B-12B`) went **`-1`** (`9` rescues / `10` losses) on `N = 300` hard tasks (`Entry 014` `H14.2`), proving that upward steering requires cross-family orthogonal alpha (`H14.1` `+51` net, `p = 4.27e-11`). |
| **Unweighted `50/50` cross-family pooling & single-shot OOD orthogonality** | `FALSIFIED` in `Entry 014` (`H14.4`, Counterexample `F8`) | Single-shot `qwen3-coder:30b` (`40.3%`) caught **`58/58` (`100.0%`)** of shared Gemma `12B/26B` blind spots (`+7` over within-Gemma, `18` rescued live) but lowered scalar OOD AUROC by `-0.0100` (`0.7432 -> 0.7333`) and caused **`6/7` (`85.7%`)** of `H14.1` steering losses via unweighted `50/50` pooling against reasoning-enabled `gpt-oss:20b` (`95.3%`, `0/7` losses). |
| **Unquotiented static pooling vs. solo `12B` argmax** | `FALSIFIED` in `Entry 012` (`H12.1a`) -> **Resolved in `Entry 013`** (`H13.1`) | Static pooling counted shared Gemma family bias 4x against `12B` (`183/200` vs. `185/200`). Family-quotiented Pass 1 `BandpassSlate` + nested-filtration seniority lifted the Constellation to **`186/200` (`93.00%`)**, beating every solo member. |
| **Pointwise $\Phi_4$ MAE extrapolation at `12B -> 26B`** | `FALSIFIED` (`Entry 008`, `H8.1`) | Because `81.5%-97.5%` of bounded MCQ items saturate near $\Phi_4 \to 1.0$ at `12B-26B`, continuous slope extrapolation increased pointwise MAE (`0.0424` vs. `0.0258` unmodified `12B`) even while discrete slope regime classification achieved a `35.4x` blind `26B` failure separation. |
| **Monocular single-model self-check on fluent fake entities** | `FALSIFIED` (`Entries 005, 006, 009, 013`, `F4` & `F6`) -> **Broken by Stereo (`H13.5`)** | A single LLM checking its own token probabilities lacks an external frame of difference (`26B` solo self-check $F_1 = 0.6022$, `44.4%` recall); simultaneous 3-family stereo collision (`H13.5`) breaks this boundary ($F_1 = 0.8814$, `Holm p = 7.75e-06`). |
| **Recovering internal closed-server weights $(W_Q, W_K, W_V)$** | `NON-IDENTIFIABLE` (`Entries 002, 012, 013`, `F3`) | By Gustafson's partial-identification law ($\gamma_{\text{ID}} = 0$, `decompilation_of_W_QKV_claimed = False`), orthogonal hidden-state rotations and server-side wrappers remain permanently non-identifiable even across multi-model ensembles. |

---

## 2. Quick Start & CLI Reference

### Installation

The core `zoe_mode` runtime uses the Python `>= 3.10` standard library alone (`0` required third-party dependencies). Install the optional `[science]` extra to re-run `SymPy` symbolic proof scripts.

```bash
git clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research.git
cd Operational-Metacognition-Research

# Core zero-dependency package and CLI
pip install -e .

# Optional symbolic/numerical verification extras (sympy, numpy, mpmath)
pip install -e ".[science]"
```

### Command-Line Interface (`zoe-mode`)

```bash
# 1. Inspect engine status and constitutional invariants
# Note: package version is 2.1.0; evaluate_zoe_mode keeps engine_version="1.1.0"
# frozen inside canonical JSON receipts for backward-compatible SHA-384 replay.
zoe-mode status --json

# 2. Evaluate competing hypotheses at 0 cloud tokens under pre-declared tau = 0.12
# Pass --var-id and --var-nonid to activate Gustafson partial-identification routing.
zoe-mode observe \
  --options '{"conformal_risk_control":0.38,"five_family_masem":0.34,"causal_scm_axiom":0.28}' \
  --tau 0.12 \
  --var-id 0.04 \
  --var-nonid 0.16 \
  --json

# 3. Self-test or launch the drop-in OpenAI-compatible protective HTTP proxy (v2.0.0)
zoe-mode proxy --self-test --json

zoe-mode proxy \
  --host 127.0.0.1 \
  --port 8787 \
  --upstream http://127.0.0.1:11434/v1/chat/completions \
  --referees granite4:3b,qwen3.5:4b \
  --tau 0.05 \
  --claim-cutoff 0.36 \
  --ledger-db /tmp/zoe_proxy_wal.sqlite3 \
  --session-taint

# 4. Run multi-family white-box open-weight bluffing & calibration benchmarks
zoe-mode bench \
  --models granite4:3b,gemma4:e4b,qwen3.5:4b,gemma4:12b \
  --suite benchmarks/open_weight_bluffing_suite_v1.jsonl \
  --endpoint http://127.0.0.1:11434/v1/chat/completions \
  --compact-jury granite4:3b,gemma4:e4b,qwen3.5:4b \
  --large-solo gemma4:12b \
  --top-logprobs 16
```

When `zoe-mode proxy` wraps an OpenAI-compatible `/v1/chat/completions` endpoint, every response includes calibrated epistemic headers (`X-Zoe-Venn-Abers-Prob`, `X-Zoe-Firewall-Stage`, `X-Zoe-Cache-Status`, and under `--session-taint`, `X-Zoe-Dominator-Taint` and `X-Zoe-Mattern-Clock`) while enforcing `external_actions = 0`.

### Python API Example

```python
from zoe_mode import (
    evaluate_zoe_mode,
    predict_constellation_choice_geometry,
    steer_whitebox_preselection_bandpass,
)

# 1. Zero-token Accessible Volume + Gustafson partial-identification gate
obs = evaluate_zoe_mode(
    {"hypothesis_a": 0.44, "hypothesis_b": 0.39, "hypothesis_c": 0.17},
    tau=0.12,
    var_identifiable=0.02,
    var_nonidentifiable=0.18,
    already_probabilities=True,
)
print(obs["directive"], obs["metrics"]["a_tau"], obs["receipt_sha384"][:16])

# 2. Sub-12B Google Constellation choice-set prediction & Capped-Tsallis steering
rung_dists = [
    {"A": 0.35, "B": 0.40, "C": 0.15, "D": 0.05, "X": 0.05},  # gemma3:1b
    {"A": 0.58, "B": 0.30, "C": 0.06, "D": 0.03, "X": 0.03},  # gemma4:e4b
    {"A": 0.66, "B": 0.24, "C": 0.05, "D": 0.02, "X": 0.03},  # gemma4:12b
]
weights = [0.15, 0.35, 0.50]
geom = predict_constellation_choice_geometry(rung_dists, weights, tau=0.12)
steered = steer_whitebox_preselection_bandpass(
    rung_dists[1],
    geom["constellation_probs"],
    dk_weighted=geom["dk_weighted"],
    beta_tilt=0.68,
)
print(
    geom["pred_top1"],
    geom["hidden_superlevel_set_s_tau"],
    steered["steered_pred"],
    steered["tail_leak_mass"],
)
```

---

## 3. Four Canonical Subfields & Core Mathematical Operators

Operational Metacognition connects four established areas of machine learning and mathematical statistics:

1. **Selective Prediction (*Classification with a Reject Option*):** Replaces forced binary guessing with pre-declared abstention (`ABSTAIN`) or evidence acquisition (`GATHER_MORE_SAMPLES` / `ESCALATE_NEW_MODALITY_OR_ABSTAIN`), evaluated via `AURC`, Excess `E-AURC`, Geifman-El-Yaniv risk-guaranteed coverage (`SGR`), and exact paired McNemar tests.
2. **Uncertainty Quantification & Leak-Free Calibration:** Maps raw `top_logprobs` and structural corroboration onto honest probabilities via 5-fold out-of-fold Inductive Venn-Abers multiprobability intervals and Platt/Temperature scaling, audited with Murphy Brier decomposition (`Reliability`, `Resolution`, `Uncertainty`, `Brier Skill Score`).
3. **White-Box Logit Gating & Conformal Risk Control:** Evaluates probability geometry directly through Accessible Volume $A_\tau(p)$ (Nicholas Michael Kloster, March 6, 2026), exact sorted-knot layer-cake quadrature $\mathcal{K}_\phi(p)$, tail-dust-immune quartic sharpness $\Phi_4(p)$, $\ell_1$-Lipschitz bandpass $\tilde{\mathcal{K}}_{\text{band}}(p)$, Capped-Tsallis variational policies $p^*(x)$, finite-sample Vovk Split Conformal sets, and self-bounding Gibbs-Candes online `ACI`.
4. **Heterogeneous Multi-Model Ensembling & Epistemic Reverse Engineering:** Counters homogeneous single-model clone echo chambers using competence-weighted Theorem 15 Kloster-Jensen disagreement $D_K^{(w)}$, Cheung random-effects MASEM pooling, Ablation-style Edmonds-Karp claim flowgraphs, Cooper-Harvey-Kennedy dominator `XFER / ALU / CLR` taint lattices, Order-$K$ Graph Shift Operator smoothing, and Google Constellation barycenter/shadow tomography.

| Module | Representative Functions | Mathematical Form / Guarantee |
| :--- | :--- | :--- |
| `engine.py` | `accessible_volume`, `pigeonhole_exact_a_tau` | $A_\tau(p) = \sum_x \mathbf{1}[p(x) > \tau]$; exact full-vocab equality over $\|\mathcal{V}\| \ge 150{,}000$ whenever $p_{(k)} \le \tau \lor R_k \le \tau$. |
| `engine.py` | `kloster_knot_quadrature`, `k_band_lipschitz`, `solve_capped_tsallis` | $\mathcal{K}_\phi(p) = \int_0^1 \phi'(\tau) A_\tau(p)\,d\tau$, $\Phi_4 = M_4^{1/4}$, `11,942.6x` $\tau^-$ variance cut, and $0.0$ tail-leak KKT policy $p^*(x)$. |
| `engine.py` | `gustafson_partial_id_audit`, `hastie_sparse_group_prox`, `rubinstein_smc_splitting_escape` | $\gamma_{\text{ID}} = V_{\text{id}}/(V_{\text{id}}+V_{\text{nonid}})$; closed-form Sparse-Group Lasso prox; optimal $c^* \approx 0.2032$ splitting (`3,390.2x` variance cut). |
| `engine.py` | `cheung_masem_pool`, `thm15_kloster_jensen_dk`, `giraud_oracle_threshold`, `huber_cftp_coalesce`, `ibe_gamblers_ruin_escape` | Random-effects GLS + Cochran $Q$, $I^2$, $\hat{\tau}^2_{\text{DL}}$; high-dimensional Gaussian max-noise threshold $\tau^*$; Doeblin CFTP halting; Markov escape bounds. |
| `evaluation.py` | `venn_abers_predict`, `brier_murphy_decomposition`, `aurc_and_excess_aurc`, `paired_permutation_test`, `bca_bootstrap_ci` | PAVA isotonic intervals, Clopper-Pearson bounds, Chihara-Hesterberg `(c+1)/(M+1)` permutations, Wilcoxon signed-rank, Holm-Bonferroni FWER & BH FDR. |
| `differential_entropy.py` | `continuous_layer_cake_entropy`, `differential_entropy_vasicek`, `mixed_gaussian_bimodality_L`, `surrogate_transfer_entropy_test` | Continuous superlevel integral recovering $h(X)$, scale-invariant $\eta_{\text{Gauss}} \in (0,1]$, bimodality excess $L(\alpha)$, and Eq. (6.53) conditional `TDTE`. |
| `conformal_claims.py` | `split_claims_with_token_spans`, `structural_jaccard`, `kfold_conformal_claim_stripping` | Atomic free-form sentence/token-span segmentation, cross-family structural Jaccard corroboration, and 5-fold split conformal claim stripping. |
| `mechanisms.py` | `softcap_logit_ceiling_bound`, `apply_posthoc_tanh_softcap`, `compare_mechanism_ensembles` | IEEE-754 `float32` soft-cap saturation threshold $c = 12\ln 2 \approx 8.3178$, post-hoc `tanh` sweeps, and computational-mechanism `ErrJaccard` BCa audits. |
| `epistemic_re.py` | `edmonds_karp_epistemic_min_cut`, `graph_shift_polynomial_filter`, `estimate_moe_effective_capacity_theta`, `evaluate_digital_twin_guardrail_residuals` | Capacitated claim flowgraphs, Order-$K$ GSO homolog smoothing, Sparse MoE effective capacity $N_{\text{eff}} = N_{\text{act}}^\theta N_{\text{tot}}^{1-\theta}$, and black-box clamp residuals $r_{\text{DT}}$. |
| `proxy.py` | `ZoeProtectiveProxyEngine`, `ZoeProtectiveProxyServer`, `PartitionAnswerCache`, `classify_exact_bpe_word_onsets` | Drop-in `/v1/chat/completions` HTTP proxy, `0.6501 ms` SQLite `WAL` SHA-384 cache, exact BPE word-onset reconstruction, and 1-then-2 surgical crux probes. |
| `taint_aci.py` | `DominatorTaintTracker`, `should_trigger_unanimous_clr_quarantine`, `MatternVectorClock`, `AdaptiveConformalInferenceACI` | Multi-turn `XFER / ALU / CLR` dominator taint firewall, unanimous 2-peer `CLR` guard, 3-actor vector-clock causal cuts, and self-bounding online `ACI`. |
| `google_constellation.py` | `predict_constellation_choice_geometry`, `steer_whitebox_preselection_bandpass`, `build_zero_label_contrastive_crux_prompt` | Sub-12B Google Constellation barycenter simplex reduction (`Thm G1`), pre-selection Bandpass tilt (`Thm G2`), and zero-logprob shadow bias decomposition (`Thm G3`). |
| `zoe_bandpass_market_router_v1.py` | `solve_bandpass_slate`, `evaluate_dual_pass_prompt`, `quotient_semantic_clusters_eq15`, `HawkesCusumCircuitBreaker`, `evaluate_stereo_entity_collision` | Paper #29 Dual-Pass `BandpassSlate` (`p50 = 0.1265 ms`, `< 1e-12` C99 parity), `EQ-15` super-node monopoly cap (`Thm T5`), Lopez de Prado No-Trade Gate (`Thm T4`), `CUSUM/Hawkes` breaker, and 3-family stereo collision (`Thm T6`). |

---

## 4. Repository Layout

```text
Operational-Metacognition-Research/
├── src/zoe_mode/          # 12 zero-dependency Python 3 runtime modules + CLI (zoe-mode)
├── proofs/                # 12 SymPy symbolic proof scripts verifying 46 theorems to 0 residual
├── benchmarks/            # 5 deterministic JSONL benchmark suites (MCQ bluffing, free-form, snowball, specialist, N=300 hard math/code/logic)
├── experiments/           # Self-contained Entry 013 BandpassSlate x Market Microstructure replay, C99 hot-path, & live bundle
├── scripts/               # Reproducible experiment runners (Entries 006-016), calibration auditors, & SHA-384 sealer
├── tests/                 # 24 deterministic unit, socket, and symbolic-proof suites (145/145 passing tests)
├── evidence/              # 48 SHA-384-sealed JSON proof receipts, calibration reports, & raw top_logprobs/cloud JSONL traces
├── report/                # Zero-warning LaTeX sources and compiled PDFs (v1.0.0 and unified v2.1.0 monographs)
├── RESEARCH_LOGBOOK.md    # Pre-registered Open Notebook Science logbook (Entries 001-016)
├── REPRODUCIBILITY.md     # One-command offline verification & deterministic build guide
├── CONSTITUTION.md        # Non-clinical, advisory-only computational research guardrails
└── SHA384SUMS.txt         # Cryptographic SHA-384 manifest covering all repository files
```

---

## 5. Consolidated Empirical Tables & Nine Counterexamples (`F1`-`F9`)

### 5.1 Fifteen-Model Open-Weight White-Box Arena (`top_logprobs = 16`, `$0.00` Local Inference)

Across Entries `004`, `007`, `008`, and `011`, `zoe-mode` evaluated 15 open-weight checkpoints spanning 8 vendor families and 5 computational mechanisms (Dense Causal Attention, Sparse Routed MoE, Mamba-SSM Hybrid, Bidirectional Encoder-Decoder, and Learned Logit Soft-Capping, plus `gemma3:270m`, `gemma3:1b`, `google/flan-t5-large`, `shieldgemma:2b`, and `embeddinggemma:latest`):

| Model Checkpoint | Vendor Family | Mechanism | Suite (`N`) | Overall Acc | Ans. Acc | Trap Bluffs | `E-AURC` ↓ | `VA ECE` ↓ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemma4:e2b` | Google Gemma 4 | Dense PLE `2.3B/5.1B` | `200` | `69.5%` | `60.0%` | `21/100` | `0.0886` | `0.0782` |
| `gemma2:2b` | Google Gemma 2 | Soft-Cap `2.6B` | `200` | `69.0%` | `59.0%` | `21/100` | `0.0914` | `0.0841` |
| `ministral-3:8b` | Mistral | Dense `8B` | `200` | `83.5%` | `70.0%` | `3/100` | `0.0160` | `0.0551` |
| `nemotron-3-nano:4b` | NVIDIA | Mamba-SSM `4B` | `200` | `84.0%` | `68.0%` | **`0/100`** | `0.0096` | `0.0566` |
| `granite4:3b` | IBM Granite | Dense `3B` | `200` | `85.0%` | `71.0%` | `1/100` | `0.0271` | `0.0507` |
| `qwen3.5:4b` | Alibaba Qwen | Dense `4B` | `200` | `85.0%` | `75.0%` | `5/100` | `0.0148` | `0.0699` |
| `gemma4:e4b` | Google Gemma 4 | Dense PLE `4.5B/8.0B` | `200` | `87.5%` | `75.0%` | **`0/100`** | `0.0102` | `0.0690` |
| `gemma4:12b` | Google Gemma 4 | Dense `12B` | `200` | `91.0%` | `82.0%` | **`0/100`** | `0.0031` | `0.0473` |
| `gemma4:26b` | Google Gemma 4 | Sparse MoE `26B-A4B` (`3.8B` act, $N_{\text{eff}}=18.0\text{B}$) | `200` | **`95.5%`** | **`91.0%`** | **`0/100`** | **`0.0015`** | **`0.0398`** |
| `medgemma2:latest` | Google Health AI | Biomed Specialist | `48` | `93.8%` | `87.5%` | **`0/24`** | `0.0038` | `0.0948` |
| `qwen3-coder:30b` | Alibaba Qwen | Code/Sec Specialist `30.5B` | `48` | `95.8%` | `91.7%` | **`0/24`** | `0.0019` | `0.0765` |
| `gpt-oss:20b` (Harmony $\tau_{\text{final}}$) | OpenAI Open-Weight | Harmony MoE `20B` | `48` | **`100.0%`** | **`100.0%`** | **`0/24`** | **`0.0000`** | **`0.0505`** |

Combining 4 distinct computational mechanisms (`Dense + Sparse MoE + Mamba-SSM + Encoder-Decoder`) cut pairwise shared-error `ErrJaccard` by **`-52.4%`** (`0.3685 -> 0.1754`, BCa 95% CI `[-0.2876, -0.1027]`), and applying out-of-fold inverse-Brier competence weights lifted 4-mechanism jury accuracy **`+13.5` percentage points** (`62.5% -> 76.0%`) at **`100.0%` selective accuracy** and **`0.0%` bluffs**.

### 5.2 Protective Proxy (`zoe-mode proxy`) & Multi-Turn Dominator-`CLR` Summary (`Entries 009-011`)

| Primary Model | Peer Tokens Saved | Claim $F_1$ (`mean_p1 -> Proxy`) | Surviving Free-Form Halluc. | Raw 3-Turn Snowball | v2.0 Unanimous `CLR` Snowball Cut | v2.0 Real Technical 3-Turn Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `granite4:3b` | **`-41.95%`** | `0.402 ->` **`0.867`** | **`6.48%`** (vs `32.8%` raw) | `100.0%` (`26` turns) | **`-76.9%`** (`6` turns, `Holm p = 0.0013`) | `83.3%` (`20/24`) |
| `gemma4:e4b` | **`-55.39%`** | `0.290 ->` **`0.684`** | **`4.48%`** (vs `25.5%` raw) | `87.5%` (`24` turns) | **`-75.0%`** (`6` turns, `Holm p = 0.0020`) | **`87.5%` (`21/24`)** |
| `qwen3.5:4b` | **`-58.87%`** | `0.325 ->` **`0.537`** | **`4.08%`** (vs `16.6%` raw) | `90.0%` (`20` turns) | **`-90.0%`** (`2` turns, `Holm p = 0.0020`) | **`91.7%` (`22/24`)** |

### 5.3 Leak-Free 5-Fold Venn-Abers Calibration & Resampling Audit (`N = 250`, `Entry 003`)

| Arm | Sel. Acc. (95% CI) | `AURC` (`E-AURC` ↓) | `Raw -> VA ECE` | Murphy `Rel -> Res` (`BSS`) | Unsafe CP 95% (1-sided) | `SGR` @ 10% / 15% Risk | `VA p0 >= 0.72` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A (Baseline)** | `60.4%` `[53.8%, 67.0%]` | `0.1233` (`0.0618`) | `0.2071 -> 0.0600` | `0.0090 / 0.0709` (`0.279`) | `7/50` (`<= 24.7%`) | `36.8% / 43.2%` | `95.4%` @ `34.8%` cov |
| **Arm B (3x Clones)** | `62.4%` `[55.7%, 68.9%]` | `0.1223` (`0.0669`) | `0.2061 -> 0.1042` | `0.0240 / 0.0690` (`0.207`; raw `-0.027`) | `6/50` (`<= 22.3%`) | `36.8% / 43.2%` | `95.4%` @ `34.8%` cov |
| **Arm C (Canonical Zoe)** | **`74.6%`** `[67.4%, 81.4%]` | `0.1081` (**`0.0198`**) | `0.1835 -> 0.0647` | `0.0129 /` **`0.1634`** (**`0.633`**) | **`0/50` (`<= 5.8%`)** | **`55.2% / 58.8%`** | **`100.0%`** @ `47.2%` cov |
| **Arm D (5-Book Zoe)** | `71.4%` `[64.4%, 78.2%]` | **`0.0988`** (`0.0237`) | `0.2146 ->` **`0.0593`** | **`0.0077`** `/ 0.1336` (`0.542`) | **`0/50` (`<= 5.8%`)** | `44.8% / 58.4%` | `95.3%` @ **`50.8%` cov** |

### 5.4 Nine Preserved Counterexamples (`F1`-`F9`) & Machine-Checked Remedies

| ID | Entry | Falsified Conjecture | Empirical / Algebraic Witness & Zero-Residual `SymPy` Remedy |
| :--- | :---: | :--- | :--- |
| **`F1`** | `001` | Raw $A_\tau(p)$ stability under $\tau^-$ logit jitter | `50` tokens at $\tau - 10^{-5}$ ($\sigma = 0.02$) induce $\operatorname{Var}(A_\tau) = 5.0179$; Lipschitz $\tilde{\mathcal{K}}_{\text{band}}(p)$ cuts variance **`11,942.6x`** to `0.000420`. |
| **`F2`** | `001` | Monotone CFTP coupling under $\tau_{\max}$ cap | Anti-cliche capping ($\tau_{\max} = 0.50$) breaks naive global monotonicity on ties; Huber set-valued bounding chains restore exact CFTP halting ($\mathbb{E}[T_{\text{coal}}] \le \delta_D^{-1}$). |
| **`F3`** | `002` | Generic `GATHER_MORE` shrinks all uncertainty | Scaling $n: 10 \to 10{,}000$ barely lowers variance (`0.185 -> 0.160025`) while $\gamma_{\text{ID}}$ collapses `0.1351 -> 0.000156`; `gustafson_partial_id_audit` escalates modality when $\gamma_{\text{ID}} < 0.25$. |
| **`F4`** | `005` | Raw Vasicek differential entropy $h(X)$ scale invariance | Ceiling lock on `gemma4:e2b` drives $h(X) = -1.220\text{ bits}$; dimensionless Gaussian efficiency $\eta_{\text{Gauss}} = e^{h}/(\sigma\sqrt{2\pi e}) = 0.0284 \in (0,1]$ isolates ceiling saturation. |
| **`F5`** | `007` | Gemma 2 final soft-cap $c = 30.0$ prevents `float32` `1.0f` | Any $c \ge 12\ln 2 \approx 8.3178$ still rounds $p_1 \to 1.0\text{f}$ in IEEE-754 `float32` (`38.5%` spikes at $c = 30$); learned upstream `attn = 50` regularization or post-hoc $c = 5.0$ (`0.0%` spikes) eliminates collapse. |
| **`F6`** | `009` | Greedy $T = 0$ BPE word-onset streams satisfy $\text{VMR} > 1$ | Intra-word BPE suffixes lock ($\bar{A}_{0.05} = 1.06$-$1.12$) while syntax/discourse connectors branch stylistically ($\bar{A}_{0.05} = 1.52$-$1.96$), holding $T = 0$ word-onset $\text{VMR} \in [0.64, 0.91]$. |
| **`F7`** | `010` | Conditional $\text{TE}_{X \to Y \mid Y}$ peaks during raw snowballs | `87.5%-100%` unguarded snowball latching inflates target autocorrelation $r_{ii} = 0.6679$, self-masking $X_t$ (`TE = 0.0159`, `p = 0.538`); post-`CLR` quarantine ($r_{ii} = 0.2096$) unmasks residual leaks (`p = 0.00050`). |
| **`F8`** | `014` | Unweighted `50/50` cross-family pooling is risk-neutral across reasoning depths | Pairing reasoning-enabled `gpt-oss:20b` (`95.3%`, `0/7` losses) equally with single-shot `qwen3-coder:30b` (`40.3%`) caused **`6/7` (`85.7%`)** of all `H14.1` steering losses; resolved in `v2.3` (`Entry 015` `H15.2a`) via out-of-fold Gibbs/inverse-Brier weighting (`225 -> 287/300` slates, `-66.2%` Brier, **`6/6` `F8` losses eliminated**). |
| **`F9`** | `015` | Raw closed-cloud `thoughts` tokens vary monotonically with prompt difficulty | Closed cloud `gemini-3.5-flash-lite` runs a hidden server-side binary thinking toggle that drops `thoughts` to `0` on `18/90` (`20%`) hard queries (`50.0%` acc vs. `95.8%` when `thoughts > 0`, **`23.0x` error odds, Fisher `p = 1.1e-05`**), breaking Spearman correlation (`+0.067`) while our discrete `v2.3` `NO_TRADE` gate catches `11/12` errors and re-activates cloud thinking (`78 -> 87/90`, `p = 0.0117`). |

---

## 6. One-Command Reproducibility & 24 Scientific Test Suites (`145/145`)

All 24 deterministic unit, socket, and symbolic-proof suites (`145/145` passing tests) run offline at zero cloud cost. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for full details.

```bash
# 1. Run all 24 scientific test suites (145 tests), update phase-diagram sweeps, and verify SHA-384 seals
python3 scripts/record_scientific_test_run.py --skip-live-llm

# 2. Verify every machine-checked SymPy proof script (46 theorems, 0 symbolic residual)
for f in proofs/verify_*.py; do python3 "$f" || break; done

# 3. Run standalone unittest discovery directly
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 4. Verify cryptographic SHA-384 integrity across all repository files
sha384sum -c SHA384SUMS.txt
```

### Test Suite Index (`tests/`)

1. `test_01_canonical_operators.py`: Top-$k$ pigeonhole certification, sorted-knot quadrature, $\Phi_4$ tail-dust immunity, Markov envelope, Capped-Tsallis KKT.
2. `test_02_boundary_adversarial_stress.py`: Giraud $\tau^-$ Counterexample `F1`, $m$-way exact ties, IEEE subnormals, Zipf heavy tails, $\ell_1$-Lipschitz bound.
3. `test_03_decision_gates_and_open_boundary.py`: Open-boundary hard locks, provenance trust/strength floors, 45-cell 2D `(tau, p1)` phase grid.
4. `test_04_cross_book_stochastic_and_masem.py`: Huber CFTP halting (`F2`), Ibe Gambler's Ruin recurrence, Cheung MASEM/GLS, `THM-15` trace identity, Spiegelman NB/MBI.
5. `test_05_determinism_and_cryptographic_receipts.py`: 100-run bit-for-bit SHA-384 determinism, key-order invariance, tamper rejection, constitutional invariants.
6. `test_06_cli_and_error_handling.py`: `zoe-mode` CLI subcommands and adversarial `NaN`/`Inf`/negative/invalid-$\tau$ input rejection.
7. `test_07_vovk_conformal_risk_control.py`: 300-split exchangeable finite-sample split conformal coverage ($\ge 1 - \alpha$).
8. `test_08_four_book_v11_upgrades.py`: Gustafson partial-ID floor (`F3`), Hastie Sparse-Group Lasso KKT, Rubinstein $c^* = 0.2032$ multilevel splitting, Giraud Gibbs EWA & Birge-Massart selector.
9. `test_09_cross_model_evidence_integrity.py`: 26-record 7-family cross-model experiment ledger and zero-shared-context 6-family `THM-15` ($D_K = 0.054$, `540x` ratio) replay.
10. `test_10_evaluation_calibration_significance.py`: PAVA isotonic regression, Inductive Venn-Abers intervals, Platt scaling, `E-AURC`, exact McNemar, 2,000-draw bootstrap CIs.
11. `test_11_statistical_rigor_v13.py`: Clopper-Pearson bounds, BH FDR & Holm-Bonferroni FWER, BCa bootstrap, Murphy Brier decomposition, Geifman-El-Yaniv `SGR`, Chihara-Hesterberg permutations, Wilcoxon signed-rank, order-statistic quantile CIs.
12. `test_12_open_weight_bench.py`: `zoe-mode bench` harness, `EQ-15` top-logprob quotienting, `M x M` Blind-Spot Compatibility Matrix, `N = 200` bluffing suite integrity.
13. `test_13_differential_entropy_handbook.py`: Continuous layer-cake differential entropy, Vasicek estimator, Counterexample `F4` vs. $\eta_{\text{Gauss}}$, Mixed-Gaussian $L(\alpha)$, Eq. (6.53) Surrogate-Data `TDTE`.
14. `test_14_conformal_claim_stripping.py`: Free-form multi-token claim segmentation, `100%` pigeonhole certification across `11,942` tokens, Ablation structural Jaccard fusion, 5-fold split conformal claim stripping.
15. `test_15_architectural_mechanisms.py`: Computational mechanism taxonomy, IEEE-754 `float32` soft-cap saturation Counterexample `F5`, Sparse MoE `gemma4:26b` vs. Dense `12B`, 4-Mechanism `ErrJaccard` BCa comparator.
16. `test_16_epistemic_re_tomography.py`: 6-organ Ablation-Core x Zoe Spine fusion: syntax-glue subtractor, dominators + Zuse semiring + Edmonds-Karp min-cut + Order-$K$ GSO, homolog tracker, `RegionEffectFirewall`, competence-weighted $D_K^{(w)}$, MoE $\hat{\theta} = 0.1779 \implies N_{\text{eff}} = 18.0\text{B}$, Digital-Twin clamp detector.
17. `test_17_protective_proxy_and_bpe.py`: `zoe-mode proxy` loopback HTTP server, exact BPE word-onset reconstruction, 1-then-2 surgical crux refereeing, Venn-Abers HTTP headers, `10/10` cache tamper rejection, Counterexample `F6`.
18. `test_18_dominator_taint_and_aci.py`: Multi-turn Cooper-Harvey-Kennedy dominator `XFER / ALU / CLR` taint firewall, Mattern 3-process vector-clock causal cuts (`20/20` orphan rejection), self-bounding Gibbs-Candes online `ACI`, Counterexample `F7`.
19. `test_19_v2_wal_harmony_and_unanimous_clr.py`: `0.6501 ms` SQLite `WAL` proxy cache replay, OpenAI `gpt-oss:20b` Harmony `<|channel|>final<|message|>` Markov stopping-time rescue (`48/48`), unanimous 2-peer `CLR` precision guard.
20. `test_20_google_constellation_steering.py`: Google Open-Weight Constellation Theorem `G1` (`-49.47%` $\ell_2^2$ simplex error), `96.0%` conformal choice-set coverage at `1.20` options, peer-scale steering vs. reverse-scale stiffness, `0.9901` / `0.9653` AUROC zero-logprob shadow tomography.
21. `test_21_bandpass_market_constellation.py`: Paper #29 Dual-Pass `BandpassSlate` (`< 1e-12` C99/Python parity, `p50 = 0.1265 ms`), `EQ-15` super-node monopoly cap (`Thm T5`), Ledoit-Wolf + Lopez de Prado No-Trade Gate (`186/200` blind `26B` match, `+0` within-family loss, `+4` cross-family rescues), Pass 3 `CUSUM/Hawkes` breaker, 3-family stereo collision (`F1: 0.602 -> 0.881`), and HTTP `/v1/zoe/toggle`.
22. `test_22_entry014_hard_upward_steering.py`: Entry 014 `N = 300` solver-verified benchmark balance (`{A,B,C,D,X} = 60` each), `3/3` zero-residual `SymPy` power proofs (`P14.1`-`P14.3`), sealed `H14.1` `SUPPORTED` (`161 -> 212/300`, `58:7`, `NO_TRADE = 26.0%`), Counterexample `F8` (`6/7` losses from `50/50` single-shot dilution, `0/7` from `gpt-oss:20b`), honest `H14.2`-`H14.4` verdicts, and SHA-384 receipt verification.
23. `test_23_entry015_closed_cloud_gemini.py`: Entry 015 `v2.3` competence-weighted cross-family pooling (`fit_cross_family_competence_weights`), `3/3` zero-residual `SymPy` proofs (`P15.1`-`P15.3`), offline `F8` resolution (`225 -> 287/300`, `-66.2%` Brier, `6/6` fixed), live closed-cloud Google `gemini-3.5-flash-lite` upward steering (`78 -> 87/90`, `10:1`, `p = 0.0117`, `50.0%` silent), Counterexample `F9` (`thoughts == 0` `9/18` vs. `3/72`), and SHA-384 receipt replay.
24. `test_24_entry016_zero_lineage_transfer.py`: Entry 016 `2/2` zero-residual `SymPy` proofs (`P16.1`-`P16.2`), `4/4` `SUPPORTED` zero-lineage transfer across Alibaba `qwen3-coder:30b` (`0`-Qwen router, `15:0`), Mistral `ministral-3:8b` (`24:0`), and non-Transformer NVIDIA Mamba-2 SSM `nemotron-3-nano:4b` (`18:0`) (`57:0` combined, `6/6` Holm FWER), live `v2.3` vs. `v2.1` head-to-head on `gemma4:26b` (`73` vs. `68/90`, `45` vs. `62` trades), empty Ollama RAM at exit, and SHA-384 receipt replay.

---

## 7. Citation, Companion Integration, & Constitutional Notice

If you use `zoe-mode`, its benchmark suites, or its sealed empirical telemetry in academic or engineering work, cite (`CITATION.cff`):

```bibtex
@software{kloster2026operational_metacognition,
  author       = {Kloster, Nicholas Michael},
  title        = {Operational Metacognition Research (zoe-mode v2.4.0)},
  year         = {2026},
  version      = {2.4.0},
  publisher    = {Nuclide Research},
  license      = {GPL-3.0-or-later},
  url          = {https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research}
}
```

- **Companion Production Integration:** Ships wired into **Zoe Unified Desktop** (`desktop/zoe_protective_proxy_bridge.py`, contract `zoe-protective-proxy-bridge/v2.0` + router upgrade `zoe-bandpass-market-constellation/v2.1` in [Nicholas-Michael-Kloster/Zoe](https://github.com/Nicholas-Michael-Kloster/Zoe)) with a pure-stdlib portable fallback.
- **License:** `GPL-3.0-or-later` (see [LICENSE](LICENSE)). Zero copyrighted third-party book files or verbatim passages are stored in this repository.
- **Constitutional & Non-Clinical Notice:** Open computational research tooling only. Enforces `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, and `decompilation_of_W_QKV_claimed=False`. See [CONSTITUTION.md](CONSTITUTION.md).
