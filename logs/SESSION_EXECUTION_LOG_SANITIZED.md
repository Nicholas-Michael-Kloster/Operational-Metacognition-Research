# Sanitized Session and Execution Audit Log

This log records the chronological execution steps, diagnostic canaries, infrastructure incidents, parser/schema fixes, RAM clearance verifications, and cryptographic sealing events across Entries 013 through 017. All local usernames, host paths, API credentials, and private scratch paths have been stripped.

---

## 1. Host Environment Baseline

- **Hardware:** 4-core / 8-thread Intel Core i5-1145G7 CPU (`2.60 GHz` base, `4.40 GHz` max turbo), `30 GiB` OS-visible RAM (`32 GB` physical), integrated Intel Iris Xe GPU (no discrete GPU; 100% CPU inference for local Ollama models).
- **RAM Hygiene Contract:** Every local Ollama benchmark executes one model family arm at a time with `keep_alive = 0` unload barriers between arms and verifies `ollama ps` returns an empty model list (`[]`) at script exit.
- **Secret and Tool Hygiene:** Zero API keys or private credentials are logged; all `gemini` CLI runs execute inside an isolated empty working directory with `--skip-trust -e none -o json` and `TERM=dumb`, and record `tool_calls` on every single response.

---

## 2. Chronological Engineering Run Log

### Phase A: Entry 013 (`BandpassSlate` x Market Microstructure & Simultaneous Stereo Vision)
- Implemented zero-dependency dual-pass Capped-Tsallis bandpass slating (`solve_bandpass_slate`, `0.13 ms` median router CPU latency) plus optional C99 fast path (`< 1e-12` parity with pure Python).
- Executed 5-fold out-of-fold frozen replay (`N = 200` tomography, `N = 130` upward steering) and live 3-family simultaneous stereo fake-entity collision (`gemma4:26b + qwen3-coder:30b + gpt-oss:20b`).
- Verified `186/200` (`93.0%`) blind `26B` agreement (surpassing solo `12B` `185/200` while cutting L2 simplex error `-53.9%`), `0.9917` zero-logprob hesitation AUROC, `0.9653` guardrail override AUROC, `121 -> 125/130` (`4:0`, `p = 0.0794` due to low error count -> motivated Entry 014 high-power `N = 300`), and `0.602 -> 0.881` Claim $F_1$ (`24:1`, `Holm p = 7.75e-06`).

### Phase B: Entry 014 (High-Power `N = 300` Hard Algorithmic Benchmark)
- Built `hard_math_code_logic_300_v1.jsonl` (`100` modular math, `100` CFG/graph/bitwise code traces, `100` multi-hop logic; 100% machine-verified via independent Python/SymPy oracles; exact `60` items per letter `{A,B,C,D,X}`).
- Pre-registered `H14.1`-`H14.4` and locked git commit `4c4979ad` prior to execution.
- Executed `2,659` live single-model-in-RAM Ollama calls over `5h 36m 57s`, leaving `0` models in RAM.
- **Post-run bug fix (zero telemetry altered):** The summary printer threw a 1-line `TypeError` because `multiple_testing_correction()["results"]` returned a list rather than a dict. Fixed the 1-line accessor without modifying any math, thresholds, or cached outputs; re-ran from sealed JSONL cache in seconds (exit `0`).
- **Outcome:** `H14.1` `SUPPORTED` (`161 -> 212/300`, `58:7`, `p = 4.27e-11`, Brier `-36.8%`, `26.0%` silent); `H14.2` same-family control `FALSIFIED` (`9:10`, `-1` net); `H14.4` `FALSIFIED` -> discovered **Counterexample `F8`** (`6/7` `v2.1` losses caused by equal `50/50` weighting of single-shot `qwen3-coder:30b` against Harmony-reasoning `gpt-oss:20b`).

### Phase C: Entry 015 (`v2.3` Competence Weighting & Live Closed-Cloud Google Gemini)
- Added strictly out-of-fold Gibbs/inverse-Brier competence weighting (`fit_cross_family_competence_weights`, `beta_cf = 6.0`), assigning `~96.4%` weight to `gpt-oss:20b` and `~3.6%` to single-shot `qwen3-coder:30b` across all 5 folds.
- Pre-registered `H15.1`-`H15.4` and locked git commit `b6718b13` prior to live cloud probes.
- Executed `215` live proprietary cloud calls (`gemini-3.5-flash-lite` + `gemini-3-flash-preview` until its `20 RPD` Free Tier daily cap).
- **Audit transparency:** `214/215` cloud calls recorded `tool_calls == 0`; `1` unsteered baseline call (`HLOG-077`) invoked `2` tools and answered incorrectly (`pred = C`, `gt = D`). Excluding `HLOG-077`, live steering remained statistically significant (`9:1`, exact McNemar `p = 0.0215`).
- **Outcome:** `H15.2a` (`6/6` `F8` losses removed) and `H15.2b` (`78 -> 87/90`, `10:1`, `p = 0.0117`) `SUPPORTED`; `H15.1` `FALSIFIED` -> discovered **Counterexample `F9`** (`18/90` hidden server thinking dropouts collapsing cloud accuracy `95.8% -> 50.0%`, Fisher `p = 1.10e-05`).

### Phase D: Entry 016 (Zero-Lineage Multi-Architecture Transfer & Live `v2.3` vs. `v2.1`)
- **Hardware safety canary:** A 1-token canary on `nemotron-3-nano:30b-a3b` (`24 GB`) triggered host OOM inside `21 GiB` free RAM during KV-cache expansion and was excluded prior to pre-registration.
- Pre-registered `H16.1`-`H16.4` and locked git commit `dea76c55` on the exact matched `N = 90` slice (`SEED_SLICE = 20261224`) across `3` RAM-safe zero-lineage non-Google targets plus live `v2.3` on `gemma4:26b`.
- Executed `360` live Ollama calls in `38m 23s` (`ollama ps = []` at exit).
- **Outcome:** `4/4` `SUPPORTED` (`57:0` combined zero-lineage tally across Alibaba `15:0`, Mistral `24:0`, and NVIDIA Mamba-2 SSM `18:0`; live `v2.3` beat `v2.1` on `gemma4:26b`, `73/90` vs. `68/90`, Brier `-53.6%`).
- **Diagnostic audit note:** Audited secondary `blind_local_error_auroc` field (which queried legacy Entry-013 `shadow_hesitation_risk`) vs. active Pass-1 uncertainty `1 - top1_prob` (`0.709-0.778`, all `p <= 0.0156`), documenting both transparently without altering sealed verdicts.

### Phase E: Entry 017 (`v2.5.0` Multi-Vendor/Dual-Cloud Expansion & Open-Ended Executable Code Synthesis)
- Pulled `phi4:14b` (`9.05 GB`, Microsoft) and `deepseek-r1:14b` (`8.99 GB`, DeepSeek); verified live DeepSeek Cloud API (`deepseek-flash` & `deepseek-v4-pro`) alongside Google Cloud `gemini-3.5-flash-lite` (Note: `OPENAI_API_KEY` returned `401` and `claude` CLI reported `loggedIn: false`; neither was bypassed).
- **Canary calibration (zero test-set peeking):**
  - `deepseek-r1:14b` ignored assistant prefill and forced long CPU CoT monologues (`> 160s`/item on 4C CPU), so Microsoft `phi4:14b`, IBM `granite4:3b`, DeepSeek Cloud `deepseek-v4-pro` (`thinking=disabled`, `1.2s`), and DeepSeek Cloud `deepseek-flash` (native thinking ON, `1.1s`) were pre-registered for Track A.
  - Built `hard_executable_code_60_v1.jsonl` (`60/60` reference solutions verified `100%` across `598` isolated `-I` sandbox assertions after independently oracle-checking and fixing `23` draft raw-string/test typos prior to any model evaluation).
  - Pre-registered `H17.1`-`H17.5` at git commit `20aead47`; caught and fixed 5 pre-run API schema binding bugs (`top1_letter` -> `pred`, `mcnemar_exact_test` vector args, `binary_auroc_with_permutation` arg order, `evaluate_dual_pass_prompt` top-level keys) via mock smoke test at commit `7b9711db` with `0` telemetry recorded.
- **Track A execution (`31m 05s`, `540` calls, `ollama ps = []` at exit):** `H17.1` **`SUPPORTED`** (`phi4:14b` `12:0`, `granite4:3b` `12:0`, `deepseek-v4-pro` `21:1` `Holm p = 6.58e-05`, `deepseek-flash` `88 -> 89/90` `1:0` with `0/90` dropouts, blind AUROC `0.977`, and **`Spearman rho = +0.4557, p = 0.00020`** vs. hidden cloud `reasoning_tokens`, mechanistically confirming Counterexample `F9`).
- **Track B hardware recovery & `H17.6` pre-registration (`61d8873b`):**
  - During the initial Track B run, an unrelated `9.7 GiB` orphaned carving temp directory on RAM-backed `tmpfs /tmp` left only `14 GiB` available RAM, causing Linux OOM to kill `ollama` when loading `qwen3-coder:30b` (`18.56 GB`). `query_ollama_code` silently caught `ConnectionRefusedError`, producing `180` empty `ok_call=False` rows.
  - Verified the orphaned `/tmp` directory contained zero repository files or open handles and removed it (`23 GiB` RAM reclaimed), hardened `query_ollama_code` to retry/raise and never cache `ok_call=False`, salvaged all `379` intact `ok_call=True` baseline/control rows, pre-registered `H17.6` (Cross-Cloud Peer Stereo Differential Witness Super-Additive Lift between `Google Cloud` and `DeepSeek Cloud`, testing Theorem `P17.2`), locked commit `61d8873b`, and relaunched Track B cleanly (`qwen3-coder:30b` completed `60/60` with zero OOMs and unloaded cleanly).
- **Track B final outcome (`3h 10m 38s`, `804` rows, `ollama ps = []` at exit, `google_cloud_gemini_tool_calls_total = 2`):**
  - `H17.5` **`SUPPORTED`** (`deepseek-v4-pro` base `38/60` vs. naive dump `33/60` `2:7` vs. witness `39/60` `4:3`, witness beat dump `9:3`).
  - `H17.2`/`H17.3`/`H17.4`/`H17.6` **`PARTIAL`**: `3/5` targets survived Holm FWER on zero-logprob open-ended tomography (`0.865` SSM, `0.762` Gemma 4B, `0.696` DS Pro); `deepseek-flash` hidden `reasoning_tokens` correlation replicated (`Spearman rho = +0.4248, p = 0.0012`); `gemini-3.5-flash-lite` lifted `45 -> 48/60` (`9:6`) while cutting `thoughts_tokens` `-66.4%` (`p = 0.0023`); `0%-25%` local scouts exposed the expected competence-gap boundary (`NO_TRADE` collapsed to `3.3%-11.7%`, local-to-cloud `15:13`); and Cross-Cloud Peer Stereo (`H17.6`) restored `60.0%` `NO_TRADE` and `0.896`/`0.847` blind error AUROC (`p = 0.0002`, `9.5x-9.7x` enrichment), flipping DeepSeek `38 -> 41/60` (`4:1`) and Gemini `45 -> 45/60` (`4:4`, combined `8:5`, `p = 0.581`).

### Phase F: Entry 018 (Halbwachs Synchronous Observer, `6 -> 3` Weak Bisimulation, & `v2.5.0` / `paper.pdf` `v1.4.0` Seal)
- Formalized the conformal router + taint quarantine as a 6-state Mealy/Argos kernel (`src/zoe_mode/synchronous_observer_v1.py`), proved `P18.1`-`P18.3` to `0` symbolic residual (`proofs/verify_synchronous_observer_bisimulation_v1.py`), verified `0` violations across `10` reachable `(state, observer-memory)` pairs with exact flawed-kernel counterexamples, and computed the `6 -> 3` deterministic weak-bisimulation quotient (`C0_READY`, `C1_ESCALATED`, `C2_CONTAINED`).
- Upgraded `paper/verify_proof_packet.py` (`19/19` SymPy checks) and compiled `paper/paper.pdf` (`v1.4.0`, `23` pages, `0` LaTeX/font/box warnings, `32/32` citations, `0` em dashes), mirrored standalone to `conformal-llm-routing` `v1.4.0`, and sealed `Operational-Metacognition-Research` `v2.5.0` (`SHA384SUMS.txt` `100% OK`).
