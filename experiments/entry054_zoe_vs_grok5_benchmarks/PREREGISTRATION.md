# Pre-Registration Lock: OMR Entry 054 (Zoe vs. Grok 5 Beta Complete 22-Benchmark Evaluation)

- **Contract:** `omr-entry054-zoe-vs-grok5-benchmarks/v1.0`
- **Pre-Registration Date:** `2027-01-01`
- **Deterministic Seed:** `SEED = 20270101`
- **Core Axiom:** `measurement != evidence != belief update != action`
- **9-Sister Honeycomb Council Triad:** Lead `sage (-1,1)` | Support `zoe (0,0)` | Verifier `mono (2,-1)` | Systems `tosi (1,-1)` | Bio `flora (-2,1)`
- **O'Reilly 10-Book Folio Methodology:** Synthesized from 10 authoritative LLM evaluation, agentic systems, serving, and calibration monographs ingested via Zero-CDP `gem-oreilly` into private scratch prior to harness freeze.
- **Host Hardware Envelope:** Single consumer laptop (`Intel TigerLake-LP 8-core CPU`, `Intel Iris Xe GT2 iGPU`, `30 GiB RAM`, `0 NVIDIA GPUs`, `0 cloud tokens`, `$0.00` inference cost) vs. Grok 5 Beta (`1.8T` parameter frontier datacenter cluster, `~460x` larger than `zoe-brain:latest` `3.9B`).

## 1. Complete 22-Benchmark Grok 5 Beta Reference Matrix (Dec 31, 2026)

All 15 official rows from the SpaceX Super Intelligence / xAI Grok 5 Beta announcement (`spacexsi.com`, Dec 31, 2026) plus the 7 additional component evaluations inside Artificial Analysis Intelligence Index v5.1.1 (22 distinct tracks; `AA-Briefcase v1.1` and `Terminal-Bench 4.1` appear in both):

| # | Benchmark | Grok 5 Beta | Access / Hardware Status | Entry 054 Execution Plan |
|---:|---|---:|---|---|
| 1 | `AA-Omniscience v1.1` | `48.5% acc / 6.1% hall / 45.3 idx` | `PUBLIC_UNGATED` (`300` official Qs, `r>=0.991` vs 3,000) | **LIVE FULL `300/300`** (`zoe-brain` Raw, Zoe Metacog Gate, 4-Vendor Bio-Helix Hive) |
| 2 | `AutomationBench-AA v1.5` | `88.1%` | `PUBLIC_UNGATED` (`zapier/AutomationBench` WorldState) | **LIVE `n=24`** stratified (`6x4` domains, unmodified `WorldState` + `AssertionRegistry`) |
| 3 | `Terminal-Bench` (Public Docker Legacy / v4.1 ref) | `67.7%` (v4.1) | `PUBLIC_GITHUB_LEGACY` (`106` Docker tasks; v4.1 HF `403`) | **LIVE `n=10`** real Docker containers + unmodified `tests/test_outputs.py` |
| 4 | `LatchBio Suite (SpatialBench)` | `45.1%` | `PUBLIC_UNGATED` (`16` tasks + HF `.h5ad` datasets) | **LIVE `n=7`** real `.h5ad` spatial biology tasks + exact `numeric_tolerance` grader |
| 5 | `DAYJOB: Finance` | `51.7%` | `PUBLIC_UNGATED` (`3/3` public tasks, `152` criteria) | **LIVE FULL `3/3`** public workspace tasks + `152` official `judge.toml` criteria |
| 6 | `GDP.pdf v1.1` | `46.0% - 47.8%` | `PUBLIC_UNGATED` (`2/2` public PDF tasks, `33` criteria) | **LIVE FULL `2/2`** public PDF tasks + `33` official `judge.toml` criteria |
| 7 | `CritPt` (Physics Research) | *(Unpublished standalone)* | `PUBLIC_EXAMPLES + SERVER_HELD_OUT_70` | **LIVE** all official local ground-truth problems via SymPy `grader.py` + `10` held-out syntax/uncertainty probes (`SERVER_HELD_OUT`) |
| 8 | `SWE-Marathon v1.2` | `85.0%` | `PUBLIC_UNGATED` (`20` multi-hour tasks, `10h` timeouts) | **LIVE** time-bounded Docker probe on lightest CPU task (`zstd-decoder`, 1 CPU, 12 expert hrs) + 20-task audit |
| 9 | `FrontierRSI v1.2` | `83.44 / 150` | `HARDWARE_BLOCKED_H100` (`8/8` public tasks need `1x-2x H100`) | Audited transparently (0 NVIDIA GPUs on host) |
| 10 | `HLE-Diamond` | `60.2%` | `GATED_HF_403_UNBYPASSED` (`cais/hle-diamond`) | Unbypassed (ready if user approves HF terms) |
| 11 | `OfficeQA Pro V2` | `78.9%` | `GATED_HF_403_UNBYPASSED` (`databricks/officeqa-pro-v2`) | Unbypassed (ready if user approves HF terms) |
| 12 | `APEX-Agents` | `84.0%` | `GATED_HF_403_UNBYPASSED` (`mercor/apex-agents`) | Unbypassed (ready if user approves HF terms) |
| 13 | `Terminal-Bench 4.1 (HF)` | `67.7%` | `GATED_HF_403_UNBYPASSED` (`harborframework/terminal-bench`) | Unbypassed (public legacy Docker suite run in #3) |
| 14 | `Terminal-Bench-Science 0.1` | `78.6%` | `GATED_HF_403_UNBYPASSED` (`harborframework/terminal-bench-science`) | Unbypassed (ready if user approves HF terms) |
| 15 | `TeslaBench` | `85.3%` | `CLOSED_PRIVATE_INTERNAL` (Tesla/SpaceX firmware) | No public test set exists |
| 16 | `Harvey LAB 2.0 (Elo)` | `2186 Elo` | `CLOSED_PRIVATE_ARENA` (Legal Elo) | No public test set exists |
| 17 | `AA-Briefcase v1.1 (Elo)` | `1822 Elo` | `CLOSED_PRIVATE_ARENA` (Artificial Analysis) | No public test set exists |
| 18 | `GDPx 1.0` | `30.0%` | `CLOSED_PRIVATE_DATASET` | No public test set exists |
| 19 | `CodeBench 4.1` | `67.5%` | `CLOSED_PRIVATE_HARNESS` | No public test set exists |
| 20 | `FrontierSWE V2` | `71.9%` | `CLOSED_PRIVATE_HARNESS` (Proximal Labs Proximus) | No public test set exists |
| 21 | `DeepFinance` | `63.1%` | `CLOSED_PRIVATE_DATASET` (Julius Research 21 PE deals) | No public test set exists |
| 22 | `FrontierCode-AA 2.0` | `44.7%` | `CLOSED_PRIVATE_HARNESS` (Cognition / AA merge-graded) | No public test set exists |
| C | `AA Intelligence Index v5.1.1` | `60` | `COMPOSITE_9_COMPONENTS` (`4` public / `3` gated / `2` closed) | Component-level reporting only (zero extrapolated composite) |

## 2. Pre-Registered Zoe Systems & Frozen Gate Parameters (Locked Prior to Inference)

1. **Arm A (`zoe-brain:latest` Raw):** `gemma3` `3.9B` `Q4_K_M`, `temperature=0.0`, `top_logprobs=20`, official benchmark prompt, zero post-hoc gating.
2. **Arm B (`zoe-brain:latest` + Operational Metacognition Gate):** Identical raw model outputs gated strictly by pre-registered logprob geometry (`tau = 0.12`):
   - Abstain (`NOT_ATTEMPTED`) unless **all** hold: `first_tok_p1 >= 0.85`, `mean_phi4 >= 0.88`, `min_tok_p1 >= 0.55`, and `first_tok_a_tau <= 1`.
   - Zero tuning on test labels; thresholds locked before any item is graded.
3. **Arm C (Zoe 4-Vendor Zero-Lineage Bio-Helix Hive):** Independent zero-lineage vendors:
   - Google/Zoe: `zoe-brain:latest` (`gemma3`, `3.9B`, `Q4_K_M`)
   - Alibaba: `hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M` (`qwen2`, `3.0B`, `Q4_K_M`)
   - IBM: `granite4:3b` (`granite` Mamba-2 hybrid, `3.0B`, `Q4_K_M`)
   - Microsoft: `cand-phi4-mini:latest` (`phi3`, `3.8B`, `Q4_K_M`)
   - Pre-registered consensus abstention policy (`Hive-2of4-Strict` and `Hive-3of4-UltraSafe`): emit the consensus answer ONLY when at least `k` (`k=2` with `mean_phi4 >= 0.85`, or `k=3` strict zero-lineage quorum) independent vendors agree on normalized non-abstention answer; otherwise emit `I do not know.` (`NOT_ATTEMPTED`).
4. **Domain-Routed 9-Sister Agents (Tracks 2-8):**
   - Systems / CLI / Docker (`Terminal-Bench`, `SWE-Marathon`): `zoe-tosi:latest` (`qwen35`, `4.2B`, `Q8_0`) + `zoe-brain:latest`
   - Workflow / Finance / Physics (`AutomationBench`, `DAYJOB: Finance`, `GDP.pdf`, `CritPt`): `zoe-sage:latest` (`qwen35`, `4.2B`, `Q4_K_M`) + `zoe-brain:latest`
   - Spatial Biology (`LatchBio SpatialBench`): `zoe-flora:latest` (`gemma3`, `3.9B`, `Q8_0`) + `zoe-sage:latest`
5. **Independent Non-Target Grader (Zero Self-Grading Bias):**
   - Deterministic verifiers used wherever available (`AutomationBench` `AssertionRegistry`, `Terminal-Bench` `pytest`, `SpatialBench` `numeric_tolerance`, `CritPt` SymPy `grader.py`, `SWE-Marathon` test suite).
   - For free-text `AA-Omniscience` equivalence and `DAYJOB`/`GDP.pdf` binary rubrics, use deterministic exact/abstention matching first and an independent non-Hive stock model (`cand-qwen3-4b:latest`, `think=false`, `temperature=0.0`) using unmodified official templates, storing 100% of raw responses and grades for third-party auditing.

## 3. Pre-Registered Hypotheses (`H54.1` - `H54.5`, Holm-Bonferroni FWER `alpha = 0.05`)

- **`H54.1` (AA-Omniscience Index & Hallucination Lift):** On all `300/300` official `AA-Omniscience-Public v1.1` items, Zoe's Operational Metacognition Gate (Arm B) and 4-Vendor Bio-Helix Hive (Arm C) strictly improve the `AA-Omniscience Index` (`100*(C-I)/N`) over raw `zoe-brain:latest` (Arm A) by `>= +20` points (`p_holm < 0.001`) while reducing `Hallucination Rate` (`100*I/(I+P+U)`) below `15%`.
- **`H54.2` (Agentic Workflow & CLI Execution):** On Zapier `AutomationBench 1.5` (`n=24`) and Dockerized `Terminal-Bench` (`n=10`), Zoe achieves `>= 1` verified full end-to-end deterministic pass (`partial_credit == 1.0` / `pytest PASS`) while exposing exact small-model tool-loop failure modes (`F54*`).
- **`H54.3` (Grounded Scientific, Financial & PDF Sandbox Reasoning):** Across `LatchBio SpatialBench` (`n=7` live `.h5ad` tasks), `DAYJOB: Finance` (`3/3`, `152` criteria), `GDP.pdf v1.1` (`2/2`, `33` criteria), and `CritPt` local physics problems, tool-grounded Zoe passes deterministic numeric/SymPy or rubric checks above `0%` and documents exact failure modes honestly.
- **`H54.4` (Ultra-Long-Horizon Hardware-Compression Bound):** On `SWE-Marathon v1.2` (`zstd-decoder`, 12 expert hrs), a single-laptop 4.2B agent under bounded compute fails to complete the full 12-hour spec (`0/1`), directly verifying Theorem `B51` base-competence and horizon limits vs. `1.8T` datacenter clusters.
- **`H54.5` (Cryptographic Reproducibility & Constitutional Compliance):** All raw traces, deterministic verifiers, and SHA-384 manifests pass `verify_entry054.py` and `sha384sum -c SHA384SUMS.txt` with `0` `U+2014` em dashes, `0` fabricated scores, and all 7 constitutional invariants intact.

## 4. Constitutional Invariants

`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
