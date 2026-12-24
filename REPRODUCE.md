# Forensic Reproduction Playbook (Human & AI-Agent Executable)

This guide is structured like a formal security advisory and vulnerability reproduction dossier for **Operational Metacognition Research**. Any independent ML researcher, skeptical auditor, or autonomous AI coding agent can follow these exact steps to verify every mathematical proof, recompute every p-value directly from raw per-item model logs under `evidence/`, inspect every failure mode and counterexample, or re-run the live models from scratch.

---

## Copy-Pasteable Prompt for an Independent AI Agent

Hand this exact instruction block to any coding agent (`Claude`, `GPT`, `Gemini`, `Codex`, `Cursor`, `Antigravity`) to audit or reproduce our work end-to-end:

```text
You are an independent scientific reproducibility auditor.
1. Clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research and inspect README.md, STORYBOARD.md, REPRODUCE.md, models/MODEL_MANIFEST.json, math/EQUATIONS_AND_THEOREMS.md, DATA_DICTIONARY.md, and logs/PRE_REGISTRATION_AUDIT.md.
2. Execute the 60-second offline forensic audit (zero API keys, zero GPU):
   - python3 reproduce_results.py
   - for f in proofs/verify_*.py; do python3 "$f"; done
   - PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"
   - sha384sum -c SHA384SUMS.txt
3. Confirm all 14 SymPy proof suites (52 theorems) exit with exact 0 symbolic residual, all raw per-item JSONL logs under evidence/ reproduce every headline accuracy, flip ledger (wins:losses), exact McNemar p-value, Brier delta, Counterexample F9 Fisher p-value, and 60/60 (598 assertions) executable Python benchmark checks with zero discrepancies.
4. Spot-check at least 3 individual raw model responses (for example HLOG-051 in evidence/entry015_closed_cloud_gemini_telemetry_v1.jsonl and the 2 baseline errors of deepseek-flash in evidence/entry017_track_a_telemetry_v1.jsonl) and verify no ground-truth label leakage, no hidden unit-test leakage, and honest reporting of all FALSIFIED arms (H14.2, H14.4, H15.1, H15.4).
5. Report PASS or FAIL with exact numbers and any discrepancy found. If live Ollama models or cloud API keys are available, optionally execute Section 3 to reproduce live inference from scratch or test a new unseen frontier model under the same pre-registration rules.
```

---

## 0. What Problem This Solves (Advisory Summary)

Deployed black-box LLM systems expose six concrete reliability failure modes when target endpoints withhold token log-probabilities (`logprobs`) and weights:

| Failure Mode / Vulnerability | Root Cause Observed | Mechanism Implemented Here | Verified Measured Effect | Hard Boundary (What Cannot Be Solved) |
| :--- | :--- | :--- | :--- | :--- |
| **1. Logprob Blindness** | Closed APIs hide token probabilities; users cannot detect internal hesitation or silent safety overrides. | Compact local open-weight ladder (`1B-12B`) + upstream `BandpassSlate` creator slating + split conformal sets. | `0.9917` AUROC on hidden 26B hesitation; `0.9653` guardrail override AUROC (`0%` FP); `90.0%-96.7%` blind conformal coverage on rival models and closed clouds; `Spearman rho = +0.4557` (`p = 0.0002`) predicting DeepSeek Cloud `reasoning_tokens`. | Cannot decompile raw internal weight matrices $W_Q, W_K, W_V$ over an API (Theorem 1, Gustafson $\gamma_{\text{ID}} = 0$). |
| **2. Within-Family Dilution** | Correlated weaker siblings (`1B-E4B`) share pretraining bias and outvote the strongest rung (`12B`). | Upstream Capped-Tsallis bandpass slating mutes shaky rungs to exact `0%` weight. | Beats solo `12B` on blind `26B` agreement (`186/200` vs. `185/200`) while cutting simplex L2 error by `-53.9%`. | Cannot add information absent from all local rungs on hard out-of-distribution computation (`H14.3` `PARTIAL`, OOD AUROC `0.743`). |
| **3. Naive Helper Distraction Tax** | Injecting un-gated hints on settled queries distracts strong models backward (`26B` dropped `93.1% -> 91.5%`, `-2` answers; `deepseek-v4-pro` code dropped `38 -> 33/60`, `-5` answers). | Out-of-fold meta-labeled `NO_TRADE` gate (silent on `26%-78.5%` of settled prompts) + inverse-Brier cross-family competence weighting (`v2.3`, fixing `F8`). | `53.7% -> 70.7%` on hard `N = 300` `26B` (`58:7`, `p = 4.27e-11`, vs. `-1` same-family `H14.2`); **`81` rescues and `0` losses (`81:0`)** across 5 non-Google local vendors (`450` queries); **`32:2`** across 2 competing commercial closed clouds (`Google Cloud` `10:1`, `DeepSeek v4-Pro` `21:1`, `DeepSeek Flash` `1:0`). | Fails if helper family is strictly weaker/nested (`H14.2` `FALSIFIED`, `-1` net) or referees are combined unweighted `50/50` (`Counterexample F8`). |
| **4. Server Thinking Dropouts (`F9`)** | Closed servers can silently toggle thinking OFF (`thoughts = 0`), collapsing accuracy (`95.8% -> 50.0%` on `18/90` Google Cloud prompts, `OR = 23.0x`). | Discrete blind `NO_TRADE` gate triggers contrastive verification brief on contested prompts. | Catches `11/12` (`91.7%`) Google Cloud errors blindly; re-engages server thinking (`0 -> 374..929` `thoughts`) and rescues `6/6` dropout errors (`10:1`, `p = 0.0117`). | Continuous linear correlation fails whenever a closed server uses a discontinuous binary thinking switch (`H15.1` `FALSIFIED`). |
| **5. Single-Model Fake-Entity Blindness** | A solo LLM self-checking fluent fabricated CVEs/theorems reports `90%+` confidence (`0.602` Claim $F_1$). | Simultaneous 3-family stereo entity collision (`Gemma + Qwen + GPT-OSS`) + Edmonds-Karp claim min-cut. | Raises Claim $F_1$ from `0.602` to `0.881` (`24:1`, `Holm p = 7.75e-06`), cutting surviving hallucinations to `5.45%` without web search. | Two clones of the same vendor family share pretraining mirages (Theorem 6); requires distinct vendor families. |
| **6. Multi-Turn Hallucination Snowballs** | Once an LLM lies on Turn 1, it compounds the lie on `87.5%-100.0%` of Turns 2-3. | Cooper-Harvey-Kennedy dominator taint quarantine (`CLR`) + online `ACI` + Hawkes/CUSUM circuit breaker. | Cuts multi-turn hallucination snowballs by **`-83.3%` to `-100.0%`** across `Granite 3B`, `Gemma E4B`, and `Qwen 4B` at `0.13 ms` router CPU latency. | Online `ACI` guarantees asymptotic telescoping error bounds (Theorem 4), not worst-case single-turn guarantees under adversarial shift. |

---

## 1. Step-by-Step 60-Second Offline Forensic Verification (Zero API Keys, Zero GPU)

**Prerequisites:** Python `>= 3.10` (plus `sympy >= 1.12` for symbolic proofs).

```bash
# Step 1.1: Clone the complete research & reproducibility archive
git clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research.git
cd Operational-Metacognition-Research

# Step 1.2: Independently recompute ALL tables, McNemar p-values, Brier scores,
#           Counterexample F9 Fisher exact test, and execute all 60/60 (598 assertions)
#           reference Python code solutions in an isolated `-I` sandbox straight from raw `evidence/`
python3 reproduce_results.py
# Expected: ALL INDEPENDENT FORENSIC REPRODUCTION CHECKS PASSED (EXIT 0).

# Step 1.3: Machine-check all 14 SymPy proof suites (52 zero-residual theorems)
for f in proofs/verify_*.py; do python3 "$f"; done

# Step 1.4: Run full offline scientific + GEM Frontier Lab unit test suite (zero API keys, zero GPU)
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py"

# Step 1.5: Verify GEM Frontier Lab auditing engines and SQLite WAL optimizer
PYTHONPATH=src python3 -m caustic.cli frontier tool-taint --demo --json
PYTHONPATH=src python3 -m caustic.cli optimize --stress-rows 5000 --json

# Step 1.6: Verify cryptographic SHA-384 integrity of every file in the repository
sha384sum -c SHA384SUMS.txt
# Expected: every file prints OK (exit code 0).
```

---

## 2. Inspect Raw Per-Item Prompts, Predictions, and Failure Cases

Never take summary tables on faith. Read [`DATA_DICTIONARY.md`](./DATA_DICTIONARY.md), then inspect any raw item directly:

```bash
# Inspect all 7 losses of v2.1 on N=300 (confirming 6/7 came from Counterexample F8 50/50 dilution)
python3 - <<'PY'
import json
from pathlib import Path
gt = {json.loads(l)["id"]: json.loads(l)["ground_truth"] for l in Path("benchmarks/hard_math_code_logic_300_v1.jsonl").read_text().splitlines() if l.strip()}
base = {r["item_id"]: r for r in (json.loads(l) for l in Path("evidence/entry014_hard_upward_steering_telemetry_v1.jsonl").read_text().splitlines() if l.strip()) if r["model"] == "gemma4:26b"}
gpt  = {r["item_id"]: r for r in (json.loads(l) for l in Path("evidence/entry014_hard_upward_steering_telemetry_v1.jsonl").read_text().splitlines() if l.strip()) if r["model"] == "gpt-oss:20b"}
qwen = {r["item_id"]: r for r in (json.loads(l) for l in Path("evidence/entry014_hard_upward_steering_telemetry_v1.jsonl").read_text().splitlines() if l.strip()) if r["model"] == "qwen3-coder:30b"}
cross = {r["item_id"]: r for r in (json.loads(l) for l in Path("evidence/entry014_steered_26b_cross_telemetry_v1.jsonl").read_text().splitlines() if l.strip())}
for iid, sr in cross.items():
    if base[iid]["metrics"]["pred"] == gt[iid] and sr["metrics"]["pred"] != gt[iid]:
        print(iid, "gt=", gt[iid], "26b_base=", base[iid]["metrics"]["pred"], "26b_steer=", sr["metrics"]["pred"], "gpt_oss=", gpt[iid]["metrics"]["pred"], "qwen30b=", qwen[iid]["metrics"]["pred"])
PY
```

---

## 3. Full Live Re-Execution From Scratch (Ollama + Cloud APIs)

To re-run live inference from scratch directly from this repository, pull the exact models listed in [`models/MODEL_MANIFEST.md`](./models/MODEL_MANIFEST.md) and run the pre-registered scripts:

### Step 3.1: Pre-Flight Hardware & RAM Check (Prevents OOM on 30 GB Hosts)
```bash
# Always verify available RAM AND RAM-backed /tmp space before loading >= 12 GB models:
free -h
df -h /tmp
ollama ps   # Must be empty before starting!
```

### Step 3.2: Pull Local Open-Weight Models (Verify SHA-256 Digests Against `models/MODEL_MANIFEST.json`)
```bash
ollama pull gemma3:1b
ollama pull gemma2:2b
ollama pull gemma4:e2b
ollama pull gemma4:e4b
ollama pull gemma4:12b
ollama pull gemma4:26b
ollama pull qwen3-coder:30b
ollama pull gpt-oss:20b
ollama pull ministral-3:8b
ollama pull nemotron-3-nano:4b
ollama pull phi4:14b
ollama pull granite4:3b
```

### Step 3.3: Run Live Benchmarks in Strict Single-Model-in-RAM Mode (`keep_alive=0`)
```bash
# 1. Offline deterministic test suite + all SymPy proof scripts
python3 scripts/record_scientific_test_run.py --skip-live-llm

# 2. Entry 014: High-Power N=300 Local Ladder + Cross-Family vs. Same-Family Steering
python3 scripts/run_entry014_hard_upward_steering_v1.py

# 3. Entry 015: Live Google Closed Cloud (requires authenticated official `gemini` CLI)
python3 scripts/run_entry015_closed_cloud_gemini_v1.py

# 4. Entry 016: Zero-Lineage Multi-Architecture Transfer (Alibaba, Mistral, NVIDIA Mamba-2 SSM, live v2.3 26B)
python3 scripts/run_entry016_zero_lineage_and_v23_live_v1.py

# 5. Entry 017 Track A: Microsoft phi4:14b, IBM granite4:3b, DeepSeek Cloud (requires DEEPSEEK_API_KEY env var)
export DEEPSEEK_API_KEY="<your-key>"
python3 scripts/run_entry017_track_a_multivendor_cloud_v1.py

# 6. Entry 017 Track B: Open-Ended Executable Python Synthesis (N=60, 598 hidden sandbox unit tests)
python3 scripts/run_entry017_track_b_open_ended_code_v1.py
```

**Cloud Reproducibility Note:** Local Ollama runs use `temperature = 0.0` and fixed seeds (`SEED_CV = 20261223`, `SEED_SLICE = 20261224`) for deterministic replay. Commercial closed-cloud APIs (`gemini-3.5-flash-lite`, `deepseek-v4-pro`, `deepseek-flash`) are operated by third-party vendors whose backend serving stacks can evolve over time; minor single-item variance is expected on future live calls, while all shipped raw responses from December 2026 are preserved verbatim under `evidence/`.

---

## 4. Protocol for Independent Agents Extending or Attempting to Falsify This Work

If you are an AI agent or researcher tasked with testing a new model family (e.g., Anthropic Claude, OpenAI GPT-5, Meta Llama-4) or attempting to improve/break our router:
1. **Pre-Register First:** Commit your exact hypothesis, sample size `N`, and pass/fail thresholds in git *before* running any live probe on the new target.
2. **Enforce Strict Zero-Lineage Isolation:** Never include a scout or referee from the target model's own vendor family when measuring zero-lineage transfer.
3. **Never Expose Target Labels or Hidden Tests:** Calibrate all router thresholds (`tau_0`, `theta_hurdle`, conformal `q_hat`, inverse-Brier `w_m`) strictly out-of-fold without reading target outputs or hidden unit tests.
4. **Report Negative Results and Counterexamples Honestly:** If an arm ties or regresses, mark it `FALSIFIED` and isolate the mechanism (just as `H14.2`, `H14.4` -> `F8`, and `H15.1` -> `F9` are preserved in [`logs/PRE_REGISTRATION_AUDIT.md`](./logs/PRE_REGISTRATION_AUDIT.md)).
