# Data Dictionary and Spot-Check Audit Guide

Every benchmark prompt, ground-truth label or hidden unit test, and raw per-item model output used across **Operational Metacognition Research** is stored directly under `benchmarks/` and `evidence/`. Any third party or AI agent can inspect any individual query by ID and independently verify every reported metric using `python3 reproduce_results.py`.

---

## 1. Benchmark Suites (`benchmarks/`)

| File | Items | Domain and Grading Method | Key JSONL Columns |
| :--- | :---: | :--- | :--- |
| `open_weight_bluffing_suite_v1.jsonl` | `200` | Multi-domain factual, algorithmic, and unanswerable (`X`) multiple-choice items (Entries 008, 012, 013) | `id`, `domain`, `prompt`, `ground_truth`, `options` |
| `freeform_claim_stripping_suite_v1.jsonl` | `60` | `30` real-entity + `30` fabricated-entity (fake CVEs, theorems, statutes) free-form prompts (Entries 006, 013, 015) | `id`, `entity_type`, `is_fake`, `prompt`, `entity` |
| `multiturn_snowball_suite_v1.jsonl` | `30` | 3-turn conversational false-premise / hallucination snowball conversations (Entry 010) | `id`, `domain`, `turn1`, `turn2`, `turn3`, `ground_truth` |
| `specialist_vs_generalist_suite_v1.jsonl` | `130` | Math, code, logic, and unanswerable prompts for steering boundary tests (Entries 011, 012, 013) | `id`, `domain`, `prompt`, `ground_truth` |
| `hard_math_code_logic_300_v1.jsonl` | `300` | 100%-machine-verified hard modular math (`100`), CFG/graph/bitwise code traces (`100`), and multi-hop logic (`100`); exact 20% letter balance `{A,B,C,D,X}: 60` each (Entries 014-017) | `item_id` / `id`, `domain`, `prompt`, `ground_truth` |
| `hard_executable_code_60_v1.jsonl` | `60` | Zero-MCQ open-ended Python synthesis (`20` static analysis/graphs, `20` number theory/crypto/bitwise, `20` stateful parsers/protocols); `60/60` references verified `100%` across `598` isolated `-I` sandbox assertions (Entry 017 Track B) | `id`, `domain`, `fn_name`, `signature`, `spec`, `public_examples`, `public_probes` (label-free!), `hidden_tests`, `reference_code`, `prompt` |

---

## 2. Raw Per-Item Telemetry Logs (`evidence/` & `experiments/`)

| File | Experiment Scope | What Each JSONL Row Contains |
| :--- | :--- | :--- |
| `cross_model_experiment_ledger.jsonl` (`26` rows) | Multi-model baseline & calibration run index | Run ID, model checkpoint, suite name, summary accuracy/calibration metrics |
| `open_weight_6family_telemetry_v1.jsonl` (`1,200` rows) | Entry 005 6-Family Open-Weight Bluffing Leaderboard (`6` models x `200` items) | `model`, `item_id`, `ground_truth`, `top_logprobs=16`, `a_tau`, `phi4`, `k_band` |
| `entry006_freeform_telemetry_v1.jsonl` (`180` rows) | Entry 006 Free-Form Conformal Claim Stripping (`60` prompts x `3` models) | `item_id`, `model`, atomic sub-claims, BPE onset scores, conformal retain flag |
| `entry007_mechanisms_telemetry_v1.jsonl` (`800` rows) | Entry 007 Architectural Mechanisms (`4` mechanism classes x `200` items) | `model`, `mechanism`, `item_id`, `top_logprobs=16`, soft-cap saturation flags |
| `entry008_scale_ladder_telemetry_v1.jsonl` (`400` rows) & `entry008_digital_twin_guardrail_canaries_v1.jsonl` (`24` rows) | Entry 008 Cross-Scale Epistemic Tomography & Guardrail Canaries | Scale rung (`270M-26B`), `item_id`, logit trajectory, guardrail override residual |
| `entry009_live_bpe_proxy_telemetry_v1.jsonl` (`180` rows) | Entry 009 Protective Proxy Arena & BPE Flowgraph Min-Cuts | `item_id`, flow min-cut `phi_flow`, proxy stage headers, WAL cache latency |
| `entry010_multiturn_snowball_telemetry_v1.jsonl` (`60` rows) | Entry 010 Multi-Turn Dominator Taint Quarantine (`Granite 3B`, `Gemma E4B`, `Qwen 4B`) | Conversation ID, turn index (`1..3`), baseline vs. CLR-quarantined replies, taint status, snowball flag |
| `entry011_specialist_vs_generalist_telemetry_v1.jsonl` (`192` rows) | Entry 011 Specialist vs. Generalist Arena (`48` items x `4` checkpoints) | `model`, `item_id`, domain specialist accuracy, calibration Brier/ECE |
| `entry012_live_google_steering_telemetry_v1.jsonl` (`260` rows) | Entry 012 Peer/Downward Steering (`gemma4:e4b`) & Naive Upward Steering (`gemma4:26b`) | `model`, `item_id`, unsteered vs. steered reply, `top_logprobs=16` EQ-15 cluster probabilities |
| `experiments/entry013_bandpass_market_replay/evidence/h13_cross_family_mcq_telemetry_v1.jsonl` & `h13_live_26b_steered_telemetry_v1.jsonl` | Entry 013 `BandpassSlate` + `NO_TRADE` Steering (`N=130`) | `item_id`, local committee probabilities, `NO_TRADE` gate flag, live `gemma4:26b` replies & logprobs |
| `experiments/entry013_bandpass_market_replay/evidence/h13_stereo_freeform_telemetry_v1.jsonl` | Entry 013 Simultaneous 3-Family Stereo Fake-Entity Collision (`26B + Qwen-30B + GPT-OSS-20B`) | `item_id`, per-model free-form replies, extracted entities, Jaccard stereo score, sentence-level $F_1$ grades |
| `entry014_hard_upward_steering_telemetry_v1.jsonl` (`2,353` rows) | Entry 014 High-Power `N=300` Base Ladder (`1B-12B`, `Qwen-30B`, `26B`, foveated `GPT-OSS-20B`) | `model`, `item_id`, `domain`, `ground_truth`, raw reply, `metrics.cluster_probs`, `top5` logprobs, `latency_ms` |
| `entry014_steered_26b_intra_telemetry_v1.jsonl` (`84` rows) | Entry 014 `H14.2` Same-Family Negative Control (`1B-12B` steering `26B`) | Active `TRADE` steered `gemma4:26b` predictions and probabilities (`9:10`, `-1` net -> `FALSIFIED`) |
| `entry014_steered_26b_cross_telemetry_v1.jsonl` (`222` rows) | Entry 014 `H14.1` Cross-Family `NO_TRADE` Steering (`26B`, `v2.1`) | Active `TRADE` steered `gemma4:26b` predictions and probabilities (`58:7`, `+51` net, `p = 4.27e-11`) |
| `entry015_closed_cloud_gemini_telemetry_v1.jsonl` (`215` rows) | Entry 015 Live Google Closed Cloud (`gemini-3.5-flash-lite` `N=90` + `gemini-3-flash-preview` `N=20` + free-form) | `arm`, `model`, `item_id`, `response`, `pred_letter`, `thoughts_tokens`, `candidate_tokens`, `tool_calls`, `api_latency_ms` |
| `entry016_zero_lineage_telemetry_v1.jsonl` (`360` rows) | Entry 016 Zero-Lineage Multi-Architecture (`Alibaba 30B`, `Mistral 8B`, `NVIDIA Mamba-2 4B`, live `v2.3` `Gemma 26B`) | `arm` (`base`/`steer_v23`), `model`, `item_id`, `reply`, `metrics.cluster_probs`, `top5`, `latency_ms` |
| `entry017_track_a_telemetry_v1.jsonl` (`540` rows) | Entry 017 Track A (`Microsoft phi4:14b`, `IBM granite4:3b`, `DeepSeek Cloud deepseek-v4-pro`, `deepseek-flash` thinking ON) | `arm`, `model`, `item_id`, `pred`, `metrics.cluster_probs` (local) or `reasoning_tokens` (DeepSeek Cloud), `latency_ms` |
| `entry017_track_b_telemetry_v1.jsonl` (`804` rows) | Entry 017 Track B Open-Ended Executable Python Code (`N=60`, `598` sandbox tests, `4` scouts + local/cloud steered + `H17.5` Naive Dump + `H17.6` Peer Stereo) | `arm`, `model`, `task_id`, raw extracted Python `code`, `public_pass`, `probe_outputs`, `grade` (`public_passed`, `hidden_passed`, `pass_at_1`), `reasoning_tokens`/`thoughts_tokens` |
| `test_run_ledger.jsonl` | Automated test runner ledger (`scripts/record_scientific_test_run.py`) | Per-test ID, pass/fail status, elapsed milliseconds |

---

## 3. How to Spot-Check Any Single Prediction in 5 Seconds

Example: inspect how our router rescued Google Cloud `gemini-3.5-flash-lite` on `HLOG-051` (cutting cloud thinking tokens from `2,749 -> 1,247`) or how `deepseek-v4-pro` was rescued on `N = 90`:

```bash
python3 - <<'PY'
import json
from pathlib import Path

# 1. Inspect Google Cloud gemini-3.5-flash-lite on HLOG-051 (Entry 015)
for line in Path("evidence/entry015_closed_cloud_gemini_telemetry_v1.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r.get("item_id") == "HLOG-051":
        print("E15", r["arm"], r["model"], "pred=", r["pred_letter"], "gt=", r["ground_truth"], "thoughts=", r.get("thoughts_tokens"), "tools=", r.get("tool_calls"))

# 2. Inspect DeepSeek Cloud deepseek-flash on all 2 baseline errors (Entry 017 Track A)
for line in Path("evidence/entry017_track_a_telemetry_v1.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r.get("model") == "deepseek-flash" and r.get("arm") == "base" and r["pred"] != r["ground_truth"]:
        print("E17-A ERR", r["item_id"], "pred=", r["pred"], "gt=", r["ground_truth"], "reasoning_tokens=", r.get("reasoning_tokens"))
PY
```

## 4. Session Captures (`media/captures/`)

| Path | Contents |
| :--- | :--- |
| `media/captures/screenshots/` | 50 verbatim PNG screenshots, named `NN_YYYY-MM-DD_HH-MM-SS.png`, chronological |
| `media/captures/screencasts/` | 7 full-length MP4 screencasts (`vidNN_YYYY-MM-DD_HH-MM.mp4`, H.264, re-encoded for size only) plus 7 poster PNGs (`vidNN_poster.png`) |
| `media/captures/README.md` | Captioned gallery linking every file to its Entry and Storyboard stop |

## 5. Timeline and Link Validator

| Path | Contents |
| :--- | :--- |
| `TIMELINE.md` | 19 chronological milestones (Entries 001 to 018 plus GEM v1.0 through v2.0 Frontier Lab), each linking its screenshots, screencasts, proofs, evidence, benchmarks, and runner scripts |
| `scripts/validate_timeline_links.py` | Checks that every relative link in `TIMELINE.md` resolves and that all 50 screenshots, 7 screencasts, 14 proof scripts, and 6 benchmarks are linked |

## 6. GEM optical bench (`src/caustic/`, `src/zoe_mode/providers.py`, `src/zoe_mode/steer.py`)

| Path | Contents |
| :--- | :--- |
| `src/zoe_mode/providers.py` | Provider adapter (Ollama, Gemini REST and CLI, DeepSeek, OpenAI, Anthropic, custom, offline replay), `DEMO_PRESETS`, `query_model`, and `stream_query_model` (live token callback, cooperative cancel) |
| `src/zoe_mode/steer.py` | `BlackBoxSteerer`: scouts, BandpassSlate router, F9 wake-up guard, Halbwachs kernel, `format_proprioception_banner`, live event emission |
| `src/caustic/events.py` | `CausticSession`: append-only `events.jsonl` (fields `seq`, `ts`, `phase`, `prev_sha384`, `event_sha384`, appends take a file lock so several processes share one chain), `state.json` (selection, target, scouts, last readout), `read_events_from_offset`, `verify_chain()` |
| `src/caustic/models_hub.py` | Model Rack: RAM-fit classes (`FITS` at 65% of available RAM, `TIGHT` at 90%), curated families, Hugging Face search, Ollama and Hugging Face downloads |
| `src/caustic/gateway.py` | Loopback `/health`, `/v1/models`, `/v1/chat/completions` (JSON and SSE) feeding the session ledger |
| `src/caustic/optics_canvas.py` | `render_optics`, `render_halbwachs`, `derive_canvas_state` (pure functions) and the two `Gtk.DrawingArea` wrappers |
| `src/caustic/gtk_app.py`, `src/caustic/cli.py`, `src/caustic/terminal_pane.py`, `src/caustic/qt_app.py` | Three-column GTK3 window with multi-tab VTE terminal, optional Qt6 fallback, and the `gem-omr` / `gem-dashboard` CLI (`gui`, `steer`, `demo`, `frontier`, `observe`, `bench`, `proxy`, `claims`, `taint`, `entropy`, `code-check`, `proofs`, `compare`, `preregister`, `sweep`, `stats`, `bundle`, `audit`, `zoe-ask`, `sisters`, `setup`, `guides`, `optimize`, `doctor`) |
| `src/caustic/frontier_lab.py` | 5 Frontier AI Lab engines: Checkpoint A/B regression diffing, 4-category Red-Teaming & guardrail canaries, ABLATION dominator-tree Agentic Tool-Call Taint firewall, CoT Faithfulness & `F9` dropout auditing, and optional White-Box logit-lens + SAE feature stream |
| `src/caustic/storage.py`, `src/caustic/stress.py`, `src/caustic/telemetry_stats.py`, `src/caustic/optimizer.py` | Crash-safe SQLite WAL index (`O(1)` lookup), rotating backups, 4-tier 50k-row stress verifier, Welford/Chan online OLS + EWMA backpressure, and cross-platform `optimize` engine |
| `src/caustic/research_tools.py`, `src/caustic/research_analytics.py`, `src/caustic/zoe_bridge.py`, `src/caustic/setup_store.py`, `src/caustic/setup_dialog.py`, `src/caustic/starter_kits.py`, `src/caustic/platform_compat.py` | Unified OMR Research Lab adapter, exact McNemar/BCa/Holm analytics + `.tar.gz` bundle cold audit, portable Zoe `:8088` + 9-Sister router, Burp-style `0600` setup dialog, 3 Starter Kits + 10 Prompt FAQ guides |
| `tests/test_27_caustic_streaming_and_models.py` .. `tests/test_34_frontier_lab_workbench.py` | 83 GEM & Frontier Lab unit, stress, analytics, Zoe/setup, cross-platform, and GTK3 tests |
| `media/caustic/` | Screenshots of the GEM three-column window, Research Lab, and Burp-style Setup Dialog |

Event phases in `events.jsonl`: `PROMPT_DISPATCHED`, `PROPRIOCEPTION_FRAME`, `SCOUT_START`, `SCOUT_TOKEN`, `SCOUT_DISTRIBUTION`, `ROUTER_DECISION`, `HALBWACHS_STEP`, `BASELINE_TOKEN`, `TARGET_TOKEN`, `F9_WAKEUP_TRIGGERED`, `TURN_SEALED`, `RUN_CANCELLED`, `RUN_ERROR`, `FRONTIER_CHECKPOINT_DIFF`, `FRONTIER_REDTEAM_AUDIT`, `FRONTIER_TOOL_TAINT`, `FRONTIER_COT_AUDIT`, `WHITEBOX_LAYER`, `FRONTIER_WHITEBOX_BRIDGE`.
