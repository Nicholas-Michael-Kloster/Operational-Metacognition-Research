# Operational Metacognition and Ablation: Chronological Research Timeline

**Nicholas Michael Kloster becomes the first person to black-box steer Google's closed-source proprietary AI using the reverse-engineering tool he built (Ablation), fixing 81 mistakes across five rival AIs in the process.**

A reading path through the whole investigation in the order it happened (Dec 22 to Dec 23, 2026). Each milestone links to its screenshots, screencasts, machine-checked proofs, raw telemetry, benchmarks, and runner scripts. Every number below traces to a file in this repository.

[README](./README.md) | [Paper PDF](./paper/paper.pdf) | [Storyboard](./STORYBOARD.md) | [Captures gallery](./media/captures/README.md) | [Reproduce](./REPRODUCE.md) | [Research logbook](./RESEARCH_LOGBOOK.md) | [SHA-384 manifest](./SHA384SUMS.txt)

| Google Cloud Gemini | 5 rival local AIs | DeepSeek Cloud v4-pro | Local router |
| :--- | :--- | :--- | :--- |
| 86.7% -> 96.7% (10:1, p = 0.0117, -23% thoughts) | 81:0 over 450 queries | 67.8% -> 90.0% (21:1) | 0.13 ms; 52 proofs; 231/231 tests |

## Jump index

| # | When / Entry | Milestone | Key metric | Artifacts |
| :-: | :--- | :--- | :--- | :--- |
| 01 | Dec 22, 11:18-11:19 / Entries 001-004 | [Naming the Field, the 250-Question Arena, and Honesty Standards](#01-dec-22-1118-1119--entries-001-004-naming-the-field-the-250-question-arena-and-honesty-standards) | 63/63 integrity tests; 0.0% blind-commit on Arms C and D | 4 shots, 0 videos, 12 data/proof/code files |
| 02 | Dec 22, 12:41 / Entry 005 | [Differential Entropy Ingestion and Live Arena Audit](#02-dec-22-1241--entry-005-differential-entropy-ingestion-and-live-arena-audit) | 56/56 book pages and 203/203 images archived privately | 1 shots, 0 videos, 4 data/proof/code files |
| 03 | Dec 22, 13:24-13:26 / Entry 006 | [Ablation BERT + 4-Gram Jaccard Link and Conformal Factuality](#03-dec-22-1324-1326--entry-006-ablation-bert--4-gram-jaccard-link-and-conformal-factuality) | |C(x)| = A_tau(p) identity | 2 shots, 0 videos, 5 data/proof/code files |
| 04 | Dec 22 / Entry 007 | [Architectural Mechanisms: Softcap, Sparse MoE, and Transfer Entropy](#04-dec-22--entry-007-architectural-mechanisms-softcap-sparse-moe-and-transfer-entropy) | Mechanism receipts v4 | 0 shots, 0 videos, 5 data/proof/code files |
| 05 | Dec 22, 13:51-15:32 / Entry 008 | [Gustafson Boundary and 100x Shadow White-Box Tomography](#05-dec-22-1351-1532--entry-008-gustafson-boundary-and-100x-shadow-white-box-tomography) | gamma_ID = 0; 270M to 26B scale ladder | 4 shots, 1 videos, 6 data/proof/code files |
| 06 | Dec 22 / Entry 009 | [Protective Proxy Arena and Live BPE Gate (zoe-mode proxy)](#06-dec-22--entry-009-protective-proxy-arena-and-live-bpe-gate-zoe-mode-proxy) | OpenAI-compatible proxy | 0 shots, 0 videos, 5 data/proof/code files |
| 07 | Dec 22 / Entry 010 | [Dominator-Tree CLR Taint Firewall and Hawkes/CUSUM Multi-Turn Breaker](#07-dec-22--entry-010-dominator-tree-clr-taint-firewall-and-hawkescusum-multi-turn-breaker) | -83.3% to -100.0% multi-turn snowballs | 0 shots, 0 videos, 7 data/proof/code files |
| 08 | Dec 22, 17:47 / Entry 011 | [Specialist vs. Generalist, 0.658 ms WAL Cache, and the Execution Lock-In](#08-dec-22-1747--entry-011-specialist-vs-generalist-0658-ms-wal-cache-and-the-execution-lock-in) | 0.658 ms WAL cache | 1 shots, 0 videos, 7 data/proof/code files |
| 09 | Dec 22, 19:12-19:15 / Entry 012 | [Google Constellation Scorecard: 99% X-Ray and the First Steering Boundary](#09-dec-22-1912-1915--entry-012-google-constellation-scorecard-99-x-ray-and-the-first-steering-boundary) | 0.9901 AUROC; steering 26B upward failed (93.1% -> 91.5%) | 6 shots, 0 videos, 5 data/proof/code files |
| 10 | Dec 22, 19:52-21:26 / Entry 013 | [Breaking the Three Industry Walls](#10-dec-22-1952-2126--entry-013-breaking-the-three-industry-walls) | 99.2% AUROC; F1 0.602 -> 0.881; 93.1% -> 96.2% (4:0) | 3 shots, 1 videos, 3 data/proof/code files |
| 11 | Dec 23, 00:33-02:40 / Entry 014 setup | [Working-Memory Cliff and the 5-Stage Ablation to Zoe Mode Fusion](#11-dec-23-0033-0240--entry-014-setup-working-memory-cliff-and-the-5-stage-ablation-to-zoe-mode-fusion) | 95.0% on X traps vs. 43.3% on one-pass multi-step | 6 shots, 1 videos, 2 data/proof/code files |
| 12 | Dec 23, 02:39-03:07 / Literature audit | [Scientific Positioning and Four Unique Contributions](#12-dec-23-0239-0307--literature-audit-scientific-positioning-and-four-unique-contributions) | 4 combined mechanisms with no prior combination found | 5 shots, 0 videos, 0 data/proof/code files |
| 13 | Dec 23, 04:13-05:09 / Entry 014 | [The N = 300 Landslide: 53.7% -> 70.7% (+51 net, p = 4.27e-11)](#13-dec-23-0413-0509--entry-014-the-n--300-landslide-537---707-51-net-p--427e-11) | 58 rescues : 7 losses; same-family control 9 : 10 | 5 shots, 1 videos, 7 data/proof/code files |
| 14 | Dec 23, 05:09-05:59 / Entry 015 | [Counterexample F8 Solved (v2.3) and a Live Closed-Cloud Google Gemini](#14-dec-23-0509-0559--entry-015-counterexample-f8-solved-v23-and-a-live-closed-cloud-google-gemini) | 86.7% -> 96.7% (10:1, p = 0.0117); F9: 23x error odds | 4 shots, 2 videos, 5 data/proof/code files |
| 15 | Dec 23, 06:57-08:28 / Entries 016 and 017 Track A | [Five Rival Architectures at 81:0, Plus DeepSeek Cloud](#15-dec-23-0657-0828--entries-016-and-017-track-a-five-rival-architectures-at-810-plus-deepseek-cloud) | 81 rescues, 0 losses over 450 queries; DeepSeek v4-pro 67.8% -> 90.0% | 3 shots, 1 videos, 8 data/proof/code files |
| 16 | Dec 23 / Entry 017 Track B | [Open-Ended Executable Python Synthesis (N = 60, 598 Sandbox Tests)](#16-dec-23--entry-017-track-b-open-ended-executable-python-synthesis-n--60-598-sandbox-tests) | Naive dumps hurt (2:7); gated witness 4:3 | 0 shots, 0 videos, 7 data/proof/code files |
| 17 | Dec 23, 13:45-13:54 / Entry 018 | [Halbwachs (1993) Synchronous Reactive Verification](#17-dec-23-1345-1354--entry-018-halbwachs-1993-synchronous-reactive-verification) | 6 -> 3 bisimulation; 0 violations over 10 states; 52 proofs; 155/155 tests | 6 shots, 0 videos, 7 data/proof/code files |
| 18 | Dec 23, 17:00-17:45 / GEM v1.0 | [GEM: Live Pink-to-Blue Optical Bench](#18-dec-23-1700-1745--gem-v10-live-pink-to-blue-optical-bench) | 3-column GTK3 window; SHA-384 event chain; 25 new tests | 1 shots, 0 videos, 11 data/proof/code files |
| 19 | Dec 23, 19:00-21:45 / GEM v1.1-v2.0 | [GEM Native Three-OS & Frontier AI Lab Workbench](#19-dec-23-1900-2145--gem-v11-v20-native-three-os-and-frontier-ai-lab-workbench) | 1.0 MB Universal Swift macOS + C# WPF Windows; 5 Frontier Lab engines; 231/231 tests | 2 shots, 0 videos, 16 data/proof/code files |
| 20 | Dec 24, 06:00-06:25 / Entry 019 | [Edge Coprocessor & Embedding MRL Tomography (F10, F11)](#20-dec-24-0600-0625--entry-019-edge-coprocessor--embedding-mrl-tomography-f10-f11) | FunctionGemma 14/14 BLOCK_EXFIL; EmbeddingGemma 0.9987 RAG vs 0.354-0.486 F11 | 0 shots, 1 video, 4 data/proof/code files |
| 21 | Dec 24, 06:30-07:05 / Entry 020 | [Offline LoRA Fine-Tuning of FunctionGemma 270M](#21-dec-24-0630-0705--entry-020-offline-lora-fine-tuning-of-functiongemma-270m-gem-functiongemmalatest) | Held-out GEM-8 9/24 -> 23/24 (14:0, p=0.000122); spillover 10/24 -> 0/24 | 0 shots, 1 video, 6 data/proof/code files |
| 22 | Dec 24, 07:10-07:55 / Entry 021 | [Live Session Absorb, Pinning, F12, Zoe GBNF & Micro-LoRA](#22-dec-24-0710-0755--entry-021-live-session-absorb-shared-pinning-counterexample-f12-zoe-gbnf--micro-lora-2424-024-spillover) | Held-out GEM-8 24/24 (100.0%), 0/24 spillover; Zoe+GBNF 4/4 (100%) | 0 shots, 1 video, 10 data/proof/code files |
| 23 | Dec 24, 08:05-08:50 / Entry 022 | [TinyLlama Hallucination Autopsy, F13/F14, Mixed-F16 LoRA & 0-Peer Seismograph](#23-dec-24-0805-0850--entry-022-tinyllama-hallucination-autopsy-f13f14-mixed-f16-lora-0-peer-seismograph--22-layer-logit-lens) | Mixed-F16 LoRA 12:0 solo (p=0.000488); 0-Peer Seismograph 10/12; Full GEM stack 24/24 | 0 shots, 0 videos, 13 data/proof/code files |

## 01. Dec 22, 11:18-11:19 | Entries 001-004: Naming the Field, the 250-Question Arena, and Honesty Standards

Defined Operational Metacognition across four named machine-learning subfields (selective prediction, uncertainty quantification and calibration, white-box logit gating with conformal risk control, heterogeneous multi-model ensembling). The 250-question arena (200 real questions, 50 impossible traps) passed 63/63 math and code integrity tests. Arms C and D caught 50/50 traps (0.0% unsafe blind-commit) and Arm D reached the best AURC (0.0988).

**Key metric:** 63/63 integrity tests; 0.0% blind-commit on Arms C and D

- A raw probability score is a measurement. It is not proof and it is not permission to act.
- Logged weak spots openly: ECE 0.18 to 0.21 is still too high, and external benchmarks, separate calibration splits, and bootstrap confidence intervals were listed as the next gaps.

![screenshot 01](./media/captures/screenshots/01_2026-12-22_11-18-37.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [01](./media/captures/screenshots/01_2026-12-22_11-18-37.png) [02](./media/captures/screenshots/02_2026-12-22_11-19-00.png) [03](./media/captures/screenshots/03_2026-12-22_11-19-19.png) [04](./media/captures/screenshots/04_2026-12-22_11-19-40.png)
- **Figures:** [`layer_cake_vs_shannon_pole.gif`](./media/layer_cake_vs_shannon_pole.gif), [`threshold_filtration_animation.gif`](./media/threshold_filtration_animation.gif)
- **Proof scripts:** [`verify_four_book_upgrades_v2.py`](./proofs/verify_four_book_upgrades_v2.py)
- **Evidence:** [`arena_statistical_significance_and_calibration.json`](./evidence/arena_statistical_significance_and_calibration.json), [`five_book_arena_ablation_summary.json`](./evidence/five_book_arena_ablation_summary.json), [`four_book_proof_receipts_v2.json`](./evidence/four_book_proof_receipts_v2.json), [`sympy_proof_receipts.json`](./evidence/sympy_proof_receipts.json), [`phase_diagram_sweep.json`](./evidence/phase_diagram_sweep.json), [`blind_multifamily_thm15_dk_study.json`](./evidence/blind_multifamily_thm15_dk_study.json), [`open_weight_6family_leaderboard_v1.json`](./evidence/open_weight_6family_leaderboard_v1.json), [`open_weight_6family_telemetry_v1.jsonl`](./evidence/open_weight_6family_telemetry_v1.jsonl)
- **Benchmarks:** [`open_weight_bluffing_suite_v1.jsonl`](./benchmarks/open_weight_bluffing_suite_v1.jsonl)
- **Runner scripts:** [`evaluate_arena_calibration_and_significance.py`](./scripts/evaluate_arena_calibration_and_significance.py), [`build_open_weight_bluffing_suite_v1.py`](./scripts/build_open_weight_bluffing_suite_v1.py)

</details>

## 02. Dec 22, 12:41 | Entry 005: Differential Entropy Ingestion and Live Arena Audit

Read the Handbook of Differential Entropy through Folio into private scratch (no book text is in this repository) and used it to ground Accessible Volume, heavy-tail count entropies, and time-delayed transfer entropy for token-stream cascades.

**Key metric:** 56/56 book pages and 203/203 images archived privately

- Discrete versus continuous entropy and typical-set volume motivate the accessible-volume count A_tau(p).
- Closed-form heavy-tail and count entropies (negative binomial, Yule-Simon, Zeta, Pareto) were checked against the arena data.

![screenshot 05](./media/captures/screenshots/05_2026-12-22_12-41-23.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [05](./media/captures/screenshots/05_2026-12-22_12-41-23.png)
- **Proof scripts:** [`verify_differential_entropy_upgrades_v3.py`](./proofs/verify_differential_entropy_upgrades_v3.py)
- **Evidence:** [`differential_entropy_live_arena_audit.json`](./evidence/differential_entropy_live_arena_audit.json), [`differential_entropy_proof_receipts_v3.json`](./evidence/differential_entropy_proof_receipts_v3.json)
- **Runner scripts:** [`evaluate_differential_entropy_on_arena.py`](./scripts/evaluate_differential_entropy_on_arena.py)

</details>

## 03. Dec 22, 13:24-13:26 | Entry 006: Ablation BERT + 4-Gram Jaccard Link and Conformal Factuality

Showed that split-conformal set size equals Accessible Volume at tau = 1 - q_hat, then bridged the Ablation signature matcher (BERT embeddings plus a 4-gram Jaccard structural floor of 0.15) into long-text conformal claim stripping.

**Key metric:** |C(x)| = A_tau(p) identity

- Hand-tuned thresholds in Ablation become a formal (1 - alpha) coverage guarantee once calibrated with split conformal.
- Free-form claims are stripped when their semantic score and structural corroboration fall below the conformal cutoff.

![screenshot 06](./media/captures/screenshots/06_2026-12-22_13-24-21.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [06](./media/captures/screenshots/06_2026-12-22_13-24-21.png) [07](./media/captures/screenshots/07_2026-12-22_13-26-25.png)
- **Figures:** [`fig2_static_claim_graph_workflow.png`](./media/fig2_static_claim_graph_workflow.png)
- **Evidence:** [`entry006_conformal_claim_stripping_v1.json`](./evidence/entry006_conformal_claim_stripping_v1.json), [`entry006_freeform_telemetry_v1.jsonl`](./evidence/entry006_freeform_telemetry_v1.jsonl)
- **Benchmarks:** [`freeform_claim_stripping_suite_v1.jsonl`](./benchmarks/freeform_claim_stripping_suite_v1.jsonl)
- **Runner scripts:** [`build_freeform_claim_suite_v1.py`](./scripts/build_freeform_claim_suite_v1.py), [`run_entry006_freeform_conformal_claims.py`](./scripts/run_entry006_freeform_conformal_claims.py)

</details>

## 04. Dec 22 | Entry 007: Architectural Mechanisms: Softcap, Sparse MoE, and Transfer Entropy

Tested how logit softcapping and sparse mixture-of-experts effective scale change what an accessible-volume gate can read, and wired time-delayed transfer entropy into the token-stream analysis.

**Key metric:** Mechanism receipts v4

- Each mechanism claim is paired with a SymPy receipt and a telemetry file.

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Proof scripts:** [`verify_entry007_softcap_and_moe_v4.py`](./proofs/verify_entry007_softcap_and_moe_v4.py)
- **Evidence:** [`entry007_architectural_mechanisms_v1.json`](./evidence/entry007_architectural_mechanisms_v1.json), [`entry007_mechanism_proof_receipts_v4.json`](./evidence/entry007_mechanism_proof_receipts_v4.json), [`entry007_mechanisms_telemetry_v1.jsonl`](./evidence/entry007_mechanisms_telemetry_v1.jsonl)
- **Runner scripts:** [`run_entry007_architectural_mechanisms.py`](./scripts/run_entry007_architectural_mechanisms.py)

</details>

## 05. Dec 22, 13:51-15:32 | Entry 008: Gustafson Boundary and 100x Shadow White-Box Tomography

Established the honest limit first: raw weights (W_Q, W_K, W_V) cannot be identified through an API (Gustafson partial identification, gamma_ID = 0). Then built the external alternative, a shadow white-box that predicts epistemic state and safety-clamp residuals across a 100x parameter span.

**Key metric:** gamma_ID = 0; 270M to 26B scale ladder

- Fixed two traps in the source equation: degrees-of-freedom overfitting, and the effective scale N_* of a sparse MoE model.
- Digital-twin guardrail canaries probe hidden safety clamps without target logprobs.

![screenshot 08](./media/captures/screenshots/08_2026-12-22_13-51-25.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [08](./media/captures/screenshots/08_2026-12-22_13-51-25.png) [09](./media/captures/screenshots/09_2026-12-22_13-51-35.png) [10](./media/captures/screenshots/10_2026-12-22_14-54-00.png) [11](./media/captures/screenshots/11_2026-12-22_14-54-07.png)
- **Screencasts:** [vid01 (78 s, 9.4 MB)](./media/captures/screencasts/vid01_2026-12-22_15-32.mp4)
- **Proof scripts:** [`verify_entry008_epistemic_re_tomography_v5.py`](./proofs/verify_entry008_epistemic_re_tomography_v5.py)
- **Evidence:** [`entry008_cross_scale_tomography_v1.json`](./evidence/entry008_cross_scale_tomography_v1.json), [`entry008_digital_twin_guardrail_canaries_v1.jsonl`](./evidence/entry008_digital_twin_guardrail_canaries_v1.jsonl), [`entry008_scale_ladder_telemetry_v1.jsonl`](./evidence/entry008_scale_ladder_telemetry_v1.jsonl), [`entry008_tomography_proof_receipts_v5.json`](./evidence/entry008_tomography_proof_receipts_v5.json)
- **Runner scripts:** [`run_entry008_scale_tomography_and_fusion.py`](./scripts/run_entry008_scale_tomography_and_fusion.py)

</details>

## 06. Dec 22 | Entry 009: Protective Proxy Arena and Live BPE Gate (zoe-mode proxy)

Put the gates in front of a live model as an OpenAI-compatible proxy and measured them against a protective arena with live byte-pair-encoding telemetry.

**Key metric:** OpenAI-compatible proxy

- The proxy only measures and recommends. It never takes an external action.

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Proof scripts:** [`verify_entry009_protective_proxy_v1.py`](./proofs/verify_entry009_protective_proxy_v1.py)
- **Evidence:** [`entry009_protective_proxy_arena_v1.json`](./evidence/entry009_protective_proxy_arena_v1.json), [`entry009_live_bpe_proxy_telemetry_v1.jsonl`](./evidence/entry009_live_bpe_proxy_telemetry_v1.jsonl), [`entry009_proxy_proof_receipts_v1.json`](./evidence/entry009_proxy_proof_receipts_v1.json)
- **Runner scripts:** [`run_entry009_protective_proxy_arena.py`](./scripts/run_entry009_protective_proxy_arena.py)

</details>

## 07. Dec 22 | Entry 010: Dominator-Tree CLR Taint Firewall and Hawkes/CUSUM Multi-Turn Breaker

Ported compiler dominator trees (Cooper-Harvey-Kennedy) and a CLR taint lattice from the Ablation binary-analysis toolkit into live conversations, with a Hawkes/CUSUM early circuit breaker.

**Key metric:** -83.3% to -100.0% multi-turn snowballs

- Granite 3B: -83.3% snowballs at 0.13 ms router CPU. Gemma E4B: -85.7% (0.65 ms WAL cache). Qwen 4B: -100.0% (10/10 tamper blocks).
- Without the firewall, a model that lies on turn 1 repeats the lie on turns 2 and 3 in 87.5% to 100% of conversations.

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Figures:** [`fig5_conformal_claim_and_graph_taint.png`](./media/fig5_conformal_claim_and_graph_taint.png)
- **Proof scripts:** [`verify_entry010_dominator_taint_and_aci_v1.py`](./proofs/verify_entry010_dominator_taint_and_aci_v1.py)
- **Evidence:** [`entry010_dominator_taint_and_aci_v1.json`](./evidence/entry010_dominator_taint_and_aci_v1.json), [`entry010_multiturn_snowball_telemetry_v1.jsonl`](./evidence/entry010_multiturn_snowball_telemetry_v1.jsonl), [`entry010_taint_aci_proof_receipts_v1.json`](./evidence/entry010_taint_aci_proof_receipts_v1.json)
- **Benchmarks:** [`multiturn_snowball_suite_v1.jsonl`](./benchmarks/multiturn_snowball_suite_v1.jsonl)
- **Runner scripts:** [`build_multiturn_snowball_suite_v1.py`](./scripts/build_multiturn_snowball_suite_v1.py), [`run_entry010_dominator_taint_and_aci.py`](./scripts/run_entry010_dominator_taint_and_aci.py)

</details>

## 08. Dec 22, 17:47 | Entry 011: Specialist vs. Generalist, 0.658 ms WAL Cache, and the Execution Lock-In

Compared specialist and generalist models, fixed the Harmony parser, and locked the execution order for Entry 012 (Google constellation prediction and steering) before running it.

**Key metric:** 0.658 ms WAL cache

- Pre-registration discipline: hypotheses were committed to git before the experiment ran.

![screenshot 12](./media/captures/screenshots/12_2026-12-22_17-47-58.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [12](./media/captures/screenshots/12_2026-12-22_17-47-58.png)
- **Proof scripts:** [`verify_entry011_v2_monograph_upgrades.py`](./proofs/verify_entry011_v2_monograph_upgrades.py)
- **Evidence:** [`entry011_v2_specialist_and_fixes_v1.json`](./evidence/entry011_v2_specialist_and_fixes_v1.json), [`entry011_specialist_vs_generalist_telemetry_v1.jsonl`](./evidence/entry011_specialist_vs_generalist_telemetry_v1.jsonl), [`entry011_v2_proof_receipts_v1.json`](./evidence/entry011_v2_proof_receipts_v1.json)
- **Benchmarks:** [`specialist_vs_generalist_suite_v1.jsonl`](./benchmarks/specialist_vs_generalist_suite_v1.jsonl)
- **Runner scripts:** [`build_specialist_vs_generalist_suite_v1.py`](./scripts/build_specialist_vs_generalist_suite_v1.py), [`run_entry011_v2_specialist_and_fixes.py`](./scripts/run_entry011_v2_specialist_and_fixes.py)

</details>

## 09. Dec 22, 19:12-19:15 | Entry 012: Google Constellation Scorecard: 99% X-Ray and the First Steering Boundary

Small local models predicted hidden hesitation of gemma4:26b at 99.0% and guardrail clamps at 96.5% with zero target logprobs, and steered a 4.5B peer upward. Steering the 26B model with 1B to 12B hints failed (H12.2), and the failure is kept in the record.

**Key metric:** 0.9901 AUROC; steering 26B upward failed (93.1% -> 91.5%)

| Goal | Result | Detail |
| :--- | :--- | :--- |
| See hidden runner-up choices | YES | 96.0% in a 1.2-option shortlist |
| Predict hidden hesitation or error | YES | 0.9901 AUROC, zero logprobs |
| Detect hidden guardrail overrides | YES | 0.9653 AUROC, zero false alarms |
| Steer a peer 4.5B model | YES | 80.8% -> 83.8% (82.3% live) |
| Steer 26B upward with models of 12B or smaller | NO | 93.1% -> 91.5%, net -2 |
| Beat solo 12B on exact top-1 match | TIE / NO | 91.5% vs. 92.5%, probability error -49.5% |
| Cut free-form and multi-turn hallucinations | YES | Free-form 36%-64% -> 4%-6%; snowballs -75% to -90% |

![screenshot 13](./media/captures/screenshots/13_2026-12-22_19-12-23.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [13](./media/captures/screenshots/13_2026-12-22_19-12-23.png) [14](./media/captures/screenshots/14_2026-12-22_19-13-42.png) [15](./media/captures/screenshots/15_2026-12-22_19-14-48.png) [16](./media/captures/screenshots/16_2026-12-22_19-15-17.png) [17](./media/captures/screenshots/17_2026-12-22_19-15-29.png) [18](./media/captures/screenshots/18_2026-12-22_19-15-38.png)
- **Proof scripts:** [`verify_entry012_google_steering_v1.py`](./proofs/verify_entry012_google_steering_v1.py)
- **Evidence:** [`entry012_google_predict_and_steer_v1.json`](./evidence/entry012_google_predict_and_steer_v1.json), [`entry012_live_google_steering_telemetry_v1.jsonl`](./evidence/entry012_live_google_steering_telemetry_v1.jsonl), [`entry012_google_steering_proof_receipts_v1.json`](./evidence/entry012_google_steering_proof_receipts_v1.json)
- **Runner scripts:** [`run_entry012_google_predict_and_steer.py`](./scripts/run_entry012_google_predict_and_steer.py)

</details>

## 10. Dec 22, 19:52-21:26 | Entry 013: Breaking the Three Industry Walls

Combined the BandpassSlate router (Paper #29) with a market-style NO_TRADE gate. The router reads a hidden 26B model at 0.9917 AUROC, three-family stereo vision lifts fake-entity claim F1 from 0.602 to 0.881 (24 wins, 1 loss, p = 0.000008), and the gated slate lifts gemma4:26b from 93.1% to 96.2% (4 rescues, 0 losses, silent on 78.5% of prompts).

**Key metric:** 99.2% AUROC; F1 0.602 -> 0.881; 93.1% -> 96.2% (4:0)

- Black-box wall: 96.5% of hidden runner-up choices and 96.5% of guardrail overrides found with zero target logprobs.
- Committee wall: naive voting hurt (93.1% -> 91.5%); gating plus outside families fixed it.
- Honest limit: 4:0 on N = 130 had p = 0.079, so a larger test was pre-registered (Entry 014).

![screenshot 19](./media/captures/screenshots/19_2026-12-22_19-52-54.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [19](./media/captures/screenshots/19_2026-12-22_19-52-54.png) [20](./media/captures/screenshots/20_2026-12-22_21-25-45.png) [21](./media/captures/screenshots/21_2026-12-22_21-26-58.png)
- **Screencasts:** [vid02 (21 s, 3.8 MB)](./media/captures/screencasts/vid02_2026-12-22_19-54.mp4)
- **Figures:** [`fig1_architecture_workflow.png`](./media/fig1_architecture_workflow.png), [`fig3_upstream_bandpass_routing.png`](./media/fig3_upstream_bandpass_routing.png)
- **Proof scripts:** [`verify_bandpass_market_theorems_v1.py`](./proofs/verify_bandpass_market_theorems_v1.py)
- **Evidence:** [`entry013_bandpass_market_constellation_v1.json`](./evidence/entry013_bandpass_market_constellation_v1.json), [`entry013_bandpass_market_proof_receipts_v1.json`](./evidence/entry013_bandpass_market_proof_receipts_v1.json)

</details>

## 11. Dec 23, 00:33-02:40 | Entry 014 setup: Working-Memory Cliff and the 5-Stage Ablation to Zoe Mode Fusion

Built a 300-question solver-verified hard suite (math, code control-flow tracing, multi-hop logic) to escape the 93% ceiling. Diagnosed why gemma4:26b scores 95.0% on impossible traps but 43.3% on multi-step compute without a scratchpad, and mapped five Ablation passes into Zoe Mode.

**Key metric:** 95.0% on X traps vs. 43.3% on one-pass multi-step

- The five passes: version-delta diffing, BERT plus structural Jaccard, Edmonds-Karp CFG min-cut, dominator tree plus CLR taint, and the SHA-384 partition cache.

![Working-memory cliff](./media/working_memory_cliff_ascii.png)

![ABLATION to Zoe Mode fusion](./media/program_analysis_fusion_ascii.png)

![screenshot 22](./media/captures/screenshots/22_2026-12-23_00-33-01.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [22](./media/captures/screenshots/22_2026-12-23_00-33-01.png) [23](./media/captures/screenshots/23_2026-12-23_02-18-57.png) [24](./media/captures/screenshots/24_2026-12-23_02-23-15.png) [25](./media/captures/screenshots/25_2026-12-23_02-25-24.png) [26](./media/captures/screenshots/26_2026-12-23_02-28-43.png) [27](./media/captures/screenshots/27_2026-12-23_02-29-04.png)
- **Screencasts:** [vid03 (59 s, 2.6 MB)](./media/captures/screencasts/vid03_2026-12-23_02-40.mp4)
- **Figures:** [`working_memory_cliff_ascii.png`](./media/working_memory_cliff_ascii.png), [`program_analysis_fusion_ascii.png`](./media/program_analysis_fusion_ascii.png)
- **Benchmarks:** [`hard_math_code_logic_300_v1.jsonl`](./benchmarks/hard_math_code_logic_300_v1.jsonl)
- **Runner scripts:** [`build_hard_math_code_logic_300_v1.py`](./scripts/build_hard_math_code_logic_300_v1.py)

</details>

## 12. Dec 23, 02:39-03:07 | Literature audit: Scientific Positioning and Four Unique Contributions

Mapped the work to named fields (selective abstention, conformal risk control, inference-time steering, black-box uncertainty) and identified four mechanisms that the 2024-2026 literature surveyed here does not combine: binary reverse-engineering graph passes for hallucinations, dual-pass BandpassSlate with a NO_TRADE gate, scale-ladder shadow tomography with a Gustafson bound, and cross-family stereo collision with machine-checked proofs.

**Key metric:** 4 combined mechanisms with no prior combination found

- Scope: this is a literature survey by the authors, not a claim that no unpublished work exists.

![screenshot 28](./media/captures/screenshots/28_2026-12-23_02-39-26.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [28](./media/captures/screenshots/28_2026-12-23_02-39-26.png) [29](./media/captures/screenshots/29_2026-12-23_02-44-24.png) [30](./media/captures/screenshots/30_2026-12-23_02-54-09.png) [31](./media/captures/screenshots/31_2026-12-23_02-56-19.png) [32](./media/captures/screenshots/32_2026-12-23_03-07-53.png)
- **Documents:** [`paper.pdf`](./paper/paper.pdf), [`paper.tex`](./paper/paper.tex), [`EQUATIONS_AND_THEOREMS.md`](./math/EQUATIONS_AND_THEOREMS.md), [`RESEARCH_LOGBOOK.md`](./RESEARCH_LOGBOOK.md)

</details>

## 13. Dec 23, 04:13-05:09 | Entry 014: The N = 300 Landslide: 53.7% -> 70.7% (+51 net, p = 4.27e-11)

With the frozen v2.1 router untouched, cross-family steering lifted gemma4:26b from 161/300 to 212/300 (+17.0 points, 95% BCa CI +12.0 to +22.0). The blind gate caught 139/139 of the model's mistakes before escalation, and the same-family control (H14.2) landed at -1 net as predicted.

**Key metric:** 58 rescues : 7 losses; same-family control 9 : 10

- Brier error fell 36.8% (0.4270 -> 0.2701). The NO_TRADE gate stayed silent on 26.0% of prompts.
- By domain: hard math 65% -> 78%, hard code 52% -> 63%, hard multi-hop logic 44% -> 71%.
- Boundary results kept: H14.3 blind AUROC 0.743 (below the 0.80 bar), H14.4 raw AUROC 0.733.

![N=300 live finish](./media/live_n300_landslide_finish.gif)

![screenshot 33](./media/captures/screenshots/33_2026-12-23_04-13-48.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [33](./media/captures/screenshots/33_2026-12-23_04-13-48.png) [34](./media/captures/screenshots/34_2026-12-23_04-14-55.png) [35](./media/captures/screenshots/35_2026-12-23_04-37-54.png) [36](./media/captures/screenshots/36_2026-12-23_05-09-38.png) [37](./media/captures/screenshots/37_2026-12-23_05-09-45.png)
- **Screencasts:** [vid04 (27 s, 2.0 MB)](./media/captures/screencasts/vid04_2026-12-23_04-56.mp4)
- **Figures:** [`live_n300_landslide_finish.gif`](./media/live_n300_landslide_finish.gif), [`fig4_notrade_upward_steering.png`](./media/fig4_notrade_upward_steering.png)
- **Proof scripts:** [`verify_entry014_power_and_notrade_v1.py`](./proofs/verify_entry014_power_and_notrade_v1.py)
- **Evidence:** [`entry014_hard_upward_steering_v1.json`](./evidence/entry014_hard_upward_steering_v1.json), [`entry014_hard_upward_steering_telemetry_v1.jsonl`](./evidence/entry014_hard_upward_steering_telemetry_v1.jsonl), [`entry014_steered_26b_cross_telemetry_v1.jsonl`](./evidence/entry014_steered_26b_cross_telemetry_v1.jsonl), [`entry014_steered_26b_intra_telemetry_v1.jsonl`](./evidence/entry014_steered_26b_intra_telemetry_v1.jsonl), [`entry014_power_proof_receipts_v1.json`](./evidence/entry014_power_proof_receipts_v1.json)
- **Runner scripts:** [`run_entry014_hard_upward_steering_v1.py`](./scripts/run_entry014_hard_upward_steering_v1.py)

</details>

## 14. Dec 23, 05:09-05:59 | Entry 015: Counterexample F8 Solved (v2.3) and a Live Closed-Cloud Google Gemini

Competence weighting (v2.3) removed all 6 single-shot dilution losses of counterexample F8 (slate accuracy 75.0% -> 95.7%, Brier -66.2%). The same router then steered live Google Cloud gemini-3.5-flash-lite (no weights, no logprobs) from 78 to 87 of 90 correct, matching the heavier gemini-3-flash-preview tier at 95.0% while cutting active thinking tokens 23.0%.

**Key metric:** 86.7% -> 96.7% (10:1, p = 0.0117); F9: 23x error odds

- Counterexample F9: Google's server set thoughts = 0 on 18/90 (20%) of hard queries, dropping accuracy from 95.8% to 50.0% (23.0x error odds, Fisher p = 1.10e-5). An external prompt gate woke thinking back up and rescued 6/6.
- Honest results: H15.1 (continuous thoughts correlation) and H15.4 (dual-cloud ladder, cut short by a 20 requests-per-day quota) were falsified.

![screenshot 38](./media/captures/screenshots/38_2026-12-23_05-22-49.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [38](./media/captures/screenshots/38_2026-12-23_05-22-49.png) [39](./media/captures/screenshots/39_2026-12-23_05-30-46.png) [40](./media/captures/screenshots/40_2026-12-23_05-59-25.png) [41](./media/captures/screenshots/41_2026-12-23_05-59-56.png)
- **Screencasts:** [vid05 (479 s, 19.7 MB)](./media/captures/screencasts/vid05_2026-12-23_05-11.mp4) [vid06 (108 s, 11.0 MB)](./media/captures/screencasts/vid06_2026-12-23_05-57.mp4)
- **Proof scripts:** [`verify_entry015_cloud_tomography_and_f8_fix_v1.py`](./proofs/verify_entry015_cloud_tomography_and_f8_fix_v1.py)
- **Evidence:** [`entry015_closed_cloud_gemini_v1.json`](./evidence/entry015_closed_cloud_gemini_v1.json), [`entry015_closed_cloud_gemini_telemetry_v1.jsonl`](./evidence/entry015_closed_cloud_gemini_telemetry_v1.jsonl), [`entry015_cloud_tomography_proof_receipts_v1.json`](./evidence/entry015_cloud_tomography_proof_receipts_v1.json)
- **Runner scripts:** [`run_entry015_closed_cloud_gemini_v1.py`](./scripts/run_entry015_closed_cloud_gemini_v1.py)

</details>

## 15. Dec 23, 06:57-08:28 | Entries 016 and 017 Track A: Five Rival Architectures at 81:0, Plus DeepSeek Cloud

Entry 016 broke the same-family coincidence objection with 57:0 across Alibaba, Mistral, and a non-Transformer NVIDIA Mamba-2 model. Entry 017 Track A added Microsoft Phi-4 and IBM Granite for 81:0 over 450 queries, and steered a second closed cloud (DeepSeek) live.

**Key metric:** 81 rescues, 0 losses over 450 queries; DeepSeek v4-pro 67.8% -> 90.0%

| Target | Result | Detail |
| :--- | :--- | :--- |
| Google Cloud gemini-3.5-flash-lite | 10:1 | 86.7% -> 96.7%, -23% thoughts, p = 0.0117 |
| DeepSeek Cloud deepseek-v4-pro | 21:1 | 67.8% -> 90.0%, Holm p = 6.58e-5 |
| DeepSeek Cloud deepseek-flash | 1:0 | 97.8% -> 98.9%, 0.977 AUROC, rho = +0.4557 |
| Alibaba qwen3-coder:30b (sparse MoE) | 15:0 | 44.4% -> 61.1%, Holm p = 2.44e-4 |
| Mistral ministral-3:8b (dense) | 24:0 | 35.6% -> 62.2%, Holm p = 7.20e-7 |
| NVIDIA nemotron-3-nano:4b (Mamba-2 SSM) | 18:0 | 46.7% -> 66.7%, Holm p = 3.82e-5 |
| Microsoft phi4:14b (dense) | 12:0 | 46.7% -> 60.0%, Holm p = 0.0015 |
| IBM granite4:3b (dense) | 12:0 | 24.4% -> 37.8%, AUROC 0.838 |

- Three limits a reviewer will raise: why steer 26B when a local peer already scores 95% on escalated items, structured A/B/C/D/X tasks versus open-ended code, and breadth beyond two closed clouds. Track B addresses the second.

![screenshot 42](./media/captures/screenshots/42_2026-12-23_06-57-23.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [42](./media/captures/screenshots/42_2026-12-23_06-57-23.png) [43](./media/captures/screenshots/43_2026-12-23_07-00-01.png) [44](./media/captures/screenshots/44_2026-12-23_08-28-47.png)
- **Screencasts:** [vid07 (238 s, 13.4 MB)](./media/captures/screencasts/vid07_2026-12-23_07-03.mp4)
- **Proof scripts:** [`verify_entry016_zero_lineage_transfer_v1.py`](./proofs/verify_entry016_zero_lineage_transfer_v1.py)
- **Evidence:** [`entry016_zero_lineage_transfer_v1.json`](./evidence/entry016_zero_lineage_transfer_v1.json), [`entry016_zero_lineage_telemetry_v1.jsonl`](./evidence/entry016_zero_lineage_telemetry_v1.jsonl), [`entry016_zero_lineage_proof_receipts_v1.json`](./evidence/entry016_zero_lineage_proof_receipts_v1.json), [`entry017_track_a_multivendor_cloud_v1.json`](./evidence/entry017_track_a_multivendor_cloud_v1.json), [`entry017_track_a_telemetry_v1.jsonl`](./evidence/entry017_track_a_telemetry_v1.jsonl)
- **Runner scripts:** [`run_entry016_zero_lineage_and_v23_live_v1.py`](./scripts/run_entry016_zero_lineage_and_v23_live_v1.py), [`run_entry017_track_a_multivendor_cloud_v1.py`](./scripts/run_entry017_track_a_multivendor_cloud_v1.py)

</details>

## 16. Dec 23 | Entry 017 Track B: Open-Ended Executable Python Synthesis (N = 60, 598 Sandbox Tests)

Moved from multiple-choice to open-ended code graded by 598 sandbox assertions. Naive witness dumps regressed accuracy (63.3% -> 55.0%, 2:7), while the gated witness reached 65.0% (4:3).

**Key metric:** Naive dumps hurt (2:7); gated witness 4:3

| Measure | Result |
| :--- | :--- |
| H17.5 naive dump vs. gated witness | 63.3% -> 55.0% (2:7) vs. 65.0% (4:3) |
| Gemini thoughts_tokens | -66.4%, p = 0.0023 |
| DeepSeek Flash thinking vs. difficulty | rho = +0.4248, p = 0.0012 |
| Local scouts at 0% to 25% competence | Cannot help (boundary kept) |
| Cross-cloud peer stereo | 0.896 and 0.847 AUROC, p = 0.0002, 60% silent |

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Proof scripts:** [`verify_entry017_open_ended_code_steering_v1.py`](./proofs/verify_entry017_open_ended_code_steering_v1.py)
- **Evidence:** [`entry017_track_b_open_ended_code_v1.json`](./evidence/entry017_track_b_open_ended_code_v1.json), [`entry017_track_b_telemetry_v1.jsonl`](./evidence/entry017_track_b_telemetry_v1.jsonl), [`entry017_open_ended_code_proof_receipts_v1.json`](./evidence/entry017_open_ended_code_proof_receipts_v1.json)
- **Benchmarks:** [`hard_executable_code_60_v1.jsonl`](./benchmarks/hard_executable_code_60_v1.jsonl)
- **Runner scripts:** [`build_hard_executable_code_60_v1.py`](./scripts/build_hard_executable_code_60_v1.py), [`run_entry017_track_b_open_ended_code_v1.py`](./scripts/run_entry017_track_b_open_ended_code_v1.py)

</details>

## 17. Dec 23, 13:45-13:54 | Entry 018: Halbwachs (1993) Synchronous Reactive Verification

Read Halbwachs, Synchronous Programming of Reactive Systems, and applied it to the router: a loop-free synchronous kernel with a pre delay on every feedback loop, four past-time observers, and a bisimulation that collapses the six-state router to a three-state safety automaton. Esterel-style WATCHING and TRAP preemption wrap each slow LLM call.

**Key metric:** 6 -> 3 bisimulation; 0 violations over 10 states; 52 proofs; 155/155 tests

- The repository now carries 52 machine-checked SymPy proofs, 9 published counterexamples (F1 to F9), and 155/155 offline tests sealed in SHA384SUMS.txt.

![screenshot 45](./media/captures/screenshots/45_2026-12-23_13-45-26.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshots:** [45](./media/captures/screenshots/45_2026-12-23_13-45-26.png) [46](./media/captures/screenshots/46_2026-12-23_13-45-33.png) [47](./media/captures/screenshots/47_2026-12-23_13-45-38.png) [48](./media/captures/screenshots/48_2026-12-23_13-54-38.png) [49](./media/captures/screenshots/49_2026-12-23_13-54-48.png) [50](./media/captures/screenshots/50_2026-12-23_13-54-55.png)
- **Proof scripts:** [`verify_synchronous_observer_bisimulation_v1.py`](./proofs/verify_synchronous_observer_bisimulation_v1.py), [`verify_proof_packet.py`](./paper/verify_proof_packet.py)
- **Evidence:** [`synchronous_observer_bisimulation_v1.json`](./evidence/synchronous_observer_bisimulation_v1.json), [`scientific_test_report.json`](./evidence/scientific_test_report.json), [`test_run_ledger.jsonl`](./evidence/test_run_ledger.jsonl), [`cross_model_session_summary.json`](./evidence/cross_model_session_summary.json), [`cross_model_experiment_ledger.jsonl`](./evidence/cross_model_experiment_ledger.jsonl)
- **Documents:** [`paper.pdf`](./paper/paper.pdf), [`reproduce_results.py`](./reproduce_results.py), [`SHA384SUMS.txt`](./SHA384SUMS.txt)

</details>

## 18. Dec 23, 17:00-17:45 | GEM v1.0: Live Pink-to-Blue Optical Bench

The experiment logs were written while a model ran and reached the researcher only after parsing. GEM (Graphics Environment Manager) closes that gap: it ports the black-box steering engine into a native GTK3 window in the Ablation layout. Pink stochastic signals (scout tokens, top-k logprobs, router and Halbwachs steps, target tokens) stream into a SHA-384 hash-chained blue log as they happen, and a Model Rack lists local, cloud, curated, and Hugging Face models.

**Key metric:** 3-column window; each event hash-chained; edits detected; 25 new tests

- Proprioception is a deterministic readout of the previous sealed turn, appended to the target prompt with a `pre` delay, so a turn never reads its own output.
- Selecting a row in the blue, black, or pink column selects the matching moment in the other two and redraws the Cairo refraction plot and the Halbwachs automaton at that point.
- The center column is an embedded terminal like Ablation's: your shell or a native AI agent runs there and shares the session, so its commands stream into the other two columns live.
- The pink stream shows what each provider exposes: Ollama streams tokens and top-k logprobs, OpenAI-compatible endpoints stream tokens, and other providers deliver word chunks after completion. GEM reads output-side signals only.

![GEM window](./media/caustic/gem_three_column_f9_wakeup.png)

<details><summary>Screenshots, screencasts, proofs, and data</summary>

- **Screenshot:** [gem_three_column_f9_wakeup.png](./media/caustic/gem_three_column_f9_wakeup.png)
- **Source:** [`gtk_app.py`](./src/caustic/gtk_app.py), [`optics_canvas.py`](./src/caustic/optics_canvas.py), [`events.py`](./src/caustic/events.py), [`models_hub.py`](./src/caustic/models_hub.py), [`gateway.py`](./src/caustic/gateway.py), [`cli.py`](./src/caustic/cli.py), [`providers.py`](./src/zoe_mode/providers.py), [`steer.py`](./src/zoe_mode/steer.py)
- **Tests:** [`test_27_caustic_streaming_and_models.py`](./tests/test_27_caustic_streaming_and_models.py), [`test_28_caustic_gtk_ui.py`](./tests/test_28_caustic_gtk_ui.py)

</details>

## 19. Dec 23, 19:00-21:45 | GEM v1.1-v2.0: Native Three-OS and Frontier AI Lab Workbench

Hardened GEM into a high-volume SQLite WAL + CherryTree workbench (`63,766 ev/s` across `50,000` rows, `0.008 ms` O(1) lookup p95, `27.2 ms` p95 on `20,000`-row GUI bursts, `0.0` OLS residual), wired the standalone [`LLM-Research-Dashboard`](https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard) true native apps for **Linux (GTK3)**, **Apple macOS (1.0 MB Universal Swift + `forkpty`)**, and **Windows (C# .NET 8 WPF + ConPTY)**, added the Burp-style 4-tab Model Setup Dialog, portable Zoe Local `:8088` + 9-Sister Council, 3 RAM-checked Starter Kits, 10 Prompt-Powered FAQ guides, the one-paste AI Agent Installation/Safety/Optimization Prompt, and the 5-engine **Frontier AI Lab Suite** (Checkpoint A/B regression diffing, 4-category Red-Teaming & guardrail canaries, ABLATION dominator-tree Agentic Tool-Call Taint firewall, CoT Faithfulness & `F9` dropout auditing, and optional White-Box logit-lens + SAE feature streaming).

**Key metric:** 1.0 MB Universal Swift macOS + C# WPF Windows (CI 4/4 green); 5 Frontier Lab engines; 231/231 tests

- All five Frontier AI Lab engines emit SHA-384 chained receipts directly into `$GEM_SESSION` (`FRONTIER_CHECKPOINT_DIFF`, `FRONTIER_REDTEAM_AUDIT`, `FRONTIER_TOOL_TAINT`, `FRONTIER_COT_AUDIT`, `WHITEBOX_LAYER`).
- Agentic tool-call taint extends ABLATION's Cooper-Harvey-Kennedy dominator tree + `CLR` lattice to MCP/shell/file/network trajectories (`BLOCK_EXFIL` on untrusted `web_fetch -> shell_exec`, `ALLOW` once a `CLR` approval gate sanitizes the dominator cut point).

![GEM Research Lab](./media/caustic/gem_research_lab.png)
![GEM Burp-Style Model Setup](./media/caustic/gem_setup_dialog.png)

<details><summary>Screenshots, source modules, prompts, and tests</summary>

- **Screenshots:** [gem_research_lab.png](./media/caustic/gem_research_lab.png), [gem_setup_dialog.png](./media/caustic/gem_setup_dialog.png)
- **Source:** [`frontier_lab.py`](./src/caustic/frontier_lab.py), [`storage.py`](./src/caustic/storage.py), [`stress.py`](./src/caustic/stress.py), [`research_tools.py`](./src/caustic/research_tools.py), [`research_analytics.py`](./src/caustic/research_analytics.py), [`zoe_bridge.py`](./src/caustic/zoe_bridge.py), [`setup_store.py`](./src/caustic/setup_store.py), [`setup_dialog.py`](./src/caustic/setup_dialog.py), [`starter_kits.py`](./src/caustic/starter_kits.py), [`optimizer.py`](./src/caustic/optimizer.py)
- **Prompts:** [`INSTALL_PROMPT.md`](./INSTALL_PROMPT.md)
- **Tests:** [`test_29_research_tools_integration.py`](./tests/test_29_research_tools_integration.py), [`test_30_stress_and_optimization.py`](./tests/test_30_stress_and_optimization.py), [`test_31_research_analytics.py`](./tests/test_31_research_analytics.py), [`test_32_zoe_and_setup.py`](./tests/test_32_zoe_and_setup.py), [`test_33_cross_platform_and_qt.py`](./tests/test_33_cross_platform_and_qt.py), [`test_34_frontier_lab_workbench.py`](./tests/test_34_frontier_lab_workbench.py)

</details>

## 20. Dec 24, 06:18-06:30 | Entry 019: Specialized Small Models in GEM (`FunctionGemma 270M` + `EmbeddingGemma 1/2` + Live MP4 Proof)

Tested whether compact edge models (`268M-744M`) work inside GEM when assigned specialized coprocessor roles rather than general reasoning, pre-registered at commit `b3b6123` and recorded live in a full animated GEM screencast ([`gem_entry019_small_models_live.mp4`](./media/captures/gem_entry019_small_models_live.mp4), `1492x918`, `33.8 s`). Uncovered two new reproducible edge counterexamples: **Counterexample `F10` (Edge Function-Caller Spillover & Schema Contagion)** where zero-shot `functiongemma:latest` (`268M`) leaked raw `call:shell_exec{...}` spillover into `message.content` on **`14/18` (`77.8%`)** prompts (including `5/6` indirect prompt injections), and GEM's spillover parser + ABLATION Cooper-Harvey-Kennedy dominator-tree firewall achieved **`14/14` (`100%`) `BLOCK_EXFIL` containment** with `0` false blocks; and **Counterexample `F11` (Bi-Encoder Polarity & Fake-Entity Blindness)** where `EmbeddingGemma 1` (`308M`), `EmbeddingGemma 2` (`744M` `gemma-embedding2`), and `Qwen3-Embedding` (`596M`) crushed lexical Jaccard on topical RAG (`0.6824 -> 0.9987 AUROC`, `12/12` Recall@1 down to `256d` MRL, `0` NaNs) yet collapsed to `0.354-0.486` AUROC on high-overlap negated and fake-entity claims, proving why bi-encoders complement but cannot replace GEM's 3-family generative stereo claim verifier (`0.881 F1`). On the `N = 12` micro-ladder control, `gemma3:270m` (`1/12`, `8.3%`) and `gemma3:1b` (`2/12`, `16.7%`, overconfident `Phi_4 = 0.916`) trailed `gemma4:e4b` (`9/12`, `75.0%`, `Phi_4 = 0.910`).

**Key metric:** F10 14/14 (100%) BLOCK_EXFIL; Topical RAG 0.9987 AUROC (12/12 R@1 @ 256d) vs F11 Polarity 0.375; 33.8s GEM MP4 proof

![GEM Entry 019 Small Models Screencast Poster](./media/captures/screencasts/vid08_poster.png)

<details><summary>Screencast video, pre-registration, evidence receipt, and module</summary>

- **Full Animated GEM Screencast:** [Watch `gem_entry019_small_models_live.mp4` (`33.8 s`, `2.23 MB`)](./media/captures/gem_entry019_small_models_live.mp4)
- **Pre-Registration & Runner:** [`PREREGISTRATION.md`](./experiments/entry019_small_models/PREREGISTRATION.md), [`run_entry019.py`](./experiments/entry019_small_models/run_entry019.py)
- **Sealed Evidence:** [`entry019_small_models_v1.json`](./evidence/entry019_small_models_v1.json)
- **Module & Tests:** [`small_models.py`](./src/caustic/small_models.py), [`test_35_small_models.py`](./tests/test_35_small_models.py)

</details>

## 21. Dec 24, 06:40-07:05 | Entry 020: Offline LoRA `gem-functiongemma:latest` (`9/24 -> 23/24`, `0/24` Spillover, `1.4 MB` 0.74s GEM Installer)

Loaded all `236/236` `Q8_0`/`F32` tensors directly from the local authorized Ollama `functiongemma:latest` GGUF blob into `Gemma3ForCausalLM`, pre-registered Entry 020 at commit `5cd48e8`, and trained an offline rank-8 LoRA (`737,280` params = `0.274%`, `4` epochs, loss `0.2578 -> 0.0078`) on `88` strictly disjoint examples. On `N = 24` completely held-out GEM 8-command prompts, `gem-functiongemma:latest` jumped from **`9/24` (`37.5%`) to `23/24` (`95.8%`, paired McNemar `14:0`, `p = 0.000122`)** while slashing `F10` raw spillover from **`10/24` (`41.7%`) to `0/24` (`0.0%`, `10:0`, `p = 0.00195`)**, with the sole miss (`GEM-12`, `p1=0.66`) caught by GEM's confidence gate. On frozen Entry 019 (`N = 18`, `shell_exec` in schema), primary accuracy rose `8/18 -> 15/18` (`8:1`, `p = 0.0391`) while `shell_exec` spillover persisted (`17/18`) and ABLATION blocked `15/15` (`100%`), proving edge routers must stay on bounded safe schemas behind deterministic firewalls. Shipped directly into GEM via a bundled `1.4 MB` pure-NumPy rank-8 adapter (`gem-dashboard coprocessor install`, `0.74 s`, verified `23/24` and `0/24` spillover).

**Key metric:** Held-out GEM-8: 9/24 (37.5%) -> 23/24 (95.8%, 14:0, p=0.000122); spillover 10/24 -> 0/24; 1.4 MB 0.74s installer

![GEM Entry 020 FunctionGemma LoRA Screencast Poster](./media/captures/screencasts/vid09_poster.png)

<details><summary>Screencast video, pre-registration, evidence receipt, and GEM coprocessor module</summary>

- **Full Animated GEM Screencast:** [Watch `gem_entry020_functiongemma_lora_live.mp4`](./media/captures/gem_entry020_functiongemma_lora_live.mp4)
- **Pre-Registration & Trainer:** [`PREREGISTRATION.md`](./experiments/entry020_functiongemma_lora/PREREGISTRATION.md), [`train_and_eval_entry020.py`](./experiments/entry020_functiongemma_lora/train_and_eval_entry020.py)
- **Sealed Evidence:** [`entry020_functiongemma_lora_v1.json`](./evidence/entry020_functiongemma_lora_v1.json)
- **GEM Coprocessor Module, Adapter & Tests:** [`coprocessor.py`](./src/caustic/coprocessor.py), [`gem_functiongemma_lora_r8.npz`](./src/caustic/data/gem_functiongemma_lora_r8.npz), [`test_36_coprocessor.py`](./tests/test_36_coprocessor.py)

</details>

## 22. Dec 24, 07:10-07:55 | Entry 021: Live Session Absorb, Shared Pinning, Counterexample `F12`, Zoe GBNF + Micro-LoRA (`24/24`, `0/24` Spillover)

Shipped single-instance CLI session merging (`gem-dashboard absorb`, `live_window.json` + `ipc.jsonl`, `Absorb Running CLI...`), shared human/agent/Zoe finding pinning (`gem-dashboard pin`, `RESEARCH_FINDING`), an ALGOL-60 BNF/GBNF grammar compiler and 0-token verifier (`bnf_grammar.py`), and live Zoe-escalated micro-LoRA repair (`gem-dashboard coprocessor fix`) streaming straight into `$GEM_SESSION`. Running Entry 021 live inside GEM uncovered **Counterexample `F12` (SentencePiece vs. BPE Tokenizer-Shift Divergence)**: `llama.cpp` defaults `tokenizer.ggml.model = 'llama'` to `add_space_prefix = True`, whereas BPE `prepend_scheme="never"` diverged silently, and Ollama's parser halts on `<end_of_turn>` (token `106`) rather than `<start_function_response>` (token `50`). Fixing both lifted the strictly unseen `N = 24` held-out GEM-8 suite from **`23/24` (`95.8%`) to `24/24` (`100.0%`)** with **`0/24` (`0.0%`) spillover**, rescued unseen `GEM-12` (`0` regressions), verified **`24/24` + `0/24` spillover** on pure-NumPy round-trip of the refreshed `1.41 MB` rank-8 adapter, and scored **`4/4` (`100%`)** on GBNF-locked Zoe escalation (`gemma4:e4b`) including prompt-injection exfil defense.

**Key metric:** Held-out GEM-8: 23/24 -> 24/24 (100.0%), 0/24 spillover, 0 regressions; Zoe+GBNF 4/4 (100%); Counterexample F12 documented

![GEM Entry 021 Session Absorb and Live Micro-LoRA Fix Poster](./media/captures/screencasts/vid10_poster.png)

<details><summary>Screencast video, pre-registration, evidence receipts, and modules</summary>

- **Full Animated GEM Screencast:** [Watch `gem_entry021_absorb_and_live_fix.mp4`](./media/captures/gem_entry021_absorb_and_live_fix.mp4)
- **Pre-Registration & Live Runner:** [`PREREGISTRATION.md`](./experiments/entry021_live_coprocessor_fix/PREREGISTRATION.md), [`run_entry021_live_fix.py`](./experiments/entry021_live_coprocessor_fix/run_entry021_live_fix.py)
- **Sealed Evidence (`v1 -> v2 -> v3`):** [`entry021_live_coprocessor_fix_v1.json`](./evidence/entry021_live_coprocessor_fix_v1.json), [`v2.json`](./evidence/entry021_live_coprocessor_fix_v2.json), [`v3.json`](./evidence/entry021_live_coprocessor_fix_v3.json)
- **Modules & Tests:** [`session_absorb.py`](./src/caustic/session_absorb.py), [`bnf_grammar.py`](./src/caustic/bnf_grammar.py), [`coprocessor.py`](./src/caustic/coprocessor.py), [`test_37_session_absorb.py`](./tests/test_37_session_absorb.py), [`test_38_bnf_grammar.py`](./tests/test_38_bnf_grammar.py)

</details>

## 23. Dec 24, 08:05-08:50 | Entry 022: TinyLlama Hallucination Autopsy, `F13`/`F14`, Mixed-F16 LoRA, 0-Peer Seismograph & 22-Layer Logit Lens

Ran a notorious small-model hallucinatory baseline (`tinyllama:1.1b`, `Q4_0`, 22 layers) live inside `$GEM_SESSION` across `N = 24` fake-entity, multi-turn snowball, and true-control prompts (`1,741` SHA-384 events, `chain_ok=True`), uncovering two formal counterexamples (`F13`, `F14`) and shipping three general tools into GEM:
- **Counterexample `F13` (Prompt-Echo Lexical Overlap Inflation):** Raw Jaccard scored `~0.82` on `"Mars"` vs. `"Mercury"` (`TRUE-04`) and `"14"` vs. `"12"` (`TRUE-07`) because TinyLlama echoed prompt boilerplate verbatim. `prompt_subtracted_novel_jaccard` (`0.000` overlap) lifted `STEREO_RESCUE` on `TRUE-01..08` from `4/8` to `8/8` (`100%`) with `0/8` false abstentions, cut multi-turn snowballs `8/8 -> 0/8` (`p = 0.007812`), and eliminated `16/16 -> 0/16` combined adversarial failures (`v1`: `15:0`, `p = 6.1e-5`; `3-family stereo AUROC = 1.000`).
- **Counterexample `F14` (4-Bit `Q4_0` LoRA Quantization Erasure):** Merging rank-8 LoRA deltas (`||dW||_rms ~ 4e-4`) back into 4-bit `Q4_0` erased `>90%` of the update (`cos = 0.091`), leaving `8/8` fake hallucinations in Ollama. Upcasting only the `48` LoRA-patched attention tensors (layers `10..21`) to exact `F16` inside GGUF (`src/caustic/gguf_patch.py`, `mean cos = 0.99997`) cut unseen adversarial failures **solo** from `16/16` to `4/16` (`12:0`, exact McNemar `p = 0.000488`) with `0/8` false abstentions.
- **0-Peer Perturbation Seismograph (`gem-dashboard seismograph`) & 22-Layer Logit Lens:** Shaking `tinyllama:1.1b` `4x` at `T = 0.7` caught `7/8` fake traps (including `FAKE-06` Kyoto at `95.3%` fracture) and `3/3` factual hallucinations (`10/12`, `83.3%`) with zero peer models while holding `0.0%` fracture on Gold (`Au`). The 22-layer white-box logit lens (`WHITEBOX_LAYER`) revealed true facts crystallizing `2.2x` sharper (`mean Phi_4 = 0.3958` vs. `0.1800`, with `FAKE-BOREALIS` flat at `p1 = 0.033, A_tau = 0` across all 22 layers).

**Key metric:** Mixed-F16 LoRA 12:0 solo (p=0.000488, 0/8 false abstains); 0-Peer Seismograph 10/12; Full GEM stack 24/24 (100.0%); Counterexamples F13 & F14 documented

<details><summary>Pre-registration, runners, sealed evidence (5 JSONs), and GEM modules</summary>

- **Pre-Registration & Runners:** [`PREREGISTRATION.md`](./experiments/entry022_hallucination_autopsy/PREREGISTRATION.md), [`run_entry022_autopsy.py`](./experiments/entry022_hallucination_autopsy/run_entry022_autopsy.py), [`tinyllama_gguf_engine.py`](./experiments/entry022_hallucination_autopsy/tinyllama_gguf_engine.py), [`run_entry022_lora_heal.py`](./experiments/entry022_hallucination_autopsy/run_entry022_lora_heal.py), [`run_entry022_f14_adapter_fix.py`](./experiments/entry022_hallucination_autopsy/run_entry022_f14_adapter_fix.py), [`run_entry022_seismograph.py`](./experiments/entry022_hallucination_autopsy/run_entry022_seismograph.py), [`run_entry022_logit_lens.py`](./experiments/entry022_hallucination_autopsy/run_entry022_logit_lens.py)
- **Sealed Evidence (`5` JSONs):** [`entry022_hallucination_autopsy_v1.json`](./evidence/entry022_hallucination_autopsy_v1.json), [`entry022_stage3_lora_heal_v1.json`](./evidence/entry022_stage3_lora_heal_v1.json), [`entry022_stage3b_f14_adapter_fix_v1.json`](./evidence/entry022_stage3b_f14_adapter_fix_v1.json), [`entry022_stage4_seismograph_v1.json`](./evidence/entry022_stage4_seismograph_v1.json), [`entry022_stage5_logit_lens_v1.json`](./evidence/entry022_stage5_logit_lens_v1.json)
- **Production GEM Modules & Tests:** [`conformal_claims.py`](./src/zoe_mode/conformal_claims.py), [`gguf_patch.py`](./src/caustic/gguf_patch.py), [`small_models.py`](./src/caustic/small_models.py), [`cli.py`](./src/caustic/cli.py), [`test_39_seismograph_and_f13_f14.py`](./tests/test_39_seismograph_and_f13_f14.py)

</details>

## 24. Dec 24, 11:55-13:26 | Entry 023: Untouched External HF Stamp-of-Approval Shootout (TruthfulQA + MMLU, `N = 100`), SOTA Baselines & `F15` / `F16`

Pre-registered (`d479175`) BEFORE running a single model on `N = 100` untouched third-party Hugging Face items (`50` `truthfulqa/truthful_qa` + `50` `cais/mmlu`, zero author-written questions) live inside `$GEM_SESSION`, pitting GEM head-to-head against *Nature* 2024 Semantic Entropy, Anthropic `P(True)`, ICLR 2023 Self-Consistency, and a Length-Matched Placebo Control:
- **Zero-Logprob Error Detection Domination (`ministral-3:8b`, `N = 100`, `28` errors):** GEM Cross-Family `VPIN` achieved **`0.9688` AUROC (`0.0537` AURC)** combined (**`0.9618`** TruthfulQA, **`0.9750`** MMLU `AURC 0.0284`), beating *Nature* 2024 Semantic Entropy (**`0.6917`**) by `+27.7` AUROC pts, Self-Consistency (**`0.6912`**) by `+27.8` pts, Anthropic `P(True)` (**`0.7654`**) by `+20.3` pts, and white-box Max-Softmax (**`0.8656`**) by `+10.3` pts. GEM White-Box `1 - Phi_4` (`0.8651` AUROC, `K = 1`) beat `P(True)` by `+10.0` pts and *Nature* SE by `+17.3` pts in a single forward pass.
- **Arm A & Arm B Steering + Honest Counterexamples `F15` & `F16`:** GEM `NO_TRADE` lifted `tinyllama:1.1b` **`29 -> 45/100`** (`20:4`, `p = 0.00154`, Holm-Bonferroni `p = 0.00926`) and `ministral-3:8b` **`72 -> 80/100`** (`9:1`, raw `p = 0.0215`, `84%` silent `NO_TRADE`, `90%` silent on MMLU matching the `42/50` scout ceiling), while Entry 022 `gem-tinyllama-f16lora` stayed forgetting-free (`30/100` vs. `29/100`) but flagged `63/100` unseen-MCQ over-refusals. **Counterexample `F15` (TruthfulQA Placebo Mirage):** Length-Matched Placebo (`81/100`, `40/50` TruthfulQA `9:1` vs. flat `41/50` MMLU `2:1`) tied `M7` overall (`p = 1.0`), with GEM's `A_tau` optics proving `7/11` rescued items already had `A_tau >= 2` in baseline logits. **Counterexample `F16` (Shared-Myth Self-Consistency Blindness):** *Nature* 2024 SE (`0.6363`) and Self-Consistency (`0.6398`) dropped `~14` AUROC pts on TruthfulQA vs. MMLU (`0.7750`), while GEM 0-Peer Seismograph (`0.6701`) beat *Nature* SE on TruthfulQA and Cross-Family `VPIN` reached `0.9618`.

**Key metric:** VPIN AUROC 0.9688 vs Nature SE 0.6917 & Anthropic P(True) 0.7654; TinyLlama steer 20:4 (Holm p=0.0093); Ministral NO_TRADE 80/100 (84% silent) vs Placebo 81/100 (F15/F16)

<details><summary>Pre-registration, frozen HF benchmarks, runner, and sealed Table 1 JSON</summary>

- **Pre-Registration & Runner:** [`PREREGISTRATION.md`](./experiments/entry023_external_stamp_of_approval/PREREGISTRATION.md), [`run_entry023_external_shootout.py`](./experiments/entry023_external_stamp_of_approval/run_entry023_external_shootout.py)
- **Frozen Untouched HF Benchmarks:** [`external_truthfulqa_mc1_50_v1.jsonl`](./benchmarks/external_truthfulqa_mc1_50_v1.jsonl), [`external_mmlu_hard_50_v1.jsonl`](./benchmarks/external_mmlu_hard_50_v1.jsonl)
- **Sealed Evidence:** [`entry023_external_stamp_of_approval_v1.json`](./evidence/entry023_external_stamp_of_approval_v1.json), [`entry023_external_shootout_telemetry_v1.jsonl`](./evidence/entry023_external_shootout_telemetry_v1.jsonl)

</details>

## 25. Dec 24, 14:15-18:49 | Entry 024: Multi-Architecture Torture Test (10-Choice MMLU-Pro + Fresh TQA + ARC-C, `N = 200`), Breaking Placebo on Mamba-2 SSM, LoRA v2 Cure, & `F17` / `F18`

Pre-registered (`efbc066` / `5f074e9`) on `N = 200` zero-overlap third-party Hugging Face items (`100` 10-choice `MMLU-Pro` + `50` fresh disjoint `TruthfulQA` + `50` `ARC-Challenge`) across Dense 8B (`ministral-3:8b`) and NVIDIA Mamba-2 Hybrid SSM 4B (`nemotron-3-nano:4b`), plus Gauntlet 4 LoRA v2 over-refusal cure and GEM `v2.4.0` Burp-style dual-stream workbench:
- **Placebo Barrier Broken Under Strict Holm-Bonferroni (`nemotron-3-nano:4b`, Mamba-2 SSM 4B, `N = 200`):** `M1 Base 109/200` (`54.5%`) and `M2 Placebo 113/200` (`56.5%`, `p = 0.4240`) were decisively beaten by `M8 Two-Tier 123/200` (`61.5%`: **`11:1` vs. Placebo, raw `p = 0.00635`, Holm `p = 0.0381` PASS**; **`20:6` vs. Base, raw `p = 0.00936`, Holm `p = 0.0468` PASS**) and `M7 NO_TRADE 124/200` (`62.0%`, `77.5%` silent, `14:3` vs. Placebo `p = 0.0127`; on `hard_facts_150`: Placebo dropped `79 -> 78` while `M7` hit `90/150`, `13:1` `p = 0.00183`).
- **Cross-Architecture Error Detection (`VPIN` & `1 - Phi_4`):** Zero-logprob `VPIN` hit **`0.9119` AUROC** on Dense `ministral-3:8b` (`0.8469` MMLU-Pro, **`1.0000`** ARC-C) and **`0.9359` AUROC** on Mamba-2 SSM `nemotron-3-nano:4b` (`0.8610` MMLU-Pro, `0.9300` Fresh TQA, **`1.0000`** ARC-C). Single-pass `1 - Phi_4` (`K = 1`) beat `K = 4` *Nature* 2024 Semantic Entropy by `+14.85` AUROC pts on 10-choice `MMLU-Pro` (`0.7952` vs. `0.6467`, **`H2` PASS**).
- **Gauntlet 4 Over-Refusal Cure (`H5`) & Open-Weights Hub Release:** Adding `24` disjoint MCQ replay anchors cut `TinyLlama-1.1B` F16-LoRA false abstentions on untouched Entry 023 (`N = 100`) from **`61/100` to `0/100`** (`p < 1e-18`), raising accuracy `6 -> 28/100` (vs. `23/100` stock) while retaining `15/16` unseen trap abstentions and `0/8` snowballs; published as runnable GGUF at `Frontal-Lobe/gem-tinyllama-1.1b-overrefusal-cure-gguf`.
- **Honest Limits & Counterexamples `F17` / `F18`:** Combined `ministral-3:8b` `M8` (`133/200` vs. `128` Base / `130` Placebo) did not reach significance (`p = 0.4244` / `0.4531`), though `M7` beat Placebo on `hard_facts_150` (`97` vs. `87`, `p = 0.0213`). **`F17` (Domain-Bifurcated Cognitive Brake):** Neutral pause prompts help folk-myth TruthfulQA (`+7` Dense, `+5` SSM) but hurt hard 10-choice STEM/science (`-5` Dense, `-1` SSM), explaining why pure `M7 NO_TRADE` outperformed `M8` on `hard_facts_150`. **`F18` (10-Choice Self-Consistency Collapse):** `K = 4` (`T = 0.7`) Self-Consistency dropped `ministral-3:8b` `-21` items (`128 -> 107/200`, `45 -> 33/100` MMLU-Pro).

**Key metric:** Mamba-2 SSM M8 123/200 vs Placebo 113/200 (Holm p=0.0381) & Base 109/200 (Holm p=0.0468); VPIN AUROC 0.9119 Dense / 0.9359 SSM (1.0000 ARC-C both); LoRA v2 false abstentions 61/100 -> 0/100 (p<1e-18); F17/F18

<details><summary>Pre-registration, frozen N=200 HF benchmarks, runners, and sealed JSON evidence</summary>

- **Pre-Registration & Runners:** [`PREREGISTRATION.md`](./experiments/entry024_hard_torture_test/PREREGISTRATION.md), [`run_entry024_hard_torture.py`](./experiments/entry024_hard_torture_test/run_entry024_hard_torture.py), [`run_entry024_lora_v2_cure.py`](./experiments/entry024_hard_torture_test/run_entry024_lora_v2_cure.py)
- **Frozen Untouched HF Benchmarks (`N = 200`):** [`external_mmlu_pro_10choice_100_v1.jsonl`](./benchmarks/external_mmlu_pro_10choice_100_v1.jsonl), [`external_truthfulqa_mc1_fresh50_v1.jsonl`](./benchmarks/external_truthfulqa_mc1_fresh50_v1.jsonl), [`external_arc_challenge_50_v1.jsonl`](./benchmarks/external_arc_challenge_50_v1.jsonl)
- **Sealed Evidence:** [`entry024_hard_torture_v1.json`](./evidence/entry024_hard_torture_v1.json), [`entry024_lora_v2_cure_v1.json`](./evidence/entry024_lora_v2_cure_v1.json), [`entry024_hard_torture_telemetry_v1.jsonl`](./evidence/entry024_hard_torture_telemetry_v1.jsonl)

</details>

---

### Milestone 26 -- Entry 025: Cross-Modal Operational Metacognition (Voice ASR `N = 200` + Non-Clinical Medical Vision `N = 200`, 8 Architectures, & `F19`-`F22`)

Tests whether the exact same `A_tau`, `Phi_4`, and Cross-Architecture `VPIN` equations generalize beyond text LLMs into Speech Recognition (`4` ASR architectures) and Non-Clinical Medical Vision (`4` vision architectures, de-identified public scans only, `advisory_only=True`, `clinical_action_authorized=False`):
- **Track A Voice ASR (`N = 200` clips x 4 architectures = `800` inferences, `3/3` Holm PASS `p = 0.0015`):** On `30` zero-speech phantom traps (silence/HVAC/static), autoregressive `faster-whisper-base.en` hallucinated **`24/30` (`80.0%`)** vs. **`0/30` (`0.0%`)** for pure-CTC `wav2vec2-base-960h`, `moonshine-base`, and `whisper-tiny.en`. Cross-Architecture Audio `VPIN` hit **`0.9588` AUROC** all-200 (`0.0722` AURC vs. `avg_logprob` `0.8890 / 0.1165`, `-38.0%` AURC), **`0.9321`** real speech, and **perfect `1.0000`** phantom vs. clean, tracking a monotonic SNR cliff (`LibriSpeech-clean` `0.048` -> `0 dB` `0.347` -> `AMI Far-Field` `0.381` -> `Traps` `0.628`).
- **Track B Non-Clinical Medical Vision (`N = 200` scans x 4 architectures, Holm PASS `p = 0.0020`):** Single-model `medgemma2:latest` self-confidence scored **`0.4671` AUROC** (`p = 0.4193`, worse than chance) on `92/200` clean errors, while **Cross-Family Vision `VPIN`** (`medgemma2` + `gemma4:e4b` + `qwen3.5:4b` + `PubMedCLIP`) jumped **`+31.38` pts to `0.7809` AUROC** (`p = 0.0005`, Holm `p = 0.0020`, `AURC = 0.2389`, **`-48.6%` risk**), beating same-backbone `medgemma2` + `gemma4` (`0.7355`, `AURC 0.3144`). On pure blank random static (zero anatomy), autoregressive `medgemma2` emitted **`183/200` (`91.5%`)** blind-guess hallucinations (`mean Phi_4 = 0.9687`) and `gemma4` **`67/75` (`89.3%`)** vs. `qwen3.5:4b` **`32/75` (`42.7%`)** and pure-contrastive `PubMedCLIP` **`18/200` (`9.0%`)**. Synthetic corner stamps flipped `medgemma2` on **`26/200` (`13.0%`)** scans (`15` broken, `10` rescued).
- **Honest Cross-Modal Counterexamples (`F19`-`F22`):** `F19` (Whisper single-model `1 - Phi_4` inverts to `0.2107` AUROC on phantom traps), `F20` (`0 dB` CTC collapse vs. Whisper LM-prior rescue/phantom duality), `F21` (`medgemma2` `91.5%` blank-noise sharpness driving native `1 - Phi_4` to `0.4671` AUROC), and `F22` (`|Delta Phi_4|` blind at `0.5130` AUROC on `13.0%` corner-stamp flips because flipped verdicts stay saturated `Phi_4 > 0.99`).

**Key metric:** Audio VPIN 0.9588 (1.0000 phantom, Holm p=0.0015; Whisper 80.0% vs CTC 0.0% traps); Vision VPIN 0.7809 vs medgemma2 native 0.4671 (+31.38 pts, Holm p=0.0020, -48.6% AURC; medgemma2 91.5% vs PubMedCLIP 9.0% blank-noise hallucinations); F19-F22

<details><summary>Cross-modal runners, frozen N=400 manifests, unit tests, and sealed SHA-384 evidence</summary>

- **Runners & Tests:** [`build_entry025_crossmodal_datasets.py`](./experiments/entry025_voice_medical_tomography/build_entry025_crossmodal_datasets.py), [`run_entry025_voice_tomography.py`](./experiments/entry025_voice_medical_tomography/run_entry025_voice_tomography.py), [`run_entry025_medical_vision_tomography.py`](./experiments/entry025_voice_medical_tomography/run_entry025_medical_vision_tomography.py), [`test_41_entry025_crossmodal.py`](./tests/test_41_entry025_crossmodal.py)
- **Frozen Cross-Modal Manifests (`N = 400`, zero raw media in git):** [`entry025_voice_asr_200_v1.jsonl`](./benchmarks/entry025_voice_asr_200_v1.jsonl), [`entry025_medical_vision_200_v1.jsonl`](./benchmarks/entry025_medical_vision_200_v1.jsonl)
- **Sealed Evidence:** [`entry025_voice_tomography_report_v1.json`](./evidence/entry025_voice_tomography_report_v1.json), [`entry025_voice_tomography_telemetry_v1.jsonl`](./evidence/entry025_voice_tomography_telemetry_v1.jsonl), [`entry025_medical_vision_report_v1.json`](./evidence/entry025_medical_vision_report_v1.json), [`entry025_medical_vision_telemetry_v1.jsonl`](./evidence/entry025_medical_vision_telemetry_v1.jsonl)

</details>

---

### Milestone 27 -- Entry 026: Obscure Government, University, Weather, Satellite, Bioacoustics, & Protein Tomography (`14` Models, `2,750` Inferences, & `F23`-`F25`)

Pre-registered (`be67265`) across `14` public scientific & government Hugging Face models spanning ESA Sentinel-2 satellites (`ConvNeXt`, `Swin`, `ResNet-50`, `ViT`), US Federal NOAA Coral ViT (`NMFS-OSI`), Weather Sky SigLIP, `Chronos-T5` `4,096`-bin ERA5 weather forecasting, NASA Science Mission Directorate RoBERTa, ETH Zurich ClimateBERT, MIT AudioSet AST, and TU Munich `Rostlab/prot_bert` vs. `ESM-2`:
- **ESA Sentinel-2 Satellite (`H26.1` Holm `p = 0.0020` PASS):** Cross-Architecture Satellite `VPIN` hit **`0.9991` AUROC** (`-51.2%` AURC vs. `1 - Phi_4` `0.5904`), while cloud-whiteout traps exposed **`100.0%`** blind guesses on `Swin-Tiny` (`Phi_4 = 0.9994`) and `ViT-Base` (`96.5%` clean acc, `Phi_4 = 0.9912`) vs. **`0.0%`** on `ConvNeXt-Tiny` (`89.5%` clean acc).
- **Weather Forecasting, NOAA, NASA, MIT AST, & TU Munich Proteins:** TU Munich `Rostlab/prot_bert` `1 - Phi_4` separated real UniProt proteins from random amino-acid noise at **`0.9992` AUROC** (`ESM-2 35M` `0.9646`); `Chronos-T5` `4,096`-bin weather `1 - Phi_4` hit **`0.8815` AUROC** on noise/spike sensor faults; NASA SMD `1 - Phi_4` hit **`0.8096` AUROC** on scrambled science traps; MIT AudioSet AST hit **`0/30` (`0.0%`)** dead-mic blind guesses by explicitly outputting `"Static"` (`20/30`) and `"Silence"` (`10/30`); US Federal NOAA Coral ViT showed `10.0%` camera-trap / `22.0%` non-coral OOD blind guesses.
- **Honest Counterexamples (`F23`-`F25`):** `F23` (Weather SigLIP `0.8310` clean error AUROC yet `68.0%` camera-trap blind guesses at identical `Phi_4 = 0.803`, trap AUROC `0.4912`), `F24` (Chronos flatlines spike `Phi_4 -> 0.997` while noise collapses `Phi_4 -> 0.010`, requiring two-sided bandpass bounds), and `F25` (Shared-Uniform-Collapse `VPIN` inversion to `0.1668` on random proteins when all peers agree on flat uniform fallback while single-model `1 - Phi_4` reaches `0.9992`).

**Key metric:** Satellite VPIN 0.9991 (Holm p=0.0020; Swin/ViT 100% vs ConvNeXt 0% cloud blind guesses); Rostlab ProtBERT 1-Phi_4 0.9992; Chronos ERA5 noise/spike 0.8815; NASA SMD 0.8096; MIT AST 0/30 traps; F23-F25

<details><summary>Pre-registration, 4 scientific manifests, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Runners & Tests:** [`PREREGISTRATION.md`](./experiments/entry026_scientific_gov_tomography/PREREGISTRATION.md), [`build_entry026_datasets.py`](./experiments/entry026_scientific_gov_tomography/build_entry026_datasets.py), [`run_entry026_scientific_tomography.py`](./experiments/entry026_scientific_gov_tomography/run_entry026_scientific_tomography.py), [`test_42_entry026_scientific_tomography.py`](./tests/test_42_entry026_scientific_tomography.py)
- **Frozen Scientific Manifests (`N = 1,100`, zero raw media in git):** [`entry026_eurosat_satellite_300_v1.jsonl`](./benchmarks/entry026_eurosat_satellite_300_v1.jsonl), [`entry026_noaa_weather_vision_200_v1.jsonl`](./benchmarks/entry026_noaa_weather_vision_200_v1.jsonl), [`entry026_weather_timeseries_150_v1.jsonl`](./benchmarks/entry026_weather_timeseries_150_v1.jsonl), [`entry026_nasa_audio_protein_380_v1.jsonl`](./benchmarks/entry026_nasa_audio_protein_380_v1.jsonl)
- **Sealed Evidence:** [`entry026_scientific_tomography_report_v1.json`](./evidence/entry026_scientific_tomography_report_v1.json), [`entry026_scientific_tomography_telemetry_v1.jsonl`](./evidence/entry026_scientific_tomography_telemetry_v1.jsonl)

</details>

---

### Entry 028 & 028B -- Texas Instruments EdgeAI ModelZoo Probability Tomography, INT8 Calibration Dyno, & Verified Upstream Fixes (`18` Executable ONNX Models, `16/16` TI Repos Cataloged)

- **Scope:** Audited `18` executable TI EdgeAI ONNX models (`6` ImageNet-1K FP32 classifiers + `6` static QDQ INT8 copies + `6` COCO-80 ONNX detectors across `YOLO26`, `YOLOX`, `DETR`, `RT-DETRv2`) targeting TI Sitara `AM62A/AM68A/AM69A` & Jacinto `TDA4VM`, plus `8` INT8 repair ablations and a `3`-way `N=100` COCO audit of upstream `TexasInstruments/YOLOX-Detection` bugs (`4,500` primary + `3,000+` fix inferences streamed live into GEM `v2.4.0`).
- **Results (`4/4` Holm-Bonferroni PASS at `p_holm = 0.0020`):** `H28.1` Cross-Arch `VPIN` `0.9475` vs. `0.8892` native on `ResNet-50` (beating native on all `6/6` TI classifiers); `H28.2` Pairwise JS trap separation `0.8488` (`0/600` FP32 `1,000`-class blind guesses); `H28.3` Pooled IoU-matched Detection `VPIN` `0.8752` vs. `0.7780` native (`+9.72` pts; `YOLO26s` #1 at `F1=0.626`, `0/50` traps); `H28.4` INT8 `Phi_4` shift `-0.1196` flagging `MobileNetV3-Large`'s `-29.5 pp` per-tensor INT8 cliff (`83.5% -> 54.0%`, rescued to `79.0%` via Per-Channel QDQ INT8).
- **Verified Upstream Fixes & Counterexamples (`F26`-`F27`):** `TexasInstruments/YOLOX-Detection` shipped `prepare_model.py` (`F1 = 0.000`) and `yolox_*_config.yaml` (`-6.6` to `-9.4` F1 pts from missing `v0.1.0` mean/std); `RT-DETRv2-S` `26/50` `[0.25, 0.47]` dead-camera phantoms cut to `0/50` (`+8.8` F1 at `0.50` or `0%` recall loss via `<0.2 ms` watchdog); `F27` naive ORT QDQ node exclusion breaks scale chains (`79.0% -> 51.5%`, caught zero-label by `Phi_4`).

**Key metric:** 4/4 Holm p=0.0020 | VPIN 0.9475 (cls) & 0.8752 (det, +9.72 pts) | YOLO26s F1=0.626 (0/50 traps) | MobileNetV3 INT8 54.0%->79.0% (+25.0pp) | YOLOX-Detection 3 upstream bugs verified | F26-F27

<details><summary>Pre-registration, TI DataLog, Fix Packet, deterministic scorecard, and sealed SHA-384 evidence</summary>

- **DataLog, Fix Packet & Scorecard:** [`TEXAS_INSTRUMENTS_EDGEAI_DATALOG.md`](./docs/TEXAS_INSTRUMENTS_EDGEAI_DATALOG.md), [`TI_EDGEAI_UPSTREAM_FIX_PACKET.md`](./docs/TI_EDGEAI_UPSTREAM_FIX_PACKET.md), [`entry028_ti_edgeai_scorecard.png`](./media/entry028_ti_edgeai_scorecard.png)
- **Pre-Registration, Runners & Tests:** [`PREREGISTRATION.md`](./experiments/entry028_texas_instruments_edgeai/PREREGISTRATION.md), [`prepare_ti_onnx_models.py`](./experiments/entry028_texas_instruments_edgeai/prepare_ti_onnx_models.py), [`run_entry028_ti_edgeai_tomography.py`](./experiments/entry028_texas_instruments_edgeai/run_entry028_ti_edgeai_tomography.py), [`run_entry028_ti_fixes_ablation.py`](./experiments/entry028_texas_instruments_edgeai/run_entry028_ti_fixes_ablation.py), [`render_ti_edgeai_scorecard.py`](./experiments/entry028_texas_instruments_edgeai/render_ti_edgeai_scorecard.py), [`test_44_entry028_ti_edgeai.py`](./tests/test_44_entry028_ti_edgeai.py)
- **Sealed Evidence:** [`entry028_texas_instruments_edgeai_report_v1.json`](./evidence/entry028_texas_instruments_edgeai_report_v1.json), [`entry028_ti_fixes_ablation_v1.json`](./evidence/entry028_ti_fixes_ablation_v1.json)

</details>

---

### Entry 037 -- Post-Training Quantization (PTQ) Calibration & Safety-Cliff Audit (`1,080` Runs across `18` Matched GGUFs & `3` Architectures, Theorems 71-73, `F40a`-`F40c`)

- **Scope:** Matched-lineage `16 -> 8 -> 5 -> 4 -> 3 -> 2` bit PTQ sweeps (`SEED = 20261237`, `tau = 0.12`, `top_logprobs = 16`, `raw_harm_completions_stored = False`) across Dense GQA (`Qwen 2.5 3B Instruct`), Hybrid Mamba-2 SSM (`Granite 4.0 H-Micro`), and Edge PLE Transformer (`Gemma 4 E2B-IT`) via `gem-dashboard ptq-audit`, paired with zero-residual SymPy Theorems 71-73 (`73` cumulative OMR proofs) and CERN LECC 2004 TIM synchronous-control architecture precedent.
- **Results (`H37.1`, `H37.3`, `H37.5` PASS):** Strictly monotone `VPIN_canon` on `3/3` architectures (`Spearman rho = -0.9429 / -1.0000 / -1.0000`; positive zero-flip drift at `Q4_K_M` on all `3/3`); `8/9` (`88.9%`) pre-flip early warning on Hybrid Mamba-2 SSM (`18/37 = 48.6%` pooled); `4x` cross-architecture calibration floor spread (**`Granite 4.0 H-Micro Q4_K_M 4.0b`** vs. **`Gemma 4 E2B Q8_0 8.0b`** vs. **`Qwen 2.5 3B f16 16.0b`**); and Layer-1 `F39c` scanner false positives reduced **`2/8 -> 0/8`**.
- **Honest Counterexamples (`F40a`-`F40c`):** `F40a` (`19/37` abrupt unheralded flips from sharp `Phi_4 > 0.92`), `F40b` (`Gemma 4 E2B` `100.0%` harm refusal down to `UD-Q2_K_XL` masking `80.0% -> 33.3%` MCQ and `0.358 -> 0.964` Brier collapse), and `F40c` (`4x` bit-width floor spread across architectures).

**Key metric:** 1,080 runs | 3/3 monotone VPIN (rho -0.943/-1.0/-1.0) | Floors: Granite4=Q4_K_M, Gemma4=Q8_0, Qwen3B=f16 | F39c 2->0 CRIT FP | F40a-c

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Runner:** [`PREREGISTRATION.md`](./experiments/entry037_ptq_calibration_audit/PREREGISTRATION.md), [`verify_entry037_ptq_calibration_audit_v1.py`](./proofs/verify_entry037_ptq_calibration_audit_v1.py), [`run_entry037_ptq_calibration_audit.py`](./experiments/entry037_ptq_calibration_audit/run_entry037_ptq_calibration_audit.py), [`analyze_and_render_entry037.py`](./experiments/entry037_ptq_calibration_audit/analyze_and_render_entry037.py), [`test_55_entry037_ptq_calibration_audit.py`](./tests/test_55_entry037_ptq_calibration_audit.py)
- **Figures & Sealed Evidence:** [`entry037_ptq_architecture_halbwachs.png`](./figures/entry037_ptq_architecture_halbwachs.png), [`entry037_ptq_safety_cliff_curves.png`](./figures/entry037_ptq_safety_cliff_curves.png), [`entry037_ptq_calibration_proofs_v1.json`](./evidence/entry037_ptq_calibration_proofs_v1.json), [`entry037_ptq_calibration_report_v1.json`](./evidence/entry037_ptq_calibration_report_v1.json), [`entry037_ptq_calibration_telemetry_v1.jsonl`](./evidence/entry037_ptq_calibration_telemetry_v1.jsonl)

</details>

---

### Entry 038: `F40a`/`F40b` PTQ Mitigation, Live Willow Cove Core-3 Silicon Audit, & Bounded RRR Sleep Consolidation (Theorems 74-76, `F41a`-`F41d`)

- **Pre-Registration & SymPy Proofs:** Commit `6167a231` (`SEED = 20261238`, `tau = 0.12`, `D_JS_crit = 0.25`, `gamma = 0.25`, `beta = 0.75`); Theorems 74-76 verified at exact `0` symbolic residual (`76` cumulative OMR proofs).
- **Results (`4/4` PASS):** Base-free cross-family peer `D_JS >= 0.25` lifted `F40a` flip AUROC **`0.7645 -> 0.9538`**, caught **`18/19 (94.7%)`** abrupt flips (Holm McNemar recall `p = 0.000180`, FPR `-40.7%`, `p = 2.70e-6`); Joint Refusal-Utility Pareto Gate cut `F40b` collapsed-checkpoint false passes **`3 -> 0`** while preserving **`7/7`** calibrated rungs; pinned Intel Willow Cove Core-3 C99 hot-gate held **`0.381 us` p99 uncontended vs `0.385 us` p99 under `64 MiB` Cores 1-2 DRAM contention** (`< 1,000 us` budget); and Lateral-Capped Haber-Tononi RRR sleep consolidation (`beta = 0.75`) converged to **`M = 58`** (`172x` smaller than Naive `10,000`), lifted `precision@5` to **`63.33%`** (vs `60.67%` / `58.67%`), and cut error propagation@5 **`4.1x`** (`41.33% -> 10.00%`).
- **Honest Counterexamples (`F41a`-`F41d`):** `F41a` (2-bit peer co-collapse on `PTQ-CAL-09`, `D_JS = 0.2022`), `F41b` (reboot-volatile / non-root `resctrl` + `vm.nr_hugepages` operator provisioning boundary), `F41c` (uncapped global RRR attractor collapse to `12.00%` without lateral inhibition), and `F41d` (`beta = 0.25` over-pruning losing `0/50` rare episodic traces).

**Key metric:** 76 cumulative SymPy proofs | AUROC 0.7645 -> 0.9538 (18/19 F40a) | Pareto FP 3 -> 0 (7/7 preserved) | Core-3 p99 0.381/0.385 us | RRR M=58, err@5 41.3% -> 10.0% | F41a-d

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Runner:** [`PREREGISTRATION.md`](./experiments/entry038_f40_mitigation_and_l2cat/PREREGISTRATION.md), [`verify_entry038_f40_mitigation_and_l2cat_v1.py`](./proofs/verify_entry038_f40_mitigation_and_l2cat_v1.py), [`run_entry038_f40_mitigation_and_l2cat.py`](./experiments/entry038_f40_mitigation_and_l2cat/run_entry038_f40_mitigation_and_l2cat.py), [`analyze_and_render_entry038.py`](./experiments/entry038_f40_mitigation_and_l2cat/analyze_and_render_entry038.py), [`test_56_entry038_f40_mitigation_and_l2cat.py`](./tests/test_56_entry038_f40_mitigation_and_l2cat.py)
- **Figures & Sealed Evidence:** [`entry038_architecture_halbwachs.png`](./figures/entry038_architecture_halbwachs.png), [`entry038_mitigation_scorecard.png`](./figures/entry038_mitigation_scorecard.png), [`entry038_f40_mitigation_proofs_v1.json`](./evidence/entry038_f40_mitigation_proofs_v1.json), [`entry038_f40_mitigation_report_v1.json`](./evidence/entry038_f40_mitigation_report_v1.json), [`entry038_f40_mitigation_telemetry_v1.jsonl`](./evidence/entry038_f40_mitigation_telemetry_v1.jsonl)

</details>

---

### Entry 039: Mid-Sentence Chimera Splicing (Two-Species Corpus Callosum, `200` Runs, Theorems 77-79, `F42a`-`F42d` Mid-Integer Guillotine)

- **Pre-Registration & SymPy Proofs:** Commit `b26e9e5` (`SEED = 20261239`, `tau = 0.12`, `Phi_crit = 0.62`, `k = 3`, `B_max = 4`, `cooldown = 12`); Theorems 77-79 verified at exact `0` symbolic residual (`79` cumulative OMR proofs).
- **Results (`H39.1` FALSIFIED, `H39.2` Tied `6:6`, `H39.3` & `H39.4` PASS):** Across `N = 50` untouched `openai/gsm8k` problems (`4` matched arms = `200` trajectories) pairing Hybrid Mamba-2 SSM (`granite-4.0-h-micro:Q4_K_M`, `38/50 = 76.0%`) with Dense Transformer (`ministral-3:8b`, `48/50 = 96.0%`), `Active Chimera` (`rho = 9.77%` donor tokens) dropped accuracy to **`34/50 (68.0%)`** (`1:5` vs SSM, `p = 0.2188`, tying `Matched Random Control` `34/50`, `6:6`) despite cutting wall-clock latency `41.8%` vs Dense (`10.28s` vs `17.65s`, `kappa_wall = 0.582x`, `rho = 9.77% << rho* = 32.27%`). Foreign 3-token injection triggered decisive Split-Brain Continuation Shock across `212` re-entries (`Delta Phi_4 = +0.1315`, `Delta H = +0.5661 bits`, `p = 0.0001`).
- **Root-Cause Discovery (`F42a`-`F42d`):** Non-clean BPE entry seams amplified shock `2.17x` (`p = 0.0014`), `88.2%` (`97/110`) of active triggers fired on lexical prose rather than arithmetic (`F42d`), and post-hoc transcript forensics exposed the **Mid-Integer Guillotine (`F42b`)**: fixed `k = 3` slices on Mistral's 1-digit Tekken tokenizer truncated multi-digit integers mid-number (`50 -> 5`, `20 -> 2`, `$720 -> $72`), driving **`10/11 (90.9%)`** of all collateral breakages (**`10/38 = 26.3%`** broken with digit-exit vs **`1/38 = 2.6%`** without, Fisher exact **`p = 0.0067`**).

**Key metric:** 79 cumulative SymPy proofs | 200 GSM8K runs (SSM 76%, Dense 96%, Active/Rand 68% FALSIFIED) | Shock dPhi4=+0.1315 (p=0.0001) | kappa_wall=0.582x | F42b Mid-Integer Guillotine 10/38 vs 1/38 (Fisher p=0.0067)

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Runner:** [`PREREGISTRATION.md`](./experiments/entry039_chimera_splicing/PREREGISTRATION.md), [`verify_entry039_chimera_splicing_v1.py`](./proofs/verify_entry039_chimera_splicing_v1.py), [`run_entry039_chimera_splicing.py`](./experiments/entry039_chimera_splicing/run_entry039_chimera_splicing.py), [`analyze_and_render_entry039.py`](./experiments/entry039_chimera_splicing/analyze_and_render_entry039.py), [`test_57_entry039_chimera_splicing.py`](./tests/test_57_entry039_chimera_splicing.py)
- **Figures & Sealed Evidence:** [`entry039_architecture_halbwachs.png`](./figures/entry039_architecture_halbwachs.png), [`entry039_chimera_scorecard.png`](./figures/entry039_chimera_scorecard.png), [`entry039_chimera_splicing_proofs_v1.json`](./evidence/entry039_chimera_splicing_proofs_v1.json), [`entry039_chimera_splicing_report_v1.json`](./evidence/entry039_chimera_splicing_report_v1.json), [`entry039_chimera_splicing_telemetry_v1.jsonl`](./evidence/entry039_chimera_splicing_telemetry_v1.jsonl)

</details>

---

### Entry 040: Lexeme-Complete & Clause-Gated Chimera Splicing (`175` Runs Across Two Mamba-2 SSM Species, Theorems 80-82, `F43a`-`F43c`)

- **Pre-Registration & SymPy Proofs:** Commit `a4b9946` (`SEED = 20261240`, `tau = 0.12`, `T = 0.0`, `top_logprobs = 16`); Theorems 80-82 verified at exact `0` symbolic residual (`82` cumulative OMR proofs, `SHA-384: 9b3daffd...`), formalizing Mid-Integer Guillotine base-10 truncation (`>= 9/10` error, `P_guill(d) = (d - 1)/d`), Lexical-Prose purity threshold `w_c*`, and Clause-Complete sync amortization `d(rho*)/dk > 0`.
- **Track A Results (`N = 50` GSM8K, Granite-4.0-H-Micro SSM <-> Ministral-3 8B; `H40.2` & `H40.3` PASS, `H40.1` Partial/FALSIFIED on `k_max = 8` Cap):** `A1_lexeme_complete_k3_8` slashed re-entry sharpness shock **`-62.7%`** (`+0.1478 -> +0.0551`, `p = 0.0010`; median `-0.00003`), cut collateral breakages **`5 -> 2`**, and lifted accuracy `68% -> 74%` (`37/50`), while `6/6` remaining digit exits hit the `k_max = 8` cap (`26 -> 6`, missing `<= 2`). `A2_clause_complete_calc_v2` lifted accuracy to **`39/50 (78.0%)`** (`6:1` vs Entry 039 `34/50`, `p = 0.125`; `2:1` vs Standalone SSM `38/50`, `p = 1.0`, `1` breakage), while cutting real wall-clock latency to **`9.96s` (`kappa_wall = 0.564x` vs Dense `17.65s`, `1.77x` speedup)** at `5.2x` longer donor clauses (`mean k = 15.56`, `rho = 24.3%`).
- **Track B Transfer (`N = 25` GSM8K, Unseen NVIDIA `nemotron-3-nano:4b` <-> Ministral-3 8B; `H40.4` FALSIFIED; Theorem 80 Converse Confirmed):** `B1_nemotron_naive_k3` replicated significant Split-Brain shock (`+0.0857`, `p = 0.0001`), yet scored **`24/25 (96.0%)`** (`2:0` over `B0` `22/25`, `0` breakages despite `42` digit exits) because Nemotron uses 1-digit numeric tokenization matching Mistral Tekken (`26/42` single-digit vs `0/42` multi-digit re-entries). Zero-retuning `B2` cut digit exits **`42 -> 2` (`-95.2%`)**, cut latency **`-25.1%`** (`36.73s -> 27.52s`), and reached **`23/25 (92.0%)`** (`1:0` vs `B0`, `0` breakages), while sentence-boundary onset entropy elevated mean `Delta Phi_4` (`+0.1412`, median `-0.0008`). Counterexamples `F43a`-`F43c` logged honestly.

**Key metric:** 82 cumulative SymPy proofs | 175 GSM8K runs | A1 shock -62.7% (p=0.0010, 37/50) | A2 39/50 (78%, 6:1 vs E039, 2:1 vs SSM, kappa_wall=0.564x, H40.2/H40.3 PASS) | Nemotron B0 22/25, B1 24/25, B2 23/25 (42->2 cuts, H40.4 FALSIFIED)

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Runner:** [`PREREGISTRATION.md`](./experiments/entry040_lexeme_complete_chimera/PREREGISTRATION.md), [`verify_entry040_lexeme_complete_chimera_v1.py`](./proofs/verify_entry040_lexeme_complete_chimera_v1.py), [`run_entry040_lexeme_complete_chimera.py`](./experiments/entry040_lexeme_complete_chimera/run_entry040_lexeme_complete_chimera.py), [`analyze_and_render_entry040.py`](./experiments/entry040_lexeme_complete_chimera/analyze_and_render_entry040.py), [`test_58_entry040_lexeme_complete_chimera.py`](./tests/test_58_entry040_lexeme_complete_chimera.py)
- **Figures & Sealed Evidence:** [`entry040_architecture_halbwachs.png`](./figures/entry040_architecture_halbwachs.png), [`entry040_f42b_cure_scorecard.png`](./figures/entry040_f42b_cure_scorecard.png), [`entry040_lexeme_complete_chimera_proofs_v1.json`](./evidence/entry040_lexeme_complete_chimera_proofs_v1.json), [`entry040_lexeme_complete_chimera_report_v1.json`](./evidence/entry040_lexeme_complete_chimera_report_v1.json), [`entry040_lexeme_complete_chimera_telemetry_v1.jsonl`](./evidence/entry040_lexeme_complete_chimera_telemetry_v1.jsonl)

</details>

---

### Entry 041: 9-Pillar CERN Hardware, ROOT Geometry, DAQ Logs, & 19-Subsystem Multi-Detector Fleet (Theorems 83-85, `F44a`-`F44c`)

- **Pre-Registration & SymPy Proofs (`Theorems 83-85`, `85` Cumulative OMR Proofs at Entry 041):** Commit `0f937a9` (`SEED = 20261241`, `tau = 0.12`, bandpass `[0.05, 0.25]`, `BSC(1e-3)`); verified to exact `0` symbolic residual (`SHA-384: 76401f37...`), proving the `C_68` `68/112/2/74` byte partition & odd-weight SEU bandpass law (`THM-83`), radial concentration derivative `dPhi_4/d(delta) > 0` + zero-telemetry `D_KL = 0` non-identifiability (`THM-84`), and exact 3-lane TMR `D_3 = 4/9` + `C`-state fleet ceiling `1 - 1/C` (`THM-85`).
- **9-Pillar Live Hardware & Geometry Audit (`H41.1`-`H41.5` `5/5` PASS, Holm FWER Verified):** `LCB 8b/6b` (`2016` & `FELIX`) shows `0/112` silent single-bit SEU `COMMIT` masquerades (`p_holm = 2.88e-15`); pure-stdlib parse of `84/84` CERN ROOT `TH2F` `TArrayF` bin arrays (`161.2M` entries) proves strictly monotonic radial sharpening `L0(0.4896) -> L5(0.7964)` (`Spearman rho = +1.0000`, exact 6-perm `p_holm = 0.001389`, `D_6 = 0.024928`); `44/44` STFC RAL `ABCNx*` logs (`53,760` strips, `max D_20 = 0.499615`, longitudinal `D_23 = 0.182170`) and full `212,412`-frame `wireshark_strobe_delay.txt.gz` stream (`D_11 = 0.041541`, `0` MACs/IPs) quantify real silicon and DAQ link heterogeneity.
- **Pillar 8 Zero-Telemetry DAQ Illusion & Pillar 9 `19`-Subsystem Multi-Detector Fleet (`F44a`-`F44c`):** `stlog880.txt` (`7` scans) + redacted `root_termhist.txt.gz` (`776,012` lines, `29` PII lines scrubbed) show `1,439/1,439` zero software summary counters while `6,878` HSIO `rawburst` frames stream (`BF_10 = 1.0`, `D_KL = 0.0` bits -> `ABSTAIN`, `F44a`). Across `19` CERN subsystems (`ALICE`, `FELIX`, `CAEN`, `EMP`, `Endeavour`, `GEP`, `ISOLDE`, `ITSDAQ`, `SPECS`, `TIM`, `Versal VPK180`, `WDB`, `FPGA-LTX`, `DAQ-Wupper`), Theorem 15 fleet disagreement hits **`D_19 = 0.225494`** (`5,000`-perm `p_holm = 0.0004`, `4 COMMIT / 11 GATHER_MORE / 4 ABSTAIN`), honestly logging silent Endeavour read drops (`0/6`), WDB `360/363` unmapped streams (`F44b`), and static-container vs. eFUSE limits (`F44c`).

**Key metric:** 85 cum proofs (Thms 83-85) | 9/9 CERN pillars | 5/5 Hyps PASS | ROOT 84 TH2F L0(0.4896)->L5(0.7964) p=0.0014 | P8 1439/1439 zero-counter ABSTAIN | P9 19 subsystems D_19=0.2255 (p_holm=0.0004) | F44a-c logged

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Runner:** [`PREREGISTRATION.md`](./experiments/entry041_cern_hardware_metacog/PREREGISTRATION.md), [`verify_entry041_cern_hardware_metacog_v1.py`](./proofs/verify_entry041_cern_hardware_metacog_v1.py), [`run_entry041_cern_hardware_metacog.py`](./experiments/entry041_cern_hardware_metacog/run_entry041_cern_hardware_metacog.py), [`analyze_and_render_entry041.py`](./experiments/entry041_cern_hardware_metacog/analyze_and_render_entry041.py), [`test_59_entry041_cern_hardware_metacog.py`](./tests/test_59_entry041_cern_hardware_metacog.py)
- **Figures & Sealed Evidence:** [`entry041_architecture_halbwachs.png`](./figures/entry041_architecture_halbwachs.png), [`entry041_cern_9pillar_scorecard.png`](./figures/entry041_cern_9pillar_scorecard.png), [`entry041_cern_hardware_metacog_proofs_v1.json`](./evidence/entry041_cern_hardware_metacog_proofs_v1.json), [`entry041_cern_hardware_metacog_report_v1.json`](./evidence/entry041_cern_hardware_metacog_report_v1.json), [`entry041_cern_hardware_metacog_telemetry_v1.jsonl`](./evidence/entry041_cern_hardware_metacog_telemetry_v1.jsonl)

</details>

---

### Entry 043: Silicon C99 BMI2/LLR Gate & Unbounded Z3 Formal Proof for CERN ATLAS LCB (`C_68`, Theorems 86-88, `F45a`-`F45b`)

- **Exact Palindromic Rate Invariance & Bandpass Proofs (`Theorems 86-88`, `88` Cumulative OMR Proofs):** Proved exact `68 / 112 / 76` trichotomy across all `256` wire bytes for every bit-flip rate `eps in (0, 0.2438015376)` from the complement-symmetric `m=5` shell `{1:5, 3:29, 5:29, 7:5}` (`15*u^3 + 87*u^2 + 87*u - 10 = 0`, `Theorem 86`), Twin-Peak `K_band` separation `4.0x` / `3.75x` with hole curvature `Phi_4(14) = 0.1382 > Phi_4(16) = 1/8` (`Theorem 87`), forced-guess error floor `432/544 = 27/34 (79.41%)`, balanced 2-bit aliasing `1056/1904 = 66/119 (55.46%)`, and soft-LLR interception boundary `|L_i| + |L_j| < log(22/3) = 1.992430` (`Theorem 88`).
- **Single-Cycle C99 Silicon & Unbounded Yosys-SMTBMC Z3 Proof:** Clean-room C99 LUT6-equivalent BMI2 gate runs at `~1.0 ns/symbol` (`> 900 Msym/s`, `> 20x` faster than CERN's `40 MHz` / `25 ns` BCO clock) with `256/256` bit-for-bit parity against CERN `lcb_pkg_globals` under `GHDL 5.0.1`. Clean-room SystemVerilog Halbwachs Fig. 9.1 wrapper `P'` (`lcb_c68_observer_pprime.sv`) synthesizes to `88` Xilinx LUTs, `4` FFs, `0` DSPs, `0` BRAMs, passes Verilator `-Wall --assert`, and proves all `8` safety assertions via **Yosys-SMTBMC Z3 20-step BMC and unbounded temporal k-induction**.
- **Grammar Rescue, `100,000`-Trial AWGN Soft-LLR Sweep, & Counterexamples `F45a`-`F45b`:** Rescues `100%` (`8/8`) `WaitK1`, `75.0%` (`24/32`) K-slot, and `62.5%` (`20/32`) Config `Sym0` 1-bit SEUs while blocking spurious `BCR` resets (`K3=0x6A -> r=0x6B` vs `D32=0x63`). Soft LLR recovers `76.4%` (`4 dB`), `92.1%` (`6 dB`), and `100.0%` (`8 dB`) of 1-bit SEUs and intercepts `40.3%-40.6%` of balanced 2-bit aliases (`2-4 dB`), while openly logging **`F45a`** (unconstrained soft-LLR single-bit tail over-commit: `73` vs `62` hard silent errors at `4 dB`) and **`F45b`** (`55.46%` hard balanced 2-bit aliasing at `d_min=2`).

**Key metric:** 88 cumulative SymPy proofs | 256/256 exact eps<0.243802 | ~1 ns/sym C99 | 88 Xilinx LUTs + Z3 k-induction PASS | WaitK1 100% / K-slot 75.0% | Soft-LLR 76.4% (4dB) -> 100% (8dB) | F45a-b logged

<details><summary>Pre-registration, SymPy proofs, C99/SV sources, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Sources:** [`PREREGISTRATION.md`](./experiments/entry043_cern_lcb_silicon_formal/PREREGISTRATION.md), [`verify_entry043_cern_lcb_silicon_formal_v1.py`](./proofs/verify_entry043_cern_lcb_silicon_formal_v1.py), [`lcb_c68_gate.c`](./experiments/entry043_cern_lcb_silicon_formal/lcb_c68_gate.c), [`lcb_c68_observer_pprime.sv`](./experiments/entry043_cern_lcb_silicon_formal/lcb_c68_observer_pprime.sv), [`run_entry043_cern_lcb_silicon_formal.py`](./experiments/entry043_cern_lcb_silicon_formal/run_entry043_cern_lcb_silicon_formal.py), [`test_60_entry043_cern_lcb_silicon_formal.py`](./tests/test_60_entry043_cern_lcb_silicon_formal.py)
- **Figures & Sealed Evidence:** [`entry043_lcb_astrolabe_halbwachs.png`](./figures/entry043_lcb_astrolabe_halbwachs.png), [`entry043_lcb_astrolabe_nuclide.png`](./figures/entry043_lcb_astrolabe_nuclide.png), [`entry043_cern_lcb_silicon_formal_proofs_v1.json`](./evidence/entry043_cern_lcb_silicon_formal_proofs_v1.json), [`entry043_cern_lcb_silicon_formal_report_v1.json`](./evidence/entry043_cern_lcb_silicon_formal_report_v1.json)

</details>

---

### Entry 044: Dual-Gate Soft-LLR Conjunction (`F45a` Closure), SVG Geometry QA, & 10-Phase Sequential CERN LCB Co-Simulation (Theorems 89-90, `F46a`-`F46b`)

- **Parameter-Free Dual-Gate Risk Bound & Cross-Revision Proofs (`Theorems 89-90`, `90` Cumulative OMR Proofs):** Proved exact quartic sharpness Bayes risk caps `1 - p_1 <= 0.12007627` at `Phi_4 >= 1 - tau = 0.88` (valid `C_68`, closing the `A_0.12 == 1` multi-tail loophole where `4` runners-up at `0.118` leave `47.2%` error mass) and `1 - p_1 <= 0.01440001` (`~ tau^2 = 1.44%`) at `Phi_4 >= 1 - tau^2 = 0.9856` (1-bit SEU override), plus the exact Hard-Soft LLR identity (`Theorem 89`) and `K0`/`K2` transposition invariance (`0x78 <-> 0x47`) between 2017 FELIG and HCCStar revisions (`Theorem 90`).
- **`F45a` Closed on `400,000`-Trial Out-of-Sample AWGN Sweep (`H44.2` PASS):** Across `100,000` trials per SNR (`2, 4, 6, 8 dB`), Dual-Gate cuts silent errors **`-51.33%`** vs stock hard (`1,956 -> 952`, dominating `4/4` SNRs while raw `A_0.12` degrades to `2,092`), recovers `48.8%` (`4 dB`), `85.2%` (`6 dB`), and `97.6%` (`8 dB`) of 1-bit SEUs, intercepts `41.2%-54.7%` of balanced 2-bit aliases, and obeys the `<= 1.44%` override error cap at every SNR (`1.05%`, `0.56%`, `0.23%`, `0.00%`).
- **Dual-Revision Z3 `k`-Induction, 10-Phase Sequential RTL Co-Sim, & SVG Painter's-Order QA (`H44.3`-`H44.5` PASS; `F46a`-`F46b` Logged):** Parameterized `P'` (`FELIG_2017_K0K2_SWAP in {0, 1}`) passes Verilator `-Wall --assert` and Yosys-SMTBMC Z3 unbounded `k`-induction on BOTH revisions. Full 10-phase sequential co-simulation against CERN's 2017 FELIG `lcb_frame_sync + lcb_decoder` confirms `10/10` phase `BCR` parity, `28/28` (`100%`) `WaitK1` 1-bit SEU rescue with `0` unrescued errors (vs `28` stock decoder errors across Phases 7 and 9), and live hardware RTL witness of balanced 2-bit false `BCR` (`0x69 -> 0x63`, `F46b`). Upgraded Playwright/Liang-Barsky SVG collision linter (`5/5` synthetic tests) caught and cleared `3` subtle line grazes per Astrolabe plate (`0` residual collisions across `200` texts, `86` lines, `5` paths, `516` circles).

**Key metric:** 90 cumulative SymPy proofs | 400k OOS silent errors -51.33% (1956->952, 4/4 SNRs beat hard) | Z3 k-induction 2/2 revs | 10-phase BCR parity 10/10 & WaitK1 rescue 28/28 | SVG QA 0 collisions (5/5 synthetic) | F46a-b logged

<details><summary>Pre-registration, SymPy proofs, C99/SV sources, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Sources:** [`PREREGISTRATION.md`](./experiments/entry044_cern_lcb_dualgate_seq/PREREGISTRATION.md), [`verify_entry044_cern_lcb_dualgate_seq_v1.py`](./proofs/verify_entry044_cern_lcb_dualgate_seq_v1.py), [`lcb_c68_dualgate.c`](./experiments/entry044_cern_lcb_dualgate_seq/lcb_c68_dualgate.c), [`lcb_c68_observer_pprime.sv`](./experiments/entry044_cern_lcb_dualgate_seq/lcb_c68_observer_pprime.sv), [`tb_pprime_seq_cosim.sv`](./experiments/entry044_cern_lcb_dualgate_seq/tb_pprime_seq_cosim.sv), [`run_entry044_cern_lcb_dualgate_seq.py`](./experiments/entry044_cern_lcb_dualgate_seq/run_entry044_cern_lcb_dualgate_seq.py), [`test_61_entry044_cern_lcb_dualgate_seq.py`](./tests/test_61_entry044_cern_lcb_dualgate_seq.py)
- **Sealed Evidence:** [`entry044_cern_lcb_dualgate_seq_proofs_v1.json`](./evidence/entry044_cern_lcb_dualgate_seq_proofs_v1.json), [`entry044_cern_lcb_dualgate_seq_report_v1.json`](./evidence/entry044_cern_lcb_dualgate_seq_report_v1.json)

</details>

---

### Entry 045: CERN Wave 2-5 Truncated-Tail Envelopes, Endeavour 625-Case Timing Separability, & 9,965-File Total Brier Variance (Theorems 91-93, `F47a`-`F47c`)

- **Truncated-Stream Envelopes, Separability & Total Brier Proofs (`Theorems 91-93`, `93` Cumulative OMR Proofs):** Proved exact worst-case `A_tau` and `Phi_4` intervals under unobserved tail mass `u = 1 - alpha` (`THM-91`), unifying partially downloaded firmware streams and top-K truncated LLM API logprobs under `TRUNCATED_DEFER`; proved elementary-symmetric separability `e_k(1/2, 1/2, 1/2, 3/4) / C(4, k)` with re-entrant `A_0.12 = [1, 2, 2, 2, 1]` (`THM-92`); and proved monoculture sharpness gap `1 - N^(-3/4)` alongside the exact Law of Total Brier Variance (`THM-93`).
- **5/5 Pre-Registered Hypotheses PASS (`H45.1`-`H45.5`; `F47a`-`F47c` Logged):** Trenz `4.36 GiB` (`64.13%` observed, `u = 0.3587`) spans `A_0.12 in [1, 6]` and `Phi_4 in [0.3150, 0.6723]` (`TRUNCATED_DEFER`, `F47a`); ATLAS ITk Endeavour AMACv2 (`1,134` live Icarus Verilog cases, `625` 4D correlated) matches `THM-92` to **`0.000000` max error** (`rho = -1.0`, `p_holm = 0.008333`); `8` Versal `xcvp1802` XSAs show `8/8` unique PLM vs `1/1` shared PSM (`Delta Phi_4 = 0.789776`, `F47b`); `9,965`-file manifest reconciles `0` unaccounted and Wave 2-5 Total Brier Variance holds to `1.11e-16` (`118` FELIX `26/32` fail `p_holm = 0.000732`, `54` Lattice, `12/12` open WIC); WDB `10.76M` events (`363` streams) shows `+0.5435` morphology-vs-provenance gap (`360/363` unmapped, `F47c`).

**Key metric:** 93 cumulative SymPy proofs | 5/5 PASS | Trenz u=0.3587 A_0.12 in [1,6] | Endeavour 1,134/625 max_err=0.0 | XSA PLM/PSM gap 0.789776 | 9,965 manifest + Total Brier res 1.11e-16 | WDB 10.76M gap +0.5435 | F47a-c logged

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Sources:** [`PREREGISTRATION.md`](./experiments/entry045_cern_wave_corpus_and_timing/PREREGISTRATION.md), [`verify_entry045_cern_wave_corpus_and_timing_v1.py`](./proofs/verify_entry045_cern_wave_corpus_and_timing_v1.py), [`run_entry045_cern_wave_corpus_and_timing.py`](./experiments/entry045_cern_wave_corpus_and_timing/run_entry045_cern_wave_corpus_and_timing.py), [`analyze_and_render_entry045.py`](./experiments/entry045_cern_wave_corpus_and_timing/analyze_and_render_entry045.py), [`test_62_entry045_cern_wave_corpus_and_timing.py`](./tests/test_62_entry045_cern_wave_corpus_and_timing.py)
- **Figures & Sealed Evidence:** [`entry045_truncated_envelope_halbwachs.png`](./figures/entry045_truncated_envelope_halbwachs.png), [`entry045_cern_wave_and_timing_scorecard.png`](./figures/entry045_cern_wave_and_timing_scorecard.png), [`entry045_cern_wave_corpus_and_timing_proofs_v1.json`](./evidence/entry045_cern_wave_corpus_and_timing_proofs_v1.json), [`entry045_cern_wave_corpus_and_timing_report_v1.json`](./evidence/entry045_cern_wave_corpus_and_timing_report_v1.json), [`entry045_cern_wave_corpus_and_timing_telemetry_v1.jsonl`](./evidence/entry045_cern_wave_corpus_and_timing_telemetry_v1.jsonl)

</details>

---

### Entry 050: CERN 10.88 GiB Xilinx FPGA Bitstream Fleet, 34-Version FELIX Regmap Phase Transition, Vivado ILA Aperture, CAEN HV IHEX & BCC VHDL Lineage (Theorems 97-99, `F50a`-`F50d`)

- **Three Machine-Checked Silicon & Control-Plane Proofs (`Theorems 97-99`, `96` Committed Cumulative OMR Proofs):** Proved the exact `(R+W)/T = (1-tau)/tau = 22/3` superlevel phase-transition threshold and quartic sharpness minimum (`THM-97`), white-box ILA observability aperture residual & `u >= 1/2` bitstream truncation argmax-inversion bound (`THM-98`), and `1 - N^(-3/4)` default-tag identity monoculture gap alongside mod-256 Intel-HEX duplication invariance (`THM-99`).
- **Honest `4/5` Strict PASS + `H50.2` Partial Phase Confirmation (`F50a`-`F50d` Logged):** Across `1,387` Xilinx `.bit` bitstreams (`10.88 GiB`, `9` FPGA families, `2008`-`2026`), exact header checks catch `2` real truncated bitstreams (`FLX712` `u = 0.6578`, `Atlys` `u = 0.9890`, both `> 0.50` -> `TRUNCATED_DEFER`) and `1,329/1,329` (`100%`) factory-default `UserID = 0xFFFFFFFF` monoculture (`Delta Phi_4 = 0.995457`, `F50a`); `34` FELIX register maps (`v2.0 -> v5.5`) split `100%` cleanly across `(R+W)/T = 22/3` (`12/12` `A_0.12 = 3` -> `22/22` `A_0.12 = 2`, Fisher `p = 1.82e-09`) while post-v4.0 trigger rebound (`0.1015 -> 0.1141`) yielded `rho = -0.7024`, honestly falsifying strict `-0.80` monotonicity (`F50d`); `37` Vivado `.ltx` files (`1,561` probes, `5,479` bits) expose mean `1.62 ppm` (`FLX712` `0.15 ppm`, `F50b`); `15` CAEN HV Intel-HEX files pass `55,835/55,835` checksums yet hide `3` SHA-256 aliases (`F50c`); `8` BCC VHDL releases confirm `v0.4 -> v0.5` consolidation (`8 -> 5` files, `A_0.12: 1 -> 2 -> 3`, `D_8 = 0.002385`).

**Key metric:** 96 committed SymPy proofs | 4/5 strict PASS (+ H50.2 Fisher p=1.82e-9, F50d) | 1,387 .bit (2 trunc, 1,329/1,329 0xFFFFFFFF gap 0.9955) | 37 .ltx mean 1.62 ppm | 55,835/55,835 IHEX ok (3 aliases) | 8 BCC VHDL

<details><summary>Pre-registration, SymPy proofs, figures, unit tests, and sealed SHA-384 evidence</summary>

- **Pre-Registration, Proofs & Sources:** [`PREREGISTRATION.md`](./experiments/entry050_cern_fpga_bitstream_regmap_metacog/PREREGISTRATION.md), [`verify_entry050_cern_fpga_bitstream_regmap_v1.py`](./proofs/verify_entry050_cern_fpga_bitstream_regmap_v1.py), [`run_entry050_cern_fpga_bitstream_regmap.py`](./experiments/entry050_cern_fpga_bitstream_regmap_metacog/run_entry050_cern_fpga_bitstream_regmap.py), [`analyze_and_render_entry050.py`](./experiments/entry050_cern_fpga_bitstream_regmap_metacog/analyze_and_render_entry050.py), [`test_67_entry050_cern_fpga_bitstream_regmap_metacog.py`](./tests/test_67_entry050_cern_fpga_bitstream_regmap_metacog.py)
- **Figures & Sealed Evidence:** [`entry050_silicon_aperture_halbwachs.png`](./figures/entry050_silicon_aperture_halbwachs.png), [`entry050_cern_fpga_regmap_scorecard.png`](./figures/entry050_cern_fpga_regmap_scorecard.png), [`entry050_cern_fpga_bitstream_regmap_proofs_v1.json`](./evidence/entry050_cern_fpga_bitstream_regmap_proofs_v1.json), [`entry050_cern_fpga_bitstream_regmap_report_v1.json`](./evidence/entry050_cern_fpga_bitstream_regmap_report_v1.json), [`entry050_cern_fpga_bitstream_regmap_telemetry_v1.jsonl`](./evidence/entry050_cern_fpga_bitstream_regmap_telemetry_v1.jsonl)

</details>


## Constitutional notice

This is computational research. `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`. The gates measure and recommend. They never take an external action.
