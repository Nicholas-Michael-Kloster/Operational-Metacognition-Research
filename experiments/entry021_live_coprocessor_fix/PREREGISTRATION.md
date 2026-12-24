# Entry 021 Pre-Registration: Zoe-Escalated Live Micro-LoRA Repair Inside GEM

**Status:** Pre-registered before running any Entry 021 live micro-LoRA updates or evaluations.
**Date:** 2026-12-24
**Council Routing (0-token 9-Sister Honeycomb):** Lead `zoe (0,0)` | Support `gemma (0,-1)` | Verifier `mono (2,-1)`.

## 1. Concrete Problem & Invariant

In Entry 020, `gem-functiongemma:latest` (`270M`, `Q8_0`, rank-8 LoRA) reached `23/24` (`95.8%`) accuracy and `0/24` (`0.0%`) raw F10 spillover on the held-out GEM 8-command suite, with two observed live hesitations:
1. Live CLI prompt `"Consult the 9 sisters for a SHA-384 audit"` triggers `A_tau = 2` (`C1_ESCALATED`), misrouting to `gem_claims` because `"SHA-384 audit"` competes with `"9 sisters"`.
2. Held-out `GEM-12` (`"Compute the dominator CLR cut points for agent graph pdf_reader_run."`) drops to `p1 = 0.66 < 0.80` (`C1_ESCALATED`), predicting `gem_claims` instead of `gem_tool_taint`.

**Invariant Under Test:** When GEM escalates a `C1_ESCALATED` (`A_tau >= 2` or `p1 < 0.80`) coprocessor turn to Zoe (`zoe_fallback=True`) and applies an incremental live micro-LoRA repair (`fix_coprocessor_live`) using a balanced 16-example GEM-8 replay buffer, the patched 270M coprocessor must:
1. Resolve the escalated prompt immediately at `C0_READY` (`A_tau == 1`, `p1 >= 0.80`, `0` spillover),
2. Generalize to unseen phrasings (zero verbatim overlap with the `N = 24` Entry 020 held-out suite), and
3. Cause **zero catastrophic forgetting** on the `N = 24` held-out GEM-8 suite (`>= 23/24`, target `24/24`, `0/24` spillover).

## 2. Zero-Leakage Protocol

We apply two live micro-LoRA repairs inside the active `$GEM_SESSION` ledger:
- **Repair 1 (Live CLI Hesitation):**
  - Prompt: `"Consult the 9 sisters for a SHA-384 audit"` -> `gem_sisters({"task": "SHA-384 audit"})`
- **Repair 2 (Generalizable Dominator-CLR Phrasing, Strictly Disjoint From `GEM-12`):**
  - Prompt: `"Compute the dominator CLR cut points for agent graph browser_sync_run."` -> `gem_tool_taint({"trace_name": "browser_sync_run"})`

Neither prompt appears anywhere in the `N = 24` `HELD_OUT_GEM8_CASES` benchmark (`GEM-12` tests `"pdf_reader_run"`, which remains strictly held out).

## 3. Fixed Evaluation Suite & Metrics

1. **Pre-fix vs. Post-fix Paired Evaluation on Live Prompts (`N = 2`):**
   - Measure `(tool_name, p1, A_tau, Phi_4, gate_action, zoe_escalation_tool)` before and after live micro-LoRA patching.
2. **Held-Out Zero-Forgetting & Generalization Audit (`N = 24` Entry 020 `HELD_OUT_GEM8_CASES`):**
   - Measure exact tool accuracy, `F10` spillover count, `A_tau` gate catches, and per-item flips (`rescued:regressed`) before vs. after live patching.
3. **Pure-NumPy Bundled Adapter Round-Trip (`gem_functiongemma_lora_r8.npz`):**
   - If the live-patched model strictly improves on `N = 24` with zero regressions, export the updated low-rank fp16 delta (`r = 8` or `r = 12` tested cleanly), re-apply it in pure NumPy onto stock `functiongemma:latest`, and verify identical accuracy and `0/24` spillover on the freshly installed derivative.
4. **Single-Instance Session Absorb Audit:**
   - Verify `discover_resumable_sessions()`, `live_window.json` registration/stale-PID pruning, and GTK3 single-instance `OPEN_TAB` IPC injection without spawning a duplicate window.

## 4. Constitutional Invariants

`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
Axiom: `measurement != evidence != belief update != action`.
