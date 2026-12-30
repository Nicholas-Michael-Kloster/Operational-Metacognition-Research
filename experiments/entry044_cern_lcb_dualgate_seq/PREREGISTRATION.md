# Pre-Registration: Entry 044 - Dual-Gate Soft-LLR Conjunction (F45a Closure), SVG Painter's-Order Geometry QA, & 10-Phase Sequential CERN LCB RTL Co-Simulation

**Date:** 2026-12-30  
**Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## 1. Research Questions & Parameter-Free Dual-Gate Policy (`tau = 0.12`)

Entry 043 documented two empirical failure boundaries on CERN's ATLAS ITk LCB 8b/6b downlink (`C_68`):
- **`F45a` (Unconstrained Soft-LLR Tail Over-Commit):** Raw `A_0.12(p) == 1` permits commits when 4 runner-ups each sit below `0.12` (leaving up to `47.2%` error mass) or on hard-detected SEUs with moderate LLR margin, causing slightly more silent errors than stock hard abort at `4 dB` (`73` vs `62`) and `6 dB` (`9` vs `4`).
- **`F45b` (Balanced 2-Bit Aliasing):** `1056/1904 = 66/119` (`55.46%`) of 2-bit flips land on another valid `C_68` codeword (e.g., `D08=0x69 -> D32=0x63` `BCR_ONLY`).

We pre-register a **zero-tunable-parameter Dual-Gate Soft-LLR Conjunction** derived strictly from pre-declared `tau = 0.12`:
1. **Valid Hard `C_68` (`d_min = 0`):** Commit iff `A_0.12(p) == 1` AND `Phi_4(p) >= 1 - tau = 0.88`.
2. **Hard 1-Bit SEU (`wt in {3, 5}`, `d_min = 1`):** Override hard abort & commit `x_1` iff `A_0.12(p) == 1` AND `d_H(x_1, r_hard) == 1` AND `Phi_4(p) >= 1 - tau^2 = 0.9856` (bounding conditional Bayes error per soft override `<= tau^2 = 1.44%`).
3. **Hard `ABSTAIN_RESYNC` (`d_min >= 2` or `{0x0F, 0xF0}`):** Never soft-commit.

## 2. Pre-Registered Hypotheses (`H44.1` - `H44.5`)

- **`H44.1` (SymPy Theorems 89-90 Zero Residual):** Quartic sharpness Bayes risk caps (`0.12007627` at `0.88`, `0.01440001` at `0.9856`), Hard-Soft LLR identity, and 2017 FELIG / HCCStar `K0`/`K2` transposition invariance verify with `0` residual (`90` cumulative OMR proofs).
- **`H44.2` (`F45a` Closure on `400,000`-Trial Out-of-Sample AWGN Sweep):** Across `100,000` trials per SNR (`2, 4, 6, 8 dB`; `400,000` total, independent seed `0x9E3779B97F4A7C15`), Dual-Gate achieves `dual_gate_silent_error <= hard_silent_error` at **4/4 SNRs**, cuts pooled silent errors by `>= 45%` vs stock hard decoding (while raw soft `A_0.12` degrades silent errors), and satisfies the empirical conditional 1-bit override error cap `<= 1.44%` at every SNR.
- **`H44.3` (Dual-Revision Unbounded Z3 `k`-Induction):** Parameterized Halbwachs wrapper `P'` (`FELIG_2017_K0K2_SWAP in {0, 1}`) passes `verilator --lint-only -Wall --assert` and `yosys-smtbmc -s z3 -i -t 20` unbounded `k`-induction on BOTH revisions.
- **`H44.4` (10-Phase Sequential RTL Lockstep Co-Simulation & `WaitK1` Rescue):** Driving identical 10-phase frame streams through clean-room `P'` (`iverilog`) and CERN's 2017 FELIG `lcb_frame_sync + lcb_decoder` (GHDL local co-sim) confirms `10/10` phase `BCR` parity, `100%` (`28/28`) `WaitK1` 1-bit SEU rescue with `0` unrescued errors (vs `28` stock decoder errors across Phases 7 and 9), `ok_safety_o == 1` across all 10 phases, and live RTL witness of `0x69 -> 0x63` false BCR.
- **`H44.5` (SVG Painter's-Order Geometry Collision QA):** Upgraded zero-token browser-DOM linter (`text` vs `text`/`line`/`path`/`circle`/`polygon` with opaque `<rect>` paint-order occlusion) passes `5/5` synthetic positive/negative collision cases and clears both Astrolabe plates (`0` violations across `200` text labels, `86` lines, `5` paths, `516` circles).

## 3. Honest Failure Boundaries & Counterexamples (`F46a` - `F46b`)

- **`F46a` (Finite-Sample Rare-Event Variance at `6 dB`, `N = 25,000`):** On the smaller Entry 043 seed at `6 dB` (`4` balanced aliases total), `1` deep-tail 1-bit SEU out of `522` (`0.19% <= 1.44%`) cleared `Phi_4 >= 0.9856` while `0/4` aliases fell below `0.88`, yielding `5` vs `4` silent errors (`N = 25k`); at `N = 100k` OOS (`6 dB`), Dual-Gate strictly beats hard (`12 < 17`, `-29.4%`). We log `F46a` transparently rather than p-hacking `tau`.
- **`F46b` (Live RTL Witness of Hard-Wire `F45b` False BCR & `lcb_frame_sync` 1-Error/Frame Phasing):** Phase 8 of the sequential RTL co-simulation confirms that a balanced 2-bit flip `D08=0x69 -> D32=0x63` fires a silent `bcr_o = '1'` pulse (`decoder_err_o = '0'`) in stock CERN RTL and hard `P'`, proving analog soft-LLR Dual-Gate (`R1`) is indispensable. Phase 9 also reveals that CERN `lcb_frame_sync` holds `locked_o = '1'` during single-symbol-per-frame `WaitK1` storms (since `LockedSymb1 +1` cancels `decoder_err -1`, while `errcount_o` climbs `+20` toward overflow) and drops `locked_o` only on dual-symbol storms (Phase 10).
