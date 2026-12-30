# Entry 043 Pre-Registration: Silicon C99 BMI2/LLR Gate & Unbounded Z3 Formal Proof for CERN ATLAS LCB (`C_68`)

**Entry:** `043` | **Theorems:** `86-88` (cumulative OMR proofs: `88`) | **Pre-Declared Threshold:** `tau = 0.12` (fixed, zero post-hoc retuning) | **Bandpass:** `[0.05, 0.25]` | **Constitutional Invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## 1. Problem & Hardware Invariant

Building directly on Entry 041 (`Theorems 83-85`, 9-pillar CERN hardware metacognition) and Entry 042 (10-layer text-free LCB wire boundary), Entry 043 closes the remaining executable silicon, formal-hardware, analog-LLR, and symbolic-bound gaps for CERN's ATLAS ITk Strips LCB 8b/6b balanced 4-of-8 downlink (`|C_68| = 68` inside `C(8,4) = 70`, excluding clock-starving `0x0F` and `0xF0`, `d_min = 2`):

1. **Exact Rate-Invariance Root (`Theorem 86`):** Derive the exact palindromic algebraic root `eps_crit` below which `A_0.12(p)` preserves the `68 / 112 / 76` trichotomy across all `256` wire bytes without live bit-error-rate estimation.
2. **Exact Bandpass & Hole Curvature (`Theorem 87`):** Prove `K_band(4)/K_band(1) = 4`, `K_band(5)/K_band(1) = 15/4`, `K_band(m) = 0` for `m >= 20`, and `Phi_4(14) > Phi_4(15) > Phi_4(16) = 1/8`.
3. **Forced-Guess Floor & Analog Soft-LLR Alias Boundary (`Theorem 88`):** Prove the `432/544 = 27/34 (79.41%)` forced-guess error floor, the `1056/1904 = 66/119 (55.46%)` hard balanced 2-bit aliasing rate, and the exact memoryless BPSK/AWGN soft-LLR interception boundary `|L_i| + |L_j| < log(22/3) = 1.992430`.

## 2. Pre-Registered Hypotheses (`H43.1`-`H43.5`) & Counterexample Slots (`F45a`-`F45b`)

- **`H43.1`:** Exact `68 / 112 / 76` partition (`0x0F`, `0xF0` blocked) verified across all `256` bytes for all `eps < eps_crit` (`eps_crit > 0.24`), matching CERN `lcb_pkg_globals` `256/256`.
- **`H43.2`:** Exact Twin-Peak `K_band` separation (`4.0x` / `3.75x`) and hole-boundary curvature `Phi_4(14) = 0.1382` proved with `0` symbolic residual.
- **`H43.3`:** C99 LUT6-equivalent BMI2 kernel clears CERN's `40 MHz` (`25.0 ns`) BCO deadline (`< 5 ns/symbol`); clean-room SystemVerilog Halbwachs Fig. 9.1 wrapper `P'` synthesizes with `0` DSPs / `0` BRAMs and passes both bounded model checking and **unbounded temporal k-induction** in `yosys-smtbmc` (`z3`).
- **`H43.4`:** Zero-bandwidth LCB FSM grammar conditioning rescues `100%` (`8/8`) `WaitK1`, `75.0%` (`24/32`) K-slot, and `62.5%` (`20/32`) Config/Idle `Sym0` 1-bit SEUs while blocking spurious `BCR` resets (`K3=0x6A -> r=0x6B` colliding with `D32=0x63`).
- **`H43.5`:** Across `100,000` BPSK/AWGN soft-LLR trials (`2-8 dB`), soft LLR recovers `>= 75%` (`4 dB`) and `>= 90%` (`6 dB`) of 1-bit SEUs and intercepts `>= 40%` of balanced 2-bit aliases at `2-4 dB` into `GATHER_MORE`, openly logging any single-bit tail over-commit (`F45a`) and the hard 2-bit aliasing boundary (`F45b`).
