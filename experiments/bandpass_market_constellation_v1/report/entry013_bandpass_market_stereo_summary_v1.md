# Entry 013 (`v2.1.0`) Technical Summary: Dual-Pass `BandpassSlate` (Paper #29) x Quantitative Market Microstructure & Simultaneous Stereo Entity Collision

- **Contract:** `zoe-bandpass-market-constellation/v2.1`
- **Constitutional Axiom:** `measurement != evidence != belief update != action` (`external_actions = 0`, `decompilation_of_W_QKV_claimed = False`)
- **Primary Proofs & Receipts:**
  - `proofs/verify_bandpass_market_theorems_v1.py` (`6/6` zero-residual `SymPy` theorems `T1`-`T6`, `SHA-384: 609b64b2ac3ffacb10a654703c6efdfb6...`)
  - `replay/h13_offline_replay_results_v1.json` (Strict 5-fold out-of-fold CV across 6 controlled arms on `N = 200` & `N = 130` frozen logs)
  - `live/h13_live_verification_results_v1.json` (`214` live multi-family probes across `qwen3-coder:30b`, `gpt-oss:20b`, and `gemma4:26b`, `SHA-384: a110e20ff24a36b6a46174928f66bf30...`)

## Summary Scorecard (`Pre-Registered Thresholds, Zero Post-Hoc Goalpost Changes`)

| Hypothesis | Target / Threshold | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **`H13.1`** | Match or beat solo `12B` (`>= 185/200`) on blind `26B` top-1 + `>= 45%` $\ell_2^2$ cut + `>= 96%` shortlist + `>= 0.9901` shadow AUROC | **`186 / 200` (`93.00%`)**, **`-53.92%` $\ell_2^2$ cut** (`Holm p = 0.00040`), **`96.5%` @ `1.150` size**, **`0.9917` AUROC** (`0.9653` clamp) | **`SUPPORTED`** |
| **`H13.2a`** | Within-family No-Trade safety gate on `26B`: `0` net degradation (`>= 121/130`) + keep `E4B` gains | **`121 / 130` (`93.08%`, `+0` net flips)** via `130/130 NO_TRADE` (eliminates `-2` `H12.2` loss); `E4B`: `83.85%` math / `82.31%` live | **`SUPPORTED`** |
| **`H13.2b`** | Live cross-family upward `26B` steering (`Qwen-Coder 30B` + `GPT-OSS 20B`): net gain `> 0` + two-sided `p < 0.05` | **`121 -> 125 / 130` (`93.08% -> 96.15%`, `+4` wins / `0` losses)** across `28/130` trades (`102/130` silent); Brier `-26.8%` (`p = 0.0794`, McNemar `p = 0.125`) | **`PARTIAL`** |
| **`H13.3`** | Dual-Pass + `EQ-15` + `CUSUM` router `p50 < 1.00 ms`, `WAL` cache `<= 0.75 ms`, `10/10` tamper rejection, `12/12` Zoe servers | **Router `p50 = 0.1265 ms`** (`0.0946 ms` live `:8770`), **WAL `p50 = 0.6683 ms`**, **`10/10` tamper rejected**, **`12/12` Zoe servers `READY`** | **`SUPPORTED`** |
| **`H13.4`** | Pass 3 multi-turn `CUSUM/Hawkes` snowball cut `>= 75%` + real 3-turn retention `>= 83.3%` | **`-83.3%` Granite, `-85.7%` Gemma, `-100.0%` Qwen** snowball cut; `87.5%-91.7%` real technical 3-turn accuracy | **`SUPPORTED`** |
| **`H13.5`** | Simultaneous 3-family stereo collision vs. solo `26B` self-check: higher Claim $F_1$, `<= 6.0%` surv. halluc., `Holm p < 0.05` | **Claim $F_1$: `0.6022 -> 0.8814` (`+27.9` pts)**, **`5.45%` surv. halluc.**, recall `44.4% -> 82.5%` (`McNemar 24:1`, **`Holm p = 7.75e-06`**) | **`SUPPORTED`** |
