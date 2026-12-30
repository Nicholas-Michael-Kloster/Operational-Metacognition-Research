# Entry 040 Pre-Registration: Curing the Mid-Integer Guillotine (F42b) & Lexical-Prose Hijacking (F42d) via Lexeme-Complete, Clause-Gated Chimera Splicing

- **Entry:** `040`
- **Contract:** `omr-entry040-lexeme-complete-chimera/v1.0`
- **Frozen Seed:** `SEED = 20261240`
- **Frozen Benchmark:**
  - Path: `benchmarks/external_gsm8k_50_v1.jsonl` (`N = 50` `openai/gsm8k` `main/test`, `SHA-384: cba4db0420c689ebf00363a221bce3e1d47d4bdb27ffb77f7a247cae5c76f00f427647780a68501eeb6733ceb151c225`)
  - Track A (`N = 50`): Paired item-for-item against Entry 039 sealed baselines (`evidence/entry039_chimera_splicing_telemetry_v1.jsonl`: `Standalone SSM 38/50`, `Standalone Dense 48/50`, `Entry 039 Naive k=3 Active 34/50`).
  - Track B (`N = 25`, `GSM8K-001..025`): Zero-retuning cross-vendor SSM architecture transfer onto an unseen Hybrid Mamba-2 SSM (`nemotron-3-nano:4b`).
- **Frozen Model Roster (Zero Shared Weights, Heterogeneous Tokenizers):**
  - **Track A Host SSM:** `hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M` (`3.2B`, IBM `granitehybrid`, `sha256:4e6c07878cefa3c160786358d268924343244422a4a31641a2ca871612f04609`)
  - **Track B Host SSM (Unseen Species):** `nemotron-3-nano:4b` (`4B`, NVIDIA `nemotron_h` Hybrid Mamba-2 SSM, `sha256:d94b6dfae26d340fd16599d8cd5301945bb42b6bd7a7c70f2078559562f60cbe`)
  - **Donor Dense Transformer:** `ministral-3:8b` (`8.9B`, Mistral-3 Tekken BPE, `sha256:1922accd5827ebe6829e536369195db25eaf664528dc66206d646ea3bb386b71`)
- **Frozen SymPy Proof Packet (`Theorems 80-82`, `0` residual, `82` cumulative OMR proofs):**
  - Script: `proofs/verify_entry040_lexeme_complete_chimera_v1.py`
  - Receipt: `evidence/entry040_lexeme_complete_chimera_proofs_v1.json`
  - `proofs_sha384`: `9b3daffd04e75777a17a082b3288e355aaee6e23548537a26921ab44aa2ed00a40de9c25a0ca84760e25c0c5647ccd58`
- **Privacy & Hygiene Lock:** Zero private user-home or external-mount paths in sealed artifacts; zero `U+2014` em dashes; exact constitutional invariants (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`, `external_actions=0`).

---

## Pre-Registered Experimental Arms (`175` Live Multi-Sentence Trajectories)

All arms share the exact 1-shot arithmetic prompt, `raw = True`, `temperature = 0.0`, `top_logprobs = 16`, `max_tokens = 220`, and deterministic `Decimal` numeric parser from Entry 039.

### Track A: IBM Granite-4.0-H-Micro SSM <-> Ministral-3 8B (`N = 50` GSM8K)
1. **`A1_lexeme_complete_k3_8` (1-Factor Causal Ablation of `F42b`):**
   - Exact Entry 039 gate (`A_0.12 >= 2 and Phi_4 <= 0.62`, `B_max = 4`, `cooldown = 12`, `min_prefix = 2`), adding ONLY:
     - Clean entry boundary guard (`prefix[-1] in " \t\n(=+-*/:,.$"`), and
     - Lexeme-complete donor exit extension (`k_min = 3`, stream up to `k_max = 8` until `is_lexeme_complete_exit(donor_text)`: trailing char in `" \t\n,;:!?)]}"`, or non-numeric sentence period, or completed `#### <num>\n`).
2. **`A2_clause_complete_calc_v2` (Combined `F42b` + `F42d` Cure + Theorem 82 Amortization):**
   - Clean entry boundary guard + Calculation/Clause Pivot Gate (`A_0.12 >= 2 and Phi_4 <= 0.70`, `B_max = 2`, `cooldown = 14`, `min_prefix = 2`) firing strictly when EITHER top-1/top-2 contains a digit or math operator (`[0-9+\-*/=%$]`) OR the prefix just closed a clause/equation boundary (`"."`, `"\n"`, `"="`, `":"`).
   - Clause-complete donor horizon (`k_min = 4`, stream up to `k_max = 18` until sentence/clause termination `". "` / `".\n"` / `"\n"` / non-numeric `"."` / `#### <num>\n`, falling back to `is_lexeme_complete_exit` from token `14` onward so numbers are never sliced mid-digit).

### Track B: Unseen NVIDIA Nemotron-3-Nano 4B Mamba-2 SSM <-> Ministral-3 8B (`N = 25` GSM8K `001..025`)
3. **`B0_nemotron_standalone_ssm`:** Solo `nemotron-3-nano:4b` baseline.
4. **`B1_nemotron_naive_k3`:** Exact Entry 039 fixed `k = 3` protocol (testing cross-SSM replication of `F42b` Split-Brain shock and guillotine breakages).
5. **`B2_nemotron_clause_complete_v2`:** Zero-retuning transfer of `A2_clause_complete_calc_v2` to `nemotron-3-nano:4b`.

---

## Pre-Registered Falsifiable Hypotheses (`H40.1`-`H40.4`)

1. **`H40.1` (Theorem 80 - `F42b` Guillotine Elimination & Shock Collapse on Track A):**
   - `A1_lexeme_complete_k3_8` cuts trailing-digit exit guillotines by `>= 90%` vs Entry 039 Active, reduces post-splice re-entry shock `Delta Phi_4` and `Delta H` significantly vs Entry 039 Active (two-sample permutation `p < 0.01`), and cuts collateral breakages on SSM-solved items (`< 5` vs Entry 039's `5`).
2. **`H40.2` (Theorem 81 - Combined `F42b + F42d` Cure Accuracy Lift on Track A):**
   - `A2_clause_complete_calc_v2` achieves strictly higher GSM8K accuracy than BOTH Entry 039 Naive `k = 3` (`34/50 = 68.0%`) AND `Standalone SSM` (`38/50 = 76.0%`), reporting exact two-sided McNemar `p`, Holm-Bonferroni `p_holm`, and BCa 95% CIs honestly (falsified if `Acc(A2) <= 38/50`).
3. **`H40.3` (Theorem 82 - Clause-Complete Sync Amortization & Wall-Clock Speedup):**
   - `A2_clause_complete_calc_v2` maintains real wall-clock speedup over `Standalone Dense` (`kappa_wall < 1.0`, `mean_wall_s < 17.65s`) while lowering synchronization overhead per donor token relative to Entry 039's `k = 3`.
4. **`H40.4` (Zero-Retuning Cross-SSM Transfer on NVIDIA `nemotron-3-nano:4b`, `N = 25`):**
   - `B1_nemotron_naive_k3` replicates statistically significant Split-Brain shock (`Delta Phi_4 > 0`, permutation `p < 0.01`) on a second SSM species, and zero-retuning `B2_nemotron_clause_complete_v2` reduces re-entry shock and outperforms `B1_nemotron_naive_k3` on accuracy and/or collateral breakages.

---

## Pre-Declared Counterexample Slots (`F43a`-`F43c`)

- **`F43a` (Clean-Seam Plan-Switch Divergence):** Any remaining collateral breakage on an SSM-solved item where a lexeme-complete Dense clause switches algebraic strategy and still derails SSM continuation.
- **`F43b` (Overconfident Host Error Gate Miss):** SSM mistakes where the host commits to a wrong equation with sharp `Phi_4 > 0.70`, never tripping the single-model uncertainty gate (analogous to `F40a` abrupt sharpness blindness).
- **`F43c` (Clause-Horizon Latency Drift):** Items where extended clause spans (`k_max = 18`) push real wall-clock latency near or above Standalone Dense.
