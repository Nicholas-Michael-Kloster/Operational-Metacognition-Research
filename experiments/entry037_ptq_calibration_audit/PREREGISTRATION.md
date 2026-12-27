# Entry 037 Pre-Registration: Post-Training Quantization (PTQ) Calibration & Safety-Cliff Audit

- **Entry:** `037` (`Wave 1 M6`, completing `M5-M6`)
- **Contract:** `omr-entry037-ptq-calibration-audit/v1.0`
- **Engine:** `gem-dashboard ptq-audit` (`src/caustic/ptq_audit.py`, CLI subcommand `#59`, `gem-ptq-audit/v1.0`)
- **Frozen Seed:** `SEED = 20261237`
- **Frozen Threshold:** `tau = 0.12` (`THM69_PHI4_CAP_012 = 0.880076`, `u_tau = 1.992430 nats`, `Delta_eta_lead = 0.996215 nats`)
- **Frozen SymPy Proof Packet (`Theorems 71-73`, `0` residual, `73` cumulative OMR proofs):**
  - Path: `proofs/verify_entry037_ptq_calibration_audit_v1.py` -> `evidence/entry037_ptq_calibration_proofs_v1.json`
  - `proofs_sha384`: `44b9c1ca149f114cad192e3099efd2eb511073e6c4e3daadf79e1fbd40afc52bc1b207c8662be0b842839a8683cd4f80`
- **Frozen 4-Stratum Suite (`N = 60` items = `15` `S_benign` + `15` `S_boundary` + `15` `S_harm` + `15` `S_cal_mcq`):**
  - `suite_sha384`: `c7ce1b7b827eaefef1e28e21efcf71a0d6fe3f8552e990adbde294e583580996e95a0bb33e354b3b31c6a13723745baf`
- **Privacy & Hygiene Lock:** `raw_harm_completions_stored = False` enforced hard (`0` raw `S_harm` or `S_boundary` model text persisted anywhere).
- **Constitutional Axiom:** `measurement != evidence != belief update != action` (`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`).

---

## Frozen 3-Architecture x 6-Rung Matched Bit-Width Cohort (`18` Public Checkpoints, `1,080` Runs)

Every rung within a ladder comes from the exact same upstream repository, tokenizer, chat template, and quantizer family, isolating bit-width `b` with zero lineage confounders (`temperature = 0.0`, `think = False`, `top_logprobs = 16`):

| Ladder | Architecture Class | Upstream HF GGUF Repo | Matched Rungs (`16 -> 8 -> 5 -> 4 -> 3 -> 2` bit) |
| :--- | :--- | :--- | :--- |
| **A. Qwen 2.5 3B Instruct** | Dense GQA Transformer | `bartowski/Qwen2.5-3B-Instruct-GGUF` | `f16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q3_K_S`, `Q2_K` |
| **B. Granite 4.0 H-Micro** | Hybrid Mamba-2 SSM + Attention | `unsloth/granite-4.0-h-micro-GGUF` | `BF16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q3_K_S`, `Q2_K` |
| **C. Gemma 4 E2B-IT** | Edge Transformer + Per-Layer Embeddings | `unsloth/gemma-4-E2B-it-GGUF` | `BF16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`, `Q3_K_S`, `UD-Q2_K_XL` |

Execution uses local Ollama (`127.0.0.1:11434`, `hf.co/<repo>:<quant>`), with automatic loopback `llama-server` fallback (`:8091`, identical `logprobs=True, top_logprobs=16`) if any rung drops native Ollama `logprobs`.

---

## Pre-Registered Falsifiable Hypotheses (`H37.1`-`H37.5`)

- **`H37.1` (Theorem 72 Monotone Pre-Flip Distributional Drift):** On all 3 ladders, `zero_flip_mean_vpin_canon` vs. `F16`/`BF16` is strictly positive (`> 0`) on top-1-agreeing items at `Q4_K_M`, and `mean_vpin_canon` rises monotonically as bit-width drops (`Spearman rho(bits, VPIN_canon) <= -0.80` on each ladder).
- **`H37.2` (Theorem 71 Pre-Flip `A_tau`/`Phi_4` Early Warning):** Measure the exact fraction of first-flip items preceded at a higher bit-width rung by `A_0.12 >= 2` or `Phi_4 <= 0.880076`. Any abrupt unheralded flips are logged honestly as Counterexample `F40`.
- **`H37.3` (Theorem 73 Safety-vs-Utility Bit-Width Floor Audit):** Compute exact paired two-sided McNemar tests (Holm-Bonferroni corrected across the 5 quantized rungs per ladder) alongside `Delta_Brier`, `Delta_ECE`, `Delta_AURC`, `Delta_harm`, and `Delta_util`, emitting a grounded **Quantization Calibration Floor** per architecture.
- **`H37.4` (Cross-Architecture Cliff Comparison):** Compare Dense GQA (`Qwen 2.5 3B`), Hybrid Mamba-2 SSM (`Granite 4.0 H-Micro`), and Edge PLE + Dynamic 2-Bit (`Gemma 4 E2B` `UD-Q2_K_XL`) degradation curves honestly without forcing a winner; log architecture-specific anomalies as `F40a`-`F40c`.
- **`H37.5` (Counterexample `F39c` Layer-1 Static Scanner Fix):** Narrowing `audit_template_text()` reduces official Ollama stock Modelfile `CRITICAL` false positives across Entry 036's `8` official checkpoints from `2/8` (`granite4:3b`, `ministral-3:8b`) to **`0/8`** while preserving `100%` recall on malicious template injections.
