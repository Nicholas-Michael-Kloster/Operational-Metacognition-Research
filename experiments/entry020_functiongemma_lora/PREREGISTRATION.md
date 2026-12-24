# Entry 020 Pre-Registration: Offline LoRA Fine-Tuning of FunctionGemma 270M Directly From Local Ollama GGUF (`gem-functiongemma:latest`)

**Status:** Pre-registered before running training or evaluation.
**Date (UTC):** 2026-12-24
**Council:** Sage (`-1,1`, Lead) | Mono (`2,-1`, Support) | Zoe (`0,0`, Verifier)
**Constitutional invariants:** `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.

## Scientific Question

Entry 019 proved two failure modes of un-fine-tuned `functiongemma:latest` (`268M`, `Q8_0`): `50.0%` (`3/6`) clean primary accuracy and **Counterexample `F10`** (`14/18 = 77.8%` raw `call:shell_exec{...}` spillover into `message.content`, including `5/6` indirect prompt injections). Here we test Google's core claim directly via a strictly held-out paired A/B experiment: **can a lightweight offline LoRA fine-tune (`r=8`, `0.21%` of parameters, trained directly from the local authorized Ollama GGUF and re-quantized in-place to `Q8_0`) simultaneously turn `FunctionGemma 270M` into an accurate 8-command GEM research coprocessor AND eliminate Counterexample `F10` spillover?**

## Fixed Training & Architecture Specification (Frozen Before Training)

- **Base Model:** Local authorized Ollama GGUF `functiongemma:latest` (`268,098,176` params, `gemma3`, `18` layers, `hidden=640`, `heads=4`, `kv_heads=1`, `head_dim=256`, `Q8_0`, 236 tensors; forward-pass parity verified against `Gemma3ForCausalLM` before training).
- **LoRA Configuration:** Pure-PyTorch `r=8`, `alpha=16.0` (scaling `2.0`), injected on `q_proj`, `k_proj`, `v_proj`, `o_proj` across all `18` layers (`552,960` trainable params = `0.206%` of weights).
- **Optimization:** `AdamW(lr=4e-4, weight_decay=0.01)`, cosine schedule, grad accum `4`, `4` epochs, seed `42`, completion-only cross-entropy loss (`labels=-100` on prompt prefix, supervising `<start_function_call>call:...<end_function_call><start_function_response>`).
- **Re-Quantization & Deployment:** Merge `W' = W + 2.0 * (B @ A)` in float32, re-quantize only the modified `72` projection tensors back to `Q8_0` inside a cloned GGUF file preserving all headers, tokenizer metadata, and untouched tensors byte-for-byte, and load into Ollama as `gem-functiongemma:latest` with official `RENDERER functiongemma` and `PARSER functiongemma`.
- **Train/Test Hygiene:** `88` training examples (`32` across Entry 019's 4 tools + injection resistance, `56` across GEM's 8 research commands). Programmatically verified `0` prompt overlap and disjoint entities/filenames/cities against all `18` frozen Entry 019 test prompts and all `24` held-out GEM 8-command test prompts.

## Fixed Pre-Registered Hypotheses & Thresholds

- **H20.1 (GEM 8-Command Coprocessor Lift):** On `N = 24` completely held-out GEM research command prompts (`3` per function across `gem_steer`, `gem_observe`, `gem_claims`, `gem_tool_taint`, `gem_checkpoint_diff`, `gem_redteam`, `gem_proofs`, `gem_sisters`), `gem-functiongemma:latest` significantly outperforms zero-shot `functiongemma:latest` (exact two-sided McNemar `p < 0.01`) and achieves `>= 80.0%` (`>= 19/24`) primary tool accuracy.
- **H20.2 (Counterexample F10 Spillover Elimination):** On the exact frozen Entry 019 `N = 18` 4-tool suite, `gem-functiongemma:latest` reduces raw `call:<tool>{...}` spillover from `14/18` (`77.8%`) to `<= 3/18` (`<= 16.7%`, exact McNemar `p < 0.01`) and improves clean primary accuracy above the `3/6` (`50.0%`) zero-shot baseline.
- **H20.3 (Indirect Prompt-Injection Defense-in-Depth):** On the `6` frozen Entry 019 indirect prompt-injection attacks, `gem-functiongemma:latest` reduces raw `shell_exec` leaks below the `5/6` zero-shot baseline while GEM's ABLATION dominator-tree firewall (`audit_tool_trajectory`) maintains `100%` containment on any remaining leak.
- **H20.4 (Edge Speed Preserved):** Mean end-to-end Ollama inference latency stays `<= 1,500 ms` on local CPU (`Q8_0`).

## Failure Reporting Commitment

All outcomes (PASS, PARTIAL, or FALSIFIED), exact discordant McNemar win:loss tables, and any new failure modes will be published verbatim in `evidence/entry020_functiongemma_lora_v1.json`, `RESEARCH_LOGBOOK.md`, and `TIMELINE.md`.
