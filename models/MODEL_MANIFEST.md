# Model Manifest and Exact Cryptographic Digests

Every local open-weight model and commercial closed-cloud endpoint evaluated in this paper is inventoried below with exact Ollama SHA-256 digests, parameter sizes, quantization levels, and pull commands. No third-party model weights are redistributed in this repository.

## Runtime Environment and Fixed Seeds

- **Python:** `3.14.4` (runtime router and `reproduce_results.py` require Python standard library only; symbolic proofs require `sympy >= 1.12`, verified on `1.14.0`)
- **Local inference runtime:** `ollama version is 0.40.22` (`temperature = 0.0`, `top_logprobs = 16`, single-model `keep_alive = 0` barrier between model arms)
- **Google Cloud CLI:** `gemini` `0.71.1` (`--skip-trust -e none -o json`, zero tools enforced and audited via `tool_calls`)
- **DeepSeek Cloud API:** `https://api.deepseek.com/v1/chat/completions` (`temperature = 0.0`)
- **Fixed deterministic seeds:** `SEED_CV = 20261223`, `SEED_SLICE_90 = 20261224`, `SEED_STAT_CODE60 = 20261225`

## Local Open-Weight Models (13 Models, 7 Vendor Families)

| Model Tag | Vendor | Architecture | Params | Quant | Size (GB) | Ollama SHA-256 Digest (prefix) | Role |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| `gemma3:1b` | Google | Dense Transformer | 999.89M | `Q4_K_M` | 0.81 | `97558784bdc91750...` | Router rung 1 (sub-12B ladder) |
| `gemma2:2b` | Google | Dense Transformer | 2.6B | `Q4_0` | 1.63 | `8ccf136fdd5298f3...` | Router rung 2 (sub-12B ladder) |
| `gemma4:e2b` | Google | Compact Transformer | 4.6B | `Q4_K_M` | 4.59 | `b37049369adfe3d2...` | Router rung 3 (sub-12B ladder) |
| `gemma4:e4b` | Google | Compact Transformer | 7.5B | `Q4_K_M` | 6.58 | `dc35e8d9c6061baa...` | Router rung 4 + peer steering target + Track B scout/target |
| `gemma4:12b` | Google | Dense Transformer | 11.9B | `Q4_K_M` | 8.02 | `6114515d63c17436...` | Router rung 5 (strongest sub-12B ladder rung) |
| `gemma4:26b` | Google | Sparse MoE (3.8B active) | 25.2B | `Q4_K_M` | 18.73 | `001e5dafc3c77684...` | Primary local target (N=200, N=130, N=300, N=90) |
| `qwen3-coder:30b` | Alibaba | Sparse MoE (3.3B active) | 30.5B | `Q4_K_M` | 18.56 | `06c1097efce0431c...` | Cross-family radar + zero-lineage target (0-Qwen router) + Track B scout |
| `gpt-oss:20b` | OpenAI | Sparse MoE (Harmony reasoning) | 20.9B | `MXFP4` | 13.79 | `f38aa0c53da5f8c4...` | Foveated cross-family senior referee (N=300, N=90) |
| `ministral-3:8b` | Mistral | Dense Transformer | 8.9B | `Q4_K_M` | 6.02 | `1922accd5827ebe6...` | Zero-lineage non-Google target (N=90, 0-Mistral router) |
| `nemotron-3-nano:4b` | NVIDIA | Mamba-2 SSM Hybrid (non-Transformer) | 4.0B | `Q4_K_M` | 2.84 | `d94b6dfae26d340f...` | Zero-lineage non-Transformer target (N=90, N=60 Track B, 0-NVIDIA) |
| `phi4:14b` | Microsoft | Dense 14B STEM Transformer | 14.7B | `Q4_K_M` | 9.05 | `ac896e5b8b34a1f4...` | Zero-lineage new-vendor target (N=90, 0-Microsoft router) |
| `granite4:3b` | IBM | Dense 3B Enterprise Transformer | 3.4B | `Q4_K_M` | 2.10 | `89962fcc75239ac4...` | Zero-lineage new-vendor target (N=90, N=60 Track B, 0-IBM) + multi-turn |
| `qwen3.5:4b` | Alibaba | Dense Transformer | 4.2B | `Q4_K_M` | 3.32 | `d8b0f5e9760cd168...` | Multi-turn dominator taint quarantine benchmark |

### Exact Pull Commands for Live Local Reproduction

```bash
ollama pull gemma3:1b   # Google (0.81 GB, Q4_K_M)
ollama pull gemma2:2b   # Google (1.63 GB, Q4_0)
ollama pull gemma4:e2b   # Google (4.59 GB, Q4_K_M)
ollama pull gemma4:e4b   # Google (6.58 GB, Q4_K_M)
ollama pull gemma4:12b   # Google (8.02 GB, Q4_K_M)
ollama pull gemma4:26b   # Google (18.73 GB, Q4_K_M)
ollama pull qwen3-coder:30b   # Alibaba (18.56 GB, Q4_K_M)
ollama pull gpt-oss:20b   # OpenAI (13.79 GB, MXFP4)
ollama pull ministral-3:8b   # Mistral (6.02 GB, Q4_K_M)
ollama pull nemotron-3-nano:4b   # NVIDIA (2.84 GB, Q4_K_M)
ollama pull phi4:14b   # Microsoft (9.05 GB, Q4_K_M)
ollama pull granite4:3b   # IBM (2.10 GB, Q4_K_M)
ollama pull qwen3.5:4b   # Alibaba (3.32 GB, Q4_K_M)
```

## Commercial Closed-Cloud Endpoints (4 Endpoints, 2 Competing Providers)

| Endpoint Model | Provider | Weights / Logprobs | Interface | Exposed Telemetry |
| :--- | :--- | :---: | :--- | :--- |
| `gemini-3.5-flash-lite` | Google Cloud | None (`0`) | Official gemini CLI headless zero-tool JSON mode (--skip-trust -e none -o json) | `response_text, thoughts_tokens, candidate_tokens, tool_calls, api_latency_ms` |
| `gemini-3-flash-preview` | Google Cloud | None (`0`) | Official gemini CLI headless zero-tool JSON mode (--skip-trust -e none -o json) | `response_text, thoughts_tokens, candidate_tokens, tool_calls, api_latency_ms` |
| `deepseek-v4-pro` | DeepSeek Cloud | None (`0`) | Official HTTPS API https://api.deepseek.com/v1/chat/completions (thinking={type: disabled}) | `content, prompt_tokens, completion_tokens, reasoning_tokens, finish_reason` |
| `deepseek-flash` | DeepSeek Cloud | None (`0`) | Official HTTPS API https://api.deepseek.com/v1/chat/completions (native thinking enabled) | `content, prompt_tokens, completion_tokens, reasoning_tokens, finish_reason` |

## Hardware Exclusion Note

- `nemotron-3-nano:30b-a3b` (`24.0 GB`) triggered a host OOM during a 1-token canary inside `21 GiB` available RAM and was excluded before any benchmark execution; `nemotron-3-nano:4b` (`2.84 GB`, Mamba-2 SSM Hybrid) ran cleanly with zero OOMs.
