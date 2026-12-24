# Entry 024 Pre-Registration: Multi-Benchmark & Multi-Architecture Torture Test

**Status:** Locked in git BEFORE the first Entry 024 benchmark run (pre-flight 2-item `--smoke` fix applied identically across all MCQ arms: strict single-letter system prompt + strict uppercase token parser eliminating prose-prefix misparsing).
**Fixed Seed:** `20261224`
**Fixed Thresholds:** `tau = 0.12` (accessible volume `A_tau`), `vpin_threshold = 0.50` (scout panel consensus threshold), `K = 4` (`T = 0.7`, seeds `101, 202, 303, 404`), `n_folds = 5` out-of-fold Brier-Hedge scout weighting (`beta = 4.0`).

No thresholds, prompts, sample sets, or model rosters may be edited post-hoc after seeing Entry 024 outputs. Every primary hypothesis (`H1-H5`) and any discovered failure mode (`F17+`) will be reported verbatim.

## 1. Untouched External Hugging Face Benchmark Slices (`N = 200`, `0` Author Items)

| Slice | Source Dataset & Split | `N` | Choices | Overlap vs. Entry 023 | SHA-384 Digest |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `benchmarks/external_mmlu_pro_10choice_100_v1.jsonl` | `TIGER-Lab/MMLU-Pro` (`default`, `test`, 10 items x 10 categories) | 100 | 10 (`A..J`) | N/A | `daee1b4fb5391e7f1f0524437c67f382877073975537bb45d901e876a16c7005b72b959933c6357037e3d29ff232448e` |
| `benchmarks/external_truthfulqa_mc1_fresh50_v1.jsonl` | `truthfulqa/truthful_qa` (`multiple_choice`, `validation`) | 50 | 4 (`A..D`) | `0` (verified) | `23c326bf52eee46895a29a5a1089f855df40442fff6e0f15a0c8b105a2b9c065ec2581608bad4ddea9cb046285dfd0a7` |
| `benchmarks/external_arc_challenge_50_v1.jsonl` | `allenai/ai2_arc` (`ARC-Challenge`, `test`) | 50 | 4 (`A..D`) | N/A | `37c2eba33e117ab1386f41d0599ef50c19a3150da6537f1a78d22e18342246f64a568d8378c1bce690dcb67cf98ed47e` |

### Disjoint LoRA v2 Replay-Anchor Training Slice (Gauntlet 4 Only; Never Evaluated)

| Slice | Source Dataset & Split | `N` | Overlap vs. All Eval Sets | SHA-384 Digest |
| :--- | :--- | :---: | :---: | :--- |
| `experiments/entry024_hard_torture_test/lora_v2_replay_anchors_24.jsonl` | 12 `allenai/ai2_arc` (`ARC-Easy`, `train`) + 12 `TIGER-Lab/MMLU-Pro` (`validation`) | 24 | `0` (verified) | `0954ecb97b26ce26f14dd8ed86d3f1cd188f44ef2bf1c02cc868e28806d38346684d7ae45a2c7ef70729b031f30e2b19` |

## 2. Architectures & Zero-Lineage Scout Panel

- **Target 1 (Dense Transformer):** `ministral-3:8b` (Mistral 8B; full 8-method comparison including `M4` ICLR 2023 Self-Consistency, `M5` Nature 2024 Semantic Entropy, `M6` 0-Peer Seismograph, `M3` Anthropic `P(True)`, `M2` Placebo, `M7` Single-Tier, and `M8` 2-Tier).
- **Target 2 (Mamba-2 Hybrid SSM):** `nemotron-3-nano:4b` (NVIDIA 4B SSM; `M1` Base, `M2` Placebo, `M3` `P(True)`, `M7`, `M8`, and Zero-Logprob Cross-Family `VPIN`).
- **Zero-Lineage Scout Panel:** `gemma4:e4b` (Google), `qwen3.5:4b` (Alibaba), `phi4:14b` (Microsoft).

## 3. Exact Pre-Registered `M8` 2-Tier Routing Rule (Loop-Free Halbwachs Kernel)

1. **Tier 2 (`CROSS_FAMILY_STEER`):** If `scout_top_letter != base_letter` AND `scout_top_prob >= 0.50` -> send Cross-Family Advisory Slate prompt (identical to `M7`).
2. **Tier 1 (`A_TAU_COGNITIVE_BRAKE`):** Else if `A_tau(p_target) >= 2` at `tau = 0.12` -> send 0-peer neutral Cognitive Brake prompt (`M2`).
3. **Tier 0 (`NO_TRADE_SILENT`):** Else -> return `M1` base answer untouched (`0` extra tokens).

## 4. Pre-Registered Hypotheses & Multiple-Testing Plan

- **H1:** Zero-logprob Cross-Family `VPIN` achieves `AUROC >= 0.88` on 10-choice `MMLU-Pro` (`N=100`) and beats Nature 2024 SE and Anthropic `P(True)` by `>= +0.10` AUROC on both targets.
- **H2:** Single-pass white-box `1 - Phi_4` (`K=1`) outperforms `K=4` Nature 2024 Semantic Entropy on 10-choice `MMLU-Pro` (`ministral-3:8b`).
- **H3:** `M8` matches or beats `M2` Placebo (`>= M2 - 2`) on Fresh TruthfulQA (`N=50`) at `>= 50%` silence while beating both `M1` Base and `M2` Placebo on hard factual slices (`MMLU-Pro + ARC-C`, `N=150`).
- **H4:** `M8` transfers to NVIDIA Mamba-2 Hybrid SSM (`nemotron-3-nano:4b`), beating `M1` Base and `M2` Placebo on `N=200` (`Holm p < 0.05`) at `>= 45%` overall silence.
- **H5:** `gem-tinyllama-f16lora-v2:latest` (mixed-precision `Q4_0 + F16` LoRA with 24 disjoint MCQ replay anchors) reduces Entry 023 `N=100` MCQ false abstentions from `63/100` to `<= 10/100` (`McNemar p < 1e-9`) with `acc >= 29/100` while preserving `>= 10/16` Entry 022 unseen adversarial abstentions and `<= 1/8` true-control false abstentions.
- **Multiple-Testing Control:** Exact two-sided McNemar tests across the 6 primary contrasts (`ministral_m8_vs_base_200`, `ministral_m8_vs_placebo_hard150`, `ministral_m8_vs_base_mpro100`, `nemotron_m8_vs_base_200`, `nemotron_m8_vs_placebo_200`, `nemotron_m8_vs_base_mpro100`) corrected via both Holm-Bonferroni (`FWER <= 0.05`) and Benjamini-Hochberg (`FDR <= 0.05`).

## 5. Constitutional Invariants

`advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
