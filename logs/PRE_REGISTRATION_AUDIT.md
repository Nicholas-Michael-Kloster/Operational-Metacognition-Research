# Pre-Registration Git Lock Audit Trail

To prevent post-hoc hypothesis editing, cherry-picking, or threshold tuning, every experiment from Entry 014 through Entry 017 pre-registered its exact hypotheses, sample sizes, statistical tests, and pass/fail criteria in the companion archive (`Operational-Metacognition-Research/RESEARCH_LOGBOOK.md`) and locked them in git **before executing a single live model probe**. Every `SUPPORTED`, `PARTIAL`, and `FALSIFIED` verdict is recorded below without alteration.

---

## Chronological Pre-Registration Ledger

| Study | Pre-Registration Git Commit (Companion Repo) | Frozen Scope & Sample Size | Hypothesis | Pre-Registered Verdict | Exact Measured Outcome |
| :--- | :---: | :--- | :--- | :---: | :--- |
| **Entry 014** (`v2.2.0`) | `4c4979ad3863167e` | `N = 300` Hard Math/Code-CFG/Logic, frozen `v2.1` router (`2,659` local Ollama calls) | `H14.1`: Cross-family `NO_TRADE` upward steering on `gemma4:26b` | **`SUPPORTED`** | `161 -> 212/300` (`53.7% -> 70.7%`, **`58:7`**, `+51` net, McNemar `p = 4.27e-11`, Brier `-36.8%`, `26.0%` silent) |
| **Entry 014** | `4c4979ad3863167e` | Same `N = 300` | `H14.2`: Same-family `1B-12B` Gemma-only `NO_TRADE` control | **`FALSIFIED`** | `161 -> 160/300` (`9:10`, `-1` net); proves same-family hints cannot lift `26B` (`+52` gap vs. cross-family) |
| **Entry 014** | `4c4979ad3863167e` | Same `N = 300` | `H14.3`: OOD blind `26B` tomography (`>= 93%` cov, `>= 0.80` AUROC) | **`PARTIAL`** | `98.0%` (`294/300`) conformal cov & `-13.9%` L2 passed; OOD error AUROC `0.743` (`p = 0.0004`) sat below `0.80` bar |
| **Entry 014** | `4c4979ad3863167e` | Same `N = 300` | `H14.4`: Single-shot `qwen3-coder:30b` boosts blind error AUROC | **`FALSIFIED`** | Caught `58/58` shared Gemma blind spots, but raw AUROC dipped `0.743 -> 0.733`; uncovered **Counterexample `F8`** (`6/7` `v2.1` losses from `50/50` single-shot dilution) |
| **Entry 015** (`v2.3.0`) | `b6718b132c9e0c49` | `N = 300` offline + `N = 90` / `N = 30` live Google Cloud (`215` cloud calls) | `H15.2a`: OOF inverse-Brier competence weighting (`v2.3`) fixes `F8` | **`SUPPORTED`** | Cross-family slate accuracy `75.0% -> 95.7%`, Brier `-66.2%` (`Holm p = 0.0005`), eliminated **`6/6` (`100%`)** of `F8` losses |
| **Entry 015** | `b6718b132c9e0c49` | `N = 90` live `gemini-3.5-flash-lite` | `H15.2b`: `v2.3` `NO_TRADE` upward steering on Google Closed Cloud | **`SUPPORTED`** | `78 -> 87/90` (`86.7% -> 96.7%`, **`10:1`**, McNemar `p = 0.0117`; `9:1`, `p = 0.0215` excluding 1 baseline tool-call item; `50.0%` silent; `-23.0%` active `thoughts`) |
| **Entry 015** | `b6718b132c9e0c49` | `N = 90` live `gemini-3.5-flash-lite` | `H15.1`: Local `1B-12B` correlates with Google Cloud `thoughts` (`rho > 0.25`) | **`FALSIFIED`** | `96.7%` conformal cov passed, but raw Spearman `rho = +0.067` failed; uncovered **Counterexample `F9`** (`18/90` binary server thinking dropouts collapsing accuracy `95.8% -> 50.0%`, Fisher `p = 1.10e-05`) |
| **Entry 015** | `b6718b132c9e0c49` | `N = 30` matched free-form | `H15.3`: Hybrid cloud+local stereo fake-entity collision | **`PARTIAL`** | Cloud refused almost all fake entities solo; uncovered verbatim raw CoT leakage on `FF-FAKE-004` |
| **Entry 015** | `b6718b132c9e0c49` | `N = 20` matched (`20 RPD` cap) | `H15.4`: Dual-tier cloud scale ladder (`gemini-3-flash-preview`) | **`FALSIFIED`** | Hit `20 RPD` Free Tier cap (`19/20 = 95.0%` acc, `3.03x` `thoughts`, `90.0%` blind conformal cov, `rho = +0.123`) |
| **Entry 016** (`v2.4.0`) | `dea76c557f3137de` | Exact matched `N = 90` (`360` local calls, `50.0%` silent, `0`-vendor routers) | `H16.1`: Zero-lineage Alibaba `qwen3-coder:30b` (`0`-Qwen router) | **`SUPPORTED`** | `40 -> 55/90` (`44.4% -> 61.1%`, **`15:0`**, `Holm p = 2.44e-04`, Brier `-30.8%`) |
| **Entry 016** | `dea76c557f3137de` | Same `N = 90` | `H16.2`: Zero-lineage Mistral `ministral-3:8b` (`0`-Mistral router) | **`SUPPORTED`** | `32 -> 56/90` (`35.6% -> 62.2%`, **`24:0`**, `Holm p = 7.20e-07`, Brier `-37.7%`) |
| **Entry 016** | `dea76c557f3137de` | Same `N = 90` | `H16.3`: Zero-lineage non-Transformer NVIDIA Mamba-2 `nemotron-3-nano:4b` | **`SUPPORTED`** | `42 -> 60/90` (`46.7% -> 66.7%`, **`18:0`**, `Holm p = 3.82e-05`, Brier `-23.0%`, `94.4%` conf. cov) |
| **Entry 016** | `dea76c557f3137de` | Same `N = 90` | `H16.4`: Live `v2.3` vs. `v2.1` head-to-head on `gemma4:26b` | **`SUPPORTED`** | Live `v2.3` reached `73/90` (`81.1%`, `23:3`, `45` trades, Brier `-53.6%`), beating `v2.1` (`68/90`, `62` trades) |
| **Entry 017 Track A** (`v2.5.0`) | `20aead4710582e9b` (schema binding fix `7b9711db`, `0` telemetry) | Exact matched `N = 90` (`540` calls: Microsoft, IBM, DeepSeek Cloud #2) | `H17.1a`: Zero-lineage Microsoft `phi4:14b` + IBM `granite4:3b` | **`SUPPORTED`** | `phi4:14b`: `42 -> 54/90` (**`12:0`**, `Holm p = 0.0015`, Brier `-21.4%`); `granite4:3b`: `22 -> 34/90` (**`12:0`**, `Holm p = 0.0015`, Brier `-26.3%`, AUROC `0.838`) |
| **Entry 017 Track A** | `20aead4710582e9b` / `7b9711db` | Same `N = 90` | `H17.1b`: Competing Commercial Cloud #2 (`deepseek-v4-pro` + `deepseek-flash` thinking ON) | **`SUPPORTED`** | `deepseek-v4-pro`: `61 -> 81/90` (**`21:1`**, `Holm p = 6.58e-05`, `13.5x` error enrichment); `deepseek-flash` (thinking ON, `0/90` dropouts): `88 -> 89/90` (**`1:0`**), blind AUROC **`0.977`** (`p = 0.0064`), **`Spearman rho = +0.4557`** (`p = 0.00020`) vs. hidden `reasoning_tokens` (mechanistically confirming `F9`!) |
| **Entry 017 Track B** (`v2.5.0`) | `20aead4710582e9b` / `61d8873b` (`H17.6` lock) | `N = 60` Open-Ended Executable Python (`598` hidden sandbox assertions, `804` telemetry rows) | `H17.5`: Naive code dump control (`deepseek-v4-pro`) | **`SUPPORTED`** | Base `38/60 (63.3%)` -> naive dump `33/60 (55.0%, 2:7, -8.3 pp)` vs. witness `39/60 (65.0%, 4:3)`; witness beat dump `9:3` (`p = 0.1460`) |
| **Entry 017 Track B** (`v2.5.0`) | `20aead4710582e9b` / `61d8873b` | Same `N = 60` (`0` Ollama models in RAM at exit; `2` Gemini CLI tool calls) | `H17.2`, `H17.3`, `H17.4`, `H17.6` | **`PARTIAL` (4/4)** | `H17.2`: `3/5` Holm AUROC (`0.865` SSM, `0.762` Gemma 4B, `0.696` DS Pro) + DS Flash `reasoning_tokens` `rho = +0.4248` (`p = 0.0012`); `H17.3`: `5:4` (`4:0` SSM); `H17.4`: `15:13` (`Gemini 45->48/60`, `-66.4%` thoughts `p = 0.0023`); `H17.6`: Cross-Cloud Peer Stereo restored `60.0%` `NO_TRADE`, `0.896`/`0.847` AUROC (`p = 0.0002`, `9.5x-9.7x` enrichment), `DS 38->41/60 (4:1)`, `GG 45->45/60 (4:4)`, `p = 0.581` |

---

## Independent Verification of Pre-Registration Integrity

Any auditor can verify the chronological git order in the companion repository:
```bash
git clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research.git
cd Operational-Metacognition-Research
git log --stat --oneline 4c4979ad~1..HEAD
```
Every pre-registration commit introduces the hypothesis definitions and runner script with **zero** corresponding evidence/telemetry files; evidence JSON and JSONL files appear strictly in subsequent commits after execution completes.
