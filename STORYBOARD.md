# The Storyboard Walkthrough: How We Built and Tested a Zero-Logprob LLM Firewall

Want to watch the whole investigation unfold like a visual board game instead of wading through 20 pages of LaTeX? Follow the 9 stops below from start to finish. Every stop shows the exact problem we hit, the visual animation or live terminal recording of what happened, the failures we refused to hide, and the exact raw data file you can inspect to verify it yourself.

- **Chronological timeline:** [`TIMELINE.md`](./TIMELINE.md)
- **Raw session record:** [`media/captures/README.md`](./media/captures/README.md) (50 screenshots, 7 screencasts)
- **Formal research paper:** [`paper/paper.pdf`](./paper/paper.pdf) ([LaTeX source](./paper/paper.tex) | [18-proof `SymPy` verifier](./paper/verify_proof_packet.py))
- **60-second offline verification & AI-agent playbook:** [`REPRODUCE.md`](./REPRODUCE.md)
- **Raw data & model SHA-256 digests:** [`DATA_DICTIONARY.md`](./DATA_DICTIONARY.md) | [`models/MODEL_MANIFEST.md`](./models/MODEL_MANIFEST.md)

---

## The Trail Map

```text
  ==============================================================================
                       CONFORMAL LLM ROUTING: THE 9-STOP TRAIL
  ==============================================================================

  [START] THE BLACK-BOX WALL (Closed APIs hide token probabilities & weights)
     |
     v
  (STOP 1) SUPERLEVEL MEADOW     -> Slice away 250k-token tail dust with A_tau(p)
     |                              [Animated Math GIFs]
     v
  (STOP 2) THE 99% X-RAY BRIDGE  -> Tiny 1B-12B local models read hidden 26B
     |                              (0.9917 AUROC, beats solo 12B at 186/200)
     v
  (STOP 3) DISTRACTION SWAMP!    -> TRAP: Naive helper hints pull 26B BACKWARD
     |                              (93.1% -> 91.5%, -2 right answers lost!)
     v
  (STOP 4) THE NO-TRADE GATE     -> Silence shaky votes to 0%; stay quiet on
     |                              settled prompts (4 wins, 0 losses!)
     v
  (STOP 5) WORKING-MEMORY CLIFF  -> Hard N=300 drops 26B to 53.7%; cross-family
     |                              steering lifts it to 70.7% (58:7, p=4.27e-11)
     v                              [Live Scrolling Terminal GIF]
  (STOP 6) F8 DILUTION CAVERN    -> PLOT TWIST: 6/7 losses came from 50/50
     |                              pooling! Inverse-Brier fixes 6/6 (v2.3)
     v
  (STOP 7) BINARY-RE FORTRESS    -> Static program-analysis graphs + 3-family
     |                              stereo vision (0.602 -> 0.881 F1, -100% snowballs)
     v
  (STOP 8) THE HIDDEN F9 SWITCH  -> Google Cloud skipped thinking on 18/90 items!
     |                              Our blind gate caught 11/12 & steered 10:1
     v
  (STOP 9) SEVEN-VENDOR TOUR     -> 81 rescues : 0 losses across 5 local vendors
     |                              + DeepSeek Cloud 21:1 & rho=+0.456 on thinking!
     v
  [FINISH] RUN `python3 reproduce_results.py` -> Independently verify all 9 stops
           directly from raw JSONL logs in 60 seconds (zero API keys, zero GPU).
  ==============================================================================
```

---

## Stop 1: Superlevel Meadow (Why Shannon Entropy Breaks on Modern LLMs)

**The problem:** Modern LLMs have vocabularies of `150,000-256,000` tokens. Standard Shannon entropy sums `-p log p` over every tiny `0.0001%` tail token, so a confident `65%` answer surrounded by `250,000` bits of subword dust looks artificially "uncertain."

**The move:** Replace the smooth Shannon tail with a strict superlevel-set count **Accessible Volume** `A_tau(p) = |{x : p(x) > tau}|` (how many options clear a fixed plausibility bar `tau = 0.12`). Tail dust below `tau` contributes exact zero.

![Animated filtration sweep showing Accessible Volume A_tau(p) separating decisive winners, structured branching, and diffuse collapse](./media/threshold_filtration_animation.gif)

![Animated comparison showing Accessible Volume staying flat at 1 across 250k-token vocabularies while Shannon entropy explodes](./media/layer_cake_vs_shannon_pole.gif)

- **Math proof:** `math/EQUATIONS_AND_THEOREMS.md` | `proofs/verify_*.py` (`13` `SymPy` proof suites, `49` zero-residual theorems).

---

## Stop 2: The 99% X-Ray Bridge (Reading a Hidden 26B Model From Outside)

[Watch full screencast (MP4)](./media/captures/screencasts/vid01_2026-12-22_15-32.mp4)

**The problem:** Closed commercial APIs lock away token log-probabilities (`logprobs`). Can cheap, free local models (`1B, 2B, E2B, E4B, 12B`) act like an external X-ray on a larger hidden target (`26B`) without seeing a single internal number from it?

**The first snag:** When we pooled `1B-12B` naively, four shaky smaller siblings shared the same pretraining blind spots and outvoted `12B` on two close calls (`183/200` vs. solo `12B`'s `185/200`).

**The fix (Pass 1 Upstream Bandpass Slating):** Treat the small models themselves like ranked candidates inside a box-constrained Capped-Tsallis projection (`BandpassSlate`). When only `12B` is sharp, noisy small-model votes drop to **exact `0%` weight**.

```text
  WITHOUT BANDPASS SLATING (Within-Family Dilution)
  1B(shaky) + 2B(shaky) + E2B(shaky) + E4B(shaky)  ---> outvote 12B ---> 183/200 (LOSES to 12B)

  WITH PASS-1 BANDPASS SLATING (Exact 0% Muting + Scale Extrapolation)
  1B(0%) + 2B(0%) + E2B(0%) + E4B(0%) + 12B(100%)  ---> clean signal -> 186/200 (BEATS solo 12B!)
                                                        L2 simplex error cut -53.9%
                                                        Hidden 26B error AUROC = 0.9917 (99.2%)
                                                        Hidden guardrail clamp AUROC = 0.9653 (0% FP)
```

![Fig. 3: Blind gemma4:26b choice-set tomography across solo rungs and Pass 1 bandpass routing](./media/fig3_upstream_bandpass_routing.png)

- **Verify raw data:** `evidence/entry013_bandpass_market_constellation_v1.json`.

---

## Stop 3 & Stop 4: Escaping Distraction Swamp via the `NO_TRADE` Gate

[Watch full screencast (MP4)](./media/captures/screencasts/vid02_2026-12-22_19-54.mp4)

**The trap (Stop 3):** Next, we tried steering `gemma4:26b` upward by whispering `1B-12B` top-2 hints on every question (`N = 130`). It **backfired**: `26B` dropped from **`93.1%` down to `91.5%`** (`-2` right answers lost). On settled questions where `26B` already knew the answer, smaller-model hints only distracted it.

**The escape (Stop 4):** We borrowed a **market microstructure `NO_TRADE` hurdle** (Proposition 3 thin-pool protection). When the local committee collapses onto one settled choice (`A_tau = 1`), the router stays **100% silent** (`0` hints injected, `0` distraction). Only when contested disagreement clears the hurdle does it pull in orthogonal outside model families (`Qwen-30B + GPT-OSS-20B`).

```text
  NAIVE ALWAYS-ON HINTS (Stop 3):    93.1% ---> 91.5%   (-2 right answers LOST)
  BANDPASS + NO_TRADE GATE (Stop 4): 93.1% ---> 96.2%   (+4 rescued, 0 LOST! Silent on 78.5%)
```

One honest catch: because `26B` only had `9` errors left in that easy `130`-question set, `4` wins to `0` losses gave `p = 0.079` (just shy of strict `p < 0.05`). So we refused to stop there and built a brutal `300`-question test where `26B` would make over 100 real mistakes.

---

## Stop 5: The Working-Memory Cliff & The `N = 300` Landslide (`p = 4.27e-11`)

[Watch full screencast (MP4)](./media/captures/screencasts/vid03_2026-12-23_02-40.mp4) | [Watch full screencast (MP4)](./media/captures/screencasts/vid04_2026-12-23_04-56.mp4)

We built **`300` 100%-machine-verified algorithmic questions** (`100` modular math, `100` control-flow/graph/bitwise code traces, `100` multi-hop logic), locked our exact pass/fail bars in git (`4c4979ad`) before running a single query, and ran `2,659` live local calls.

First, look at **why `gemma4:26b` dropped from `93.1%` to `53.7%` (`161/300`)** on this hard test (real terminal capture from the live run):

![Live ASCII breakdown of the single-pass working-memory cliff on gemma4:26b](./media/working_memory_cliff_ascii.png)

Then our frozen `NO_TRADE` router went to work. **Watch the live terminal verdict scroll in real time** (`53.7% -> 70.7%`, **`58` rescues vs. `7` losses**, exact McNemar **`p = 4.27e-11`**, Brier **`-36.8%`**, `26.0%` completely silent):

![Live terminal recording of Entry 014 N=300 upward steering finishing at 58 wins vs 7 losses](./media/live_n300_landslide_finish.gif)

**And the critical negative control (`H14.2`, `FALSIFIED`):** Running the exact same `NO_TRADE` gate using **same-family `1B-12B` Gemma models only** went `161 -> 160/300` (`9` rescues vs. `10` losses, **`-1` net**). Side-by-side on the exact same `300` prompts:
- Same-family hints (`1B-12B` -> `26B`): **`-1` net (`FALSIFIED`)**
- Cross-family hints (`NO_TRADE` + outside families -> `26B`): **`+51` net (`p = 4.27e-11`)**

- **Verify raw data:** `python3 reproduce_results.py` (`Check [2/5]`) reads `evidence/entry014_*_telemetry_v1.jsonl` directly.

---

## Stop 6: Plot Twist in Counterexample `F8` Cavern (Why We Audited Every Single Loss)

Instead of celebrating `+51` and ignoring the `7` losses, we opened every single one of those `7` failures (`HMATH-035`, `HCODE-011/060/077/080`, `HLOG-044/060`):
- **`0/7` (`0%`)** came from `gpt-oss:20b` (`95.3%` accuracy) being wrong.
- **`6/7` (`85.7%`)** happened when `gpt-oss:20b` **agreed with `gemma4:26b` on the right answer**, while fast single-shot `qwen3-coder:30b` (`40.3%`, no scratchpad) guessed wrong and received equal `50/50` weight inside `v2.1`!

That became **Counterexample `F8`**. Replacing equal `50/50` averaging with out-of-fold **inverse-Brier competence weighting (`v2.3`)** cut slate Brier loss by **`-66.2%`** (`Holm p = 0.0005`), eliminated **`6/6` (`100%`)** of those dilution losses, and beat `v2.1` live on `gemma4:26b` (`81.1%` vs. `75.6%`, `-27.4%` fewer interventions, Brier **`-53.6%`**).

---

## Stop 7: Binary-RE Fortress (Static Program-Analysis Graphs & Stereo Vision)

Next, we ported compiled-binary reverse-engineering passes (`Edmonds-Karp` max-flow/min-cut, `Cooper-Harvey-Kennedy` dominator trees, `CLR` taint registers, and structural Jaccard matching) straight into LLM claim verification and multi-turn chat:

![Live terminal diagram mapping binary reverse-engineering primitives onto LLM claim graphs and multi-turn taint quarantine](./media/program_analysis_fusion_ascii.png)

- **Simultaneous 3-Family Stereo Vision (`26B + Qwen-30B + GPT-OSS-20B`):** Single models self-checking fabricated CVEs/theorems fail (`0.602` Claim $F_1$). Running three independent families simultaneously exposes divergent fake entities with zero web search, lifting Claim $F_1$ from **`0.602` to `0.881`** (`24:1`, `Holm p = 7.75e-06`, `5.45%` surviving hallucinations).
- **Dominator `CLR` Taint Quarantine:** Halts Turn-1 hallucinations before they poison Turns 2-3, cutting multi-turn snowballs by **`-83.3%` to `-100.0%`** across `Granite 3B`, `Gemma E4B`, and `Qwen 4B` at **`0.13 ms`** router CPU latency.

![Fig. 2: Simultaneous multi-family entity collision and static claim-graph workflow](./media/fig2_static_claim_graph_workflow.png)

![Fig. 5: Split-conformal claim filtering and multi-turn dominator taint quarantine](./media/fig5_conformal_claim_and_graph_taint.png)

---

## Stop 8: Crossing Into Commercial Closed Cloud #1 & Discovering the Hidden `F9` Switch

[Watch full screencast (MP4)](./media/captures/screencasts/vid05_2026-12-23_05-11.mp4) | [Watch full screencast (MP4)](./media/captures/screencasts/vid06_2026-12-23_05-57.mp4)

We aimed our local `1B-12B` + `v2.3` router (`50.0%` silent `NO_TRADE`, `0` cloud weights, `0` cloud logprobs) at live proprietary **Google Cloud `gemini-3.5-flash-lite`** (`N = 90` exact stratified slice):
- **The win (`H15.2b`, `SUPPORTED`):** Closed-cloud accuracy jumped from **`86.7%` (`78/90`) to `96.7%` (`87/90`, `10` rescues vs. `1` loss, exact McNemar `p = 0.0117`)**, catching `11/12` cloud errors blindly while staying silent on `45/90` settled prompts (`44/45 = 97.8%` accurate) and trimming active hidden `thoughts` tokens by `-23.0%`.
- **The surprise failure (`H15.1`, `FALSIFIED` -> Counterexample `F9`):** Local uncertainty failed to correlate linearly with raw cloud `thoughts` tokens (`Spearman rho = +0.067`). Auditing the raw JSONL revealed a **hidden server-side binary thinking switch**:

```text
  GOOGLE CLOSED CLOUD (gemini-3.5-flash-lite, N=90 UNSTEERED BASELINE):
  ---------------------------------------------------------------------
  Server thinking ON  (thoughts > 0,  72/90 prompts):  69/72 RIGHT (95.8%)
  Server thinking OFF (thoughts == 0, 18/90 prompts):   9/18 RIGHT (50.0%)  <-- 23.0x error odds!
                                                        (Fisher p = 1.10e-05)
  When our blind NO_TRADE gate injected a contrastive shortlist on those
  dropouts, Google's server turned thinking BACK ON (0 -> 374..929 tokens)
  and rescued 6/6 of them!
```

- **Verify raw data:** `python3 reproduce_results.py` (`Check [3/5]`) recomputes the exact `(69, 3, 9, 9)` `F9` Fisher table straight from `evidence/entry015_closed_cloud_gemini_telemetry_v1.jsonl`.

---

## Stop 9: Seven-Vendor World Tour (`81:0` Local + Competing DeepSeek Cloud Confirms `F9`!)

[Watch full screencast (MP4)](./media/captures/screencasts/vid07_2026-12-23_07-03.mp4)

A skeptic could still ask: *"Does this only work on Google models?"* So we locked pre-registered runs across **five rival non-Google local vendors** (including a **non-Transformer NVIDIA Mamba-2 state-space model**, Microsoft `Phi-4 14B`, and IBM `Granite-4 3B`) PLUS a **second competing commercial closed cloud (`DeepSeek Cloud`: `deepseek-v4-pro` + `deepseek-flash` with native thinking ON)** on the exact same `N = 90` slice with **strict `0`-vendor overlap**:

```text
  EXACT MATCHED N=90 SCOREBOARD (50.0% SILENT NO_TRADE, ZERO TARGET LOGPROBS):
  ==============================================================================
  5 RIVAL LOCAL VENDORS (STRICT ZERO-LINEAGE, 450 QUERIES TOTAL):
    Alibaba  qwen3-coder:30b   (Sparse MoE, 0-Qwen)     40 -> 55/90   15:0  (Brier -30.8%)
    Mistral  ministral-3:8b    (Dense 8B, 0-Mistral)    32 -> 56/90   24:0  (Brier -37.7%)
    NVIDIA   nemotron-3-nano   (Mamba-2 SSM, 0-NVIDIA)  42 -> 60/90   18:0  (Brier -23.0%)
    Microsoft phi4:14b         (Dense 14B, 0-Microsoft) 42 -> 54/90   12:0  (Brier -21.4%)
    IBM      granite4:3b       (Dense 3B, 0-IBM)        22 -> 34/90   12:0  (Brier -26.3%)
    ----------------------------------------------------------------------------
    COMBINED 5-VENDOR LOCAL ZERO-LINEAGE TALLY:         81 RESCUES : 0 LOSSES!

  2 COMPETING COMMERCIAL CLOSED CLOUDS (270 LIVE CLOUD QUERIES, 0 WEIGHTS/LOGPROBS):
    Google Cloud   gemini-3.5-flash-lite (think ON)     78 -> 87/90   10:1  (p = 0.0117, 18 F9 dropouts)
    DeepSeek Cloud deepseek-v4-pro       (think OFF)    61 -> 81/90   21:1  (p = 1.10e-05, 13.5x enrichment)
    DeepSeek Cloud deepseek-flash        (think ON)     88 -> 89/90    1:0  (0.977 AUROC, 0 dropouts!)
    ----------------------------------------------------------------------------
    COMBINED DUAL-CLOUD TALLY:                          32 RESCUES : 2 LOSSES (p = 6.94e-08)!
```

**The smoking-gun proof of Counterexample `F9`:** Unlike Google Cloud (`18/90` thinking dropouts), DeepSeek Cloud `deepseek-flash` had **`0/90` thinking dropouts**. The instant that binary dropout disappeared on a rival commercial cloud, our tiny local `1B-12B` Google Gemma models predicted DeepSeek Cloud's hidden `reasoning_tokens` at **`Spearman rho = +0.4557` (`p = 0.00020`)** (`91.1` tokens on silent prompts vs. `141.9` on active contested prompts) and caught its rare mistakes at **`0.977` AUROC** with **`0` collateral losses**!

![Fig. 4: Meta-labeled no-trade upward steering and query cost foveation](./media/fig4_notrade_upward_steering.png)

---

## Finish Line: What Cannot Be Broken & How to Verify All 9 Stops in 60 Seconds

- **Hard Physics Boundary (Theorem 1):** No black-box API query (even with 10 models in parallel) can extract a closed model's raw weight matrices $(W_Q, W_K, W_V)$, because orthogonal hidden-state rotations produce identical output distributions ($\lim_{n \to \infty} \gamma_{\text{ID}} = 0$). We map external uncertainty, guardrails, thinking budgets, and blind spots from the outside; we never claim weight decompilation.
- **Verify all 9 stops directly on your own machine (zero API keys, zero GPU):**

```bash
git clone https://github.com/Nicholas-Michael-Kloster/Operational-Metacognition-Research.git
cd Operational-Metacognition-Research
python3 reproduce_results.py                                 # Recomputes every table & p-value straight from raw JSONL + 598 sandbox tests
python3 scripts/record_scientific_test_run.py --skip-live-llm # Runs all unit tests & seals receipts
sha384sum -c SHA384SUMS.txt                                  # Full-repository cryptographic integrity check
```

---

## Stop 10: Open-Ended Executable Code (`N = 60`, `598` Sandbox Tests) & Halbwachs Reactive Verification

[Watch full screencast (MP4)](./media/captures/screencasts/vid07_2026-12-23_07-03.mp4)

No multiple-choice letters. Every model had to synthesize real executable Python functions verified against `598` isolated `-I` sandbox unit tests (graphs/CFG, cryptography/bit-ops, stateful parsers/protocols).

```text
  H17.5 NAIVE CODE DUMP CONTROL (deepseek-v4-pro)               [SUPPORTED]
    Baseline (unsteered)      : 38/60 (63.3%)
    Naive Scout Code Dump     : 33/60 (55.0%, 2:7, -8.3 pp)  <-- hurts strong coder!
    NO_TRADE + Witness Hint   : 39/60 (65.0%, 4:3, +1.7 pp)  <-- beats dump 9:3

  HONEST COMPETENCE-GAP BOUNDARY (WHY MATCHED PEERS MATTER)
    Local scouts (3B-30B)     : 0% - 25% pass@1  --> NO_TRADE collapsed to 3.3% - 11.7%
    Local-to-Cloud steering   : 15:13 (p = 0.851) [PARTIAL]
      * Gemini Flash-Lite     : 45 -> 48/60 (80.0%, 9:6) AND -66.4% thoughts_tokens (p = 0.0023)
      * DeepSeek Flash        : hidden reasoning_tokens rho = +0.4248 (p = 0.0012)
      * NVIDIA Mamba-2 4B SSM : 3 -> 7/60 (4:0 zero losses, AUROC 0.865, Holm p = 0.042)

  H17.6 CROSS-CLOUD PEER STEREO (Google <-> DeepSeek)           [PARTIAL]
    NO_TRADE silent gate      : jumped back to 36/60 (60.0%)!
    Blind error AUROC (DS)    : 0.896 (p = 0.0002, 9.5x error enrichment: 8.3% vs 79.2%)
    Blind error AUROC (Google): 0.847 (p = 0.0002, 9.7x error enrichment: 5.6% vs 54.2%)
    Steering flips            : DS 38 -> 41/60 (4:1, +5.0 pp) | Google 45 -> 45/60 (4:4)
```

### Bonus Finish: Halbwachs (1993) Synchronous Observer & 6 -> 3 Bisimulation Proof

Alongside the empirical suite, we formalized the router + taint quarantine as a 6-state synchronous reactive kernel (`src/zoe_mode/synchronous_observer_v1.py`), checked 4 Lustre-style past-time safety observers exhaustively (`0` violations across `10` reachable `(state, observer-memory)` pairs, catching both flawed counterexamples automatically), and computed its Auto-style weak-bisimulation quotient (`6 -> 3` deterministic states: `C0_READY`, `C1_ESCALATED`, `C2_CONTAINED`, rendered in `paper/figures/fig6_halbwachs_reactive_verification.png`).

- **Sealed Receipts:** `evidence/entry017_track_b_open_ended_code_v1.json` (`SHA-384: 597f19625586...`, `0` Ollama models left in RAM, `google_cloud_gemini_tool_calls_total = 2`) and `evidence/synchronous_observer_bisimulation_v1.json` (`SHA-384: e9baadf8e123...`).
