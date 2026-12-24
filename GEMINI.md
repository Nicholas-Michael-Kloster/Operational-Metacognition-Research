---
description: "Operational-Metacognition-Research architecture, dual SHA-384 forensic immutability invariants, and offline verification commands."
---

# Operational-Metacognition-Research (`zoe-mode`)

Context routing manifest for `@google/gemini-cli`, Google Antigravity, Google AI Studio, and CI.

## Core Architectural Invariant

```text
measurement != evidence != belief update != action
```

Inference-time routing gates and `ABLATION` program-analysis passes measure uncertainty and emit advisory recommendations without modifying target weights or taking autonomous external actions (`advisory_only=True`, `external_actions=0`).

## Forensic Immutability Rules (Read Before Editing)

1. **Dual Forensic Seal Integrity:** Never edit, reformat, or rename sealed empirical, benchmark, log, model, or proof artifacts tracked in root `SHA384SUMS.txt` (`340` entries). Nested Entry 013 archive `experiments/bandpass_market_constellation_v1/SHA384SUMS.txt` seals `14` files.
2. **Dependency Hygiene:** `reproduce_results.py`, `src/zoe_mode/`, `scripts/build_gemini_context.py`, and `scripts/build_static_mirror.py` must run on Python 3 standard library only. Symbolic proof scripts (`proofs/verify_*.py` and `paper/verify_proof_packet.py`) isolate `sympy` under the optional `[science]` extra.
3. **Mandatory Verification Gate:** Run and confirm zero failures after any code or documentation change:
   - `sha384sum -c SHA384SUMS.txt`
   - `(cd experiments/bandpass_market_constellation_v1 && sha384sum -c SHA384SUMS.txt)`
   - `python3 reproduce_results.py`
   - `python3 paper/verify_proof_packet.py`
   - `PYTHONPATH=src QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -p "test_*.py"`
4. **Constitutional & Copy Hygiene:** Preserve all seven invariants in `CONSTITUTION.md`, keep failed arms (`H14.2`, `F1`-`F9`) intact, and emit zero `U+2014` em dashes.

## Directory Routing Map

- `README.md` (first 5,200 chars = Executive Technical Manifest), `TIMELINE.md`, `STORYBOARD.md`, `REPRODUCE.md`, `DATA_DICTIONARY.md`, `RESEARCH_LOGBOOK.md`, `CONSTITUTION.md`.
- `paper/paper.tex`, `paper/paper.pdf`, `paper/verify_proof_packet.py`: Formal manuscript (`v1.4.0`) and 19-result SymPy proof packet verifier.
- `math/EQUATIONS_AND_THEOREMS.md` & `proofs/`: Formal equations and `14` SymPy proof scripts covering `52` machine-checked theorems.
- `evidence/`, `benchmarks/`, `experiments/`: Raw empirical receipts, 60-task (`598`-assertion) Python synthesis benchmark, and frozen Entry 013 replay bundle.
- **Module Provenance Note (`zoe_bandpass_market_router_v1.py`):** `experiments/bandpass_market_constellation_v1/zoe_bandpass_market_router_v1.py` (`58,257` B) is the frozen Entry 013 archive; `src/zoe_mode/zoe_bandpass_market_router_v1.py` (`60,007` B) extends it with `fit_cross_family_competence_weights()` (`v2.3` Counterexample `F8` fix).
- `src/` & `tests/`: `zoe-mode` core library, `caustic` (`GEM`) optical bench, and `35` test modules.
- `logs/` & `models/`: Pre-registration audit (`logs/PRE_REGISTRATION_AUDIT.md`) and exact Ollama SHA-256 digests (`models/MODEL_MANIFEST.md`).

## Consolidated Long-Context Bundles & Static Mirror

- Regenerate deterministic bundles into gitignored `dist/`: `python3 scripts/build_gemini_context.py --strict-seals --check-readme-budget`
- Attach `dist/GEMINI_RESEARCH_BUNDLE.md` (identical to `dist/llms-full.txt`) + `paper/paper.pdf` (plus `dist/GEMINI_CODE_BUNDLE.md` for line-by-line `src/`/`tests/` audits) to Gemini Web or Google AI Studio.
- Rebuild the zero-chrome `<= 6,000`-byte/page HTML mirror into gitignored `site/`: `python3 scripts/build_static_mirror.py --verify`
