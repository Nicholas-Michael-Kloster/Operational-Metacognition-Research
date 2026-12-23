# Reproducibility Protocol (v2.1.0)

Every symbolic proof receipt, phase-diagram sweep, out-of-fold calibration table, protective-proxy replay check, multi-turn dominator taint audit, Google Constellation choice-set prediction, Dual-Pass `BandpassSlate` x Market Microstructure replay, simultaneous stereo entity-collision check, and scientific test record in **Operational Metacognition Research (`zoe-mode` v2.1.0)** reproduces deterministically from a clean checkout.

## 1. Environment Requirements

- Python `>= 3.10` (the runtime `zoe_mode` package and deterministic test suites run on the Python standard library alone; `proofs/verify_*.py` use `sympy >= 1.12`; optional C99 compiler `/usr/bin/cc` compiles `experiments/bandpass_market_constellation_v1/zoe_bandpass_slate_fast_v1.c` with `< 1e-12` pure-Python parity).
- Optional LaTeX compiler (`/usr/bin/pdflatex`) to recompile the zero-warning `v1.0.0` and unified `v2.1.0` scientific PDF monographs under `report/`.
- Zero cloud API keys or external network calls are required.

## 2. One-Command Verification & Cryptographic Sealing

```bash
# 1. Re-verify all 9 machine-checked SymPy zero-residual proof suites (38 theorems, Entries 001-013)
python3 proofs/verify_four_book_upgrades_v2.py
python3 proofs/verify_differential_entropy_upgrades_v3.py
python3 proofs/verify_entry007_softcap_and_moe_v4.py
python3 proofs/verify_entry008_epistemic_re_tomography_v5.py
python3 proofs/verify_entry009_protective_proxy_v1.py
python3 proofs/verify_entry010_dominator_taint_and_aci_v1.py
python3 proofs/verify_entry011_v2_monograph_upgrades.py
python3 proofs/verify_entry012_google_steering_v1.py
python3 proofs/verify_bandpass_market_theorems_v1.py

# 2. Run Entry 013 leak-free 5-fold out-of-fold frozen replay across all 6 controlled arms (0 GPU wait)
python3 experiments/bandpass_market_constellation_v1/replay/run_h13_offline_replay_v1.py

# 3. Run all 21 scientific test suites (137 tests), regenerate phase-diagram sweeps, record JSONL ledger, and seal SHA-384
python3 scripts/record_scientific_test_run.py --skip-live-llm

# 4. Run strict leak-free 5-fold blind calibration (Venn-Abers & Platt), BCa CIs, McNemar, permutation, & Holm FWER
python3 scripts/evaluate_arena_calibration_and_significance.py

# 5. Self-test the drop-in local OpenAI-compatible protective HTTP proxy (SQLite WAL cache + CLR taint + CUSUM/Hawkes + Mattern cuts)
PYTHONPATH=src python3 -m zoe_mode.cli proxy --self-test --json

# 6. Recompile the unified v2.1.0 scientific monograph (zero LaTeX warnings / zero overfull boxes)
cd report && pdflatex -interaction=nonstopmode -halt-on-error operational_metacognition_and_epistemic_re_v2.tex && pdflatex -interaction=nonstopmode -halt-on-error operational_metacognition_and_epistemic_re_v2.tex && rm -f *.aux *.log *.out && cd ..

# 7. Verify cryptographic SHA-384 integrity of every file in the repository and Entry 013 experiment bundle
sha384sum -c SHA384SUMS.txt
(cd experiments/bandpass_market_constellation_v1 && sha384sum -c SHA384SUMS.txt)
```

To also probe a live local loopback Ollama server (`http://127.0.0.1:11434`, exposing `top_logprobs=16` on local open-weight models such as `granite4:3b`, `gemma4:e4b`, `qwen3.5:4b`, or `gemma4:26b`), omit `--skip-live-llm`:

```bash
python3 scripts/record_scientific_test_run.py
```

## 3. Standalone Unit Test Discovery (All 21 Suites, 137 Tests)

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 4. Determinism, RAM Clearance, & Seed Controls

- All Monte Carlo falsification tests, bootstrap CIs, and Chihara-Hesterberg `(count + 1) / (M + 1)` permutation tests use explicit fixed seeds (`101`, `0..99`, `20261222`).
- Live open-weight benchmark runners (`scripts/run_entry007_*.py` through `scripts/run_entry012_*.py`) enforce single-model resident RAM discipline on 30 GB hosts via `keep_alive=0` unload barriers between model arms.
- Every Zoe Mode evaluation produces canonical sorted-key ASCII JSON hashed with SHA-384 (`receipt_sha384`), guaranteeing bit-for-bit identical digests across repeated runs and architectures.
