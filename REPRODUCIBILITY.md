# Reproducibility Protocol

Every numerical result, phase-diagram sweep, symbolic proof receipt, and test record in **Zoe Mode** reproduces deterministically from a clean checkout.

## 1. Environment Requirements

- Python `>= 3.10` (core engine and test suites 1 through 9 run on Python standard library alone; `test_04`'s optional SymPy check uses `sympy >= 1.12` when installed).
- No cloud API keys or network calls are required.

## 2. One-Command Verification & Recording

```bash
# Re-verify all four v1.1.0 SymPy symbolic & Monte Carlo proofs (zero residual)
python3 proofs/verify_four_book_upgrades_v2.py

# Run all 10 scientific test suites (70/70 tests), generate phase-diagram sweeps, record JSONL ledger, and seal SHA-384
python3 scripts/record_scientific_test_run.py --skip-live-llm

# Run strict leak-free 5-fold blind calibration (Venn-Abers & Platt) + 95% bootstrap CIs + exact McNemar tests
python3 scripts/evaluate_arena_calibration_and_significance.py

# Inspect the 26-record cross-model experiment ledger and blind 6-family THM-15 D_K study
python3 scripts/inspect_cross_model_ledger.py

# Verify cryptographic integrity of every file in the repository
sha384sum -c SHA384SUMS.txt
```

To also probe a live local loopback Ollama server (`http://127.0.0.1:11434`, exposing `top_logprobs=16` on local open-weight models such as `granite4:3b`, `gemma4:e2b`, or `qwen3.5:4b`), omit `--skip-live-llm`:

```bash
python3 scripts/record_scientific_test_run.py
```

## 3. Standalone Unit Test Invocation

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 4. Determinism & Seed Controls

- All Monte Carlo falsification tests (Giraud boundary variance, Huber CFTP bounding chains, Vovk 300-split conformal calibration) use explicit fixed seeds (`101`, `0..99`, `20261222`).
- Every Zoe Mode evaluation produces canonical sorted-key ASCII JSON hashed with SHA-384 (`receipt_sha384`), guaranteeing bit-for-bit identical digests across repeated runs and architectures.
