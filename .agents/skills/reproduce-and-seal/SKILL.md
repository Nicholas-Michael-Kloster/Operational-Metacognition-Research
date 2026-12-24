---
name: reproduce-and-seal
description: >-
  Run offline forensic verification (dual SHA-384 manifests, reproduce_results.py,
  paper/verify_proof_packet.py, offline unit tests) and rebuild deterministic Gemini
  context bundles and zero-chrome static mirror shards without mutating sealed evidence.
---

# Reproduce, Bundle & Audit Workflow

Use this workflow whenever verifying `Operational-Metacognition-Research` or rebuilding its Gemini long-context bundles and static HTML mirror.

## Steps

1. Verify both cryptographic seal manifests (never run `scripts/record_scientific_test_run.py` if you want sealed `evidence/` files untouched):
   ```bash
   sha384sum -c SHA384SUMS.txt
   (cd experiments/bandpass_market_constellation_v1 && sha384sum -c SHA384SUMS.txt)
   ```
2. Run the zero-dependency master reproducer and the 19-result SymPy proof packet verifier:
   ```bash
   python3 reproduce_results.py
   python3 paper/verify_proof_packet.py
   ```
3. Run the complete offline unit test suite:
   ```bash
   PYTHONPATH=src QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s tests -p "test_*.py"
   ```
4. Rebuild deterministic Gemini context bundles (`dist/`) and the zero-chrome `<= 6,000`-byte static HTML mirror (`site/`):
   ```bash
   python3 scripts/build_gemini_context.py --strict-seals --check-readme-budget
   python3 scripts/build_static_mirror.py --verify
   ```
5. Confirm zero modifications to sealed empirical, benchmark, model, log, proof, or paper directories via `git diff --stat -- evidence/ benchmarks/ logs/ models/ proofs/ paper/ src/ report/ media/ experiments/`.
