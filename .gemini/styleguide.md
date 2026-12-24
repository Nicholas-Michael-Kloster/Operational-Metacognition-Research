# Operational-Metacognition-Research Review Style Guide

1. **Dual Forensic Seal Safety:** Flag as Critical any diff that modifies sealed files in `evidence/`, `benchmarks/`, `logs/`, `models/`, `proofs/`, root `SHA384SUMS.txt`, or nested `experiments/bandpass_market_constellation_v1/SHA384SUMS.txt` without explicit approval and passing `python3 reproduce_results.py` output.
2. **Dependency Hygiene:** `reproduce_results.py`, `src/zoe_mode/`, `scripts/build_gemini_context.py`, and `scripts/build_static_mirror.py` must use Python 3 standard library modules only. Symbolic proof scripts (`proofs/verify_*.py` and `paper/verify_proof_packet.py`) isolate `sympy` under the optional `[science]` extra.
3. **Statistical Precision:** Every reported accuracy lift, error AUROC, or flip ratio in documentation or comments must cite sample size `N`, discordant pair ratio (`wins:losses`), and the exact statistical test used.
4. **Determinism & Hygiene:** Avoid wall-clock timestamps, unsorted `os.listdir()` calls, unseeded RNGs, or literal `U+2014` em dashes in build, bundling, mirror, and verification scripts.
5. **Constitutional Invariants:** Preserve all seven non-clinical advisory invariants defined in `CONSTITUTION.md` (`advisory_only=True`, `external_actions=0`).
