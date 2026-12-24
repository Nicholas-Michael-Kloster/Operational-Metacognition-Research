---
trigger: always_on
description: "Enforce dual SHA384SUMS.txt immutability, pre-registration integrity, and constitutional invariants across all tasks."
---

- Check both root `SHA384SUMS.txt` and nested `experiments/bandpass_market_constellation_v1/SHA384SUMS.txt` before proposing edits. Sealed files in `evidence/`, `benchmarks/`, `logs/`, `models/`, `proofs/`, and `experiments/` must not be modified unless the user explicitly authorizes a new versioned seal.
- Preserve failed experimental arms, negative controls (`H14.2`), and counterexamples (`F1`-`F9`) intact in all summaries and tables.
- Preserve all seven invariants in `CONSTITUTION.md` (`advisory_only=True`, `external_actions=0`) and emit zero literal `U+2014` em dashes.
