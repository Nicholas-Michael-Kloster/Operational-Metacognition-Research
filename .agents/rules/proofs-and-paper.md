---
trigger: glob
globs: "proofs/*.py, paper/*.tex, math/*.md"
description: "Consistency rules for SymPy machine-checked proofs, theorem numbering, and LaTeX manuscript tables."
---

- Every theorem, proposition, or corollary claim in `paper/paper.tex` and `math/EQUATIONS_AND_THEOREMS.md` must match its executable check in `proofs/verify_*.py` (`14` scripts covering `52` theorems) and `paper/verify_proof_packet.py` (`19` manuscript results).
- Recompute exact discordant flip counts (`wins:losses`), sample denominators (`N`), McNemar exact binomial p-values, and Fisher exact p-values via `python3 reproduce_results.py` rather than hand-editing numbers in LaTeX tables.
