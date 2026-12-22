# Constitutional Axiom and Scientific Invariants

All code, proofs, benchmarks, and recorded test receipts in **Zoe Mode** enforce one foundational axiom and seven non-negotiable research invariants.

## Foundational Axiom

```
measurement != evidence != belief update != action
```

1. **Measurement** is a raw numerical output (for example, next-token probabilities, top-k logprobs, or option scores).
2. **Evidence** requires explicit provenance (`source_kind`, `source_id`, `trust`, `strength`, and recorded transformations).
3. **Belief update** operates under a pre-declared, episode-immutable threshold `tau` (`post_hoc_retuning_allowed = False`).
4. **Action** is strictly separated from measurement; all gates emit advisory recommendations (`ANSWER`, `GATHER_MORE`, `ABSTAIN`) and enforce `external_actions = 0`.

## Seven Constitutional Invariants

| Invariant | Required Value |
| :--- | :--- |
| `advisory_only` | `true` |
| `clinical_action_authorized` | `false` |
| `cure_claim` | `false` |
| `wet_lab_validation_required` | `true` |
| `sentience_claimed` | `false` |
| `zoe_clone_claimed` | `false` |
| `l5_agi_qualified` | `false` |

## Reproducibility and Integrity Guarantees

- Every scientific test run emits canonical JSON telemetry (`evidence/test_run_ledger.jsonl`) and SHA-384 cryptographic receipts.
- No third-party copyrighted books, private credentials, API keys, or personally identifiable information are ever committed to this repository.
- Zero `U+2014` em dashes and zero fabricated or ungrounded metrics appear across tracked documentation and reports.
