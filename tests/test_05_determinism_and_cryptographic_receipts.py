"""Suite 05: Bit-for-Bit Determinism, SHA-384 Receipts, and Constitutional Invariants."""
from __future__ import annotations

import unittest

from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384, evaluate_zoe_mode


class Test05DeterminismAndReceipts(unittest.TestCase):
    def test_100_run_bit_for_bit_sha384_receipt_reproducibility(self) -> None:
        opts = {"alpha": 0.42, "beta": 0.31, "gamma": 0.17, "delta": 0.10}
        first = evaluate_zoe_mode(opts, tau=0.12)
        ref_hash = first["receipt_sha384"]
        self.assertEqual(len(ref_hash), 96)
        for _ in range(100):
            nxt = evaluate_zoe_mode(opts, tau=0.12)
            self.assertEqual(nxt["receipt_sha384"], ref_hash)

    def test_key_insertion_order_invariance(self) -> None:
        r1 = evaluate_zoe_mode({"a": 0.5, "b": 0.3, "c": 0.2}, tau=0.12)
        r2 = evaluate_zoe_mode({"c": 0.2, "a": 0.5, "b": 0.3}, tau=0.12)
        self.assertEqual(r1["receipt_sha384"], r2["receipt_sha384"])
        self.assertEqual(r1["metrics"], r2["metrics"])

    def test_receipt_tamper_detection(self) -> None:
        res = evaluate_zoe_mode({"a": 0.6, "b": 0.4}, tau=0.12)
        orig_hash = res.pop("receipt_sha384")
        self.assertEqual(canonical_sha384(res), orig_hash)
        res["metrics"]["a_tau"] = 999
        self.assertNotEqual(canonical_sha384(res), orig_hash)

    def test_constitutional_invariants_exact_values(self) -> None:
        res = evaluate_zoe_mode({"x": 0.9, "y": 0.1}, tau=0.10)
        c = res["constitutional"]
        self.assertEqual(c["axiom"], "measurement != evidence != belief update != action")
        self.assertTrue(c["advisory_only"])
        self.assertFalse(c["clinical_action_authorized"])
        self.assertFalse(c["cure_claim"])
        self.assertTrue(c["wet_lab_validation_required"])
        self.assertFalse(c["sentience_claimed"])
        self.assertFalse(c["zoe_clone_claimed"])
        self.assertFalse(c["l5_agi_qualified"])
        self.assertEqual(c["external_actions"], 0)
        self.assertEqual(c["tokens_used"], 0)
        self.assertEqual(c, CONSTITUTIONAL_INVARIANTS)

    def test_zero_em_dash_in_serialized_output(self) -> None:
        import json
        res = evaluate_zoe_mode({"h1": 0.4, "h2": 0.35, "h3": 0.25}, tau=0.12)
        serialized = json.dumps(res, ensure_ascii=False)
        self.assertNotIn("\u2014", serialized)


if __name__ == "__main__":
    unittest.main()
