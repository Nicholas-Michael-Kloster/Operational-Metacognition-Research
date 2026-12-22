"""Suite 09: Cross-Model Session Ledger & Blind 6-Family THM-15 Disagreement Integrity."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

from zoe_mode import (
    CONSTITUTIONAL_INVARIANTS,
    accessible_volume,
    canonical_sha384,
    cheung_masem_pool,
    evaluate_zoe_mode,
    thm15_kloster_jensen_dk,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "evidence"


class Test09CrossModelEvidenceIntegrity(unittest.TestCase):
    def test_cross_model_ledger_schema_hygiene_and_three_gates(self) -> None:
        ledger_path = EVIDENCE_DIR / "cross_model_experiment_ledger.jsonl"
        self.assertTrue(ledger_path.is_file(), "Missing cross_model_experiment_ledger.jsonl")
        raw = ledger_path.read_text(encoding="utf-8")
        self.assertEqual(raw.count("\u2014"), 0, "Zero U+2014 em dashes allowed in evidence ledger")
        self.assertNotIn("/home/", raw, "No private local filesystem paths allowed in public ledger")

        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 25)

        gates = {r["decision_gate"] for r in rows if "decision_gate" in r}
        self.assertEqual(gates, {"ANSWER", "GATHER_MORE", "ABSTAIN"})

        events = {r["event"] for r in rows}
        self.assertTrue({"session_start", "experiment_run", "tool_gap_repair"}.issubset(events))

        for r in rows:
            if r.get("event") == "experiment_run":
                self.assertTrue(r.get("constitutional_and_hygiene_pass") is True)
            if "prior_hypotheses" in r:
                probs = list(r["prior_hypotheses"].values())
                self.assertAlmostEqual(sum(probs), 1.0, places=5)
                if "metrics" in r and "tau" in r:
                    expected_a_tau = accessible_volume(probs, r["tau"])
                    self.assertEqual(r["metrics"]["a_tau"], expected_a_tau)

    def test_fixed_protocol_determinism_across_models(self) -> None:
        ledger_path = EVIDENCE_DIR / "cross_model_experiment_ledger.jsonl"
        rows = [
            json.loads(line)
            for line in ledger_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        exp01_hashes = {
            r["zoe_mode_receipt_sha384"]
            for r in rows
            if r.get("experiment_id") == "exp_01_gap_and_calibration"
        }
        self.assertEqual(len(exp01_hashes), 1, "Fixed uniform input must produce identical SHA-384")

    def test_blind_six_family_thm15_dk_and_masem_recomputation(self) -> None:
        study_path = EVIDENCE_DIR / "blind_multifamily_thm15_dk_study.json"
        self.assertTrue(study_path.is_file(), "Missing blind_multifamily_thm15_dk_study.json")
        raw = study_path.read_text(encoding="utf-8")
        self.assertEqual(raw.count("\u2014"), 0)
        doc = json.loads(raw)

        # Verify cryptographic bundle seal
        check_copy = dict(doc)
        recorded_sha = check_copy.pop("bundle_sha384")
        self.assertEqual(canonical_sha384(check_copy), recorded_sha)

        # Verify constitutional invariants
        for k, v in CONSTITUTIONAL_INVARIANTS.items():
            self.assertEqual(doc["constitutional"][k], v)

        keys = doc["hypothesis_keys"]
        per_model = doc["per_model_results"]
        self.assertEqual(len(per_model), 6)

        vecs = []
        for entry in per_model:
            p_map = entry["probs"]
            vec = [p_map[k] for k in keys]
            self.assertAlmostEqual(sum(vec), 1.0, places=5)
            ev = evaluate_zoe_mode(p_map, tau=doc["tau"], domain="action", open_boundary=True)
            self.assertEqual(ev["receipt_sha384"], entry["receipt_sha384"])
            self.assertEqual(ev["metrics"]["a_tau"], entry["metrics"]["a_tau"])
            vecs.append(vec)

        recomputed_dk = thm15_kloster_jensen_dk(vecs)
        self.assertAlmostEqual(recomputed_dk, doc["thm15_kloster_jensen_dk"], places=7)
        self.assertAlmostEqual(recomputed_dk, 0.054, places=6)

        masem = cheung_masem_pool(vecs, [0.015] * len(vecs))
        self.assertAlmostEqual(masem["cochran_Q"], doc["cheung_masem_pooling"]["cochran_Q"], places=6)
        self.assertAlmostEqual(masem["i_squared"], doc["cheung_masem_pooling"]["i_squared"], places=6)
        self.assertGreater(masem["i_squared"], 0.70)

        # Pooled distribution preserves full A_tau = 4 superlevel breadth vs individual mean 2.8333
        self.assertEqual(doc["cheung_masem_pooling"]["pooled_metrics"]["a_tau"], 4)
        self.assertLess(doc["spiegelman_a_tau_dispersion"]["mean"], 4.0)

    def test_cross_family_vs_within_family_disagreement_amplification(self) -> None:
        study = json.loads(
            (EVIDENCE_DIR / "blind_multifamily_thm15_dk_study.json").read_text(encoding="utf-8")
        )
        ctrl = study["within_family_shared_context_control"]
        recomputed_ctrl_dk = thm15_kloster_jensen_dk(ctrl["distributions"])
        self.assertAlmostEqual(recomputed_ctrl_dk, ctrl["thm15_dk"], places=8)
        self.assertAlmostEqual(recomputed_ctrl_dk, 0.0001, places=8)
        ratio = study["thm15_kloster_jensen_dk"] / recomputed_ctrl_dk
        self.assertAlmostEqual(ratio, 540.0, places=4)

    def test_cross_model_session_summary_seal(self) -> None:
        summary_path = EVIDENCE_DIR / "cross_model_session_summary.json"
        self.assertTrue(summary_path.is_file())
        raw = summary_path.read_text(encoding="utf-8")
        self.assertEqual(raw.count("\u2014"), 0)
        doc = json.loads(raw)
        copy_doc = dict(doc)
        recorded = copy_doc.pop("summary_sha384")
        self.assertEqual(canonical_sha384(copy_doc), recorded)


if __name__ == "__main__":
    unittest.main()
