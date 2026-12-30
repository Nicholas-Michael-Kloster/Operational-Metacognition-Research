#!/usr/bin/env python3
"""Entry 045 Offline Verification Test Suite (Theorems 91-93, Trenz Truncated-Tail
Envelopes, Endeavour 625-Case Elementary-Symmetric Separability, 9,965-Artifact
CERN Manifest & Wave 2-5 Law of Total Brier Variance, and WDB F47c Deficit).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"

PROOFS_PATH = EVIDENCE_DIR / "entry045_cern_wave_corpus_and_timing_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry045_cern_wave_corpus_and_timing_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry045_cern_wave_corpus_and_timing_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry045_truncated_envelope_halbwachs.png"
SCORECARD_PNG = FIGURES_DIR / "entry045_cern_wave_and_timing_scorecard.png"

_LEAK_RE = re.compile(
    r"(/home/|/media/|/users/|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b|"
    r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b|@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\bcern\.ch\b|\.ac\.uk\b|\u2014)",
    re.IGNORECASE,
)


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry045CernWaveCorpusAndTiming(unittest.TestCase):
    def test_theorems_91_to_93_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file())
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 93)
        self.assertEqual([t["id"] for t in doc["theorems"]], ["THM-91", "THM-92", "THM-93"])
        for thm in doc["theorems"]:
            self.assertTrue(thm["all_zero_residual"])
            for k, v in (thm.get("symbolic_residuals") or {}).items():
                self.assertEqual(str(v), "0", f"Non-zero residual in {thm['id']}.{k}: {v}")

    def test_report_sha384_hypotheses_and_counterexamples(self) -> None:
        self.assertTrue(REPORT_PATH.is_file())
        raw = REPORT_PATH.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(raw))

        doc = json.loads(raw)
        saved = doc.pop("report_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertEqual(int(doc["proofs"]["cumulative_omr_proofs"]), 93)
        self.assertAlmostEqual(float(doc["tau"]), 0.12, places=6)
        self.assertFalse(bool(doc["post_hoc_retuning_allowed"]))

        hyps = doc["hypotheses"]
        self.assertEqual(len(hyps), 5)
        for hname, hobj in hyps.items():
            self.assertTrue(hobj["passed"], f"Hypothesis {hname} failed")

        self.assertEqual(hyps["H45_1_truncated_tail_envelope_gate"]["gate"], "TRUNCATED_DEFER")
        self.assertEqual(hyps["H45_1_truncated_tail_envelope_gate"]["a_tau_interval"], [1, 6])
        self.assertEqual(float(hyps["H45_2_endeavour_elementary_symmetric_separability"]["max_separability_abs_error"]), 0.0)
        self.assertEqual(hyps["H45_2_endeavour_elementary_symmetric_separability"]["reentrant_a_tau_sequence"], [1, 2, 2, 2, 1])
        self.assertAlmostEqual(float(hyps["H45_3_xsa_monoculture_sharpness_gap"]["observed_gap"]), 1.0 - 8 ** (-0.75), places=6)
        self.assertLessEqual(float(hyps["H45_4_manifest_and_total_brier_variance"]["decomposition_residual"]), 1e-12)
        self.assertEqual(int(hyps["H45_4_manifest_and_total_brier_variance"]["manifest_entries"]), 9965)
        self.assertEqual(int(hyps["H45_4_manifest_and_total_brier_variance"]["manifest_unaccounted"]), 0)
        self.assertEqual(int(hyps["H45_5_wdb_morphology_vs_provenance"]["physical_a_tau"]), 4)
        self.assertGreater(float(hyps["H45_5_wdb_morphology_vs_provenance"]["phi4_provenance_gap"]), 0.50)

        self.assertEqual([c["id"] for c in doc["counterexamples"]], ["F47a", "F47b", "F47c"])

        inv = doc["constitutional"]
        self.assertTrue(inv["advisory_only"])
        self.assertFalse(inv["clinical_action_authorized"])
        self.assertFalse(inv["cure_claim"])
        self.assertTrue(inv["wet_lab_validation_required"])
        self.assertFalse(inv["sentience_claimed"])
        self.assertFalse(inv["zoe_clone_claimed"])
        self.assertFalse(inv["l5_agi_qualified"])

    def test_telemetry_hygiene_and_figures_present(self) -> None:
        self.assertTrue(TELEMETRY_PATH.is_file())
        raw_tel = TELEMETRY_PATH.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(raw_tel))
        rows = [json.loads(ln) for ln in raw_tel.splitlines() if ln.strip()]
        self.assertEqual(len(rows), 27)
        for p in (ARCH_PNG, SCORECARD_PNG):
            self.assertTrue(p.is_file(), f"Missing figure {p}")
            self.assertGreater(p.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main()
