#!/usr/bin/env python3
"""Entry 041 Offline Verification Test Suite (Theorems 83-85 & 9-Pillar CERN
Detector Hardware, Wire-Protocol, ROOT Geometry, DAQ Log, & Multi-Detector Fleet
Operational Metacognition).

Verifies at 0 cloud tokens (zero external mount required):
  1. SymPy Theorems 83-85 proof receipt exists, has exact 0 symbolic residuals,
     and matches its canonical SHA-384 digest (85 cumulative OMR proofs at Entry 041).
  2. Sealed Entry 041 report matches its canonical SHA-384 digest, verifies all
     9 CERN pillars, confirms all 5 pre-registered hypotheses H41.1-H41.5 PASS
     with Holm-Bonferroni FWER adjustment, and logs explicit counterexamples
     F44a-F44c honestly.
  3. Privacy & hygiene lock: zero /home/, /media/, MAC, IPv4, email, hostname,
     or U+2014 em-dash leaks across report and telemetry JSONL.
  4. Both Entry 041 publication figures exist and are non-empty PNGs.
  5. All 7 non-clinical constitutional invariants preserved.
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

PROOFS_PATH = EVIDENCE_DIR / "entry041_cern_hardware_metacog_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry041_cern_hardware_metacog_report_v1.json"
TELEMETRY_PATH = EVIDENCE_DIR / "entry041_cern_hardware_metacog_telemetry_v1.jsonl"
ARCH_PNG = FIGURES_DIR / "entry041_architecture_halbwachs.png"
SCORECARD_PNG = FIGURES_DIR / "entry041_cern_9pillar_scorecard.png"

_LEAK_RE = re.compile(
    r"(/home/|/media/|/users/|\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b|"
    r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b|@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\bcern\.ch\b|\.ac\.uk\b|\u2014)",
    re.IGNORECASE,
)


def canonical_sha384(obj: object) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


class TestEntry041CernHardwareMetacog(unittest.TestCase):
    def test_theorems_83_to_85_zero_residual_and_receipt(self) -> None:
        self.assertTrue(PROOFS_PATH.is_file(), f"Missing {PROOFS_PATH}")
        doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
        saved = doc.pop("proofs_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertTrue(doc["all_zero_residual"])
        self.assertEqual(int(doc["cumulative_omr_proofs"]), 85)
        self.assertEqual(len(doc["theorems"]), 3)
        self.assertEqual([t["id"] for t in doc["theorems"]], ["THM-83", "THM-84", "THM-85"])
        for thm in doc["theorems"]:
            self.assertTrue(thm["all_zero_residual"])
            for k, v in (thm.get("symbolic_residuals") or {}).items():
                self.assertEqual(str(v), "0", f"Non-zero residual in {thm['id']}.{k}: {v}")

    def test_report_sha384_9_pillars_hypotheses_and_counterexamples(self) -> None:
        self.assertTrue(REPORT_PATH.is_file(), f"Missing {REPORT_PATH}")
        raw = REPORT_PATH.read_text(encoding="utf-8")
        self.assertIsNone(_LEAK_RE.search(raw))

        doc = json.loads(raw)
        saved = doc.pop("report_sha384")
        self.assertEqual(saved, canonical_sha384(doc))
        self.assertEqual(int(doc["pillars_evaluated"]), 9)
        self.assertEqual(int(doc["proofs"]["cumulative_omr_proofs"]), 85)
        self.assertAlmostEqual(float(doc["tau"]), 0.12, places=6)
        self.assertFalse(bool(doc["post_hoc_retuning_allowed"]))

        ps = doc["pillars_summary"]
        # Pillar 1 LCB 8b/6b
        p1 = ps["pillar_1_lcb_8b6b"]
        self.assertEqual(int(p1["total_bytes_verified"]), 256)
        self.assertEqual(int(p1["valid_hw4_commit"]), 68)
        self.assertEqual(int(p1["single_bit_seu_total"]), 112)
        self.assertEqual(int(p1["single_bit_seu_deg4"]), 16)
        self.assertEqual(int(p1["single_bit_seu_deg5"]), 96)
        self.assertEqual(int(p1["parity_trap_abstain"]), 2)
        self.assertEqual(int(p1["multi_bit_abstain"]), 74)
        self.assertEqual(int(p1["silent_seu_commit_masquerades"]), 0)

        # Pillar 4 ABCN 44 logs & Pillar 5 212,412 strobe frames
        p4 = ps["pillar_4_abcn_silicon"]
        self.assertEqual(int(p4["total_abcn_logs"]), 44)
        self.assertEqual(int(p4["total_channels"]), 53760)
        self.assertGreater(float(p4["max_module_d20"]), 0.49)
        self.assertGreater(float(p4["longitudinal_d23"]), 0.18)

        p5 = ps["pillar_5_hsio_pcap"]
        self.assertEqual(int(p5["pcap_packets"]), 2001)
        self.assertEqual(int(p5["strobe_frames_total"]), 212412)
        self.assertTrue(bool(p5["mac_addresses_redacted"]))

        # Pillar 6 ROOT 84 TH2F radial sharpening
        p6 = ps["pillar_6_slhc_root"]
        self.assertEqual(int(p6["tkey_count"]), 103)
        self.assertEqual(int(p6["th2f_bins_parsed"]), 84)
        self.assertTrue(bool(p6["radial_monotonic_phi4"]))
        self.assertEqual(float(p6["radial_spearman_rho"]), 1.0)
        phi4s = [r["mean_phi4"] for r in p6["barrel_layers"]]
        self.assertEqual(len(phi4s), 6)
        self.assertTrue(all(phi4s[i] < phi4s[i + 1] for i in range(5)))

        # Pillar 8 Zero-Telemetry DAQ Illusion (F44a)
        p8 = ps["pillar_8_daq_logs"]
        self.assertEqual(int(p8["combined_summary_rows"]), 1439)
        self.assertEqual(int(p8["combined_nonzero_counter_rows"]), 0)
        self.assertEqual(int(p8["root_termhist"]["total_lines"]), 776012)
        self.assertEqual(int(p8["root_termhist"]["rawburst_hsio_frames"]), 6878)
        self.assertEqual(int(p8["root_termhist"]["pii_lines_redacted_never_emitted"]), 29)
        self.assertTrue(bool(p8["zero_telemetry_illusion_detected"]))
        self.assertEqual(p8["health_gate"]["decision"], "ABSTAIN")

        # Pillar 9 19-subsystem multi-detector fleet
        p9 = ps["pillar_9_multidetector"]
        self.assertEqual(int(p9["subsystems_count"]), 19)
        self.assertGreater(float(p9["theorem_15_fleet_d_19"]), 0.20)
        self.assertLess(float(p9["theorem_15_fleet_d_19"]), 2.0 / 3.0)

        # All 5 pre-registered hypotheses PASS
        hyps = doc["hypotheses"]
        self.assertEqual(len(hyps), 5)
        for hname, hobj in hyps.items():
            self.assertTrue(hobj["passed"], f"Hypothesis {hname} did not pass")
        self.assertLess(float(hyps["H41_1_lcb_zero_silent_seu"]["p_holm"]), 1e-12)
        self.assertLess(float(hyps["H41_2_root_radial_monotonicity"]["p_holm"]), 0.01)
        self.assertLess(float(hyps["H41_5_multidetector_fleet_d19"]["p_holm"]), 0.01)

        # Counterexamples F44a-F44c logged honestly
        self.assertEqual([c["id"] for c in doc["counterexamples"]], ["F44a", "F44b", "F44c"])

        # Constitutional invariants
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
        self.assertEqual(len(rows), 78)
        for p in (ARCH_PNG, SCORECARD_PNG):
            self.assertTrue(p.is_file(), f"Missing figure {p}")
            self.assertGreater(p.stat().st_size, 50_000)


if __name__ == "__main__":
    unittest.main()
