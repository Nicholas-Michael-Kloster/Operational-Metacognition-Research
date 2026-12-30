"""Offline forensic tests for Entry 044 (Dual-Gate Soft-LLR Conjunction,
Theorems 89-90, SVG Painter's-Order Geometry QA, & 10-Phase Sequential Co-Sim)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOFS_P = REPO_ROOT / "evidence" / "entry044_cern_lcb_dualgate_seq_proofs_v1.json"
REPORT_P = REPO_ROOT / "evidence" / "entry044_cern_lcb_dualgate_seq_report_v1.json"


def _sha384(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha384(raw).hexdigest()


def test_entry044_proofs_and_hygiene() -> None:
    for p in (PROOFS_P, REPORT_P):
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt
        assert "/home/" not in txt
        assert "/media/" not in txt

    pdoc = json.loads(PROOFS_P.read_text(encoding="utf-8"))
    assert _sha384({k: v for k, v in pdoc.items() if k != "proofs_sha384"}) == pdoc["proofs_sha384"]
    assert pdoc["all_zero_residual"] is True
    assert pdoc["cumulative_omr_proofs"] == 90
    assert [t["id"] for t in pdoc["theorems"]] == ["Theorem 89", "Theorem 90"]
    assert abs(pdoc["theorems"][0]["bayes_silent_error_cap_seu"] - 0.01440001) < 1e-6
    assert pdoc["theorems"][1]["distance_shell_mismatches_256"] == 0


def test_entry044_report_dualgate_and_seq_cosim() -> None:
    doc = json.loads(REPORT_P.read_text(encoding="utf-8"))
    assert _sha384({k: v for k, v in doc.items() if k != "report_sha384"}) == doc["report_sha384"]
    assert all(h["passed"] for h in doc["hypotheses"].values())
    assert [c["id"] for c in doc["counterexamples"]] == ["F46a", "F46b"]

    oos = doc["oos_400k_summary"]
    assert oos["all_4_snrs_dominate_hard"] is True
    assert oos["all_overrides_below_tau_squared_cap"] is True
    assert oos["dual_gate_silent_error_total"] < oos["hard_silent_error_total"] < oos["raw_soft_silent_error_total"]

    hdl = doc["hdl_dual_revision_and_seq_cosim"]
    assert hdl["swap_0_unbounded_kinduction_pass"] is True
    assert hdl["swap_1_unbounded_kinduction_pass"] is True
    assert hdl["bcr_parity_all_10_phases"] is True
    assert hdl["waitk1_cern_stock_errors_ph7_ph9"] == 28
    assert hdl["waitk1_pprime_rescued_ph7_ph9"] == 28
    assert hdl["waitk1_pprime_unrescued_ph7_ph9"] == 0
    assert hdl["phase8_balanced_2bit_alias_false_bcr_witness"] is True
