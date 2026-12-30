#!/usr/bin/env python3
"""Entry 043 unit & formal verification tests: Silicon C99 BMI2/LLR & Z3 Proof (C_68)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOFS_JSON = REPO_ROOT / "evidence" / "entry043_cern_lcb_silicon_formal_proofs_v1.json"
REPORT_JSON = REPO_ROOT / "evidence" / "entry043_cern_lcb_silicon_formal_report_v1.json"
PROOFS_PY = REPO_ROOT / "proofs" / "verify_entry043_cern_lcb_silicon_formal_v1.py"
FIG_HAL = REPO_ROOT / "figures" / "entry043_lcb_astrolabe_halbwachs.png"
FIG_NUC = REPO_ROOT / "figures" / "entry043_lcb_astrolabe_nuclide.png"


def _canonical_sha384(obj: object) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha384(raw).hexdigest()


def test_entry043_sympy_proofs_zero_residual() -> None:
    proc = subprocess.run([sys.executable, str(PROOFS_PY)], capture_output=True, text=True, check=True)
    doc = json.loads(proc.stdout)
    assert doc["all_zero_residual"] is True
    assert doc["cumulative_omr_proofs"] == 88
    assert [t["id"] for t in doc["theorems"]] == ["Theorem 86", "Theorem 87", "Theorem 88"]
    assert abs(doc["theorems"][0]["eps_crit"] - 0.2438015376) < 1e-6
    assert doc["theorems"][1]["twin_peak_ratios"] == {"m4_over_m1": "4", "m5_over_m1": "15/4"}
    assert doc["theorems"][2]["forced_guess_error_exact"] == "27/34"
    assert doc["theorems"][2]["balanced_alias_exact"] == "66/119"
    assert doc["theorems"][2]["llr_interception_threshold_exact"] == "log(22/3)"


def test_entry043_sealed_report_and_figures() -> None:
    assert PROOFS_JSON.is_file()
    assert REPORT_JSON.is_file()
    assert FIG_HAL.is_file() and FIG_HAL.stat().st_size > 100_000
    assert FIG_NUC.is_file() and FIG_NUC.stat().st_size > 100_000

    for pth in (PROOFS_JSON, REPORT_JSON):
        raw = pth.read_text(encoding="utf-8")
        assert "\u2014" not in raw
        assert "/home/" not in raw
        assert "/media/" not in raw

    pdoc = json.loads(PROOFS_JSON.read_text(encoding="utf-8"))
    assert _canonical_sha384({k: v for k, v in pdoc.items() if k != "proofs_sha384"}) == pdoc["proofs_sha384"]

    rdoc = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    assert _canonical_sha384({k: v for k, v in rdoc.items() if k != "report_sha384"}) == rdoc["report_sha384"]
    assert rdoc["cumulative_omr_proofs"] == 88
    assert rdoc["tau"] == 0.12

    ex256 = rdoc["c99_benchmark"]["exhaustive_256"]
    assert (ex256["commit"], ex256["gather_more"], ex256["abstain"]) == (68, 112, 76)
    assert ex256["hole_0x0F_blocked"] is True and ex256["hole_0xF0_blocked"] is True

    hdl = rdoc["hdl_formal_verification"]
    assert hdl["verilator_lint_pass"] is True
    assert hdl["yosys_z3_bmc_20step_pass"] is True
    assert hdl["yosys_z3_unbounded_kinduction_pass"] is True
    assert hdl["xilinx_synthesis"]["total_dsps"] == 0
    assert hdl["xilinx_synthesis"]["total_bram"] == 0

    for hname, hobj in rdoc["hypotheses"].items():
        assert hobj["passed"] is True, f"Hypothesis failed: {hname}"

    assert [c["id"] for c in rdoc["counterexamples"]] == ["F45a", "F45b"]
    c = rdoc["constitutional"]
    assert c["advisory_only"] is True
    assert c["clinical_action_authorized"] is False
    assert c["wet_lab_validation_required"] is True
