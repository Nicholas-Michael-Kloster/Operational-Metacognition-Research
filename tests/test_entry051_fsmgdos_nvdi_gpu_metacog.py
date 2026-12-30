"""Entry 051 integrity, SymPy 8-theorem, live Intel Iris Xe GPU benchmark,
0-LSB ZoeCard INS 0x03 parity, SHA-384 seal, and zero-leak tests.
"""
from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRY_DIR = REPO_ROOT / "experiments" / "entry051_fsmgdos_nvdi_gpu_metacog"
VERIFY_SCRIPT = ENTRY_DIR / "verify_entry051.py"

_LEAK_RE = re.compile(r"(/home/|/media/|/users/|Nicholas-Kloster|\u2014)", re.IGNORECASE)


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_entry051", VERIFY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_entry051_verify_script_cli_and_module() -> None:
    proc = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT)],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["entry"] == "Entry 051"
    assert payload["status"] == "PASS"
    assert payload["sympy"]["theorems_verified"] == 8
    assert payload["sympy"]["theorems_total"] == 8
    assert abs(payload["iris_xe_gpu"]["shader3_gfx_speedup"] - 18.873) < 1e-3
    assert abs(payload["iris_xe_gpu"]["shader3_compute_speedup"] - 21.8408) < 1e-3
    assert abs(payload["iris_xe_gpu"]["shader4_65k_speedup"] - 2.0501) < 1e-3
    assert abs(payload["iris_xe_gpu"]["shader4_1m_speedup"] - 39.121) < 1e-3
    assert payload["iris_xe_gpu"]["tinyzoe_k_band_q15"] == 12453
    assert payload["iris_xe_gpu"]["tinyzoe_m2_per_term_q15"] == 17588
    assert payload["seal"]["sealed_files_verified"] == 6

    mod = _load_verifier()
    assert mod.verify_all()["status"] == "PASS"


def test_entry051_sha384sums_cli_and_zero_leaks() -> None:
    res = subprocess.run(
        ["sha384sum", "-c", "SHA384SUMS.txt"],
        cwd=str(ENTRY_DIR),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "README.md: OK" in res.stdout
    assert "evidence/iris_xe_gpu_benchmark.json: OK" in res.stdout
    assert "evidence/iris_xe_glyph_comparison.png: OK" in res.stdout

    for rel in (
        "README.md",
        "evidence/sympy_proof_certificate.json",
        "evidence/verification_report.json",
        "evidence/iris_xe_gpu_benchmark.json",
    ):
        raw = (ENTRY_DIR / rel).read_text(encoding="utf-8")
        assert not _LEAK_RE.search(raw), f"Leak or em dash found in {rel}"


def test_entry051_constitutional_invariants() -> None:
    expected = {
        "advisory_only": True,
        "clinical_action_authorized": False,
        "cure_claim": False,
        "wet_lab_validation_required": True,
        "sentience_claimed": False,
        "zoe_clone_claimed": False,
        "l5_agi_qualified": False,
    }
    for name in (
        "sympy_proof_certificate.json",
        "verification_report.json",
        "iris_xe_gpu_benchmark.json",
    ):
        doc = json.loads((ENTRY_DIR / "evidence" / name).read_text(encoding="utf-8"))
        assert doc["constitutional_invariants"] == expected, name
