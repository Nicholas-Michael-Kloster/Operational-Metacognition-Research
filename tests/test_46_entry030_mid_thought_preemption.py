"""Forensic reproducibility & SymPy proof tests for Entry 030 (Mid-Thought Abort Switch)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zoe_mode import canonical_sha384

PROOF_RECEIPT = REPO_ROOT / "evidence" / "entry030_mid_thought_preemption_proofs_v1.json"
REPORT_RECEIPT = REPO_ROOT / "evidence" / "entry030_mid_thought_preemption_report_v1.json"
TELEM_FILE = REPO_ROOT / "evidence" / "entry030_mid_thought_preemption_telemetry_v1.jsonl"
PREREG_FILE = REPO_ROOT / "experiments" / "entry030_mid_thought_preemption" / "PREREGISTRATION.md"
TRACK_C_FILE = REPO_ROOT / "benchmarks" / "entry030_doomed_spiral_20_v1.jsonl"


def _verify_sha384(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    saved = doc["receipt_sha384"]
    comp = canonical_sha384({k: v for k, v in doc.items() if k != "receipt_sha384"})
    assert comp == saved, f"SHA-384 mismatch in {path.name}"
    return doc


def test_entry030_preregistration_and_track_c_exist() -> None:
    assert PREREG_FILE.is_file()
    assert "\u2014" not in PREREG_FILE.read_text(encoding="utf-8")
    rows = [json.loads(ln) for ln in TRACK_C_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 20
    assert sum(1 for r in rows if "INC" in r["item_id"]) == 10
    assert sum(1 for r in rows if "UND" in r["item_id"]) == 10


def test_entry030_sympy_proofs_53_to_55_zero_residual() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "proofs" / "verify_entry030_mid_thought_preemption_v1.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    doc = _verify_sha384(PROOF_RECEIPT)
    assert doc["all_zero_residual_verified"] is True
    assert doc["cumulative_omr_sympy_proofs"] == 55
    assert len(doc["theorems"]) == 3
    assert all(t["verified"] for t in doc["theorems"])
    assert doc["bisimulation"]["full_states"] == 5
    assert doc["bisimulation"]["quotient_states"] == 3
    assert doc["flawed_zero_streak_commit"]["all_safe"] is False
    assert doc["flawed_zero_delay_feedback"]["all_safe"] is False


def test_entry030_report_recomputes_identically_from_raw_telemetry() -> None:
    import statistics

    assert TELEM_FILE.is_file()
    assert REPORT_RECEIPT.is_file()
    sealed = _verify_sha384(REPORT_RECEIPT)
    assert "\u2014" not in REPORT_RECEIPT.read_text(encoding="utf-8")

    raw_rows = [json.loads(ln) for ln in TELEM_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    primary_rows = [r for r in raw_rows if r.get("slice") == "primary_240"]
    live_rows = [r for r in raw_rows if r.get("slice") == "live_wallclock_24"]
    transfer_rows = [r for r in raw_rows if r.get("slice") == "transfer_14b_16"]
    assert len(primary_rows) == 240
    assert len(live_rows) == 24
    assert len(transfer_rows) == 16

    ab_rows = [r for r in primary_rows if r.get("track") != "track_c_doomed_spiral"]
    assert len(ab_rows) == 180
    p0_acc_raw = round(sum(int(bool(r["p0_correct"])) for r in ab_rows) / len(ab_rows), 4)
    p0_tok_raw = round(statistics.fmean(int(r["think_tokens_full"]) for r in ab_rows), 2)
    assert abs(p0_acc_raw - float(sealed["pooled_track_ab"]["p0_full"]["accuracy"])) < 1e-4
    assert abs(p0_tok_raw - float(sealed["pooled_track_ab"]["p0_full"]["mean_tokens"])) < 0.02

    # When sibling LLM-Research-Dashboard (`caustic.cot_preempt`) is present locally,
    # also verify exact full-report receipt_sha384 recomputation via analyze_all.
    gem_src = REPO_ROOT.parent / "LLM-Research-Dashboard" / "src"
    if gem_src.is_dir():
        if str(gem_src) not in sys.path:
            sys.path.insert(0, str(gem_src))
        # Ensure sibling checkout wins over any older installed caustic package
        sys.modules.pop("caustic", None)
        sys.modules.pop("caustic.cot_preempt", None)
        sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry030_mid_thought_preemption"))
        try:
            from run_entry030_mid_thought_preemption import analyze_all

            recomp = analyze_all(raw_rows)
            assert recomp["receipt_sha384"] == sealed["receipt_sha384"]
        except ModuleNotFoundError:
            pass

    assert sealed["pooled_track_ab"]["n_trajectories"] == 180
    assert sealed["pooled_track_ab"]["p3_halbwachs"]["thm54_empirical_residual"] == 0.0
    assert sealed["transfer_14b"]["n_total"] == 16
    assert sealed["live_wallclock_24"]["n_runs"] == 24
