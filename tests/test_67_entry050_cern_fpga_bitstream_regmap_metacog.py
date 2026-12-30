"""Entry 050 integrity, proof-receipt, hypothesis, and zero-leak tests."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PROOFS_PATH = REPO_ROOT / "evidence" / "entry050_cern_fpga_bitstream_regmap_proofs_v1.json"
REPORT_PATH = REPO_ROOT / "evidence" / "entry050_cern_fpga_bitstream_regmap_report_v1.json"
TELEM_PATH = REPO_ROOT / "evidence" / "entry050_cern_fpga_bitstream_regmap_telemetry_v1.jsonl"
FIG_H = REPO_ROOT / "figures" / "entry050_silicon_aperture_halbwachs.png"
FIG_S = REPO_ROOT / "figures" / "entry050_cern_fpga_regmap_scorecard.png"

_LEAK_RE = re.compile(r"(/home/|/media/|/users/|@cern\.ch|\.ac\.uk|\u2014)", re.IGNORECASE)


def _sha384(obj: object) -> str:
    return hashlib.sha384(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")).hexdigest()


def test_entry050_proofs_sha384_and_zero_residual() -> None:
    doc = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))
    assert _sha384({k: v for k, v in doc.items() if k != "proofs_sha384"}) == doc["proofs_sha384"]
    assert doc["all_zero_residual"] is True
    assert [t["id"] for t in doc["theorems"]] == ["THM-97", "THM-98", "THM-99"]
    assert all(t["all_zero_residual"] for t in doc["theorems"])
    assert int(doc["committed_cumulative_omr_proofs"]) == 96


def test_entry050_report_hypotheses_counterexamples_and_figures() -> None:
    doc = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    assert _sha384({k: v for k, v in doc.items() if k != "report_sha384"}) == doc["report_sha384"]
    assert doc["tau"] == 0.12 and doc["post_hoc_retuning_allowed"] is False
    assert len(doc["hypotheses"]) == 5
    hyps = doc["hypotheses"]
    # Honest 4/5 strict PASS: H50.1, H50.3, H50.4, H50.5 PASS; H50.2 partial (phase Fisher p=1.82e-9, rho=-0.7024 > -0.80 -> F50d)
    assert hyps["H50_1_bitstream_truncation_and_userid_monoculture"]["passed"] is True
    assert hyps["H50_2_felix_regmap_superlevel_phase_transition"]["passed"] is False
    assert hyps["H50_3_vivado_ltx_observability_aperture"]["passed"] is True
    assert hyps["H50_4_caen_ihex_checksum_vs_alias"]["passed"] is True
    assert hyps["H50_5_bcc_vhdl_longitudinal_consolidation"]["passed"] is True
    assert [c["id"] for c in doc["counterexamples"]] == ["F50a", "F50b", "F50c", "F50d"]

    bf = doc["xilinx_bitstream_fleet"]
    assert bf["total_bitstreams"] == 1387 and bf["valid_headers"] == 1387 and bf["truncated_count"] == 2
    assert bf["userid_tagged_count"] == 1329 and bf["userid_default_0xffffffff_count"] == 1329
    assert abs(float(bf["userid_monoculture_sharpness_gap"]) - 0.995457) < 1e-5

    rg = doc["felix_regmap_evolution"]
    assert rg["versions_count"] == 34 and rg["exact_single_step_transition"] is True
    assert rg["pre_v4_a3_count"] == 12 and rg["v4_plus_a2_count"] == 22

    ltx = doc["vivado_ltx_aperture"]
    assert ltx["ltx_files_count"] == 37 and ltx["total_probes"] == 1561 and ltx["total_probe_bits"] == 5479
    assert ltx["all_below_100ppm"] is True

    caen = doc["caen_ihex_integrity"]
    assert caen["ihex_files_count"] == 15 and caen["total_ihex_records"] == 55835 and caen["total_bad_checksums"] == 0
    assert len(caen["cross_folder_alias_groups"]) == 3

    bcc = doc["bcc_vhdl_lineage"]
    assert bcc["releases_count"] == 8 and bcc["theorem_15_structural_d_8"] > 0.0

    rows = [json.loads(ln) for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == int(doc["telemetry_record_count"]) and len(rows) >= 60
    assert FIG_H.is_file() and FIG_H.stat().st_size > 20_000
    assert FIG_S.is_file() and FIG_S.stat().st_size > 30_000


def test_entry050_zero_privacy_leaks_and_constitutional_invariants() -> None:
    for p in (PROOFS_PATH, REPORT_PATH, TELEM_PATH):
        raw = p.read_text(encoding="utf-8")
        assert not _LEAK_RE.search(raw), f"Leak found in {p.name}"
    doc = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    c = doc["constitutional"]
    assert c["advisory_only"] is True and c["clinical_action_authorized"] is False
    assert c["cure_claim"] is False and c["wet_lab_validation_required"] is True
    assert c["sentience_claimed"] is False and c["zoe_clone_claimed"] is False and c["l5_agi_qualified"] is False
