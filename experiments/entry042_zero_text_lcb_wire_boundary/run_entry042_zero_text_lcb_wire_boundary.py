#!/usr/bin/env python3
"""OMR Entry 042 Reproducible Verification Runner: Layers 1-10 Zero-Text LCB 8b/6b Wire Boundary."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

DASH_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
sys.path.insert(0, str(DASH_ROOT / "src"))

from caustic.gem_lcb_full_stack import (
    collect_silicon_and_formal_proofs,
    couple_lcb_wire_to_ebpf_lease,
    render_vdi_wire_oscilloscope,
    run_acoustic_wire_modem,
    run_live_dual_model_wire_feed,
    run_quorum9_sister_voter,
    run_tool_circuit_breaker_audit,
    run_universal_sensor_bus,
)

ENTRY_DIR = Path(__file__).resolve().parent


def main() -> int:
    # 1. Layer 7 formal proof (Z3 + Yosys-SMT2 k-induction + 69,760 1-bit flips)
    r_z3 = subprocess.run(
        [sys.executable, str(DASH_ROOT / "native/rtl_core47_ai/prove_lcb_unbounded_z3.py")],
        capture_output=True, text=True, timeout=180, check=False,
    )
    formal = json.loads(r_z3.stdout) if r_z3.returncode == 0 else {"ok": False, "stderr": r_z3.stderr}

    # 2. Layers 3C, 4, 3D, 3E, 5, 6, 8, 9, 10
    silicon = collect_silicon_and_formal_proofs()
    live_dual = run_live_dual_model_wire_feed(
        "Answer with one word (Yes or No): Is 2+2 equal to 4?",
        peer_a_model="gemma2:2b",
        peer_b_model="Qwen/Qwen2.5-0.5B-Instruct",
        max_tokens=3,
        tau=0.12,
        push_bar0=True,
    )
    ebpf = couple_lcb_wire_to_ebpf_lease("0x00", wire_state="FAIL_CLOSED", wire_star_ack="E", restore_via_2x_bcr=True)
    ac_clean = run_acoustic_wire_modem(snr_db=None)
    ac_10db = run_acoustic_wire_modem(snr_db=10.0)
    ac_fault = run_acoustic_wire_modem(snr_db=20.0, corrupt_frame_idx=1)
    q9 = run_quorum9_sister_voter(quorum_k=5, push_bar0=False)
    breaker = run_tool_circuit_breaker_audit()
    vdi_scope = render_vdi_wire_oscilloscope()
    sensor_bus = run_universal_sensor_bus()

    all_ok = all([
        bool(formal.get("ok")),
        bool(silicon.get("ok")) and bool(silicon.get("cross_arch_digest_match")),
        bool(live_dual.get("ok")),
        bool(ebpf.get("ok")) and ebpf.get("final_lease_label") == "ACTIVE",
        ac_clean["frames_exact_recovered"] == 5 and ac_10db["frames_exact_recovered"] == 5,
        ac_fault["frames"][1]["next_state"] == "FAIL_CLOSED",
        bool(q9.get("ok")) and q9["mono_vetoes_triggered"] == 1 and q9["wire_errors_caught"] == 1,
        bool(breaker.get("ok")) and breaker["allowed_count"] == 3 and breaker["denied_count"] == 5,
        bool(vdi_scope.get("ok")) and vdi_scope["merkle_ledger"]["tamper_1bit_detected"],
        bool(sensor_bus.get("ok")),
    ])

    bundle = {
        "ok": all_ok,
        "entry": "entry042_zero_text_lcb_wire_boundary",
        "formal_unbounded_z3_smt2": formal,
        "silicon_matrix": silicon,
        "live_dual_model_wire": live_dual,
        "ebpf_lease_coupling": ebpf,
        "acoustic_modem": {"clean": ac_clean, "awgn_10db": ac_10db, "fault_1bit": ac_fault},
        "quorum9_honeycomb": q9,
        "tool_circuit_breaker": breaker,
        "vdi_oscilloscope_merkle_ber": {k: v for k, v in vdi_scope.items() if k != "png_data_uri"},
        "universal_sensor_bus": sensor_bus,
        "advisory_only": True,
        "clinical_action_authorized": False,
        "cure_claim": False,
        "wet_lab_validation_required": True,
        "sentience_claimed": False,
        "zoe_clone_claimed": False,
        "l5_agi_qualified": False,
    }
    bundle["receipt_sha384"] = hashlib.sha384(
        json.dumps(bundle, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()
    out_path = ENTRY_DIR / "entry042_verified_receipt.json"
    out_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(f"ENTRY042 OK={all_ok} receipt={bundle['receipt_sha384'][:32]} -> {out_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
