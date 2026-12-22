#!/usr/bin/env python3
"""Zero-token CLI inspector for the Zoe Mode cross-model scientific ledger and blind THM-15 D_K study."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEDGER = REPO_ROOT / "evidence" / "cross_model_experiment_ledger.jsonl"
DEFAULT_STUDY = REPO_ROOT / "evidence" / "blind_multifamily_thm15_dk_study.json"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect Zoe Mode cross-model experiment ledger and blind 6-family THM-15 study."
    )
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER, help="Path to JSONL ledger.")
    parser.add_argument("--study", type=Path, default=DEFAULT_STUDY, help="Path to blind D_K study JSON.")
    parser.add_argument("--json", action="store_true", help="Emit summary JSON instead of ASCII table.")
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.ledger.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    study = json.loads(args.study.read_text(encoding="utf-8"))

    if args.json:
        summary = {
            "ledger_records": len(rows),
            "experiment_runs": sum(1 for r in rows if r.get("event") == "experiment_run"),
            "tool_gap_repairs": sum(1 for r in rows if r.get("event") == "tool_gap_repair"),
            "gates_observed": sorted({
                r["decision_gate"] for r in rows if r.get("decision_gate")
            }),
            "blind_study_models": study["models_evaluated"],
            "thm15_kloster_jensen_dk": study["thm15_kloster_jensen_dk"],
            "within_family_control_dk": study["within_family_shared_context_control"]["thm15_dk"],
            "cross_vs_within_dk_ratio": study["cross_vs_within_dk_ratio"],
            "cheung_cochran_Q": study["cheung_masem_pooling"]["cochran_Q"],
            "cheung_i_squared": study["cheung_masem_pooling"]["i_squared"],
            "bundle_sha384": study["bundle_sha384"],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    print(f"Ledger: {args.ledger} ({len(rows)} records)")
    header = (
        f"{'#':>2} | {'Event':<15} | {'Model':<26} | {'Experiment ID':<38} | "
        f"{'Gate':<11} | {'A_tau':>5} | {'M4^(1/4)':>10} | {'K_band':>8}"
    )
    print(header)
    print("-" * len(header))
    for idx, r in enumerate(rows, 1):
        m = r.get("metrics", {})
        model_short = str(r.get("model_label", "-"))[:26]
        exp_short = str(r.get("experiment_id", r.get("event", "-")))[:38]
        print(
            f"{idx:2d} | {str(r.get('event', '-')):<15} | {model_short:<26} | {exp_short:<38} | "
            f"{str(r.get('decision_gate', '-')):<11} | {str(m.get('a_tau', '-')):>5} | "
            f"{str(m.get('m4_root_phi4', '-')):>10} | {str(m.get('k_band_lipschitz_norm', '-')):>8}"
        )

    print(
        f"\nBlind 6-Family Study: D_K={study['thm15_kloster_jensen_dk']:.6f} "
        f"(vs within-family D_K={study['within_family_shared_context_control']['thm15_dk']:.6f}, "
        f"ratio={study['cross_vs_within_dk_ratio']:.1f}x) | "
        f"Cochran Q={study['cheung_masem_pooling']['cochran_Q']:.4f} | "
        f"I^2={study['cheung_masem_pooling']['i_squared']:.4%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
