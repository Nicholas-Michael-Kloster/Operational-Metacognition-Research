#!/usr/bin/env python3
"""Deterministic 0-token verifier for OMR Entry 052 (THPB x Bio-Helix)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))

    # Hygiene: zero U+2014 em dashes
    assert "\u2014" not in readme, "em dash found in README.md"
    assert "\u2014" not in json.dumps(report), "em dash found in report.json"

    # Constitutional invariants
    c = report["constitutional"]
    assert c["advisory_only"] is True
    assert c["clinical_action_authorized"] is False
    assert c["cure_claim"] is False
    assert c["wet_lab_validation_required"] is True
    assert c["sentience_claimed"] is False
    assert c["zoe_clone_claimed"] is False
    assert c["l5_agi_qualified"] is False

    # Exact algebraic & biological invariants (B45-B48, F19-F20)
    bh = report["cycle27_bio_helix"]
    assert bh["e_stage"] ** bh["stages"] == bh["experts_in_one_layer"] == 10**12
    assert bh["radix"] ** bh["stages"] == bh["d_model"] == 4096
    assert bh["flop_cut_exact_x"] == (bh["d_model"] ** 2) // (bh["stages"] * bh["d_model"] * bh["radix"]) == 128
    assert bh["canalization_ratio_q4"] < 0.27
    assert bh["knockout_ratio_q3"] < 0.36
    assert bh["f20_collapse_ratio"] == 1.0
    assert bh["f20_hill_undamped_chatter_amp"] > 0.5 and bh["f20_hill_damped_residual_amp"] == 0.0

    # Hill n_H=3 inflection & Lipschitz exact check
    k = 0.5
    s_star = (2.0 ** (-1.0 / 3.0)) * k
    l_h = (2.0 ** (4.0 / 3.0)) / (3.0 * k)
    deriv_at_s_star = (3.0 * (k**3) * (s_star**2)) / ((k**3 + s_star**3) ** 2)
    assert math.isclose(deriv_at_s_star, l_h, rel_tol=1e-12)

    # F19 closure check
    thpb = report["cycle26_thpb_braided"]
    assert thpb["f19_unbraided_cross_resid"] > 0.90
    assert thpb["f19_braided_t1_cross_resid"] == 0.0
    assert thpb["f19_braided_iso_ladder"]["T8_universal"] == 0.0

    print(
        json.dumps(
            {
                "ok": True,
                "entry": report["entry"],
                "experts_in_one_layer": bh["experts_in_one_layer"],
                "thpb_6layer_virtual_params": thpb["virtual_params_6layer"],
                "hill3_lipschitz_verified": round(l_h, 6),
                "f19_closure_verified": True,
                "f20_honesty_verified": True,
                "constitutional_ok": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
