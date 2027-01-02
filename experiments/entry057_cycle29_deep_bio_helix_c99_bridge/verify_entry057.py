#!/usr/bin/env python3
"""Deterministic 0-token verifier for OMR Entry 057 (Cycle 29/30+ Deep Bio-Helix & C99 Bridge)."""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / float(2**n))


def main() -> int:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))

    assert "\u2014" not in readme, "em dash in README.md"
    assert "\u2014" not in json.dumps(report), "em dash in report.json"

    c = report["constitutional"]
    assert c["advisory_only"] is True
    assert c["clinical_action_authorized"] is False
    assert c["cure_claim"] is False
    assert c["wet_lab_validation_required"] is True
    assert c["sentience_claimed"] is False
    assert c["zoe_clone_claimed"] is False
    assert c["l5_agi_qualified"] is False

    t05 = report["track_a_05b_d896"]
    assert t05["d_model"] == 896 and t05["radices"] == [8, 8, 14]
    assert t05["l0_germline_sha384_match"] is True
    assert t05["waddington_l4"]["correct"] == 41 and t05["l0_baseline"]["correct"] == 23
    assert t05["waddington_l4"]["q3_worst_drop_pp"] == 0.0
    assert t05["no_waddington_l4"]["q3_worst_drop_pp"] == 18.33
    assert math.isclose(t05["waddington_l4"]["mcnemar_vs_l0"]["exact_p"], _mcnemar_exact(31, 13), rel_tol=1e-9)
    b05 = t05["c99_bridge_gate1"]
    assert b05["avx512_threads_8_tok_per_sec"] >= 30000.0
    assert b05["avx512_threads_8_speedup_vs_ref_x"] >= 30.0
    assert b05["avx512_vs_scalar_crc32c_exact_match"] is True
    assert b05["tamper_rejected_ok"] is True

    t15 = report["track_a_15b_coder_d1536"]
    assert t15["d_model"] == 1536 and t15["radices"] == [8, 8, 8, 3]
    assert t15["l0_germline_sha384_match"] is True
    assert t15["waddington_l4"]["correct"] == 44 and t15["waddington_l4"]["ece"] == 0.0454
    assert t15["waddington_l4"]["max_layer_norm_ratio_eval"] == 1.0
    assert t15["matched_lora_l4"]["ece"] == 0.1398 and t15["matched_lora_l4"]["max_layer_norm_ratio_eval"] > 1.38
    b15 = t15["c99_bridge_gate1"]
    assert b15["avx512_threads_8_tok_per_sec"] >= 30000.0
    assert b15["avx512_threads_8_speedup_vs_ref_x"] >= 30.0
    assert b15["rel_l2_err"] < 1e-6
    assert b15["avx512_vs_scalar_crc32c_exact_match"] is True
    assert b15["tamper_rejected_ok"] is True

    he = report["track_b_coding_hive"]["humaneval_50"]
    assert he["n"] == 50 and he["differential_fuzzing_hive_hid"] == 44
    assert he["oracle_4vendor_union_hid"] == 48
    assert he["f21_leaks_rescued"] == 2 and he["f22_homogeneous_self_fuzz_caught"] == 0
    assert he["frtm_round_savings_pct"] == 60.67
    sig_count = 0
    for fam, d in he["mcnemar_diff_hive_vs_0shot_p"].items():
        expected_p = _mcnemar_exact(d["wins"], d["losses"])
        assert math.isclose(d["exact_p"], expected_p, rel_tol=1e-9), f"McNemar mismatch on {fam}"
        if expected_p < 0.05:
            sig_count += 1
    assert sig_count == 3

    c60 = report["track_b_coding_hive"]["hard_code_60_strong_roster"]
    assert c60["n"] == 12 and c60["differential_fuzzing_hive_hid"] == 4
    assert c60["cycle28_baseline_hid"] == 1 and c60["f21_leaks_rescued"] == 1
    assert c60["f22_homogeneous_self_fuzz_caught"] == 0

    sp = report["sympy_proofs"]
    assert sp["b37_b60_passed"] == 24 and sp["b37_b60_total"] == 24
    assert sp["cumulative_b1_b60_passed"] == 60 and sp["cumulative_b1_b60_total"] == 60
    assert sp["symbolic_residual"] == 0
    assert sp["counterexamples_proved"] == ["F19", "F20", "F20b", "F21", "F22"]

    print(
        json.dumps(
            {
                "ok": True,
                "entry": report["entry"],
                "c99_05b_tok_s": b05["avx512_threads_8_tok_per_sec"],
                "c99_15b_tok_s": b15["avx512_threads_8_tok_per_sec"],
                "humaneval_hive": f"{he['differential_fuzzing_hive_hid']}/{he['n']}",
                "code60_strong_hive": f"{c60['differential_fuzzing_hive_hid']}/{c60['n']}",
                "sympy_b37_b60": f"{sp['b37_b60_passed']}/{sp['b37_b60_total']}",
                "cumulative_b1_b60": f"{sp['cumulative_b1_b60_passed']}/{sp['cumulative_b1_b60_total']}",
                "constitutional_ok": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
