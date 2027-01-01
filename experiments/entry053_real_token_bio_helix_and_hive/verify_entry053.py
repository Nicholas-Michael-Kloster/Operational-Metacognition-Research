#!/usr/bin/env python3
"""Deterministic 0-token verifier for OMR Entry 053 (Cycle 28 Real-Token Bio-Helix & 4-Vendor Hive)."""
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

    ta = report["track_a_real_token_qwen25_05b"]
    assert ta["overlap_n"] == 0
    assert ta["l0_germline_zero_drift_ok"] is True
    assert ta["live_hook_logit_max_abs_err"] < 1e-4
    bh = ta["bio_helix_full"]
    assert bh["correct"] > ta["matched_lora_r29"]["correct"]
    assert bh["correct"] > ta["matched_kronecker_f19"]["correct"]
    assert bh["ood_mean_djs"] < ta["matched_lora_r29"]["ood_mean_djs"]
    assert bh["mean_pos_cosine"] < ta["bio_helix_unreg_f20"]["mean_pos_cosine"] / 1000.0
    assert math.isclose(bh["mcnemar_vs_l0"]["exact_p"], _mcnemar_exact(32, 11), rel_tol=1e-9)

    tb = report["track_b_live_4vendor_hive"]
    mp = tb["mmlu_pro_10choice"]
    assert mp["bio_helix_hive_acc"] > max(mp["solo_accs"].values())
    assert mp["q3_knockout_min_acc"] > max(mp["solo_accs"].values())
    assert mp["f20_5clone_swamp_inhib_acc"] > mp["f20_5clone_swamp_naive_acc"]
    assert mp["pure_self_frtm_f21_calm_errors"] == 19
    assert math.isclose(mp["bio_helix_hive_mcnemar_vs_zoe"]["exact_p"], _mcnemar_exact(6, 0), rel_tol=1e-9)

    hc = tb["hard_executable_code"]
    assert hc["bio_helix_hive_hidden_pass"] == hc["oracle_4family_union_hidden_pass"] == 1
    assert hc["f21_honest_public_pass_hidden_fail_gap"] == 2

    print(
        json.dumps(
            {
                "ok": True,
                "entry": report["entry"],
                "track_a_bio_helix_unseen_acc": bh["accuracy"],
                "track_b_mmlu_pro_hive_acc": mp["bio_helix_hive_acc"],
                "track_b_mcnemar_vs_zoe_p": mp["bio_helix_hive_mcnemar_vs_zoe"]["exact_p"],
                "track_b_5clone_swamp_inhib_acc": mp["f20_5clone_swamp_inhib_acc"],
                "constitutional_ok": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
