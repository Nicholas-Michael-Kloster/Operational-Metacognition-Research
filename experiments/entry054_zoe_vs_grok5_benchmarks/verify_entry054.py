#!/usr/bin/env python3
"""Deterministic 0-token verifier for OMR Entry 054 (Zoe vs. Grok 5 Beta & Frontier AI Labs)."""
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
    prereg = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))

    # Hygiene: zero U+2014 em dashes
    assert "\u2014" not in readme, "em dash in README.md"
    assert "\u2014" not in prereg, "em dash in PREREGISTRATION.md"
    assert "\u2014" not in json.dumps(report), "em dash in report.json"

    # Constitutional invariants
    c = report["constitutional"]
    assert c["advisory_only"] is True
    assert c["clinical_action_authorized"] is False
    assert c["cure_claim"] is False
    assert c["wet_lab_validation_required"] is True
    assert c["sentience_claimed"] is False
    assert c["zoe_clone_claimed"] is False
    assert c["l5_agi_qualified"] is False

    # Complete 22-benchmark Grok 5 Beta coverage ledger
    assert len(report["grok5_22_benchmark_ledger"]) == 22

    # Track 1 AA-Omniscience v1.1 exact checks
    t1 = report["track1_aa_omniscience_v1_1"]
    assert t1["n_questions"] == 300
    raw = t1["arms"]["solo_zoe_google_gemma3"]
    gate = t1["arms"]["zoe_brain_metacog_gate"]
    hive3 = t1["arms"]["zoe_bio_helix_hive_3of4"]
    hive4 = t1["arms"]["zoe_bio_helix_hive_4of4"]
    assert gate["omniscience_index"] - raw["omniscience_index"] > 50.0
    assert hive3["omniscience_index"] - raw["omniscience_index"] > 60.0
    assert hive3["hallucination_rate_pct"] < 6.1  # beats Grok 5 Beta 6.10%
    assert hive4["hallucination_rate_pct"] < 2.0
    h3_mc = t1["paired_statistics"]["zoe_bio_helix_hive_3of4_vs_zoe_raw"]["hallucination_mcnemar"]
    assert math.isclose(h3_mc["exact_p"], _mcnemar_exact(h3_mc["fixed"], h3_mc["added"]), rel_tol=1e-9)

    # Audit JSONL integrity: exactly 300 questions
    audit_lines = [l for l in (ROOT / "aa_omniscience_v1_1_full_audit.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(audit_lines) == 300

    # Tracks 2-6 structural & honest bounds checks
    assert report["track2_automationbench_v1_5"]["n_tasks"] == 24
    assert report["track2_automationbench_v1_5"]["tasks_passed"] == 1
    assert report["track3_terminal_bench_docker"]["n_tasks"] == 10
    assert report["track3_terminal_bench_docker"]["tasks_passed"] == 3
    assert report["track4_latchbio_spatialbench"]["n_tasks"] == 7
    assert report["track4_latchbio_spatialbench"]["tasks_passed"] == 0
    assert report["track5_dayjob_gdppdf_critpt_swe_rsi"]["dayjob_finance"]["total_criteria"] == 152
    assert report["track5_dayjob_gdppdf_critpt_swe_rsi"]["gdp_pdf_v1_1"]["total_criteria"] == 33
    assert report["track5_dayjob_gdppdf_critpt_swe_rsi"]["swe_marathon_v1_2"]["passed"] is False
    assert report["track5_dayjob_gdppdf_critpt_swe_rsi"]["frontier_rsi_v1_2"]["status"] == "HARDWARE_BLOCKED_H100_REQUIRED"

    t6 = report["track6_classic_frontier_labs"]
    assert len(t6) == 9
    assert t6["arc_challenge"]["raw_acc_pct"] == 84.0
    assert t6["mbpp_50"]["pass_at_1_pct"] == 72.0
    assert t6["gsm8k"]["acc_pct"] == 70.0
    assert t6["humaneval_50"]["pass_at_1_pct"] == 64.0
    assert t6["ifeval"]["prompt_strict_acc_pct"] == 54.0
    assert t6["aime_2025"]["acc_pct"] == 0.0

    print(
        json.dumps(
            {
                "ok": True,
                "entry": report["entry"],
                "total_live_evaluations": report["total_live_evaluations"],
                "aa_omniscience_hive3_hall_pct": hive3["hallucination_rate_pct"],
                "aa_omniscience_hive4_hall_pct": hive4["hallucination_rate_pct"],
                "terminal_bench_docker_pass_pct": report["track3_terminal_bench_docker"]["pass_rate_pct"],
                "arc_challenge_pct": t6["arc_challenge"]["raw_acc_pct"],
                "mbpp_pct": t6["mbpp_50"]["pass_at_1_pct"],
                "gsm8k_pct": t6["gsm8k"]["acc_pct"],
                "humaneval_pct": t6["humaneval_50"]["pass_at_1_pct"],
                "constitutional_ok": True,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
