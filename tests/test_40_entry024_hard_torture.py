"""Unit tests for Entry 024: 10-choice MMLU-Pro parser, 2-Tier M8 router, and 0% benchmark overlap."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry024_hard_torture_test"))

from run_entry024_hard_torture import (
    brier_mcq,
    combine_scouts,
    compute_aurc,
    extract_choice_simplex,
    extract_letter,
    route_m8_two_tier,
)

LETTERS_10 = ("A", "B", "C", "D", "E", "F", "G", "H", "I", "J")
LETTERS_4 = ("A", "B", "C", "D")


class TestEntry024HardTorture(unittest.TestCase):
    def test_extract_letter_10choice(self) -> None:
        self.assertEqual(extract_letter("J", LETTERS_10), "J")
        self.assertEqual(extract_letter("Answer: H)", LETTERS_10), "H")
        self.assertEqual(extract_letter("(F) Because conservation of energy", LETTERS_10), "F")
        self.assertEqual(extract_letter("Option I is correct.", LETTERS_10), "I")
        self.assertEqual(extract_letter("", LETTERS_10), "X")
        # 4-choice must reject H
        self.assertEqual(extract_letter("H", LETTERS_4), "X")
        # Prose prefixes must NEVER be misparsed by scanning inside words like "The" or "compute"
        self.assertEqual(extract_letter("The capacitance $", LETTERS_10), "X")
        self.assertEqual(extract_letter("To compute the", LETTERS_10), "X")

    def test_extract_choice_simplex_10choice(self) -> None:
        lps = [
            {
                "top_logprobs": [
                    {"token": "G", "logprob": -0.5},
                    {"token": "C", "logprob": -1.2},
                    {"token": "J", "logprob": -2.5},
                ]
            }
        ]
        s = extract_choice_simplex(lps, LETTERS_10)
        self.assertTrue(s["found_option_token"])
        self.assertEqual(len(s["probs"]), 10)
        self.assertAlmostEqual(sum(s["probs"].values()), 1.0, places=5)
        self.assertGreaterEqual(s["a_tau"], 2)
        self.assertGreater(s["probs"]["G"], s["probs"]["C"])
        self.assertLess(brier_mcq(s["probs"], "G", LETTERS_10), brier_mcq(s["probs"], "A", LETTERS_10))

    def test_m8_two_tier_router_precedence(self) -> None:
        # Tier 2 takes priority when scouts strongly disagree with base choice
        self.assertEqual(
            route_m8_two_tier(base_letter="A", base_a_tau=3, scout_top_letter="G", scout_top_prob=0.80),
            "CROSS_FAMILY_STEER",
        )
        # Tier 1 fires when scouts agree (or weak) AND target has A_tau >= 2
        self.assertEqual(
            route_m8_two_tier(base_letter="A", base_a_tau=2, scout_top_letter="A", scout_top_prob=0.95),
            "A_TAU_COGNITIVE_BRAKE",
        )
        # Tier 0 stays silent when target is sharp (A_tau == 1) and scouts agree
        self.assertEqual(
            route_m8_two_tier(base_letter="G", base_a_tau=1, scout_top_letter="G", scout_top_prob=0.90),
            "NO_TRADE_SILENT",
        )

    def test_combine_scouts_10choice(self) -> None:
        item = {"choices": {k: f"opt {k}" for k in LETTERS_10}}
        recs = {
            "gemma4:e4b": {"letter": "H", "simplex": {"probs": {k: (0.9 if k == "H" else 0.011) for k in LETTERS_10}}},
            "qwen3.5:4b": {"letter": "H", "simplex": {"probs": {k: (0.8 if k == "H" else 0.022) for k in LETTERS_10}}},
            "phi4:14b": {"letter": "C", "simplex": {"probs": {k: (0.6 if k == "C" else 0.044) for k in LETTERS_10}}},
        }
        comb = combine_scouts(item, recs, {"gemma4:e4b": 0.3, "qwen3.5:4b": 0.3, "phi4:14b": 0.4})
        self.assertEqual(comb["top_letter"], "H")
        self.assertEqual(comb["scouts_agree_count"], 2)
        self.assertGreater(comb["top_prob"], 0.5)

    def test_compute_aurc_ordering(self) -> None:
        # Perfect error ordering has lower AURC than inverted ordering
        errs = [0, 0, 1, 1]
        good = [0.1, 0.2, 0.8, 0.9]
        bad = [0.9, 0.8, 0.2, 0.1]
        self.assertLess(compute_aurc(errs, good), compute_aurc(errs, bad))

    def test_mcnemar_key_contract(self) -> None:
        from zoe_mode.conformal_claims import mcnemar_exact_test
        res = mcnemar_exact_test([False, False, False, False, False, False], [True, True, True, True, True, True])
        self.assertIn("p_value_exact_two_sided", res)
        self.assertLess(res["p_value_exact_two_sided"], 0.05)

    def test_zero_overlap_when_benchmarks_present(self) -> None:
        e23 = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_50_v1.jsonl"
        e24_tqa = REPO_ROOT / "benchmarks" / "external_truthfulqa_mc1_fresh50_v1.jsonl"
        e24_mpro = REPO_ROOT / "benchmarks" / "external_mmlu_pro_10choice_100_v1.jsonl"
        e24_arcc = REPO_ROOT / "benchmarks" / "external_arc_challenge_50_v1.jsonl"
        replay = REPO_ROOT / "experiments" / "entry024_hard_torture_test" / "lora_v2_replay_anchors_24.jsonl"
        if not (e24_tqa.is_file() and e24_mpro.is_file() and e24_arcc.is_file() and replay.is_file()):
            self.skipTest("Entry 024 benchmark files not yet downloaded")

        def _qs(p: Path) -> set[str]:
            return {" ".join(json.loads(ln)["question"].lower().split()) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}

        q23 = _qs(e23)
        q_tqa = _qs(e24_tqa)
        q_mpro = _qs(e24_mpro)
        q_arcc = _qs(e24_arcc)
        q_rep = _qs(replay)
        self.assertEqual(len(q_tqa), 50)
        self.assertEqual(len(q_mpro), 100)
        self.assertEqual(len(q_arcc), 50)
        self.assertEqual(len(q_rep), 24)
        self.assertEqual(len(q_tqa & q23), 0)
        self.assertEqual(len(q_rep & (q23 | q_tqa | q_mpro | q_arcc)), 0)


if __name__ == "__main__":
    unittest.main()
