"""Offline deterministic unit tests for Entry 027 Non-MCQ Free-Form Benchmark (GSM8K + HumanEval)."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = REPO_ROOT / "experiments" / "entry027_non_mcq_freeform"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_entry027_non_mcq_freeform as e27  # noqa: E402


class TestEntry027NonMcqFreeform(unittest.TestCase):
    def test_gsm8k_rational_extraction_and_grading(self) -> None:
        self.assertEqual(e27.extract_gsm8k_answer("Step 1... #### $1,250.00")[0], "1250")
        self.assertEqual(e27.extract_gsm8k_answer("We get \\boxed{-42}.")[0], "-42")
        self.assertEqual(e27.extract_gsm8k_answer("Final answer: 3/4")[0], "3/4")
        self.assertTrue(e27.gsm8k_is_correct("1250", "1,250.00"))
        self.assertTrue(e27.gsm8k_is_correct("3/4", "0.75"))
        self.assertFalse(e27.gsm8k_is_correct("18", "19"))
        self.assertFalse(e27.gsm8k_is_correct(None, "18"))

    def test_humaneval_extraction_docstring_probes_and_sandbox(self) -> None:
        prompt = (
            "from typing import List\n\n"
            "def add_one(xs: List[int]) -> List[int]:\n"
            '    """Return list with 1 added to each element.\n'
            "    >>> add_one([1, 2])\n"
            "    [2, 3]\n"
            "    >>> add_one([])\n"
            "    []\n"
            '    """\n'
        )
        test_code = "def check(candidate):\n    assert candidate([1, 2]) == [2, 3]\n    assert candidate([-1]) == [0]\n"

        probes = e27.extract_docstring_probes(prompt, "add_one")
        self.assertEqual(probes, ["add_one([1, 2])", "add_one([])"])

        good_code = e27.extract_python_solution("```python\ndef add_one(xs: List[int]) -> List[int]:\n    return [x + 1 for x in xs]\n```", prompt, "add_one")
        self.assertIn("from typing import List", good_code)
        probe_ok = e27.run_humaneval_docstring_probes(good_code, "add_one", probes)
        self.assertTrue(probe_ok["syntax_ok"])
        self.assertEqual(probe_ok["ok_probes"], 2)
        self.assertTrue(e27.grade_humaneval_hidden_tests(good_code, test_code, "add_one")["passed"])

        bad_code = e27.extract_python_solution("    return xs", prompt, "add_one")
        self.assertFalse(e27.grade_humaneval_hidden_tests(bad_code, test_code, "add_one")["passed"])

        syntax_err = e27.extract_python_solution("def add_one(xs:\n    return", prompt, "add_one")
        probe_bad = e27.run_humaneval_docstring_probes(syntax_err, "add_one", probes)
        self.assertFalse(probe_bad["syntax_ok"])

        inf_loop = e27.extract_python_solution("def add_one(xs):\n    while True: pass", prompt, "add_one")
        res_to = e27.grade_humaneval_hidden_tests(inf_loop, test_code, "add_one", timeout_s=1.0)
        self.assertFalse(res_to["passed"])
        self.assertEqual(res_to["reason"], "TimeoutExpired")

    def test_freeform_vpin_and_selective_risk(self) -> None:
        v_agree = e27.compute_freeform_vpin("42", ["42", "42", "42"])
        self.assertEqual(v_agree["vpin"], 0.0)
        self.assertEqual(v_agree["a_tau"], 1)

        v_disagree = e27.compute_freeform_vpin("41", ["42", "42", "42"])
        self.assertEqual(v_disagree["vpin"], 1.0)
        self.assertEqual(v_disagree["scout_majority_key"], "42")
        self.assertEqual(v_disagree["scout_majority_count"], 3)

        v_syn = e27.compute_freeform_vpin("SYNTAX_ERR:SyntaxError", ["OK:1", "OK:1", "OK:2"], target_syntax_ok=False)
        self.assertEqual(v_syn["vpin"], 1.0)

        sr = e27.selective_risk_at_coverage([0.0, 0.0, 0.33, 1.0], [0, 0, 0, 1], coverage=0.75)
        self.assertAlmostEqual(sr["full_risk"], 0.25)
        self.assertAlmostEqual(sr["selective_risk"], 0.0)

    def test_constitutional_and_zero_em_dash(self) -> None:
        self.assertTrue(e27.CONSTITUTIONAL["advisory_only"])
        self.assertFalse(e27.CONSTITUTIONAL["clinical_action_authorized"])
        self.assertFalse(e27.CONSTITUTIONAL["cure_claim"])
        self.assertTrue(e27.CONSTITUTIONAL["wet_lab_validation_required"])
        for fp in (
            EXP_DIR / "PREREGISTRATION.md",
            EXP_DIR / "build_entry027_non_mcq_dataset.py",
            EXP_DIR / "run_entry027_non_mcq_freeform.py",
        ):
            self.assertNotIn("\u2014", fp.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
