"""Suite 06: CLI Subcommands, Input Validation, and Adversarial Error Handling."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

from zoe_mode import evaluate_zoe_mode

REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env_py = sys.executable
    return subprocess.run(
        [env_py, "-m", "zoe_mode.cli", *args],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": REPO_SRC, "PATH": "/usr/bin:/bin"},
        check=False,
    )


class Test06CliAndErrorHandling(unittest.TestCase):
    def test_cli_status_json(self) -> None:
        proc = _run_cli("status", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["mode"], "zoe-mode")
        self.assertTrue(data["constitutional"]["advisory_only"])

    def test_cli_observe_json_all_gates(self) -> None:
        # GATHER_MORE
        p1 = _run_cli("observe", "--options", '{"a":0.4,"b":0.35,"c":0.25}', "--tau", "0.12", "--json")
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(json.loads(p1.stdout)["decision_gate"]["action"], "GATHER_MORE")

        # ABSTAIN
        p2 = _run_cli("observe", "--options", '{"a":0.1,"b":0.1,"c":0.1,"d":0.1,"e":0.1,"f":0.1,"g":0.1,"h":0.1,"i":0.1,"j":0.1}', "--tau", "0.12", "--json")
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertEqual(json.loads(p2.stdout)["decision_gate"]["action"], "ABSTAIN")

        # ANSWER
        p3 = _run_cli("observe", "--options", '{"w":0.95,"a":0.05}', "--tau", "0.12", "--json")
        self.assertEqual(p3.returncode, 0, p3.stderr)
        self.assertEqual(json.loads(p3.stdout)["decision_gate"]["action"], "ANSWER")

        # OPEN-BOUNDARY
        p4 = _run_cli("observe", "--options", '{"w":0.95,"a":0.05}', "--tau", "0.12", "--open-boundary", "--json")
        self.assertEqual(p4.returncode, 0, p4.stderr)
        self.assertEqual(json.loads(p4.stdout)["decision_gate"]["action"], "GATHER_MORE")

    def test_rejects_invalid_tau_boundaries(self) -> None:
        for bad_tau in (0.0, -0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                evaluate_zoe_mode({"a": 0.5, "b": 0.5}, tau=bad_tau)

    def test_rejects_negative_nan_inf_or_bool_scores(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": -0.1, "b": 1.1}, tau=0.1)
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": math.nan, "b": 0.5}, tau=0.1)
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": math.inf, "b": 0.5}, tau=0.1)
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": True, "b": 0.5}, tau=0.1)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": 0.0, "b": 0.0}, tau=0.1)

    def test_rejects_invalid_probabilities_when_already_probabilities_true(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_zoe_mode({"a": 0.5, "b": 0.2}, tau=0.1, already_probabilities=True)

    def test_cli_returns_nonzero_on_malformed_json(self) -> None:
        proc = _run_cli("observe", "--options", "{not_json", "--tau", "0.12")
        self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
