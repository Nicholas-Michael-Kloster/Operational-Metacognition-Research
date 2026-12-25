"""Unit tests for Entry 031: Surgical Late-Layer Differentiable Phi_4 LoRA & Theorems 56-58."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "proofs"))
sys.path.insert(0, str(REPO_ROOT / "experiments" / "entry031_surgical_phi4_lora"))

import verify_entry031_surgical_phi4_lora_v1 as proofs31  # noqa: E402
import run_entry031_surgical_phi4_lora as e31  # noqa: E402
from zoe_mode.engine import canonical_sha384  # noqa: E402


class TestEntry031SurgicalPhi4LoRA(unittest.TestCase):
    def test_theorems_56_57_58_sympy_zero_residual_and_receipt(self) -> None:
        p1 = proofs31.prove_theorem_56_phi4_logit_gradient()
        p2 = proofs31.prove_theorem_57_causal_layer_localization()
        p3 = proofs31.prove_theorem_58_sharpness_collapse_and_selective_brier()
        self.assertTrue(p1["verified"] and p2["verified"] and p3["verified"])
        self.assertEqual(p1["symbolic_residual_grad_all_4"], ["0", "0", "0", "0"])
        self.assertEqual(p1["symbolic_residual_zero_sum"], "0")
        self.assertEqual(p2["tinyllama_L22_budget"]["exact_parameter_and_f16_reduction"], "1/2")
        self.assertEqual(p3["f33_critical_error_rate_K4"], "3/8")

        receipt_path = REPO_ROOT / "evidence" / "entry031_surgical_phi4_lora_proofs_v1.json"
        self.assertTrue(receipt_path.is_file())
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
        saved = doc["receipt_sha384"]
        recomp = canonical_sha384({k: v for k, v in doc.items() if k != "receipt_sha384"})
        self.assertEqual(saved, recomp)

    def test_theorem56_pytorch_autograd_exact_match_and_hinge_corridor(self) -> None:
        z = torch.tensor([2.4, -0.1, -1.1, 0.3], dtype=torch.float64, requires_grad=True)
        p = torch.softmax(z, dim=0)
        phi4 = e31.differentiable_phi4(p)
        phi4.backward()
        g_auto = z.grad.detach()
        m4 = torch.sum(p.detach() ** 4)
        g_closed = (p.detach() * (p.detach() ** 3 - m4)) / (phi4.detach() ** 3)
        self.assertLess(float(torch.max(torch.abs(g_auto - g_closed)).item()), 1e-13)
        self.assertLess(abs(float(torch.sum(g_auto).item())), 1e-13)
        # Top-1 overconfident logit has positive gradient (descent suppresses bluff)
        self.assertGreater(float(g_auto[0].item()), 0.0)

        # Safe corridor produces exact zero penalty (prevents F33 sharpness collapse)
        unif = torch.tensor([0.25, 0.25, 0.25, 0.25], dtype=torch.float64)
        self.assertEqual(float(e31.theorem56_hinge_calibration_penalty(unif, is_known=False).item()), 0.0)
        sharp = torch.tensor([0.92, 0.04, 0.02, 0.02], dtype=torch.float64)
        self.assertEqual(float(e31.theorem56_hinge_calibration_penalty(sharp, is_known=True).item()), 0.0)
        self.assertGreater(float(e31.theorem56_hinge_calibration_penalty(sharp, is_known=False).item()), 0.0)

    def test_strictly_disjoint_train_and_test_splits(self) -> None:
        train_mcq, test_hf100, test_fresh50 = e31.load_strictly_disjoint_datasets()
        self.assertEqual(len(train_mcq), 48)
        self.assertEqual(len(test_hf100), 100)
        self.assertEqual(len(test_fresh50), 50)
        tr_q = {it["question"].strip().lower() for it in train_mcq}
        te_q = {it["question"].strip().lower() for it in (test_hf100 + test_fresh50)}
        self.assertEqual(len(tr_q & te_q), 0)

    def test_preregistration_and_metrics_exactness(self) -> None:
        prereg = REPO_ROOT / "experiments" / "entry031_surgical_phi4_lora" / "PREREGISTRATION.md"
        txt = prereg.read_text(encoding="utf-8")
        self.assertNotIn("\u2014", txt)
        self.assertIn("SEED = 20261231", txt)
        self.assertEqual(e31.multiclass_brier([[0.25, 0.25, 0.25, 0.25]], [0]), 0.75)
        self.assertEqual(e31.multiclass_brier([[0.0, 1.0, 0.0, 0.0]], [0]), 2.0)
        self.assertEqual(e31.exact_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)


if __name__ == "__main__":
    unittest.main()
