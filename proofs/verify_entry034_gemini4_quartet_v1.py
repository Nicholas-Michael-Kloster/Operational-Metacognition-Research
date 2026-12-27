#!/usr/bin/env python3
"""Entry 034 Pre-Registered SymPy Proof Packet (Theorems 62-64).

Verifies three formal theorems to exact zero symbolic residual BEFORE executing
any hosted Gemini 4 Quartet (Neon, Carbon, Helium, Hydrogen) or local white-box
peer turns:

  - Theorem 62 (Cross-Tier Effort-Elasticity Invariance & Regime Breaks):
      Proves that under linear difficulty scaling T_m(e, x) = c_m(e) U_m(x),
      the log-effort elasticity eta_m(e_1, e_2; x) = log(T_m(e_2, x)/T_m(e_1, x))
      is strictly invariant to task difficulty (d eta_m / d U_m = 0), and derives
      exact non-zero partial derivatives under (i) additive floor / discrete
      step-cliff transitions (generalizing F36a) and (ii) upper-tier budget
      clipping on non-halting spiral traps (d eta_clip / d U_m = -1 / U_m < 0).

  - Theorem 63 (Same-Lineage vs. Zero-Lineage Cross-Boundary Ensemble Dominance):
      Extends P15.2 / Entry 016 by deriving both the exact unconstrained
      minimum-MSE linear predictor and the exact convex weight w* in [0, 1]
      combining a same-lineage local white-box peer U_G (e.g., gemma4:e4b) and
      a zero-lineage heterogeneous peer U_Z (e.g., qwen3.5:4b / nemotron-3-nano
      or multi-family VPIN). Proves strict R^2 gain Delta_R^2 =
      (rho_Z - rho_GZ * rho_G)^2 / (1 - rho_GZ^2) > 0 outside the exact
      correlated-lineage saturation manifold rho_Z = rho_GZ * rho_G, and proves
      exact interior convex dominance whenever |rho_G - rho_Z| < 1 - rho_GZ.

  - Theorem 64 (Selective Cross-Tier Escalation Break-Even Frontier):
      Proves the exact break-even escalation precision p_esc* = c_F /
      (Delta_gain * V_err) for cascading lighter tiers (Hydrogen / Helium) to
      frontier tiers (Carbon / Neon), derives the critical rework rate r* above
      which a retry-heavy lightweight cascade strictly loses in net cost/latency
      to direct frontier dispatch, and proves that even an oracle gate matching
      frontier error rate loses whenever lightweight error rate e_L > 1 - c_L/c_F.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "axiom": "measurement != evidence != belief update != action",
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
    "external_actions": 0,
    "tokens_used": 0,
}

OUT_RECEIPT = REPO_ROOT / "evidence" / "entry034_gemini4_quartet_proofs_v1.json"


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def verify_theorem_62_effort_elasticity_and_regime_breaks() -> dict[str, Any]:
    """Theorem 62: Linear effort-elasticity invariance, F36a floor/cliff break, and trap clip break."""
    c1, c2, b1, b2, U, B1, B2 = sp.symbols("c1 c2 b1 b2 U B1 B2", positive=True)

    # Part A: Linear scaling T(e_i, x) = c_i * U
    eta_linear = sp.simplify(sp.log((c2 * U) / (c1 * U)))
    d_eta_linear = sp.simplify(sp.diff(eta_linear, U))
    res_linear = sp.simplify(eta_linear - sp.log(c2 / c1))
    assert d_eta_linear == 0 and res_linear == 0

    # Part B: Affine overhead / discrete tier step-cliff T(e_i, x) = c_i * U + b_i
    eta_affine = sp.log((c2 * U + b2) / (c1 * U + b1))
    d_eta_affine = sp.simplify(sp.diff(eta_affine, U))
    expected_d_affine = (c2 * b1 - c1 * b2) / ((c1 * U + b1) * (c2 * U + b2))
    res_affine = sp.simplify(d_eta_affine - expected_d_affine)
    # Invariance holds iff c2/c1 == b2/b1 (i.e. b2 = b1 * c2 / c1)
    res_affine_balanced = sp.simplify(expected_d_affine.subs(b2, b1 * c2 / c1))
    assert res_affine == 0 and res_affine_balanced == 0

    # Part C: Upper-tier budget ceiling clip on non-halting spiral trap:
    # T(e_2, x) = B2 (clipped), T(e_1, x) = c1 * U (unclipped)
    eta_clip = sp.log(B2 / (c1 * U))
    d_eta_clip = sp.simplify(sp.diff(eta_clip, U))
    res_clip = sp.simplify(d_eta_clip - (-1 / U))
    # Dual saturation: T(e_2, x) = B2, T(e_1, x) = B1 -> collapses to log(B2/B1)
    eta_sat = sp.log(B2 / B1)
    res_sat = sp.simplify(sp.diff(eta_sat, U))
    assert res_clip == 0 and res_sat == 0

    return {
        "theorem": "Theorem_62_effort_elasticity_invariance_and_regime_breaks",
        "linear_elasticity_formula": str(sp.log(c2 / c1)),
        "linear_invariance_residual": str(d_eta_linear),
        "linear_identity_residual": str(res_linear),
        "affine_step_cliff_derivative": str(expected_d_affine),
        "affine_derivative_residual": str(res_affine),
        "affine_balanced_invariance_residual": str(res_affine_balanced),
        "trap_clip_derivative": str(-1 / U),
        "trap_clip_residual": str(res_clip),
        "dual_saturation_residual": str(res_sat),
        "verified": True,
    }


def verify_theorem_63_cross_boundary_ensemble_dominance() -> dict[str, Any]:
    """Theorem 63: Same-lineage U_G + zero-lineage U_Z exact R^2 gain and convex weight w*."""
    rho_G, rho_Z, rho_GZ = sp.symbols("rho_G rho_Z rho_GZ", real=True)
    a_G, a_Z, w = sp.symbols("a_G a_Z w", real=True)

    # Standardized predictors: E[Y^2]=E[U_G^2]=E[U_Z^2]=1, E[Y U_G]=rho_G, E[Y U_Z]=rho_Z, E[U_G U_Z]=rho_GZ
    mse_unconstrained = 1 - 2 * a_G * rho_G - 2 * a_Z * rho_Z + a_G**2 + a_Z**2 + 2 * a_G * a_Z * rho_GZ
    sol = sp.solve([sp.diff(mse_unconstrained, a_G), sp.diff(mse_unconstrained, a_Z)], [a_G, a_Z])
    a_G_star = sp.simplify(sol[a_G])
    a_Z_star = sp.simplify(sol[a_Z])
    expected_aG = (rho_G - rho_GZ * rho_Z) / (1 - rho_GZ**2)
    expected_aZ = (rho_Z - rho_GZ * rho_G) / (1 - rho_GZ**2)
    res_aG = sp.simplify(a_G_star - expected_aG)
    res_aZ = sp.simplify(a_Z_star - expected_aZ)

    mse_star = sp.simplify(mse_unconstrained.subs({a_G: a_G_star, a_Z: a_Z_star}))
    r2_ens = sp.simplify(1 - mse_star)
    delta_r2_over_G = sp.simplify(r2_ens - rho_G**2)
    expected_delta_r2 = (rho_Z - rho_GZ * rho_G) ** 2 / (1 - rho_GZ**2)
    res_delta_r2 = sp.simplify(delta_r2_over_G - expected_delta_r2)

    # Exact correlated-lineage saturation floor: when rho_Z = rho_GZ * rho_G, Delta_R^2 == 0
    res_saturation = sp.simplify(expected_delta_r2.subs(rho_Z, rho_GZ * rho_G))

    # Convex combination U_w = w * U_G + (1 - w) * U_Z, w in [0, 1]
    mse_convex = sp.expand(mse_unconstrained.subs({a_G: w, a_Z: 1 - w}))
    w_star = sp.simplify(sp.solve(sp.diff(mse_convex, w), w)[0])
    expected_w_star = (1 - rho_GZ + rho_G - rho_Z) / (2 * (1 - rho_GZ))
    res_w = sp.simplify(w_star - expected_w_star)

    # Second derivative d^2 MSE_convex / dw^2 = 4 * (1 - rho_GZ) > 0 for rho_GZ < 1
    d2_mse_w = sp.simplify(sp.diff(mse_convex, w, 2))
    res_d2 = sp.simplify(d2_mse_w - 4 * (1 - rho_GZ))

    # Strict MSE reduction of interior w* over same-lineage endpoint w = 1
    mse_at_1 = sp.simplify(mse_convex.subs(w, 1))
    mse_at_wstar = sp.simplify(mse_convex.subs(w, w_star))
    convex_gain = sp.simplify(mse_at_1 - mse_at_wstar)
    expected_convex_gain = (1 - rho_GZ - (rho_G - rho_Z)) ** 2 / (2 * (1 - rho_GZ))
    res_convex_gain = sp.simplify(convex_gain - expected_convex_gain)

    assert all(r == 0 for r in (res_aG, res_aZ, res_delta_r2, res_saturation, res_w, res_d2, res_convex_gain))
    return {
        "theorem": "Theorem_63_same_lineage_vs_zero_lineage_ensemble_dominance",
        "alpha_G_star_formula": str(expected_aG),
        "alpha_Z_star_formula": str(expected_aZ),
        "delta_r2_over_same_lineage_formula": str(expected_delta_r2),
        "saturation_manifold": "rho_Z = rho_GZ * rho_G => Delta_R^2 = 0",
        "convex_w_star_formula": str(expected_w_star),
        "convex_gain_over_same_lineage_formula": str(expected_convex_gain),
        "alpha_G_residual": str(res_aG),
        "alpha_Z_residual": str(res_aZ),
        "delta_r2_residual": str(res_delta_r2),
        "saturation_residual": str(res_saturation),
        "convex_w_residual": str(res_w),
        "convex_second_deriv_residual": str(res_d2),
        "convex_gain_residual": str(res_convex_gain),
        "verified": True,
    }


def verify_theorem_64_selective_escalation_breakeven() -> dict[str, Any]:
    """Theorem 64: Selective cross-tier escalation break-even precision and rework dominance frontier."""
    c_L, c_F, V_err = sp.symbols("c_L c_F V_err", positive=True)
    e_L, e_F, r, p_esc, d_gain = sp.symbols("e_L e_F r p_esc d_gain", positive=True)

    # Policy L (Light only):      J_L = c_L + e_L * V_err
    # Policy D (Direct Frontier): J_D = c_F + e_F * V_err
    # Policy S (Cascade):         J_S = c_L + r * c_F + (e_L - r * p_esc * d_gain) * V_err
    J_L = c_L + e_L * V_err
    J_D = c_F + e_F * V_err
    J_S = c_L + r * c_F + (e_L - r * p_esc * d_gain) * V_err

    # Part A: Exact break-even escalation precision p_esc* where J_S == J_L
    p_esc_star = sp.simplify(sp.solve(sp.Eq(J_S, J_L), p_esc)[0])
    expected_p_star = c_F / (d_gain * V_err)
    res_p_star = sp.simplify(p_esc_star - expected_p_star)

    # Check net gain identity J_L - J_S = r * d_gain * V_err * (p_esc - p_esc*)
    res_margin = sp.simplify((J_L - J_S) - r * d_gain * V_err * (p_esc - expected_p_star))

    # Part B: Exact rework rate frontier r* where Cascade J_S == Direct Frontier J_D
    r_star = sp.simplify(sp.solve(sp.Eq(J_S, J_D), r)[0])
    expected_r_star = (c_F - c_L - (e_L - e_F) * V_err) / (c_F - p_esc * d_gain * V_err)
    res_r_star = sp.simplify(r_star - expected_r_star)

    # Part C: Oracle-gate dominance limit (r = e_L, p_esc = 1, d_gain = (e_L - e_F) / e_L => identical error e_F)
    J_S_oracle = sp.simplify(J_S.subs({r: e_L, p_esc: 1, d_gain: (e_L - e_F) / e_L}))
    oracle_diff = sp.simplify(J_S_oracle - J_D)
    expected_oracle_diff = c_L - (1 - e_L) * c_F
    res_oracle = sp.simplify(oracle_diff - expected_oracle_diff)
    e_L_crit = sp.simplify(sp.solve(sp.Eq(oracle_diff, 0), e_L)[0])
    res_e_crit = sp.simplify(e_L_crit - (1 - c_L / c_F))

    assert all(res == 0 for res in (res_p_star, res_margin, res_r_star, res_oracle, res_e_crit))
    return {
        "theorem": "Theorem_64_selective_cross_tier_escalation_breakeven_frontier",
        "breakeven_precision_formula": str(expected_p_star),
        "rework_frontier_r_star_formula": str(expected_r_star),
        "oracle_cascade_minus_direct_formula": str(expected_oracle_diff),
        "oracle_rework_error_threshold": "e_L > 1 - c_L / c_F => Direct Frontier dominates even oracle cascade",
        "breakeven_precision_residual": str(res_p_star),
        "margin_identity_residual": str(res_margin),
        "r_star_residual": str(res_r_star),
        "oracle_diff_residual": str(res_oracle),
        "oracle_error_threshold_residual": str(res_e_crit),
        "verified": True,
    }


def main() -> int:
    theorems = [
        verify_theorem_62_effort_elasticity_and_regime_breaks(),
        verify_theorem_63_cross_boundary_ensemble_dominance(),
        verify_theorem_64_selective_escalation_breakeven(),
    ]
    assert all(t["verified"] for t in theorems)
    doc: dict[str, Any] = {
        "entry": "Entry 034",
        "title": "Cross-Tier Test-Time Compute & Epistemic Tomography Across the Complete Gemini 4 Quartet (Theorems 62-64)",
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
        "theorems": theorems,
        "all_zero_residual_verified": True,
    }
    doc["receipt_sha384"] = canonical_sha384(doc)
    OUT_RECEIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_RECEIPT.write_text(json.dumps(doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Verified {len(theorems)}/3 Entry 034 SymPy theorems (Theorems 62-64) to 0 symbolic residual.")
    print(f"Receipt SHA-384: {doc['receipt_sha384'][:32]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
