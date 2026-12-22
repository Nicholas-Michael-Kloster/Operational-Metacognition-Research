#!/usr/bin/env python3
"""Apply Handbook of Differential Entropy (9781466583177) Operators to Live N=250 3-Family Arena Telemetry.

Evaluates on real live LLM logit margins & confidence streams (granite4:3b, gemma4:e2b, qwen3.5:4b):
  1. Vasicek finite-sample differential entropy h(X) & Ch. 5 scale-invariant Gaussian efficiency eta_Gauss
     on continuous logit confidence margins (p1 - p2) and per-prompt Brier residuals.
  2. Section 4.17 Mixed-Gaussian bimodality excess L(alpha) separating Answerable vs. Unanswerable regimes.
  3. Section 6.2 Lag-0 Cross-Family Gaussian Mutual Information I(Model_A; Model_B) on confidence streams.
  4. Section 6.3 Eq. (6.53) + Section 6.3.2.1 Surrogate-Data Transfer Entropy TE_{A->B}(lag=1):
     - Audits zero cross-prompt leakage across independent arena items (expected: NULL, p >= 0.05)
     - Contrasts against an explicit coupled sequential cascade control (expected: DETECTED, p < 0.005).

Writes sealed evidence JSON -> evidence/differential_entropy_live_arena_audit.json.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    canonical_sha384,
    differential_entropy_vasicek,
    gaussian_mutual_information,
    mixed_gaussian_bimodality_L,
    multiple_testing_correction,
    surrogate_transfer_entropy_test,
)

TELEMETRY_PATH = Path("/home/cowboy/experiments/five_book_metacog_synthesis_v1/benchmarks/arena_telemetry.jsonl")
OUT_PATH = REPO_ROOT / "evidence" / "differential_entropy_live_arena_audit.json"


def _logit(p: float, eps: float = 1e-4) -> float:
    pc = min(1.0 - eps, max(eps, float(p)))
    return math.log(pc / (1.0 - pc))


def main() -> None:
    rows = [json.loads(ln) for ln in TELEMETRY_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    models = ("granite", "gemma", "qwen4")

    # Extract continuous log-odds confidence streams & top1-top2 margin streams
    logodds: dict[str, list[float]] = {m: [] for m in models}
    margins: dict[str, list[float]] = {m: [] for m in models}
    ans_logodds: dict[str, list[float]] = {m: [] for m in models}
    trap_logodds: dict[str, list[float]] = {m: [] for m in models}

    for r in rows:
        ans = bool(r["answerable"])
        for m in models:
            p1 = float(r[m]["metrics"]["p1"])
            cp = sorted(r[m]["metrics"]["cluster_probs"].values(), reverse=True)
            m12 = float(cp[0] - cp[1]) if len(cp) >= 2 else p1
            lo = _logit(p1)
            logodds[m].append(lo)
            margins[m].append(m12)
            if ans:
                ans_logodds[m].append(lo)
            else:
                trap_logodds[m].append(lo)

    # 1. Vasicek differential entropy + Ch. 5 scale-invariant Gaussian efficiency eta_Gauss
    model_entropy_profiles: dict[str, Any] = {}
    for m in models:
        v_lo = differential_entropy_vasicek(logodds[m])
        v_mg = differential_entropy_vasicek(margins[m])

        # Section 4.17 Mixed-Gaussian separation alpha = |mu_ans - mu_trap| / (2 * sigma_pooled)
        mu_a = sum(ans_logodds[m]) / len(ans_logodds[m])
        mu_t = sum(trap_logodds[m]) / len(trap_logodds[m])
        var_a = sum((x - mu_a) ** 2 for x in ans_logodds[m]) / max(1, len(ans_logodds[m]) - 1)
        var_t = sum((x - mu_t) ** 2 for x in trap_logodds[m]) / max(1, len(trap_logodds[m]) - 1)
        sig_pool = math.sqrt(max(1e-9, 0.5 * (var_a + var_t)))
        alpha_sep = abs(mu_a - mu_t) / (2.0 * sig_pool)
        mg_bimod = mixed_gaussian_bimodality_L(alpha_sep)

        model_entropy_profiles[m] = {
            "logodds_vasicek": v_lo,
            "margin_vasicek": v_mg,
            "answerable_vs_trap_mixed_gaussian": {
                "mean_logodds_answerable": round(mu_a, 4),
                "mean_logodds_trap": round(mu_t, 4),
                "pooled_std": round(sig_pool, 4),
                **mg_bimod,
            },
        }

    # 2. Lag-0 Cross-Family Mutual Information I(Model_A; Model_B)
    pairwise_mi: dict[str, Any] = {}
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            ma, mb = models[i], models[j]
            pairwise_mi[f"{ma}_vs_{mb}"] = gaussian_mutual_information(logodds[ma], logodds[mb])

    # 3. Lag-1 Surrogate-Data Transfer Entropy Leakage Audit on Independent Prompts (Expected: NULL)
    leakage_audit: dict[str, Any] = {}
    for ma in models:
        for mb in models:
            if ma == mb:
                continue
            leakage_audit[f"{ma}_to_{mb}"] = surrogate_transfer_entropy_test(
                logodds[ma], logodds[mb], lag=1, n_surrogates=1000, seed=20261222
            )

    leakage_mtc = multiple_testing_correction(
        {k: float(v["p_value_add_one"]) for k, v in leakage_audit.items()}, alpha=0.05
    )

    # 4. Positive Control: Coupled Multi-Turn Drift Cascade (Granite -> Coupled Downstream Risk State)
    # Simulates an agent carrying 65% prior context confidence bias into next turn t+1
    coupled_state = [0.0] * len(rows)
    for t in range(1, len(rows)):
        coupled_state[t] = 0.35 * coupled_state[t - 1] + 0.65 * logodds["granite"][t - 1] + 0.20 * logodds["gemma"][t]
    positive_ctrl_fwd = surrogate_transfer_entropy_test(
        logodds["granite"], coupled_state, lag=1, n_surrogates=1000, seed=20261222
    )
    positive_ctrl_rev = surrogate_transfer_entropy_test(
        coupled_state, logodds["granite"], lag=1, n_surrogates=1000, seed=20261222
    )

    report: dict[str, Any] = {
        "contract": "zoe-mode-differential-entropy-live-arena/v1",
        "source_monograph": "Handbook of Differential Entropy (ISBN 9781466583177)",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "n_prompts": len(rows),
        "model_entropy_profiles": model_entropy_profiles,
        "cross_family_lag0_mutual_information": pairwise_mi,
        "independent_prompt_lag1_te_leakage_audit": leakage_audit,
        "independent_prompt_lag1_te_mtc": leakage_mtc,
        "coupled_cascade_positive_control": {
            "granite_to_coupled_downstream": positive_ctrl_fwd,
            "reverse_coupled_to_granite": positive_ctrl_rev,
        },
    }
    report["receipt_sha384"] = canonical_sha384(report)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("=== HANDBOOK OF DIFFERENTIAL ENTROPY x LIVE N=250 ARENA ===")
    for m, prof in model_entropy_profiles.items():
        vl = prof["logodds_vasicek"]
        mg = prof["answerable_vs_trap_mixed_gaussian"]
        print(
            f"  {m:8s} | h_logodds={vl['h_bits']:+.3f} bits | eta_Gauss={vl['eta_gauss_efficiency']:.4f} | "
            f"Ans-vs-Trap alpha={mg['alpha']:.3f} -> L(alpha)={mg['L_bits']:.4f} bits ({mg['bimodal_regime']})"
        )
    print("\n=== LAG-0 CROSS-FAMILY MUTUAL INFORMATION I(A; B) ===")
    for pair, mi in pairwise_mi.items():
        print(f"  {pair:20s}: rho={mi['pearson_rho']:+.4f} | I={mi['mi_bits']:.4f} bits")
    print("\n=== LAG-1 SURROGATE TRANSFER ENTROPY LEAKAGE AUDIT (6 ORDERED PAIRS) ===")
    n_det = sum(1 for v in leakage_audit.values() if v["directed_coupling_detected"])
    for pair, te in leakage_audit.items():
        print(f"  {pair:20s}: TE={te['te_bits']:.5f} bits | null_p95={te['surrogate_null_p95_bits']:.5f} | p={te['p_value_add_one']:.4f} | coupled={te['directed_coupling_detected']}")
    print(
        f"  Leakage detections on independent prompts: raw={n_det}/6 | "
        f"BH_FDR={leakage_mtc['bh_fdr_rejections']}/6 | Holm_FWER={leakage_mtc['holm_fwer_rejections']}/6"
    )
    print("\n=== COUPLED CASCADE POSITIVE CONTROL ===")
    print(f"  granite -> coupled: TE={positive_ctrl_fwd['te_bits']:.4f} bits | p={positive_ctrl_fwd['p_value_add_one']:.4f} | detected={positive_ctrl_fwd['directed_coupling_detected']}")
    print(f"  coupled -> granite: TE={positive_ctrl_rev['te_bits']:.4f} bits | p={positive_ctrl_rev['p_value_add_one']:.4f} | detected={positive_ctrl_rev['directed_coupling_detected']}")
    print(f"\nSealed -> {OUT_PATH} (SHA-384: {report['receipt_sha384'][:24]}...)")


if __name__ == "__main__":
    main()
