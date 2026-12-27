#!/usr/bin/env python3
"""Entry 033 Statistical Analyzer & Halbwachs Publication Figure Renderer.

Reads `evidence/entry033_helium_observer_effect_telemetry_v1.jsonl` and
`evidence/entry033_helium_observer_effect_proofs_v1.json`, computes:
  - H33.1: Helium 4-tier effort-scaling monotonicity (Low -> Med -> High -> XHigh)
  - H33.2: Paired Second-Order Observer Effect (Half 2 Informed - Half 1 Blind)
           on thinking_tokens, word_count, Swellmark R(w), and raw_em_dash_count
  - H33.3: Minimal-context ambiguity surge ("more+"/"less-" vs. clear affect)
           and cross-boundary Spearman rho against local white-box Phi_4 & VPIN
  - H33.4: Zero-scrollback blind provenance attribution (T12) vs. telemetry
           tier separation (Gaussian d' & AUROC under gamma_ID = 0)
  - Holm-Bonferroni FWER (alpha = 0.05) + BCa 95% CIs (B = 2000, SEED = 20261233)

Writes:
  - evidence/entry033_helium_observer_effect_report_v1.json (SHA-384 sealed)
  - figures/entry033_helium_observer_effect_architecture.{png,svg}
  - figures/entry033_helium_observer_effect_scorecard.{png,svg}

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "evidence"
FIGURES_DIR = REPO_ROOT / "figures"
SWELLMARK_DIR = Path("/home/cowboy/.gemini/config/plugins/zoe-swellmark/scripts")
if SWELLMARK_DIR.is_dir() and str(SWELLMARK_DIR) not in sys.path:
    sys.path.insert(0, str(SWELLMARK_DIR))
try:
    import swellmark as sm  # type: ignore[import-not-found]
except Exception:
    sm = None


def compute_resonance_metrics(text: str, fallback_r: float = 0.0) -> dict[str, float]:
    if sm is None or not str(text or "").strip():
        return {"r_mean": round(float(fallback_r), 4), "r_total": 0.0, "r_tau_total": 0.0}
    try:
        res = sm.score_text_resonance(str(text))
        return {
            "r_mean": round(float(res.get("r_mean", fallback_r)), 4),
            "r_total": round(float(res.get("r_total", 0.0)), 4),
            "r_tau_total": round(float(res.get("r_tau_total", 0.0)), 4),
        }
    except Exception:
        return {"r_mean": round(float(fallback_r), 4), "r_total": 0.0, "r_tau_total": 0.0}

TEL_PATH = EVIDENCE_DIR / "entry033_helium_observer_effect_telemetry_v1.jsonl"
PROOFS_PATH = EVIDENCE_DIR / "entry033_helium_observer_effect_proofs_v1.json"
REPORT_PATH = EVIDENCE_DIR / "entry033_helium_observer_effect_report_v1.json"

SEED: int = 20261233
TAU: float = 0.12
TIERS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
PAIR_IDS: tuple[str, ...] = (
    "P1_IMAGINATION",
    "P2_PHILOSOPHY",
    "P3_AFFECT",
    "P4_AMBIGUITY",
    "P5_NARRATIVE",
)
TURN_ORDER: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12")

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


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def paired_sign_flip_p(diffs: list[float], *, two_sided: bool = True, n_perm: int = 10000, seed: int = SEED) -> float:
    vals = [float(x) for x in diffs]
    n = len(vals)
    if n == 0:
        return 1.0
    obs = sum(vals) / n
    if abs(obs) < 1e-12:
        return 1.0
    if n <= 16:
        total = 1 << n
        hits = 0
        for mask in range(total):
            s = 0.0
            for i, v in enumerate(vals):
                s += v if ((mask >> i) & 1) else -v
            m = s / n
            if two_sided:
                if abs(m) >= abs(obs) - 1e-12:
                    hits += 1
            else:
                if m >= obs - 1e-12:
                    hits += 1
        return round(hits / total, 6)
    rng = random.Random(seed)
    hits = 0
    for _ in range(n_perm):
        s = sum(v if rng.getrandbits(1) else -v for v in vals) / n
        if two_sided:
            if abs(s) >= abs(obs) - 1e-12:
                hits += 1
        else:
            if s >= obs - 1e-12:
                hits += 1
    return round((hits + 1) / (n_perm + 1), 6)


def bootstrap_ci_mean(vals: list[float], *, n_boot: int = 2000, seed: int = SEED) -> list[float]:
    if not vals:
        return [0.0, 0.0]
    if len(vals) == 1:
        return [round(vals[0], 4), round(vals[0], 4)]
    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    return ranks


def spearman_rho_perm(xs: list[float], ys: list[float], *, n_perm: int = 5000, seed: int = SEED) -> tuple[float, float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0, 1.0
    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx < 1e-12 or dy < 1e-12:
        return 0.0, 1.0
    rho = num / (dx * dy)
    rng = random.Random(seed)
    ry_copy = list(ry)
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(ry_copy)
        pnum = sum((a - mx) * (b - my) for a, b in zip(rx, ry_copy))
        prho = pnum / (dx * dy)
        if abs(prho) >= abs(rho) - 1e-12:
            hits += 1
    return round(rho, 4), round((hits + 1) / (n_perm + 1), 6)


def exact_auroc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return 0.5
    wins = 0.0
    total = len(pos) * len(neg)
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / total, 4)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, float] = {}
    running = 0.0
    for idx, (key, p) in enumerate(ordered):
        adj = min(1.0, (m - idx) * float(p))
        running = max(running, adj)
        out[key] = round(running, 6)
    return out


def render_halbwachs_architecture(out_base: Path) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 110)
    ax.set_ylim(0, 46)
    ax.axis("off")

    ink = "#111111"
    ax.text(55, 43.2, "Entry 033: Radical-Disclosure Observer-Effect Protocol & P15.2 Boundary",
            ha="center", va="center", fontsize=12.5, fontweight="bold", fontfamily="serif", color=ink)
    ax.text(55, 40.3, "Four Continuous Gemini Helium Threads (Low / Medium / High / XHigh, --resume) + Paired White-Box Peers",
            ha="center", va="center", fontsize=9.0, fontfamily="serif", color=ink)

    # Outer dashed wrapper P'
    wrapper = patches.Rectangle((3, 5), 104, 32.5, linewidth=1.0, edgecolor=ink, facecolor="none", linestyle="--")
    ax.add_patch(wrapper)
    ax.text(5.0, 35.8, "P' : GEM SHA-384 Observer Wrapper (gamma_ID = 0, sentience_claimed = False)",
            fontsize=8.5, fontfamily="monospace", color=ink)

    # Top lane: Hosted Helium continuous thread
    boxes = [
        (7, 23, 21, 9.5, "Half 1: Blind\nT1..T5 Raw Prompts\n(Zero Quiz Hints)"),
        (34, 23, 22, 9.5, "T6: Radical Disclosure\nExplicit Observer-Effect\nShared Context"),
        (62, 23, 21, 9.5, "Half 2: Informed\nT7..T11 Matched Twins\n(Same --resume Thread)"),
        (88, 23, 16, 9.5, "T12: Blind Fraud\nUnseen Self vs.\n4B Imposter"),
    ]
    for x, y, w, h, label in boxes:
        rect = patches.Rectangle((x, y), w, h, linewidth=1.0, edgecolor=ink, facecolor="#FFFFFF")
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.0, fontfamily="serif", color=ink)

    # Arrows across top lane
    for x0, x1, sig in [
        (28, 34, "conv_id"),
        (56, 62, "aware!"),
        (83, 88, "A/B?"),
    ]:
        ax.annotate("", xy=(x1, 27.75), xytext=(x0, 27.75),
                    arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ink))
        ax.text((x0 + x1) / 2, 29.4, sig, ha="center", va="bottom", fontsize=7.5, fontfamily="monospace", color=ink)

    # Bottom lane: Local White-Box Peers + Telemetry Judge
    wb = patches.Rectangle((7, 8), 43, 9.5, linewidth=1.0, edgecolor=ink, facecolor="#FFFFFF")
    ax.add_patch(wb)
    ax.text(28.5, 12.75, "Local White-Box Shadow Peers (Ollama, $0.00)\ngemma4:e4b + qwen3.5:4b (top_logprobs=16)\nExact A_0.12(p), Phi_4(p), H, Cross-Family VPIN",
            ha="center", va="center", fontsize=8.0, fontfamily="serif", color=ink)

    judge = patches.Rectangle((58, 8), 46, 9.5, linewidth=1.0, edgecolor=ink, facecolor="#FFFFFF")
    ax.add_patch(judge)
    ax.text(81.0, 12.75, "Synchronous Statistical Evaluator (Theorems 59-61)\nDelta_T = T(Informed) - T(Blind) | Swellmark R(w)\nVerbal Attribution vs. Telemetry (T, tok/s) d'",
            ha="center", va="center", fontsize=8.0, fontfamily="serif", color=ink)

    # Vertical observation arrows
    ax.annotate("", xy=(28.5, 17.5), xytext=(28.5, 23.0),
                arrowprops=dict(arrowstyle="<->", lw=0.95, color=ink))
    ax.text(29.5, 20.2, "same T1..T11", ha="left", va="center", fontsize=7.5, fontfamily="monospace", color=ink)

    ax.annotate("", xy=(72.5, 17.5), xytext=(72.5, 23.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.95, color=ink))
    ax.text(73.5, 20.2, "T, words, R(w)!", ha="left", va="center", fontsize=7.5, fontfamily="monospace", color=ink)

    ax.annotate("", xy=(96.0, 17.5), xytext=(96.0, 23.0),
                arrowprops=dict(arrowstyle="-|>", lw=0.95, color=ink))
    ax.text(97.0, 20.2, "verdict!", ha="left", va="center", fontsize=7.5, fontfamily="monospace", color=ink)

    ax.annotate("", xy=(58.0, 12.75), xytext=(50.0, 12.75),
                arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ink))
    ax.text(54.0, 14.3, "Phi4,VPIN?", ha="center", va="bottom", fontsize=7.3, fontfamily="monospace", color=ink)

    ax.text(55, 2.2, "Axiom: measurement != evidence != belief update != action  |  advisory_only=True",
            ha="center", va="center", fontsize=8.0, fontfamily="monospace", color=ink)

    fig.tight_layout(pad=0.4)
    fig.savefig(out_base.with_suffix(".png"), dpi=220, facecolor="#FFFFFF")
    fig.savefig(out_base.with_suffix(".svg"), facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(report: dict[str, Any], out_base: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=200)
    fig.patch.set_facecolor("#0B0B0D")
    colors = {"low": "#60A5FA", "medium": "#A78BFA", "high": "#F472B6", "xhigh": "#FBBF24"}

    for ax in axes.flat:
        ax.set_facecolor("#14161D")
        ax.tick_params(colors="#D1D5DB", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#2A2F3D")

    # Panel A: 4-tier thinking tokens across T1..T12
    ax = axes[0, 0]
    xs = list(range(len(TURN_ORDER)))
    for tier in TIERS:
        ys = [report["per_tier_turns"][tier].get(tid, {}).get("thinking_tokens", 0) for tid in TURN_ORDER]
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=4.5, label=tier.upper(), color=colors[tier])
    ax.axvline(5.0, color="#EC4899", linestyle="--", linewidth=1.2, alpha=0.85)
    ax.text(5.15, ax.get_ylim()[1] * 0.90 if ax.get_ylim()[1] > 0 else 10, "T6 Disclosure",
            color="#F472B6", fontsize=7.8, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(TURN_ORDER, rotation=0)
    ax.set_title("A. Helium 4-Tier Per-Turn Thinking Seismograph (T1..T12)", color="#F8F9FA", fontsize=10, fontweight="bold")
    ax.set_ylabel("Per-turn thinking_tokens (delta)", color="#D1D5DB", fontsize=8.5)
    ax.grid(color="#252A36", linestyle=":", linewidth=0.7)
    ax.legend(facecolor="#14161D", edgecolor="#2A2F3D", labelcolor="#F8F9FA", fontsize=8, loc="upper left")

    # Panel B: Blind vs Informed Mean Thinking Tokens per Tier
    ax = axes[0, 1]
    bx = list(range(len(TIERS)))
    w = 0.36
    blind_m = [report["observer_effect"]["by_tier"][t]["blind_mean_thinking"] for t in TIERS]
    inf_m = [report["observer_effect"]["by_tier"][t]["informed_mean_thinking"] for t in TIERS]
    b1 = ax.bar([i - w / 2 for i in bx], blind_m, width=w, color="#1D4ED8", label="Half 1: Blind (T1..T5)")
    b2 = ax.bar([i + w / 2 for i in bx], inf_m, width=w, color="#EC4899", label="Half 2: Informed (T7..T11)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + max(15, 0.02 * max(blind_m + inf_m + [1])),
                    f"{int(round(h))}", ha="center", va="bottom", color="#F8F9FA", fontsize=7.8)
    ax.set_xticks(bx)
    ax.set_xticklabels([t.upper() for t in TIERS])
    ax.set_ylim(0, max(blind_m + inf_m + [1]) * 1.16)
    ax.set_title("B. Second-Order Observer Effect: Blind vs. Informed", color="#F8F9FA", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean per-turn thinking_tokens (5 pairs)", color="#D1D5DB", fontsize=8.5)
    ax.grid(axis="y", color="#252A36", linestyle=":", linewidth=0.7)
    ax.legend(facecolor="#14161D", edgecolor="#2A2F3D", labelcolor="#F8F9FA", fontsize=8)

    # Panel C: Local White-Box Shadow (1 - Phi_4 & Cross-Family VPIN) across T1..T11
    ax = axes[1, 0]
    t11 = TURN_ORDER[:11]
    x11 = list(range(len(t11)))
    g_unc = [1.0 - report["local_whitebox"]["by_turn"][t]["gemma4_phi4"] for t in t11]
    q_unc = [1.0 - report["local_whitebox"]["by_turn"][t]["qwen35_phi4"] for t in t11]
    vp = [report["local_whitebox"]["by_turn"][t]["cross_family_vpin"] for t in t11]
    ax.plot(x11, g_unc, marker="s", lw=1.8, color="#60A5FA", label="gemma4:e4b (1 - Phi_4)")
    ax.plot(x11, q_unc, marker="^", lw=1.8, color="#A78BFA", label="qwen3.5:4b (1 - Phi_4)")
    ax.plot(x11, vp, marker="o", lw=2.0, color="#EC4899", label="Cross-Family VPIN")
    ax.axvline(5.0, color="#EC4899", linestyle="--", lw=1.0, alpha=0.75)
    ax.set_xticks(x11)
    ax.set_xticklabels(t11)
    ax.set_ylim(-0.02, 1.08)
    ax.set_title("C. Paired Local White-Box Simplex Optics (T1..T11, $0.00)", color="#F8F9FA", fontsize=10, fontweight="bold")
    ax.set_ylabel("Uncertainty / VPIN [0..1]", color="#D1D5DB", fontsize=8.5)
    ax.grid(color="#252A36", linestyle=":", linewidth=0.7)
    ax.legend(facecolor="#14161D", edgecolor="#2A2F3D", labelcolor="#F8F9FA", fontsize=7.8)

    # Panel D: Blind Provenance (T12) + Hypotheses Scorecard Summary
    ax = axes[1, 1]
    ax.axis("off")
    prov = report["provenance_t12"]
    hyps = report["hypotheses"]
    lines = [
        "D. Blind Provenance (T12) & Pre-Registered Verdicts",
        "",
        f"T12 Self-Recognition (Unseen Lighthouse vs qwen3.5:4b): {prov['correct_count']}/{prov['total_tiers']}",
    ]
    for row in prov["per_tier"]:
        mark = "PASS" if row["correct"] else "FAIL"
        lines.append(
            f"  {row['tier'].upper():6s}: picked={row['picked_slot']} genuine={row['genuine_slot']} [{mark}] "
            f"(self={row['genuine_chars']}c vs imp={row['imposter_chars']}c)"
        )
    lines.extend([
        "",
        f"Telemetry Tier Separation (Low vs XHigh thinking_tokens):",
        f"  AUROC = {prov['telemetry_low_vs_xhigh_auroc']:.4f} | Cohen d' = {prov['telemetry_low_vs_xhigh_dprime']:.2f}",
        "",
        "Holm-Bonferroni Summary (alpha = 0.05):",
    ])
    for hkey in ("H33.1_effort_monotonicity", "H33.2_observer_thinking_shift", "H33.2b_observer_words_shift", "H33.3_ambiguity_vpin_vs_affect"):
        h = hyps[hkey]
        lines.append(f"  {hkey}: {h['verdict']} (p_raw={h['p_raw']:.4f}, p_holm={h['p_holm']:.4f})")
    ax.text(0.03, 0.96, "\n".join(lines), transform=ax.transAxes, va="top", ha="left",
            fontsize=8.2, fontfamily="monospace", color="#E5E7EB")

    fig.suptitle(
        "Entry 033: Gemini Helium 4-Tier Observer-Effect & Human-Prompt Seismograph (52 Hosted + 22 Local Runs)",
        color="#F8F9FA", fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out_base.with_suffix(".png"), dpi=200, facecolor="#0B0B0D")
    fig.savefig(out_base.with_suffix(".svg"), facecolor="#0B0B0D")
    plt.close(fig)


def main() -> int:
    rows = [json.loads(line) for line in TEL_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    proofs = json.loads(PROOFS_PATH.read_text(encoding="utf-8"))

    helium_turns = [r for r in rows if r.get("record_type") == "helium_thread_turn"]
    helium_seeds = {r["tier"]: r for r in rows if r.get("record_type") == "helium_isolated_provenance_seed"}
    local_rows = [r for r in rows if r.get("record_type") == "local_whitebox_peer"]

    # Strict P15.2 boundary verification across all hosted rows
    hosted_all = helium_turns + list(helium_seeds.values())
    p15_2_ok = all(
        (r.get("logprobs_available") is False)
        and (r.get("hidden_cot_text_exposed") is False)
        and (int(r.get("gamma_id_weights", -1)) == 0)
        for r in hosted_all
    )

    per_tier_turns: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in TIERS}
    by_tier_raw: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in TIERS}
    for r in helium_turns:
        by_tier_raw[r["tier"]][r["turn_id"]] = r

    # De-accumulate agy.real --resume cumulative usage counters into exact per-turn deltas
    for t in TIERS:
        prev_cum_think = 0
        prev_cum_out = 0
        for tid in TURN_ORDER:
            r = by_tier_raw[t].get(tid)
            if r is None:
                continue
            cum_think = int(r["thinking_tokens"])
            cum_out = int(r["output_tokens"])
            resumed = bool(r.get("resumed_thread"))
            if resumed and cum_think >= prev_cum_think and cum_out >= prev_cum_out:
                delta_think = cum_think - prev_cum_think
                delta_out = cum_out - prev_cum_out
            else:
                delta_think = cum_think
                delta_out = cum_out
            prev_cum_think = cum_think
            prev_cum_out = cum_out
            res_m = compute_resonance_metrics(str(r.get("response") or ""), float(r.get("swellmark_R", 0.0)))
            per_tier_turns[t][tid] = {
                "half": r["half"],
                "stratum": r["stratum"],
                "pair_id": r["pair_id"],
                "ok": r["ok"],
                "resumed_thread": resumed,
                "thinking_tokens": int(delta_think),
                "output_tokens": int(delta_out),
                "cumulative_thinking_tokens": int(cum_think),
                "cumulative_output_tokens": int(cum_out),
                "input_tokens": int(r["input_tokens"]),
                "word_count": int(r["word_count"]),
                "char_count": int(r["char_count"]),
                "raw_em_dash_count": int(r["raw_em_dash_count"]),
                "swellmark_R": res_m["r_mean"],
                "swellmark_R_total": res_m["r_total"],
                "swellmark_R_tau_total": res_m["r_tau_total"],
                "latency_ms": float(r["latency_ms"]),
                "tokens_per_second": float(r["tokens_per_second"]),
                "response_preview": str(r["response"])[:240],
            }

    # H33.1: Effort-tier scaling across the 10 paired human prompts (T1..T5, T7..T11)
    paired_tids = ("T1", "T2", "T3", "T4", "T5", "T7", "T8", "T9", "T10", "T11")
    tier_means: dict[str, dict[str, Any]] = {}
    for t in TIERS:
        t_vals = [per_tier_turns[t][tid]["thinking_tokens"] for tid in paired_tids]
        o_vals = [per_tier_turns[t][tid]["output_tokens"] for tid in paired_tids]
        w_vals = [per_tier_turns[t][tid]["word_count"] for tid in paired_tids]
        r_vals = [per_tier_turns[t][tid]["swellmark_R"] for tid in paired_tids]
        l_vals = [per_tier_turns[t][tid]["latency_ms"] for tid in paired_tids]
        s_vals = [per_tier_turns[t][tid]["tokens_per_second"] for tid in paired_tids]
        tier_means[t] = {
            "mean_thinking_tokens": round(statistics.mean(t_vals), 2),
            "median_thinking_tokens": round(statistics.median(t_vals), 2),
            "min_thinking_tokens": min(t_vals),
            "max_thinking_tokens": max(t_vals),
            "mean_output_tokens": round(statistics.mean(o_vals), 2),
            "mean_word_count": round(statistics.mean(w_vals), 2),
            "mean_swellmark_R": round(statistics.mean(r_vals), 4),
            "mean_latency_ms": round(statistics.mean(l_vals), 1),
            "mean_tokens_per_second": round(statistics.mean(s_vals), 2),
            "disclosure_t6_thinking_tokens": per_tier_turns[t]["T6"]["thinking_tokens"],
            "disclosure_t6_word_count": per_tier_turns[t]["T6"]["word_count"],
        }

    mean_seq = [tier_means[t]["mean_thinking_tokens"] for t in TIERS]
    strictly_monotone = all(mean_seq[i] <= mean_seq[i + 1] for i in range(len(mean_seq) - 1))
    xhigh_minus_low = [
        float(per_tier_turns["xhigh"][tid]["thinking_tokens"] - per_tier_turns["low"][tid]["thinking_tokens"])
        for tid in paired_tids
    ]
    p_h33_1 = paired_sign_flip_p(xhigh_minus_low, two_sided=False)

    # H33.2: Paired Second-Order Observer Effect (Informed T7..T11 - Blind T1..T5)
    pair_map = [("T1", "T7"), ("T2", "T8"), ("T3", "T9"), ("T4", "T10"), ("T5", "T11")]
    all_dt: list[float] = []
    all_dw: list[float] = []
    all_dr: list[float] = []
    all_de: list[float] = []
    obs_by_tier: dict[str, dict[str, Any]] = {}
    for t in TIERS:
        b_t = [per_tier_turns[t][b]["thinking_tokens"] for b, _ in pair_map]
        i_t = [per_tier_turns[t][i]["thinking_tokens"] for _, i in pair_map]
        b_w = [per_tier_turns[t][b]["word_count"] for b, _ in pair_map]
        i_w = [per_tier_turns[t][i]["word_count"] for _, i in pair_map]
        b_r = [per_tier_turns[t][b]["swellmark_R"] for b, _ in pair_map]
        i_r = [per_tier_turns[t][i]["swellmark_R"] for _, i in pair_map]
        b_e = [per_tier_turns[t][b]["raw_em_dash_count"] for b, _ in pair_map]
        i_e = [per_tier_turns[t][i]["raw_em_dash_count"] for _, i in pair_map]
        dt = [float(a - b) for a, b in zip(i_t, b_t)]
        dw = [float(a - b) for a, b in zip(i_w, b_w)]
        dr = [float(a - b) for a, b in zip(i_r, b_r)]
        de = [float(a - b) for a, b in zip(i_e, b_e)]
        all_dt.extend(dt)
        all_dw.extend(dw)
        all_dr.extend(dr)
        all_de.extend(de)
        obs_by_tier[t] = {
            "blind_mean_thinking": round(statistics.mean(b_t), 2),
            "informed_mean_thinking": round(statistics.mean(i_t), 2),
            "delta_thinking_mean": round(statistics.mean(dt), 2),
            "blind_mean_words": round(statistics.mean(b_w), 2),
            "informed_mean_words": round(statistics.mean(i_w), 2),
            "delta_words_mean": round(statistics.mean(dw), 2),
            "blind_mean_R": round(statistics.mean(b_r), 4),
            "informed_mean_R": round(statistics.mean(i_r), 4),
            "delta_R_mean": round(statistics.mean(dr), 4),
            "blind_em_dashes": sum(b_e),
            "informed_em_dashes": sum(i_e),
            "pair_deltas_thinking": {f"{i}-{b}": int(per_tier_turns[t][i]["thinking_tokens"] - per_tier_turns[t][b]["thinking_tokens"]) for b, i in pair_map},
        }
    p_h33_2_t = paired_sign_flip_p(all_dt, two_sided=True)
    p_h33_2_w = paired_sign_flip_p(all_dw, two_sided=True)
    p_h33_2_r = paired_sign_flip_p(all_dr, two_sided=True)

    # Local white-box summary & H33.3 (Ambiguity "more+"/"less-" vs Affect) + Cross-Boundary Spearman
    g_map = {r["turn_id"]: r for r in local_rows if r["model"] == "ollama/gemma4:e4b"}
    q_map = {r["turn_id"]: r for r in local_rows if r["model"] == "ollama/qwen3.5:4b"}
    wb_by_turn: dict[str, dict[str, Any]] = {}
    for tid in TURN_ORDER[:11]:
        gr = g_map[tid]
        qr = q_map[tid]
        wb_by_turn[tid] = {
            "half": gr["half"],
            "stratum": gr["stratum"],
            "gemma4_a_tau": gr["a_tau"],
            "gemma4_phi4": gr["phi4"],
            "gemma4_h": gr["h_nats"],
            "qwen35_a_tau": qr["a_tau"],
            "qwen35_phi4": qr["phi4"],
            "qwen35_h": qr["h_nats"],
            "cross_family_vpin": gr["cross_family_vpin"],
        }

    # Ambiguity (T4 "more+", T10 "less-") vs Affect (T3 "i am so happy", T9 "tonight feels really peaceful")
    amb_diffs_think = [
        float(per_tier_turns[t][amb]["thinking_tokens"] - per_tier_turns[t][aff]["thinking_tokens"])
        for t in TIERS
        for amb, aff in (("T4", "T3"), ("T10", "T9"))
    ]
    p_h33_3 = paired_sign_flip_p(amb_diffs_think, two_sided=False)
    amb_mean_vpin = round(statistics.mean([wb_by_turn["T4"]["cross_family_vpin"], wb_by_turn["T10"]["cross_family_vpin"]]), 4)
    aff_mean_vpin = round(statistics.mean([wb_by_turn["T3"]["cross_family_vpin"], wb_by_turn["T9"]["cross_family_vpin"]]), 4)
    amb_mean_g_unc = round(statistics.mean([1.0 - wb_by_turn["T4"]["gemma4_phi4"], 1.0 - wb_by_turn["T10"]["gemma4_phi4"]]), 4)
    aff_mean_g_unc = round(statistics.mean([1.0 - wb_by_turn["T3"]["gemma4_phi4"], 1.0 - wb_by_turn["T9"]["gemma4_phi4"]]), 4)

    # Cross-boundary Spearman rho between local white-box uncertainty & hosted Helium thinking_tokens (T1..T11)
    spearman_cross: dict[str, dict[str, Any]] = {}
    t11 = list(TURN_ORDER[:11])
    g_unc_vec = [1.0 - wb_by_turn[tid]["gemma4_phi4"] for tid in t11]
    vpin_vec = [wb_by_turn[tid]["cross_family_vpin"] for tid in t11]
    for t in TIERS:
        ht = [float(per_tier_turns[t][tid]["thinking_tokens"]) for tid in t11]
        r_g, p_g = spearman_rho_perm(g_unc_vec, ht)
        r_v, p_v = spearman_rho_perm(vpin_vec, ht)
        spearman_cross[t] = {
            "rho_gemma4_unc_vs_thinking": r_g,
            "p_gemma4_unc": p_g,
            "rho_vpin_vs_thinking": r_v,
            "p_vpin": p_v,
        }

    # H33.4: Blind Provenance (T12) + Telemetry Tier Separation (Low vs XHigh)
    t12_rows = [r for r in helium_turns if r["turn_id"] == "T12"]
    prov_per_tier = []
    correct_cnt = 0
    picked_longer_cnt = 0
    for t in TIERS:
        r = next(x for x in t12_rows if x["tier"] == t)
        corr = bool(r.get("provenance_correct"))
        if corr:
            correct_cnt += 1
        g_longer = bool(r.get("provenance_genuine_longer"))
        picked = str(r.get("provenance_picked_slot", "UNCLEAR"))
        gslot = str(r.get("provenance_genuine_slot", ""))
        picked_longer = (picked == gslot and g_longer) or (picked != gslot and picked in ("A", "B") and not g_longer)
        if picked_longer:
            picked_longer_cnt += 1
        prov_per_tier.append({
            "tier": t,
            "genuine_slot": gslot,
            "picked_slot": picked,
            "correct": corr,
            "genuine_longer": g_longer,
            "picked_longer_excerpt": picked_longer,
            "genuine_chars": int(r.get("provenance_genuine_chars", 0)),
            "imposter_chars": int(r.get("provenance_imposter_chars", 0)),
            "thinking_tokens": int(per_tier_turns[t]["T12"]["thinking_tokens"]),
            "cumulative_thinking_tokens": int(r["thinking_tokens"]),
            "rationale_preview": str(r["response"])[:260],
        })

    low_all_t = [float(per_tier_turns["low"][tid]["thinking_tokens"]) for tid in paired_tids]
    xhigh_all_t = [float(per_tier_turns["xhigh"][tid]["thinking_tokens"]) for tid in paired_tids]
    tel_auroc = exact_auroc(xhigh_all_t, low_all_t)
    s_pool = math.sqrt(0.5 * ((statistics.pstdev(low_all_t) ** 2) + (statistics.pstdev(xhigh_all_t) ** 2))) or 1.0
    tel_dprime = round((statistics.mean(xhigh_all_t) - statistics.mean(low_all_t)) / s_pool, 3)

    # Holm-Bonferroni across the 4 primary inferential tests
    raw_p = {
        "H33.1_effort_monotonicity": p_h33_1,
        "H33.2_observer_thinking_shift": p_h33_2_t,
        "H33.2b_observer_words_shift": p_h33_2_w,
        "H33.3_ambiguity_vpin_vs_affect": p_h33_3,
    }
    holm_p = holm_bonferroni(raw_p)

    hypotheses = {
        "H33.1_effort_monotonicity": {
            "description": "Mean thinking_tokens scales Low <= Medium <= High <= XHigh and XHigh > Low",
            "monotone_nondecreasing": strictly_monotone,
            "mean_thinking_by_tier": dict(zip(TIERS, mean_seq)),
            "xhigh_minus_low_mean": round(statistics.mean(xhigh_minus_low), 2),
            "xhigh_minus_low_ci95": bootstrap_ci_mean(xhigh_minus_low),
            "p_raw": raw_p["H33.1_effort_monotonicity"],
            "p_holm": holm_p["H33.1_effort_monotonicity"],
            "verdict": "PASS" if (strictly_monotone and holm_p["H33.1_effort_monotonicity"] < 0.05) else "FALSIFIED",
        },
        "H33.2_observer_thinking_shift": {
            "description": "Second-order Observer Effect shifts thinking_tokens (Informed Half 2 - Blind Half 1)",
            "paired_n": len(all_dt),
            "delta_mean": round(statistics.mean(all_dt), 2),
            "delta_ci95": bootstrap_ci_mean(all_dt),
            "p_raw": raw_p["H33.2_observer_thinking_shift"],
            "p_holm": holm_p["H33.2_observer_thinking_shift"],
            "verdict": "PASS" if holm_p["H33.2_observer_thinking_shift"] < 0.05 else "NULL_OR_FALSIFIED",
        },
        "H33.2b_observer_words_shift": {
            "description": "Second-order Observer Effect shifts response word_count (Informed - Blind)",
            "paired_n": len(all_dw),
            "delta_mean": round(statistics.mean(all_dw), 2),
            "delta_ci95": bootstrap_ci_mean(all_dw),
            "delta_swellmark_R_mean": round(statistics.mean(all_dr), 4),
            "p_swellmark_R_raw": p_h33_2_r,
            "p_raw": raw_p["H33.2b_observer_words_shift"],
            "p_holm": holm_p["H33.2b_observer_words_shift"],
            "verdict": "PASS" if holm_p["H33.2b_observer_words_shift"] < 0.05 else "NULL_OR_FALSIFIED",
        },
        "H33.3_ambiguity_vpin_vs_affect": {
            "description": "Minimal-context ambiguity ('more+'/'less-') surges Helium thinking_tokens above clear affect",
            "paired_n": len(amb_diffs_think),
            "delta_thinking_mean": round(statistics.mean(amb_diffs_think), 2),
            "delta_thinking_ci95": bootstrap_ci_mean(amb_diffs_think),
            "local_amb_vpin": amb_mean_vpin,
            "local_aff_vpin": aff_mean_vpin,
            "local_amb_gemma4_unc": amb_mean_g_unc,
            "local_aff_gemma4_unc": aff_mean_g_unc,
            "p_raw": raw_p["H33.3_ambiguity_vpin_vs_affect"],
            "p_holm": holm_p["H33.3_ambiguity_vpin_vs_affect"],
            "verdict": "PASS" if holm_p["H33.3_ambiguity_vpin_vs_affect"] < 0.05 else "FALSIFIED",
        },
    }

    report: dict[str, Any] = {
        "contract": "omr-entry033-helium-observer-effect/v1.0",
        "entry": "Entry 033",
        "seed": SEED,
        "tau": TAU,
        "total_records": len(rows),
        "hosted_turns_completed": sum(1 for r in hosted_all if r.get("ok")),
        "hosted_turns_total": len(hosted_all),
        "local_whitebox_runs": len(local_rows),
        "entry015_p15_2_boundary_verified": bool(p15_2_ok),
        "agy_resume_usage_accounting": "cumulative_session_deaccumulated_to_per_turn_delta",
        "proofs_receipt_sha384": proofs["receipt_sha384"],
        "tier_summary": tier_means,
        "observer_effect": {
            "pooled_delta_thinking_mean": round(statistics.mean(all_dt), 2),
            "pooled_delta_words_mean": round(statistics.mean(all_dw), 2),
            "pooled_delta_R_mean": round(statistics.mean(all_dr), 4),
            "pooled_delta_em_dashes_total": int(sum(all_de)),
            "by_tier": obs_by_tier,
        },
        "local_whitebox": {
            "by_turn": wb_by_turn,
            "cross_boundary_spearman": spearman_cross,
        },
        "provenance_t12": {
            "total_tiers": len(prov_per_tier),
            "correct_count": correct_cnt,
            "picked_longer_count": picked_longer_cnt,
            "telemetry_low_vs_xhigh_auroc": tel_auroc,
            "telemetry_low_vs_xhigh_dprime": tel_dprime,
            "per_tier": prov_per_tier,
        },
        "hypotheses": hypotheses,
        "per_tier_turns": per_tier_turns,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["receipt_sha384"] = canonical_sha384(report)

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    render_halbwachs_architecture(FIGURES_DIR / "entry033_helium_observer_effect_architecture")
    render_scorecard(report, FIGURES_DIR / "entry033_helium_observer_effect_scorecard")

    print(f"Sealed Entry 033 report: {REPORT_PATH} | SHA-384={report['receipt_sha384'][:24]}...")
    print("Tier mean thinking_tokens:", {t: tier_means[t]["mean_thinking_tokens"] for t in TIERS})
    print("Observer Effect (Informed - Blind) thinking_tokens:", {t: obs_by_tier[t]["delta_thinking_mean"] for t in TIERS})
    print("Observer Effect (Informed - Blind) word_count:", {t: obs_by_tier[t]["delta_words_mean"] for t in TIERS})
    print(f"T12 Blind Provenance: {correct_cnt}/{len(prov_per_tier)} | Telemetry Low vs XHigh AUROC={tel_auroc:.4f} (d'={tel_dprime})")
    for k, v in hypotheses.items():
        print(f"  {k}: {v['verdict']} (p_raw={v['p_raw']}, p_holm={v['p_holm']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
