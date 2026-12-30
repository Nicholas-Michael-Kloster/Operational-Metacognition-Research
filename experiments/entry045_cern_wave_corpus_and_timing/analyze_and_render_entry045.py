#!/usr/bin/env python3
"""Entry 045 Figure Renderer (Offline from Sealed SHA-384 Evidence).

Generates two publication-grade figures:
  1. figures/entry045_truncated_envelope_halbwachs.png
     Monochrome (#111111 on #FFFFFF) Halbwachs architecture diagram unifying
     Theorem 91 (Truncated-Tail Envelope Gate), Theorem 92 (4-Comparator
     Separable Endeavour Receiver), and Theorem 93 (Law of Total Brier Variance).
  2. figures/entry045_cern_wave_and_timing_scorecard.png
     4-panel empirical scorecard across Trenz truncated-tail envelopes, Endeavour
     625-case exact elementary-symmetric phase transition, 9,965-artifact & Wave
     2-5 monoculture/variance decomposition, and WDB morphology vs provenance gap.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry045_cern_wave_corpus_and_timing_report_v1.json"
FIG_DIR = REPO_ROOT / "figures"
ARCH_PNG = FIG_DIR / "entry045_truncated_envelope_halbwachs.png"
SCORECARD_PNG = FIG_DIR / "entry045_cern_wave_and_timing_scorecard.png"


def render_halbwachs(doc: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.5, 7.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ink = "#111111"
    gray = "#555555"

    ax.text(50, 59.0, "Entry 045: Truncated-Tail Envelope & Separable Hardware Timing Observer  P' = [P -> B]",
            ha="center", va="center", fontsize=13.2, fontweight="bold", family="serif", color=ink)
    ax.text(50, 55.8, "Fixed tau = 0.12 | Theorems 91-93 (0 symbolic residual, 93/93 OMR proofs) | 5/5 Hyps PASS | Advisory Only",
            ha="center", va="center", fontsize=9.0, family="monospace", color=gray)

    # Outer dashed wrapper P'
    ax.add_patch(Rectangle((24.2, 11.5), 54.8, 40.5, fill=False, edgecolor=ink, linewidth=1.1, linestyle=(0, (6, 4))))
    ax.text(25.3, 50.2, "P'  (Truncated-Stream, Timing-Grid, & Hierarchical Fleet Wrapper)", fontsize=9.3, fontweight="bold", family="serif", color=ink)

    in_boxes = [
        (2.0, 41.0, 17.2, 8.2, "Trenz 4.36 GiB\nalpha = 64.13%\nu = 35.87% tail"),
        (2.0, 31.0, 17.2, 8.2, "Endeavour RTL\n1,134 Verilog Cases\n4 Pulse Comparators"),
        (2.0, 21.0, 17.2, 8.2, "Wave 2-5 Fleets\n9,965 Manifest\n118 FLX / 12 WIC / 8 XSA"),
        (2.0, 11.0, 17.2, 8.2, "WDB 10.76M Events\n363 Streams\n8 Morph vs Unmapped"),
    ]
    for x, y, w, h, txt in in_boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.6, family="monospace", color=ink)
        ax.annotate("", xy=(26.0, y + h / 2), xytext=(x + w, y + h / 2), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.0))
        ax.text(21.6, y + h / 2 + 1.0, "OBS?", ha="center", va="bottom", fontsize=7.0, family="monospace", color=ink)

    # Module P
    ax.add_patch(Rectangle((26.0, 14.5), 22.5, 32.5, fill=False, edgecolor=ink, linewidth=1.2))
    ax.text(37.25, 44.5, "P : Exact Bounds Core", ha="center", va="center", fontsize=9.8, fontweight="bold", family="serif", color=ink)
    p_lines = [
        "THM-91 Tail Envelope:",
        " A in [A_min, A_max]",
        " Phi4 in [q^4, (q1+u)^4]",
        " Trenz: [1,6], w=0.3573",
        "",
        "THM-92 Separability:",
        " r_k = e_k(s) / C(4,k)",
        " max_err = 0.000000",
        " A_0.12 = [1,2,2,2,1]",
        "",
        "THM-93 Fleet Variance:",
        " D_tot = D_in + D_bet",
        " res = 1.11e-16",
        " XSA gap = 0.7898",
    ]
    ax.text(27.2, 41.3, "\n".join(p_lines), ha="left", va="top", fontsize=7.4, family="monospace", color=ink)

    ax.annotate("", xy=(54.5, 31.0), xytext=(48.5, 31.0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.1))
    ax.text(51.5, 32.4, "BOUNDS?", ha="center", va="bottom", fontsize=7.0, family="monospace", color=ink)

    # Module B
    ax.add_patch(Rectangle((54.5, 19.5), 21.8, 27.5, fill=False, edgecolor=ink, linewidth=1.2))
    ax.text(65.4, 44.5, "B : Certified Gate", ha="center", va="center", fontsize=9.8, fontweight="bold", family="serif", color=ink)
    for cx, cy, lbl in [
        (60.0, 37.0, "CERTIFY\nu<=tau\nA_max=1"),
        (70.8, 37.0, "GATHER\nA>=2"),
        (65.4, 26.2, "DEFER\nTrunc /\nUnmapped"),
    ]:
        ax.add_patch(Circle((cx, cy), 4.2, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=6.6, family="monospace", color=ink)

    ax.annotate("", xy=(66.4, 37.0), xytext=(64.3, 37.0), arrowprops=dict(arrowstyle="<->", color=ink, lw=0.9))
    ax.annotate("", xy=(63.2, 29.8), xytext=(61.4, 33.0), arrowprops=dict(arrowstyle="->", color=ink, lw=0.9))
    ax.annotate("", xy=(67.6, 29.8), xytext=(69.4, 33.0), arrowprops=dict(arrowstyle="->", color=ink, lw=0.9))

    # pre delay
    ax.add_patch(Rectangle((58.5, 13.0), 13.8, 4.0, fill=False, edgecolor=ink, linewidth=1.0))
    ax.text(65.4, 15.0, "pre(order_k-1)", ha="center", va="center", fontsize=7.8, family="monospace", color=ink)
    ax.annotate("", xy=(65.4, 17.0), xytext=(65.4, 19.5), arrowprops=dict(arrowstyle="<-", color=ink, lw=0.9))
    ax.annotate("", xy=(48.5, 15.0), xytext=(58.5, 15.0), arrowprops=dict(arrowstyle="-|>", color=ink, lw=0.9))
    ax.text(53.5, 15.7, "Delta A_k", ha="center", va="bottom", fontsize=7.1, family="monospace", color=ink)

    out_boxes = [
        (82.5, 39.0, 15.5, 9.5, "ADVISORY!\nSHA-384 Receipt\n0 External Acts\n0 PII / 0 MACs"),
        (82.5, 25.5, 15.5, 10.5, "F47a / F47b / F47c\nTrenz DEFER\nXSA Monoculture\nWDB +0.54 Gap"),
        (82.5, 12.0, 15.5, 10.5, "Verified Proof\n5/5 Hyps PASS\n93/93 SymPy = 0\nHolm FWER OK"),
    ]
    for x, y, w, h, txt in out_boxes:
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ink, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=7.5, family="monospace", color=ink)
        ax.annotate("", xy=(x, y + h / 2), xytext=(76.3, min(43.5, max(23.0, y + h / 2))), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.0))

    ax.add_patch(Rectangle((2.0, 1.8), 96.0, 6.8, fill=False, edgecolor=ink, linewidth=0.9))
    ax.text(
        50.0, 5.2,
        "Constitutional Invariant:  measurement != evidence != belief update != action\n"
        "advisory_only=True  |  clinical_action_authorized=False  |  external_actions=0  |  tokens_used=0",
        ha="center", va="center", fontsize=8.0, family="monospace", color=ink, linespacing=1.45,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ARCH_PNG, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(doc: dict) -> None:
    trenz = doc["trenz_truncated_stream"]
    env = trenz["envelope_all_recovered"]
    end = doc["endeavour_timing_tomography"]
    fleets = doc["wave_fleets"]
    decomp = fleets["law_of_total_brier_variance"]
    wdb = doc["wdb_morphology_vs_provenance"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=200)
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle(
        "Entry 045: Truncated-Tail Envelopes, Endeavour 625-Case Timing Separability, & CERN Fleets (93/93 SymPy Proofs)",
        fontsize=12.8, fontweight="bold", family="serif", color="#111111", y=0.98,
    )

    blue = "#1D4ED8"
    dark = "#111827"
    pink = "#DB2777"
    slate = "#64748B"

    # Panel A: Trenz 4.36 GiB Truncated-Tail Exact Envelope (Theorem 91 / F47a)
    ax = axes[0, 0]
    metrics = ["Observed\nalpha", "Missing\nTail u", "Phi_4^min\n(Flat Tail)", "Phi_4^max\n(Peak Tail)", "Envelope\nWidth"]
    vals = [env["alpha_observed"], env["u_unobserved"], env["phi4_min"], env["phi4_max"], env["phi4_width"]]
    cols = [blue, pink, slate, dark, pink]
    bars = ax.bar(range(len(metrics)), vals, color=cols, edgecolor="#111111", linewidth=0.8)
    ax.axhline(0.12, color="#111111", linestyle="--", linewidth=0.9, label="tau = 0.12")
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=8.0)
    ax.set_ylabel("Probability / Sharpness", fontsize=9.0)
    ax.set_ylim(0, 0.85)
    ax.set_title("(A) Trenz 64.13% Truncated-Tail Envelope (THM-91 / F47a)", fontsize=10.3, fontweight="bold", family="serif")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.4f}", ha="center", va="bottom", fontsize=8.2, family="monospace")
    ax.text(0.98, 0.94, f"A_0.12 in [{env['a_tau_min']}, {env['a_tau_max']}]\nGate -> TRUNCATED_DEFER\n129,527 files / 5.58 GB",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec=pink, lw=0.8))

    # Panel B: Endeavour 625-Case Exact Elementary-Symmetric Separability (Theorem 92)
    ax = axes[0, 1]
    prof = end["order_profile"]
    ks = [r["k"] for r in prof]
    obs = [r["accept_rate_obs"] for r in prof]
    thm = [r["accept_rate_thm92"] for r in prof]
    phi4s = [r["phi4"] for r in prof]
    ax.plot(ks, thm, linestyle="--", linewidth=2.4, color=dark, label="THM-92 e_k(s)/C(4,k)")
    ax.scatter(ks, obs, s=68, color=blue, edgecolor="#111111", zorder=5, label="Observed RTL (625 cases)")
    ax.plot(ks, phi4s, marker="s", linewidth=1.8, markersize=6, color=pink, label="U-Shaped Phi_4(r_k)")
    ax.axhline(0.12, color=slate, linestyle=":", linewidth=1.1, label="tau = 0.12 crossing")
    for k, o, p4 in zip(ks, obs, phi4s):
        if k == 1:
            ax.text(k, o - 0.065, f"{o:.3f}", ha="center", va="top", fontsize=7.8, family="monospace", color=blue)
        else:
            ax.text(k, o + 0.04, f"{o:.3f}", ha="center", va="bottom", fontsize=7.8, family="monospace", color=blue)
        if k in (0, 4):
            ax.text(k, p4 - 0.065, f"A={prof[k]['a_tau']}", ha="center", va="top", fontsize=7.5, family="monospace", color=pink)
        else:
            ax.text(k, p4 + 0.032, f"A={prof[k]['a_tau']}", ha="center", va="bottom", fontsize=7.5, family="monospace", color=pink)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}\n({prof[k]['family']})" for k in ks], fontsize=7.8)
    ax.set_ylabel("Acceptance Rate / Phi_4", fontsize=9.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_title("(B) Endeavour AMACv2 Exact Separability (THM-92)", fontsize=10.3, fontweight="bold", family="serif")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.3, framealpha=0.92)
    ax.text(0.98, 0.94, "max |obs - THM92| = 0.0000\nSpearman rho = -1.0000\nExact perm p = 0.008333",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#111111", lw=0.7))

    # Panel C: Wave 2-5 Monoculture Sharpness Gap & Total Brier Variance (Theorem 93 / F47b)
    ax = axes[1, 0]
    gnames = ["FELIX 32\n(26/32 fail)", "Lattice 54\n(39/54 16b)", "WIC 12\n(12/12 open)", "XSA 16\n(8 PLM/1 PSM)", "D_between\n(4 Groups)", "D_total\n(All 114)"]
    pg = decomp["per_group"]
    gvals = [
        pg["felix_timing_32"]["d_within"],
        pg["lattice_54_modern_vs_legacy16"]["d_within"],
        pg["wic_12_clean_vs_open_posture"]["d_within"],
        pg["xsa_8_plm_diverse_vs_psm_mono"]["d_within"],
        decomp["d_between"],
        decomp["d_total"],
    ]
    gcols = [blue, slate, pink, dark, pink, blue]
    bars = ax.bar(range(len(gnames)), gvals, color=gcols, edgecolor="#111111", linewidth=0.8)
    ax.set_xticks(range(len(gnames)))
    ax.set_xticklabels(gnames, fontsize=7.5)
    ax.set_ylabel("Theorem 15 Disagreement D_k", fontsize=9.0)
    ax.set_ylim(0, 0.62)
    ax.set_title("(C) Wave 2-5 Law of Total Brier Variance (THM-93 / F47b)", fontsize=10.3, fontweight="bold", family="serif")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for b, v in zip(bars, gvals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=7.9, family="monospace")
    ax.text(0.03, 0.94, f"XSA Monoculture Gap = {fleets['xsa_8']['monoculture_sharpness_gap']:.4f}\n"
                        f"Residual = {decomp['decomposition_residual']:.2e}\n9,965 Manifest: 0 unaccounted",
            transform=ax.transAxes, ha="left", va="top", fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F8FAFC", ec="#111111", lw=0.7))

    # Panel D: WDB Physical Morphology vs Symbolic Provenance Deficit (F47c)
    ax = axes[1, 1]
    phys = wdb["physical_morphology_metrics"]["probs"]
    items = sorted(phys.items(), key=lambda kv: kv[1])
    lbls = [k.replace("-like", "").replace("state-or-enumerated-scalar", "enum-scalar").replace("serial-or-bursty-control", "serial-ctrl").replace("enumerated-vector", "enum-vec").replace("reset-or-sparse-control", "reset-ctrl").replace("mixed-or-complex-data", "mixed-data").replace("complex-or-wide-data", "wide-data") for k, _ in items]
    pvals = [v for _, v in items]
    bcols = [blue if v > 0.12 else slate for v in pvals]
    bars = ax.barh(range(len(lbls)), pvals, color=bcols, edgecolor="#111111", linewidth=0.6)
    ax.axvline(0.12, color=pink, linestyle="--", linewidth=1.1, label="tau = 0.12 (4 classes > tau)")
    ax.set_yticks(range(len(lbls)))
    ax.set_yticklabels(lbls, fontsize=8.0, family="monospace")
    ax.set_xlim(0, 0.56)
    ax.set_xlabel("Proportion of 363 WDB Storage Streams (10.76M Events)", fontsize=8.5)
    ax.set_title("(D) WDB Physical Diversity vs Symbolic Deficit (F47c)", fontsize=10.3, fontweight="bold", family="serif")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    for b, v in zip(bars, pvals):
        ax.text(v + 0.008, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=7.8, family="monospace")
    ax.text(0.98, 0.08, f"Physical: A_0.12=4, Phi_4={wdb['physical_morphology_metrics']['phi4']:.4f}\n"
                        f"Symbolic: 360/363 unmapped\nPhi_4 = {wdb['symbolic_provenance_metrics']['phi4']:.4f} (+{wdb['phi4_provenance_gap']:.4f} gap)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFF1F2", ec=pink, lw=0.8))
    ax.legend(loc="lower right", bbox_to_anchor=(0.98, 0.34), fontsize=7.4, framealpha=0.92)

    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(SCORECARD_PNG, dpi=200, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    doc = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    render_halbwachs(doc)
    render_scorecard(doc)
    print(f"[ENTRY 045 FIGURES RENDERED] {ARCH_PNG.name} ({ARCH_PNG.stat().st_size} B) | {SCORECARD_PNG.name} ({SCORECARD_PNG.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
