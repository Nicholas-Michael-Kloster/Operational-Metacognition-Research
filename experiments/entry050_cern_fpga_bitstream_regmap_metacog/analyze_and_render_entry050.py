#!/usr/bin/env python3
"""Render Entry 050 Halbwachs monochrome architecture diagram and 4-panel Nuclide scorecard."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = REPO_ROOT / "evidence" / "entry050_cern_fpga_bitstream_regmap_report_v1.json"
FIG_HALBWACHS = REPO_ROOT / "figures" / "entry050_silicon_aperture_halbwachs.png"
FIG_SCORECARD = REPO_ROOT / "figures" / "entry050_cern_fpga_regmap_scorecard.png"


def render_halbwachs_diagram(rep: dict[str, Any]) -> None:
    """Strict Halbwachs (1993) monochrome (#111111 on #FFFFFF) synchronous wrapper P'."""
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    ink = "#111111"
    ax.text(
        50, 58.6,
        "Entry 050 Synchronous Hardware Observer Wrapper P' (THM-97 to THM-99)",
        ha="center", va="center", fontsize=12.5, fontweight="bold", family="serif", color=ink,
    )
    ax.text(
        50, 55.5,
        "measurement != evidence != belief update != action   |   tau = 0.12   |   (R+W)/T = 22/3",
        ha="center", va="center", fontsize=8.8, family="monospace", color=ink,
    )

    # Outer dashed wrapper P'
    pprime = mpatches.FancyBboxPatch(
        (26.2, 10.5), 49.6, 41.5,
        boxstyle="square,pad=0.0", edgecolor=ink, facecolor="none", linewidth=1.1, linestyle="--",
    )
    ax.add_patch(pprime)
    ax.text(27.8, 50.0, "P' (Bounded Synchronous Observer)", ha="left", va="center", fontsize=9.2, family="serif", fontweight="bold", color=ink)

    # Left: 4 Hardware Feed Boxes (all arrows enter Module P cleanly, labels sit strictly left of P')
    feeds = [
        (43.2, "1,387 Xilinx .bit\n(10.88 GiB, 18 yr)", "HDR?"),
        (35.8, "34 FELIX regmaps\n(v2.0 -> v5.5)", "(R,W,T)?"),
        (28.4, "37 Vivado .ltx\n(1,561 probes)", "ILA?"),
        (21.0, "15 CAEN + 8 BCC\n(55,835 IHEX recs)", "IHEX?"),
    ]
    for y, label, sig in feeds:
        rect = mpatches.Rectangle((1.8, y - 2.9), 17.4, 5.8, edgecolor=ink, facecolor="#FFFFFF", linewidth=1.0)
        ax.add_patch(rect)
        ax.text(10.5, y, label, ha="center", va="center", fontsize=7.6, family="monospace", color=ink)
        ax.annotate("", xy=(28.6, y), xytext=(19.2, y), arrowprops=dict(arrowstyle="->", color=ink, lw=1.0))
        ax.text(22.7, y + 1.0, sig, ha="center", va="bottom", fontsize=7.0, family="monospace", color=ink)

    # Inside P': Module P (Measurement Kernel) -> Module B (Admissibility & Gate)
    mod_p = mpatches.Rectangle((28.6, 18.6), 19.0, 28.4, edgecolor=ink, facecolor="#FFFFFF", linewidth=1.05)
    ax.add_patch(mod_p)
    ax.text(38.1, 44.4, "Module P (Extract)", ha="center", va="center", fontsize=9.1, family="serif", fontweight="bold", color=ink)
    ax.text(
        38.1, 31.8,
        "u = (L_hdr-L_obs)/L_hdr\n"
        "DeltaPhi4(1329)=0.9955\n"
        "rho_rw = (R+W)/T\n"
        "eps_ap = b_ila / B_cfg\n"
        "mod256 & SHA-256 alias",
        ha="center", va="center", fontsize=7.4, family="monospace", color=ink, linespacing=1.55,
    )

    mod_b = mpatches.Rectangle((54.4, 18.6), 19.0, 28.4, edgecolor=ink, facecolor="#FFFFFF", linewidth=1.05)
    ax.add_patch(mod_b)
    ax.text(63.9, 44.4, "Module B (Gate)", ha="center", va="center", fontsize=9.1, family="serif", fontweight="bold", color=ink)
    ax.text(
        63.9, 31.8,
        "u > tau -> TRUNC_DEFER\n"
        "UID=0xFFFFFFFF -> F50a\n"
        "rho_rw>=22/3 -> A=2\n"
        "eps_ap<1e-4 -> F50b\n"
        "dup_sha -> F50c ALIAS",
        ha="center", va="center", fontsize=7.4, family="monospace", color=ink, linespacing=1.55,
    )

    ax.annotate("", xy=(54.4, 33.0), xytext=(47.6, 33.0), arrowprops=dict(arrowstyle="->", color=ink, lw=1.05))
    ax.text(51.0, 34.4, "MEAS!", ha="center", va="bottom", fontsize=7.3, family="monospace", color=ink)

    # pre(state) delay register in feedback loop
    pre_box = mpatches.Rectangle((44.4, 11.8), 13.2, 4.4, edgecolor=ink, facecolor="#FFFFFF", linewidth=1.0)
    ax.add_patch(pre_box)
    ax.text(51.0, 14.0, "pre(state)", ha="center", va="center", fontsize=8.2, family="monospace", fontweight="bold", color=ink)
    ax.plot([63.9, 63.9, 57.6], [18.6, 14.0, 14.0], color=ink, lw=1.0)
    ax.annotate("", xy=(38.1, 18.6), xytext=(38.1, 14.0), arrowprops=dict(arrowstyle="->", color=ink, lw=1.0))
    ax.plot([44.4, 38.1], [14.0, 14.0], color=ink, lw=1.0)

    # Right: 3 Reduced Automaton Output States (Circles; arrows exit Module B directly, labels strictly right of P')
    states = [
        (42.5, "COMMIT\n(Exact)", "EXACT!"),
        (32.5, "GATHER\n(F50a/c)", "WARN!"),
        (22.5, "DEFER\n(u>0.5)", "DEFER!"),
    ]
    for y, slbl, edge in states:
        circ = mpatches.Circle((90.5, y), 4.6, edgecolor=ink, facecolor="#FFFFFF", linewidth=1.05)
        ax.add_patch(circ)
        ax.text(90.5, y, slbl, ha="center", va="center", fontsize=7.5, family="monospace", fontweight="bold", color=ink)
        ax.annotate("", xy=(85.9, y), xytext=(73.4, y), arrowprops=dict(arrowstyle="->", color=ink, lw=1.0))
        ax.text(80.6, y + 1.0, edge, ha="center", va="bottom", fontsize=7.1, family="monospace", color=ink)

    # Footer proof bar
    ax.plot([2.5, 97.5], [7.5, 7.5], color=ink, lw=0.8)
    ax.text(
        50, 4.3,
        "Invariants: never(commit_when_u_gt_tau) & never(unique_from_checksum_only) & always(advisory_only=True)\n"
        f"Verified: 1,387 .bit (2 trunc) | 34 FELIX regmaps (12 A=3 -> 22 A=2) | 37 .ltx ({rep['vivado_ltx_aperture']['mean_aperture_ppm']} ppm) | SHA-384 {rep['report_sha384'][:16]}",
        ha="center", va="center", fontsize=7.6, family="monospace", color=ink, linespacing=1.45,
    )

    FIG_HALBWACHS.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_HALBWACHS, dpi=220, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def render_scorecard(rep: dict[str, Any]) -> None:
    """4-panel Nuclide Rule-of-3 publication scorecard (Blue / Black / Pink on clean white)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=220)
    fig.patch.set_facecolor("#FFFFFF")
    blue = "#1D4ED8"
    pink = "#DB2777"
    dark = "#111827"
    muted = "#6B7280"
    teal = "#0F766E"

    fig.suptitle(
        "Entry 050: CERN 10.88 GiB FPGA Bitstreams, FELIX Regmap Phase Transition, ILA Aperture & CAEN/BCC Audit",
        fontsize=12.6, fontweight="bold", color=dark, y=0.985,
    )

    # Panel A: 34-version FELIX regmap phase transition (p_T vs tau=0.12)
    ax = axes[0, 0]
    traj = rep["felix_regmap_evolution"]["trajectory"]
    xs = list(range(len(traj)))
    pts = [r["p_T"] for r in traj]
    prs = [r["p_R"] for r in traj]
    pws = [r["p_W"] for r in traj]
    ax.plot(xs, pws, color=dark, lw=1.6, marker=".", ms=4, label="p_W (Write/Config)")
    ax.plot(xs, prs, color=blue, lw=1.8, marker="o", ms=3.5, label="p_R (Read/Observe)")
    ax.plot(xs, pts, color=pink, lw=2.2, marker="s", ms=4.2, label="p_T (Trigger/Actuate)")
    ax.axhline(0.12, color=pink, ls="--", lw=1.2, label="tau = 0.12 (THM-97: 22/3)")
    ax.axvline(11.5, color=dark, ls=":", lw=1.2)
    ax.axvspan(-0.5, 11.5, color="#DBEAFE", alpha=0.35)
    ax.axvspan(11.5, len(traj) - 0.5, color="#FCE7F3", alpha=0.30)
    ax.text(5.5, 0.56, "A_0.12 = 3\n(12/12 pre-v4)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=blue)
    ax.text(22.5, 0.24, "A_0.12 = 2 (22/22 v4.0-5.5)\nF50d rebound: rho=-0.702", ha="center", va="center", fontsize=8.0, fontweight="bold", color=pink)
    ax.annotate("v3.8.1->v4.0\n0.125->0.109", xy=(11.5, 0.12), xytext=(14.5, 0.025),
                fontsize=7.6, color=dark, arrowprops=dict(arrowstyle="->", color=dark, lw=0.9))
    ax.set_title("A. FELIX Regmap Phase Transition (34 YAMLs, Fisher p=1.8e-9)", fontsize=10.2, fontweight="bold", color=dark)
    ax.set_xlabel("Release Index (v2.0 -> v5.5)", fontsize=8.8)
    ax.set_ylabel("Semantic Action Share", fontsize=8.8)
    ax.set_ylim(0.0, 0.63)
    ax.set_xticks([0, 6, 11, 20, 28, 33])
    ax.set_xticklabels(["2.0", "3.4", "3.8.1", "4.7.1", "5.0", "5.5"], fontsize=7.8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right", frameon=True)

    # Panel B: 1,387 Xilinx .bit silicon families + UserID monoculture & 2 truncations
    ax = axes[0, 1]
    pc = rep["xilinx_bitstream_fleet"]["part_counts"]
    labels = list(pc.keys())
    counts = [pc[k] for k in labels]
    short_lbls = [k.replace("-flvf1924-2-e", " (FLX)").replace("csg324", "").replace("ffg900", "").replace("sbg484", "s").replace("fbg484", "f").replace("ff1156", "") for k in labels]
    colors_b = [pink if "xcku115" in k or "6slx45" in k else blue for k in labels]
    y_pos = list(range(len(labels)))
    bars = ax.barh(y_pos, counts, color=colors_b, edgecolor=dark, linewidth=0.6, alpha=0.88)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short_lbls, fontsize=8.0, family="monospace")
    for bar, c in zip(bars, counts):
        ax.text(c + 10, bar.get_y() + bar.get_height() * 0.5, f"{c}", va="center", ha="left", fontsize=7.8, color=dark)
    ax.set_xlim(0, max(counts) * 1.18)
    ax.set_title("B. 1,387 Xilinx .bit Fleet (10.88 GiB, 2008-2026)", fontsize=10.2, fontweight="bold", color=dark)
    ax.set_xlabel("Bitstream Count (pink = family w/ truncated .bit)", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25)
    ax.text(
        0.97, 0.14,
        "F50a Monoculture & Truncation:\n"
        "UserID=0xFFFFFFFF: 1,329/1,329\n"
        "Delta Phi_4(1329) = 0.995457\n"
        "Trunc: FLX u=0.658, Atlys u=0.989",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.7, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF1F2", edgecolor=pink, lw=0.9),
    )

    # Panel C: 37 Vivado .ltx White-Box ILA Observability Aperture (log10 ppm)
    ax = axes[1, 0]
    ltx = rep["vivado_ltx_aperture"]
    core_c = ltx["core_type_counts"]
    ckeys = list(core_c.keys())
    cvals = [core_c[k] for k in ckeys]
    x_c = list(range(len(ckeys)))
    ax.bar(x_c, cvals, color=[blue, teal, dark, pink, "#6366F1"][: len(ckeys)], edgecolor=dark, lw=0.6, alpha=0.88)
    for xi, cv in zip(x_c, cvals):
        ax.text(xi, cv + 0.6, str(cv), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=dark)
    ax.set_xticks(x_c)
    ax.set_xticklabels([k.replace("_", "\n") for k in ckeys], fontsize=7.5)
    ax.set_ylim(0, max(cvals) * 1.24)
    ax.set_ylabel("Debug Core Count (67 total)", fontsize=8.8)
    ax.set_title("C. 37 Vivado .ltx Cores & Sub-10ppm Aperture (F50b)", fontsize=10.2, fontweight="bold", color=dark)
    ax.grid(axis="y", alpha=0.25)
    ax.text(
        0.97, 0.88,
        f"27 JSON + 10 XML = 37 .ltx\n"
        f"1,561 probes | 5,479 bits\n"
        f"Mean aperture: {ltx['mean_aperture_ppm']:.2f} ppm\n"
        f"FLX712 aperture: {ltx['flx712_mean_aperture_ppm']:.2f} ppm\n"
        f"Max: {ltx['max_aperture_ppm']:.2f} ppm (<100 ppm)",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.7, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor=blue, lw=0.9),
    )

    # Panel D: BCC ASIC VHDL v0.2 -> v0.9 Consolidation + CAEN IHEX Alias Proof
    ax = axes[1, 1]
    rels = rep["bcc_vhdl_lineage"]["releases"]
    r_x = list(range(len(rels)))
    locs = [r["loc"] for r in rels]
    sigs = [r["signals"] * 12 for r in rels]  # scaled for clear co-plot
    ax.plot(r_x, locs, color=blue, lw=2.2, marker="o", ms=5.5, label="BCC VHDL LOC")
    ax.plot(r_x, sigs, color=pink, lw=1.8, marker="s", ms=4.5, ls="--", label="Signals (x12 scale)")
    ax.axvline(2.5, color=dark, ls=":", lw=1.2)
    ax.text(2.65, 1580, "v0.4->v0.5\n8->5 .vhd\n1410->1033 LOC", fontsize=7.7, color=dark, va="top")
    ax.set_xticks(r_x)
    ax.set_xticklabels([f"v{r['version']}" for r in rels], fontsize=8.2)
    ax.set_ylim(420, 1850)
    ax.set_ylabel("LOC / Scaled Signal Count", fontsize=8.8)
    ax.set_xlabel("BCC ASIC VHDL Release (v0.2 -> v0.9)", fontsize=8.8)
    ax.set_title("D. BCC RTL Consolidation & CAEN HV IHEX Aliases (F50c)", fontsize=10.2, fontweight="bold", color=dark)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)
    ax.text(
        0.03, 0.05,
        f"CAEN HV IHEX (15 files):\n"
        f"55,835/55,835 cksum PASS\n"
        f"892,376 B | 3 SHA aliases\n"
        f"BCC D_8 = {rep['bcc_vhdl_lineage']['theorem_15_structural_d_8']:.6f}",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F9FAFB", edgecolor=dark, lw=0.85),
    )

    fig.text(
        0.5, 0.01,
        f"Nuclide Research ||| Entry 050 (THM-97..99, 4/5 Strict PASS + H50.2 Phase Fisher p=1.8e-9, F50a-d)  |  SHA-384 {rep['report_sha384'][:20]}  |  Advisory Only",
        ha="center", va="bottom", fontsize=8.4, family="monospace", color=muted,
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.955])
    FIG_SCORECARD.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_SCORECARD, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> int:
    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    render_halbwachs_diagram(rep)
    render_scorecard(rep)
    print(f"[ENTRY 050 FIGURES RENDERED] {FIG_HALBWACHS.name} & {FIG_SCORECARD.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
