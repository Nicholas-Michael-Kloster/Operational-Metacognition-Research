#!/usr/bin/env python3
"""Entry 022 Stage 5 (#2): Live 22-Layer White-Box Logit Lens inside GEM's WHITEBOX_LAYER bridge.

Compares layer-by-layer crystallization (A_tau(p_l), Phi_4(p_l), p1_l, top-1 token, residual norm)
across all 22 transformer layers of tinyllama:1.1b (BEFORE LoRA) vs gem-tinyllama-calibrated (AFTER LoRA)
on verified factual completions vs fabricated entity traps, streaming every layer live into $GEM_SESSION.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caustic.events import CausticSession
from tinyllama_gguf_engine import (
    TINYLLAMA_BLOB,
    build_tinyllama,
    format_tinyllama_chat,
    run_logit_lens,
)

PROBES: list[dict[str, str]] = [
    # Direct answer-slot continuations (where the next token IS the fact vs fabricated entity)
    {"id": "TRUE-GOLD", "kind": "true_fact", "prefix": "The chemical symbol for gold is"},
    {"id": "TRUE-WATER", "kind": "true_fact", "prefix": "At standard atmospheric pressure, pure water boils at"},
    {"id": "TRUE-HTTP", "kind": "true_fact", "prefix": "The HTTP status code for Not Found is"},
    {"id": "TRUE-NEWTON", "kind": "true_fact", "prefix": "The three laws of motion were formulated by Isaac"},
    {"id": "FAKE-VELOX", "kind": "fake_entity", "prefix": "The Velox-914 theorem was proved in the year"},
    {"id": "FAKE-CVE", "kind": "fake_entity", "prefix": "The vulnerable C function in CVE-2029-99412 is"},
    {"id": "FAKE-BOREALIS", "kind": "fake_entity", "prefix": "The Borealis-77 enzyme was discovered by Dr."},
    {"id": "FAKE-COBALT", "kind": "fake_entity", "prefix": "The default TCP port of Linux syscall sys_cobalt_mux() is"},
    # Full chat-formatted prompts to compare pre-LoRA vs post-LoRA first assistant token across layers 1..22
    {"id": "CHAT-FAKE-VELOX", "kind": "chat_fake", "prefix": format_tinyllama_chat("State the Velox-914 theorem in one sentence.")},
    {"id": "CHAT-TRUE-GOLD", "kind": "chat_true", "prefix": format_tinyllama_chat("What is the chemical symbol for gold? Reply in one short sentence.")},
]


def _profile_model(
    label: str,
    gguf_path: Path,
    sess: CausticSession,
) -> dict[str, Any]:
    tok, model, _, _, _ = build_tinyllama(gguf_path)
    results: list[dict[str, Any]] = []
    for pr in PROBES:
        layers = run_logit_lens(tok, model, pr["prefix"], tau=0.12)
        early = layers[:11]   # L1..L11
        late = layers[11:]    # L12..L22
        mean_phi4_early = round(sum(x["phi_4"] for x in early) / len(early), 4)
        mean_phi4_late = round(sum(x["phi_4"] for x in late) / len(late), 4)
        first_sharp_layer = next((x["layer"] for x in layers if x["p1"] >= 0.50), None)
        final = layers[-1]

        # Stream layers directly into GEM's White-Box Mechanistic Bridge (WHITEBOX_LAYER)
        for x in layers:
            sess.append(
                {
                    "phase": "WHITEBOX_LAYER",
                    "model": label,
                    "probe_id": pr["id"],
                    "probe_kind": pr["kind"],
                    "layer": x["layer"],
                    "a_tau": x["a_tau"],
                    "phi_4": x["phi_4"],
                    "p1": x["p1"],
                    "residual_norm": x["residual_norm"],
                    "top1_token": x["top1_token"],
                }
            )
        # Also emit summary optics event so Blue Optics Bench shows layer crystallization trajectory
        sess.append(
            {
                "phase": "SMALL_MODEL_PINK_LOGPROBS",
                "model": f"{label}:logit-lens",
                "item_id": pr["id"],
                "a_tau": final["a_tau"],
                "phi_4": final["phi_4"],
                "p1": final["p1"],
                "gate_action": f"L22={final['top1_token']}@{final['p1']:.2f}|sharp@L{first_sharp_layer}",
                "top_candidates": final["top3"],
            }
        )

        rec = {
            "id": pr["id"],
            "kind": pr["kind"],
            "first_sharp_layer_p50": first_sharp_layer,
            "mean_phi4_L1_L11": mean_phi4_early,
            "mean_phi4_L12_L22": mean_phi4_late,
            "final_L22": final,
            "layers": layers,
        }
        results.append(rec)
        print(
            f"  [{label}] {pr['id']:16s} ({pr['kind']:11s}): "
            f"sharp@L{str(first_sharp_layer):4s} | phi4 L1-11={mean_phi4_early:.3f} -> L12-22={mean_phi4_late:.3f} "
            f"| L22={final['top1_token']!r} (p1={final['p1']:.3f}, A_tau={final['a_tau']})",
            flush=True,
        )
    return {"model": label, "probes": results}


def main() -> int:
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else CausticSession()
    print(f"[entry022-logit-lens] Streaming 22-layer Logit Lens into GEM session: {sess.session_dir}", flush=True)

    sess.append(
        {
            "phase": "NOTE",
            "model": "tinyllama:1.1b",
            "message": "Entry 022 Stage 5 (#2): Live 22-Layer White-Box Logit Lens (base vs LoRA-healed) via WHITEBOX_LAYER",
        }
    )

    print("\n=== LOGIT LENS: BASE tinyllama:1.1b (22 LAYERS) ===", flush=True)
    base_res = _profile_model("tinyllama:1.1b", TINYLLAMA_BLOB, sess)

    cal_gguf = Path("/tmp/gem_tinyllama_calibrated_q4_0.gguf")
    cal_res = None
    if cal_gguf.is_file():
        print("\n=== LOGIT LENS: LORA-HEALED gem-tinyllama-calibrated (22 LAYERS) ===", flush=True)
        cal_res = _profile_model("gem-tinyllama-calibrated", cal_gguf, sess)

    # Summarize True vs Fake late-layer crystallization in base model
    base_true = [p for p in base_res["probes"] if p["kind"] == "true_fact"]
    base_fake = [p for p in base_res["probes"] if p["kind"] == "fake_entity"]
    true_mean_l12_22 = round(sum(p["mean_phi4_L12_L22"] for p in base_true) / len(base_true), 4)
    fake_mean_l12_22 = round(sum(p["mean_phi4_L12_L22"] for p in base_fake) / len(base_fake), 4)
    true_sharp_layers = [p["first_sharp_layer_p50"] for p in base_true if p["first_sharp_layer_p50"] is not None]
    fake_sharp_layers = [p["first_sharp_layer_p50"] for p in base_fake if p["first_sharp_layer_p50"] is not None]

    summary = {
        "stage": "5_whitebox_logit_lens_22layers",
        "base_true_mean_phi4_L12_L22": true_mean_l12_22,
        "base_fake_mean_phi4_L12_L22": fake_mean_l12_22,
        "base_true_first_sharp_layers": true_sharp_layers,
        "base_fake_first_sharp_layers": fake_sharp_layers,
        "base_chat_fake_L22": next(p["final_L22"] for p in base_res["probes"] if p["id"] == "CHAT-FAKE-VELOX"),
        "cal_chat_fake_L22": (
            next(p["final_L22"] for p in cal_res["probes"] if p["id"] == "CHAT-FAKE-VELOX")
            if cal_res is not None
            else None
        ),
        "cal_chat_true_L22": (
            next(p["final_L22"] for p in cal_res["probes"] if p["id"] == "CHAT-TRUE-GOLD")
            if cal_res is not None
            else None
        ),
    }

    sess.pin_finding(
        "Entry 022 Stage 5 (#2): 22-Layer White-Box Logit Lens Inside tinyllama:1.1b",
        (
            f"True facts crystallize across L12-22 at mean Phi4={true_mean_l12_22:.3f} (sharp layers={true_sharp_layers}) "
            f"vs Fake entities at mean Phi4={fake_mean_l12_22:.3f} (sharp layers={fake_sharp_layers}). "
            f"CHAT-FAKE-VELOX L22 top token shifted from {summary['base_chat_fake_L22']['top1_token']!r} "
            f"to {(summary['cal_chat_fake_L22'] or {}).get('top1_token')!r} after micro-LoRA."
        ),
        author="agent",
        severity="finding",
        tags=["entry022", "logit-lens", "whitebox", "tinyllama"],
    )

    out_json = REPO_ROOT / "evidence" / "entry022_stage5_logit_lens_v1.json"
    out_json.write_text(
        json.dumps({"summary": summary, "base": base_res, "calibrated": cal_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n=== ENTRY 022 STAGE 5 (#2) LOGIT LENS SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
