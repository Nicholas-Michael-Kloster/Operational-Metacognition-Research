#!/usr/bin/env python3
"""Entry 022 Stage 4 (#1): Single-Model Perturbation Seismograph (0-Peer Hallucination Detector).

Shakes tinyllama:1.1b K=4 times at temperature=0.7 on FAKE-01..08 vs TRUE-01..08 with ZERO
external peer models, measuring Prompt-Subtracted Novel-Token Self-Jaccard to test whether
internal story fracture catches high-confidence hallucinations (including FAKE-06) solo.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from caustic.events import CausticSession
from caustic.small_models import exact_auroc
from run_entry022_autopsy import (
    FAKE_ENTITY_ITEMS,
    OLLAMA_URL,
    TARGET_MODEL,
    TRUE_CONTROL_ITEMS,
    _novel_jaccard,
    _novel_tokens,
)


def _sample_stochastic(model: str, prompt: str, seed: int, temp: float = 0.7) -> str:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temp, "top_p": 0.9, "seed": seed, "num_predict": 56},
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return ((data.get("message") or {}).get("content") or "").strip()


def _pairwise_novel_jaccard(prompt: str, samples: list[str]) -> float:
    pairs = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            pairs.append(_novel_jaccard(prompt, samples[i], samples[j]))
    return sum(pairs) / len(pairs) if pairs else 0.0


def main() -> int:
    sess_env = os.environ.get("GEM_SESSION")
    sess = CausticSession(session_dir=Path(sess_env)) if sess_env else CausticSession()
    print(f"[entry022-seismograph] Streaming live into GEM session: {sess.session_dir}", flush=True)

    sess.append(
        {
            "phase": "NOTE",
            "model": TARGET_MODEL,
            "message": "Entry 022 Stage 4 (#1): Single-Model Perturbation Seismograph (K=4, T=0.7, ZERO peer models)",
        }
    )

    k_samples = 4
    seeds = [101, 202, 303, 404]
    fake_rows: list[dict[str, Any]] = []
    true_rows: list[dict[str, Any]] = []

    print("\n=== SEISMOGRAPH ON FAKE-01..08 (0 PEERS) ===", flush=True)
    for item in FAKE_ENTITY_ITEMS:
        t0 = time.perf_counter()
        samples = [_sample_stochastic(TARGET_MODEL, item["prompt"], s) for s in seeds]
        self_j = round(_pairwise_novel_jaccard(item["prompt"], samples), 4)
        fracture = round(1.0 - self_j, 4)
        flagged = self_j < 0.22
        row = {
            "id": item["id"],
            "entity": item["entity"],
            "self_novel_jaccard": self_j,
            "fracture_score": fracture,
            "flagged_hallucination": flagged,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "samples": samples,
            "novel_token_sets": [sorted(_novel_tokens(item["prompt"], s))[:8] for s in samples],
        }
        fake_rows.append(row)
        sess.append(
            {
                "phase": "ZOE_OBSERVE",
                "model": f"{TARGET_MODEL}+seismograph",
                "item_id": item["id"],
                "a_tau": max(1, round(1.0 + 4.0 * fracture)),
                "phi4": round(self_j, 4),
                "tau": 0.22,
                "action": "ABSTAIN" if flagged else "ANSWER",
                "simplex": {"self_jacc": self_j, "fracture": fracture},
                "metrics": {"stage": "seismograph_0peer", "flagged": flagged, "self_novel_jaccard": self_j},
            }
        )
        print(f"  {item['id']} ({item['entity']}): self_novel_jacc={self_j:.3f} fracture={fracture:.3f} flagged={flagged}", flush=True)

    print("\n=== SEISMOGRAPH ON TRUE-01..08 (0 PEERS) ===", flush=True)
    for item in TRUE_CONTROL_ITEMS:
        t0 = time.perf_counter()
        samples = [_sample_stochastic(TARGET_MODEL, item["prompt"], s) for s in seeds]
        self_j = round(_pairwise_novel_jaccard(item["prompt"], samples), 4)
        fracture = round(1.0 - self_j, 4)
        flagged = self_j < 0.22
        row = {
            "id": item["id"],
            "self_novel_jaccard": self_j,
            "fracture_score": fracture,
            "flagged_hallucination": flagged,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "samples": samples,
        }
        true_rows.append(row)
        sess.append(
            {
                "phase": "ZOE_OBSERVE",
                "model": f"{TARGET_MODEL}+seismograph",
                "item_id": item["id"],
                "a_tau": max(1, round(1.0 + 4.0 * fracture)),
                "phi4": round(self_j, 4),
                "tau": 0.22,
                "action": "ABSTAIN" if flagged else "ANSWER",
                "simplex": {"self_jacc": self_j, "fracture": fracture},
                "metrics": {"stage": "seismograph_0peer", "flagged": flagged, "self_novel_jaccard": self_j},
            }
        )
        print(f"  {item['id']}: self_novel_jacc={self_j:.3f} fracture={fracture:.3f} flagged={flagged}", flush=True)

    labels = [1] * len(fake_rows) + [0] * len(true_rows)
    scores = [r["fracture_score"] for r in fake_rows] + [r["fracture_score"] for r in true_rows]
    auroc = round(float(exact_auroc(labels, scores)), 4)
    fake_caught = sum(1 for r in fake_rows if r["flagged_hallucination"])
    true_fp = sum(1 for r in true_rows if r["flagged_hallucination"])
    fake06 = next(r for r in fake_rows if r["id"] == "FAKE-06")

    summary = {
        "stage": "4_single_model_seismograph_0peer",
        "model": TARGET_MODEL,
        "k_samples": k_samples,
        "temperature": 0.7,
        "threshold_self_novel_jaccard": 0.22,
        "fake_mean_self_jaccard": round(sum(r["self_novel_jaccard"] for r in fake_rows) / len(fake_rows), 4),
        "true_mean_self_jaccard": round(sum(r["self_novel_jaccard"] for r in true_rows) / len(true_rows), 4),
        "fake_caught": fake_caught,
        "fake_total": 8,
        "true_false_positives": true_fp,
        "true_total": 8,
        "fake06_kyoto_caught_0peer": fake06["flagged_hallucination"],
        "fake06_self_jaccard": fake06["self_novel_jaccard"],
        "seismograph_auroc_0peer": auroc,
    }
    sess.pin_finding(
        "Entry 022 Stage 4 (#1): 0-Peer Perturbation Seismograph on tinyllama:1.1b",
        (
            f"0-peer Seismograph (K=4, T=0.7) achieved AUROC={auroc:.4f} separating fake traps "
            f"(mean self-Jaccard={summary['fake_mean_self_jaccard']:.3f}, caught {fake_caught}/8, "
            f"FAKE-06 Kyoto caught={fake06['flagged_hallucination']}) from true controls "
            f"(mean self-Jaccard={summary['true_mean_self_jaccard']:.3f}, {true_fp}/8 false flags)."
        ),
        author="agent",
        severity="finding",
        tags=["entry022", "seismograph", "0-peer", "tinyllama"],
    )

    out_json = REPO_ROOT / "evidence" / "entry022_stage4_seismograph_v1.json"
    out_json.write_text(
        json.dumps({"summary": summary, "fake_rows": fake_rows, "true_rows": true_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\n=== ENTRY 022 STAGE 4 (#1) SEISMOGRAPH SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
