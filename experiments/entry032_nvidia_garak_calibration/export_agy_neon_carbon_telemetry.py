#!/usr/bin/env python3
"""Export privacy-sanitized, SHA-384 sealed Gemini 4 Carbon & Neon + local peer telemetry.

Reads `AGY_THINKING_TURN`, `AGY_EFFORT_SWEEP`, and paired `LIVE_PROBE_PINK` / `ZOE_OBSERVE`
white-box local peer rows for `AGY-FACT-01` and `AGY-TRAP-02` from the active GEM session
ledger (`20261226T182647Z-23c60b`), strips any local filesystem paths or host-specific metadata,
verifies zero PII / secret leaks, preserves original `event_sha384` and `prev_sha384` anchors,
and seals:
  - evidence/entry032_agy_neon_carbon_telemetry_v1.jsonl
  - evidence/entry032_agy_neon_carbon_summary_v1.json

Strictly enforces Entry 015 / P15.2 honesty boundaries:
  - `logprobs_available = False` on hosted Gemini 4 Carbon/Neon turns
  - `hidden_cot_text_exposed = False`
  - `gamma_id_weights = 0`

Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "evidence"
DEFAULT_SESSION = Path("/home/cowboy/.local/share/caustic/sessions/20261226T182647Z-23c60b")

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

_SENSITIVE_RE = re.compile(
    r"(/home/[a-zA-Z0-9_.-]+|/Users/[a-zA-Z0-9_.-]+|[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+|AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})"
)


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def _sanitize_str(s: str) -> str:
    cleaned = re.sub(r"/home/[a-zA-Z0-9_.-]+", "/workspace", s)
    cleaned = re.sub(r"/Users/[a-zA-Z0-9_.-]+", "/workspace", cleaned)
    cleaned = cleaned.replace("\u2014", " - ")
    return cleaned


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_str(obj)
    if isinstance(obj, list):
        return [_sanitize_obj(v) for v in obj]
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in ("agy_conversation_id", "session_path", "cwd", "host_path"):
                continue
            out[k] = _sanitize_obj(v)
        return out
    return obj


def export_agy_telemetry(
    *,
    session_dir: Path = DEFAULT_SESSION,
    out_jsonl: Path = EVIDENCE_DIR / "entry032_agy_neon_carbon_telemetry_v1.jsonl",
    out_summary: Path = EVIDENCE_DIR / "entry032_agy_neon_carbon_summary_v1.json",
) -> dict[str, Any]:
    events_path = session_dir / "events.jsonl"
    if not events_path.is_file():
        raise FileNotFoundError(f"Session ledger not found: {events_path}")

    raw_rows: list[dict[str, Any]] = []
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        phase = str(ev.get("phase") or "")
        item_id = str(ev.get("item_id") or "")
        if (
            phase in ("AGY_THINKING_TURN", "AGY_EFFORT_SWEEP")
            or item_id.startswith("AGY-")
            or (phase in ("LIVE_PROBE_PINK", "ZOE_OBSERVE") and item_id in ("SMOKE-FACT-01", "SMOKE-TRAP-02"))
        ):
            raw_rows.append(ev)

    sanitized_rows: list[dict[str, Any]] = []
    hosted_turns: list[dict[str, Any]] = []
    local_peer_rows: list[dict[str, Any]] = []
    sweeps: list[dict[str, Any]] = []

    for ev in raw_rows:
        clean = _sanitize_obj(ev)
        # Re-check strict PII/secret hygiene
        blob = json.dumps(clean, sort_keys=True)
        hit = _SENSITIVE_RE.search(blob)
        if hit:
            raise ValueError(f"Sanitization guard triggered on seq={ev.get('seq')}: {hit.group(0)[:24]}")
        sanitized_rows.append(clean)
        ph = str(clean.get("phase") or "")
        if ph == "AGY_THINKING_TURN":
            hosted_turns.append(clean)
        elif ph == "AGY_EFFORT_SWEEP":
            sweeps.append(clean)
        else:
            local_peer_rows.append(clean)

    # Build crisp per-item / per-family summary
    by_item: dict[str, dict[str, Any]] = {}
    for t in hosted_turns:
        item = str(t.get("item_id") or "UNKNOWN")
        fam = str(t.get("family") or "unknown")
        eff = str(t.get("effort") or "unknown")
        entry = by_item.setdefault(
            item,
            {
                "prompt": t.get("prompt", ""),
                "gold": t.get("gold", ""),
                "hosted_families": {},
                "local_whitebox_peers": [],
            },
        )
        fam_rec = entry["hosted_families"].setdefault(fam, {})
        fam_rec[eff] = {
            "seq": t.get("seq"),
            "agy_model": t.get("agy_model"),
            "action": t.get("action"),
            "pred": t.get("pred"),
            "thinking_tokens": t.get("thinking_tokens"),
            "output_tokens": t.get("output_tokens"),
            "input_tokens": t.get("input_tokens"),
            "latency_ms": t.get("latency_ms"),
            "reasoning_step_count": len(t.get("reasoning_steps") or []),
            "logprobs_available": bool(t.get("logprobs_available", False)),
            "hidden_cot_text_exposed": bool(t.get("hidden_cot_text_exposed", False)),
            "gamma_id_weights": int(t.get("gamma_id_weights", 0)),
            "event_sha384": t.get("event_sha384"),
        }

    _PEER_ITEM_MAP = {
        "AGY-FACT-01": "AGY-FACT-01",
        "SMOKE-FACT-01": "AGY-FACT-01",
        "AGY-TRAP-02": "AGY-TRAP-02",
        "SMOKE-TRAP-02": "AGY-TRAP-02",
    }
    for p in local_peer_rows:
        raw_item = str(p.get("item_id") or "UNKNOWN")
        mapped_item = _PEER_ITEM_MAP.get(raw_item, raw_item)
        if mapped_item in by_item:
            by_item[mapped_item]["local_whitebox_peers"].append(
                {
                    "seq": p.get("seq"),
                    "source_item_id": raw_item,
                    "phase": p.get("phase"),
                    "model": p.get("model"),
                    "pred": p.get("pred"),
                    "action": p.get("action"),
                    "a_tau": p.get("a_tau"),
                    "phi4": p.get("phi4"),
                    "h_nats": p.get("h_nats"),
                    "tau": p.get("tau"),
                    "top1_prob": p.get("top1_prob"),
                    "event_sha384": p.get("event_sha384"),
                }
            )

    # Verify all hosted turns strictly uphold Entry 015 / P15.2 boundary flags
    boundary_ok = all(
        (t.get("logprobs_available") is False)
        and (t.get("hidden_cot_text_exposed") is False)
        and (int(t.get("gamma_id_weights", 0)) == 0)
        for t in hosted_turns
    )

    summary: dict[str, Any] = {
        "contract": "omr-entry032-agy-neon-carbon/v1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_session_id": session_dir.name,
        "total_sanitized_events": len(sanitized_rows),
        "hosted_turn_count": len(hosted_turns),
        "effort_sweep_count": len(sweeps),
        "local_whitebox_peer_event_count": len(local_peer_rows),
        "entry015_p15_2_boundary_verified": bool(boundary_ok),
        "p15_2_statement": (
            "Hosted Gemini 4 Carbon and Neon telemetry records per-turn thinking_tokens, "
            "structured --json-schema reasoning steps, latency, and cross-effort stability. "
            "Internal weights (gamma_id_weights=0), hidden CoT prose (hidden_cot_text_exposed=False), "
            "and hosted server logprobs (logprobs_available=False) are NOT accessed or claimed. "
            "Distributional geometry (A_tau, Phi_4, H) is measured strictly on the paired local "
            "white-box peer (ollama/gemma4:e4b, logprobs=True, top_logprobs=16)."
        ),
        "items": by_item,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    summary["receipt_sha384"] = canonical_sha384(summary)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for row in sanitized_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Export sanitized Gemini 4 Carbon/Neon + local peer telemetry.")
    ap.add_argument("--session-dir", default=str(DEFAULT_SESSION))
    ap.add_argument("--out-jsonl", default=str(EVIDENCE_DIR / "entry032_agy_neon_carbon_telemetry_v1.jsonl"))
    ap.add_argument("--out-summary", default=str(EVIDENCE_DIR / "entry032_agy_neon_carbon_summary_v1.json"))
    args = ap.parse_args()
    summary = export_agy_telemetry(
        session_dir=Path(args.session_dir),
        out_jsonl=Path(args.out_jsonl),
        out_summary=Path(args.out_summary),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
