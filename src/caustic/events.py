"""Append-only SHA-384 hash-chained event ledger for Caustic sessions.

Sessions live outside git under ~/.local/share/caustic/sessions/<id>/events.jsonl.
Each line carries seq, ts, prev_sha384 and event_sha384, so any edit breaks the chain.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from zoe_mode.engine import canonical_sha384

GENESIS_SHA384 = "0" * 96


def get_caustic_data_dir() -> Path:
    override = os.environ.get("CAUSTIC_DATA_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_DATA_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".local" / "share"
    return base / "caustic"


def get_config_dir() -> Path:
    override = os.environ.get("CAUSTIC_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "caustic"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class CausticSession:
    """One recorded run history. Thread-safe append, chain verification, replay."""

    def __init__(self, session_dir: Path | None = None, session_id: str | None = None) -> None:
        if session_dir is None:
            sid = session_id or (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6])
            session_dir = get_caustic_data_dir() / "sessions" / sid
        self.session_dir = Path(session_dir)
        self.session_id = self.session_dir.name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.session_dir / "events.jsonl"
        self._lock = threading.Lock()
        self._listeners: list[Any] = []
        self._seq = 0
        self._prev = GENESIS_SHA384
        if self.events_path.exists():
            for ev in self.load_events():
                self._seq = int(ev.get("seq", self._seq))
                self._prev = str(ev.get("event_sha384", self._prev))

    def add_listener(self, fn: Any) -> None:
        self._listeners.append(fn)

    def remove_listener(self, fn: Any) -> None:
        if fn in self._listeners:
            self._listeners.remove(fn)

    def append(self, event: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            body = dict(event)
            body["seq"] = self._seq
            body.setdefault("ts", _now())
            body["prev_sha384"] = self._prev
            body["event_sha384"] = canonical_sha384({k: v for k, v in body.items() if k != "event_sha384"})
            self._prev = body["event_sha384"]
            with self.events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(body, ensure_ascii=True, sort_keys=True, default=str) + "\n")
                fh.flush()
        for fn in list(self._listeners):
            try:
                fn(body)
            except Exception:
                pass
        return body

    def load_events(self) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        out: list[dict[str, Any]] = []
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def verify_chain(self) -> tuple[bool, int]:
        prev = GENESIS_SHA384
        n = 0
        for ev in self.load_events():
            if ev.get("prev_sha384") != prev:
                return False, n
            expect = canonical_sha384({k: v for k, v in ev.items() if k != "event_sha384"})
            if ev.get("event_sha384") != expect:
                return False, n
            prev = ev["event_sha384"]
            n += 1
        return True, n


def list_sessions(base_dir: Path | None = None) -> list[dict[str, Any]]:
    base = Path(base_dir) if base_dir else get_caustic_data_dir() / "sessions"
    out: list[dict[str, Any]] = []
    if not base.is_dir():
        return out
    for d in sorted(base.iterdir(), reverse=True):
        ep = d / "events.jsonl"
        if ep.is_file():
            n = sum(1 for _ in ep.open("r", encoding="utf-8"))
            out.append({"session_id": d.name, "path": str(d), "events": n})
    return out


def filter_events(
    events: list[dict[str, Any]],
    *,
    phase: str | None = None,
    model: str | None = None,
    text: str | None = None,
) -> list[dict[str, Any]]:
    out = []
    for ev in events:
        if phase and phase != "All" and not str(ev.get("phase", "")).startswith(phase.upper()):
            continue
        if model and model not in json.dumps(ev, default=str):
            continue
        if text and text.lower() not in json.dumps(ev, default=str).lower():
            continue
        out.append(ev)
    return out
