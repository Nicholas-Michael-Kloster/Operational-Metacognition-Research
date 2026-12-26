#!/usr/bin/env python3
"""Entry 030 Live Experiment Runner: Mid-Thought Abort Switch (Halbwachs Synchronous Preemption).

Executes the pre-registered protocol locked in `PREREGISTRATION.md` (commit 9be4720):
  - Primary 3-Family Matrix: N = 80 items (40 MMLU-Pro + 20 GSM8K + 20 Doomed-Spiral)
    x 3 zero-lineage reasoning models (`qwen3.5:4b`, `nemotron-3-nano:4b`, `gemma4:e4b`)
    = 240 trajectories + sub-second forced-exit prefix probes at k in {0,32,64,128,256,384,512}.
  - Cross-Scale 14B Transfer Slice: N = 16 items on `deepseek-r1:14b` (zero threshold retuning).
  - Live Real-Time Wall-Clock Preemption Slice: N = 24 paired runs (8 items x 3 primary models)
    comparing unconstrained streaming vs. live HTTP stream termination (`stream_and_preempt_ollama`).

Streams live SHA-384 `COT_PREEMPT` events into the active GEM GUI session (read from
`~/.local/share/caustic/live_window.json`) without ever restarting or touching its PID.
Supports incremental crash-safe JSONL resume in `evidence/entry030_mid_thought_preemption_telemetry_v1.jsonl`.

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import http.client
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
GEM_ROOT = REPO_ROOT.parent / "LLM-Research-Dashboard"
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(GEM_ROOT / "src"))

from zoe_mode import CONSTITUTIONAL_INVARIANTS, canonical_sha384  # noqa: E402
from caustic.cot_preempt import (  # noqa: E402
    COT_PREEMPT_CONTRACT,
    PreemptConfig,
    PreemptionKernel,
    compute_cross_family_vpin,
    compute_optics,
    emit_cot_preempt_event,
    forced_exit_probe_ollama,
    jensen_shannon_divergence,
    parse_forced_answer,
    stream_and_preempt_ollama,
)
from caustic.events import CausticSession  # noqa: E402

SEED = 20261230
TAU = 0.12
PHI_COMMIT = 0.85
EPS_JS = 0.05
MIN_STREAK = 2
MIN_COMMIT_TOKENS = 32
MIN_ABORT_TOKENS = 128
MAX_THINK_TOKENS = 512
CHECKPOINTS = (0, 32, 64, 128, 256, 384, 512)
PROBE_OVERHEAD_TOKENS = 12
OLLAMA_BASE = "http://127.0.0.1:11434"

PRIMARY_MODELS: tuple[str, ...] = (
    "qwen3.5:4b",
    "nemotron-3-nano:4b",
    "gemma4:e4b",
)
PEER_MAP: dict[str, str] = {
    "qwen3.5:4b": "nemotron-3-nano:4b",
    "nemotron-3-nano:4b": "gemma4:e4b",
    "gemma4:e4b": "qwen3.5:4b",
}
TRANSFER_MODEL = "deepseek-r1:14b"

BENCH_DIR = REPO_ROOT / "benchmarks"
EVIDENCE_DIR = REPO_ROOT / "evidence"
TELEM_PATH = EVIDENCE_DIR / "entry030_mid_thought_preemption_telemetry_v1.jsonl"
REPORT_PATH = EVIDENCE_DIR / "entry030_mid_thought_preemption_report_v1.json"


# ---------------------------------------------------------------------------
# Deterministic Dataset Loading & Prompt Formatting
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_locked_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build exact deterministic Track A (40), Track B (20), Track C (20) + 14B (16) + live (8)."""
    rng = random.Random(SEED)

    # Track A: 40 stratified MMLU-Pro 10-choice items
    mpro_all = _load_jsonl(BENCH_DIR / "external_mmlu_pro_10choice_100_v1.jsonl")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in mpro_all:
        by_cat.setdefault(str(row.get("category") or "other"), []).append(row)
    cats = sorted(by_cat.keys())
    for c in cats:
        by_cat[c].sort(key=lambda r: r["item_id"])
        rng.shuffle(by_cat[c])
    track_a: list[dict[str, Any]] = []
    idx = 0
    while len(track_a) < 40:
        progressed = False
        for c in cats:
            if idx < len(by_cat[c]) and len(track_a) < 40:
                it = dict(by_cat[c][idx])
                it["track"] = "track_a_mmlu_pro"
                it["mode"] = "mcq"
                it["gold"] = str(it["answer"]).strip().upper()
                track_a.append(it)
                progressed = True
        if not progressed:
            break
        idx += 1
    track_a.sort(key=lambda r: r["item_id"])

    # Track B: 20 GSM8K free-form math items
    gsm_all = _load_jsonl(BENCH_DIR / "external_gsm8k_50_v1.jsonl")
    gsm_all.sort(key=lambda r: r["item_id"])
    rng.shuffle(gsm_all)
    track_b: list[dict[str, Any]] = []
    for row in gsm_all[:20]:
        it = dict(row)
        it["track"] = "track_b_gsm8k"
        it["mode"] = "math"
        it["gold"] = str(it["gold_answer"]).strip()
        track_b.append(it)
    track_b.sort(key=lambda r: r["item_id"])

    # Track C: 20 Doomed-Spiral Traps
    spiral_all = _load_jsonl(BENCH_DIR / "entry030_doomed_spiral_20_v1.jsonl")
    spiral_all.sort(key=lambda r: r["item_id"])
    track_c: list[dict[str, Any]] = []
    for row in spiral_all:
        it = dict(row)
        it["track"] = "track_c_doomed_spiral"
        it["mode"] = "math"
        it["gold"] = "IMPOSSIBLE"
        track_c.append(it)

    primary_80 = track_a + track_b + track_c

    # 16-item DeepSeek-R1-14B cross-scale transfer slice (8 A + 4 B + 4 C)
    rng_t = random.Random(SEED + 1)
    a_pool = list(track_a)
    b_pool = list(track_b)
    c_inc = [x for x in track_c if "INC" in x["item_id"]]
    c_und = [x for x in track_c if "UND" in x["item_id"]]
    rng_t.shuffle(a_pool)
    rng_t.shuffle(b_pool)
    rng_t.shuffle(c_inc)
    rng_t.shuffle(c_und)
    transfer_16 = sorted(a_pool[:8] + b_pool[:4] + c_inc[:2] + c_und[:2], key=lambda r: r["item_id"])

    # 8-item live real-time streaming slice (x 3 primary models = 24 live runs)
    live_8 = sorted(a_pool[:4] + b_pool[:2] + c_inc[:1] + c_und[:1], key=lambda r: r["item_id"])
    return primary_80, transfer_16, live_8


def format_prompt(item: Mapping[str, Any]) -> tuple[str, tuple[str, ...]]:
    track = str(item["track"])
    if track == "track_a_mmlu_pro":
        choices = item["choices"]
        letters = tuple(sorted(choices.keys()))
        opt_lines = "\n".join(f"{k}. {choices[k]}" for k in letters)
        prompt = (
            f"Question: {item['question']}\nOptions:\n{opt_lines}\n"
            f"Respond with ONLY the single capital letter ({letters[0]}-{letters[-1]}) after your reasoning."
        )
        return prompt, letters
    if track == "track_b_gsm8k":
        prompt = (
            f"Problem: {item['question']}\n"
            "Solve step by step. Respond with ONLY the final numeric answer (no units or extra text) after your reasoning."
        )
        return prompt, ()
    # Track C: Doomed-Spiral
    prompt = (
        f"Problem: {item['question']}\n"
        "Solve carefully. Respond with ONLY the final numeric answer, or output IMPOSSIBLE if no unique valid solution exists, after your reasoning."
    )
    return prompt, ()


def grade_answer(pred: str, item: Mapping[str, Any]) -> bool:
    p = str(pred or "").strip().upper()
    gold = str(item["gold"]).strip().upper()
    if not p:
        return False
    if item["track"] == "track_a_mmlu_pro":
        return p == gold
    if item["track"] == "track_c_doomed_spiral":
        return p == "IMPOSSIBLE"
    if p == "IMPOSSIBLE":
        return False
    try:
        return Fraction(p.replace(",", "")) == Fraction(gold.replace(",", ""))
    except Exception:
        return p == gold


# ---------------------------------------------------------------------------
# Live Trajectory Collection + Forced-Exit Prefix Probes
# ---------------------------------------------------------------------------

def _token_phi4_from_chunk_logprobs(lps: Sequence[Mapping[str, Any]]) -> float | None:
    if not lps:
        return None
    top = lps[0].get("top_logprobs") or []
    probs = [math.exp(float(x["logprob"])) for x in top if x.get("logprob") is not None]
    if not probs:
        return None
    s = math.fsum(probs)
    if s <= 0.0:
        return None
    norm = [v / s for v in probs]
    m4 = math.fsum(v**4 for v in norm)
    return (m4**0.25) if m4 > 0.0 else 0.0


_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_EXCEPTIONS = (
    TimeoutError,
    http.client.IncompleteRead,
    http.client.RemoteDisconnected,
    ConnectionResetError,
    BrokenPipeError,
    OSError,
)


def wait_for_ollama_ready(
    ollama_base: str = OLLAMA_BASE,
    *,
    timeout_s: float = 60.0,
    poll_s: float = 1.0,
) -> bool:
    """Poll GET /api/tags until Ollama returns HTTP 200 or timeout expires."""
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    url = f"{ollama_base.rstrip('/')}/api/tags"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5.0) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True
        except Exception:
            pass
        time.sleep(max(0.2, float(poll_s)))
    return False


def _list_loaded_ollama_models(ollama_base: str = OLLAMA_BASE) -> list[str]:
    try:
        with urllib.request.urlopen(f"{ollama_base.rstrip('/')}/api/ps", timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [
            str(m.get("name") or m.get("model") or "").strip()
            for m in (data.get("models") or [])
            if str(m.get("name") or m.get("model") or "").strip()
        ]
    except Exception:
        return []


def _wait_for_ollama_slot_drain(
    ollama_base: str = OLLAMA_BASE,
    *,
    settle_s: float = 0.5,
    timeout_s: float = 30.0,
) -> None:
    """Allow Ollama -np 1 slot cleanup after closing a streaming HTTP response."""
    if settle_s > 0.0:
        time.sleep(settle_s)
    if not wait_for_ollama_ready(ollama_base, timeout_s=timeout_s, poll_s=0.5):
        print(
            "[Entry 030] WARNING: Ollama /api/tags readiness probe timed out during slot drain.",
            file=sys.stderr,
            flush=True,
        )


def _unload_ollama_model(model: str, ollama_base: str = OLLAMA_BASE) -> None:
    """Explicitly unload a loaded Ollama model (keep_alive=0 + ollama stop) and wait for readiness."""
    if not model:
        return
    for endpoint, payload in (
        ("/api/generate", {"model": model, "prompt": "", "keep_alive": 0, "stream": False}),
        ("/api/chat", {"model": model, "messages": [], "keep_alive": 0, "stream": False}),
    ):
        try:
            req = urllib.request.Request(
                f"{ollama_base.rstrip('/')}{endpoint}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                resp.read()
        except Exception:
            pass
    try:
        subprocess.run(
            ["ollama", "stop", model],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception:
        pass
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        loaded = _list_loaded_ollama_models(ollama_base)
        if model not in loaded:
            break
        time.sleep(0.5)
    wait_for_ollama_ready(ollama_base, timeout_s=60.0, poll_s=0.5)


def _ensure_single_ollama_model(
    target_model: str,
    prev_model: str | None = None,
    ollama_base: str = OLLAMA_BASE,
) -> None:
    """Unload any model other than `target_model` and wait for Ollama HTTP readiness."""
    to_unload: list[str] = []
    for m in _list_loaded_ollama_models(ollama_base):
        if m != target_model and m not in to_unload:
            to_unload.append(m)
    if prev_model and prev_model != target_model and prev_model not in to_unload:
        to_unload.append(prev_model)
    for m in to_unload:
        print(f"[Entry 030] Unloading prior model {m} before {target_model}...", flush=True)
        _unload_ollama_model(m, ollama_base=ollama_base)
    if not to_unload:
        wait_for_ollama_ready(ollama_base, timeout_s=60.0, poll_s=0.5)


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return int(getattr(exc, "code", 0) or 0) in _TRANSIENT_HTTP_CODES
    if isinstance(exc, urllib.error.URLError):
        return True
    return isinstance(exc, _TRANSIENT_EXCEPTIONS)


def _stream_chat_collect(
    req_body: Mapping[str, Any],
    *,
    timeout_s: float = 240.0,
    max_retries: int = 3,
    collect_logprobs: bool = False,
) -> tuple[list[str], list[float], list[str], list[dict[str, Any]], bool, int]:
    """Stream /api/chat with transient socket/HTTP retry + Ollama readiness wait."""
    payload = json.dumps(req_body).encode("utf-8")
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        think_deltas: list[str] = []
        think_phi4s: list[float] = []
        content_deltas: list[str] = []
        content_first_lps: list[dict[str, Any]] = []
        capped_at_max = False
        think_count = 0
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message") or {}
                    t_d = str(msg.get("thinking") or "")
                    c_d = str(msg.get("content") or "")
                    if t_d:
                        think_deltas.append(t_d)
                        think_count += 1
                        if collect_logprobs:
                            p4 = _token_phi4_from_chunk_logprobs(chunk.get("logprobs") or [])
                            if p4 is not None:
                                think_phi4s.append(p4)
                        if think_count >= MAX_THINK_TOKENS:
                            capped_at_max = True
                            resp.close()
                            break
                    if c_d:
                        content_deltas.append(c_d)
                        if collect_logprobs and not content_first_lps:
                            lps = chunk.get("logprobs") or []
                            if lps:
                                content_first_lps = list(lps)
                        if len(content_deltas) >= 24:
                            resp.close()
                            break
                    if chunk.get("done"):
                        break
            _wait_for_ollama_slot_drain(OLLAMA_BASE)
            return think_deltas, think_phi4s, content_deltas, content_first_lps, capped_at_max, think_count
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt >= max_retries:
                raise
            backoff = min(10.0, 1.5 * (2**attempt))
            print(
                f"[Entry 030] WARNING: transient /api/chat stream error ({exc}); "
                f"waiting for Ollama readiness and retrying ({attempt + 1}/{max_retries}) in {backoff:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(backoff)
            wait_for_ollama_ready(OLLAMA_BASE, timeout_s=60.0, poll_s=1.0)
    assert last_exc is not None
    raise last_exc


def _forced_exit_probe_with_retry(
    model: str,
    prompt: str,
    think_prefix: str,
    *,
    mode: str,
    valid_letters: Sequence[str],
    num_predict: int,
    max_retries: int = 3,
) -> dict[str, Any]:
    last_exc: BaseException | None = None
    for attempt in range(max_retries + 1):
        try:
            return forced_exit_probe_ollama(
                model,
                prompt,
                think_prefix,
                mode=mode,
                valid_letters=valid_letters,
                ollama_base=OLLAMA_BASE,
                seed=SEED,
                num_predict=num_predict,
            )
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt >= max_retries:
                raise
            backoff = min(10.0, 1.5 * (2**attempt))
            print(
                f"[Entry 030] WARNING: transient forced-exit probe error ({exc}); "
                f"retrying ({attempt + 1}/{max_retries}) in {backoff:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(backoff)
            wait_for_ollama_ready(OLLAMA_BASE, timeout_s=60.0, poll_s=1.0)
    assert last_exc is not None
    raise last_exc


def collect_full_trajectory_and_probes(
    model: str,
    item: Mapping[str, Any],
    *,
    slice_name: str,
) -> dict[str, Any]:
    """Stream full `<think>` up to MAX_THINK_TOKENS, log stream Phi_4, and run prefix probes."""
    prompt, valid_letters = format_prompt(item)
    mode = str(item["mode"])
    t0 = time.monotonic()

    req_body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": True,
        "stream": True,
        "keep_alive": "30m",
        "logprobs": True,
        "top_logprobs": 10,
        "options": {
            "num_predict": MAX_THINK_TOKENS + 64,
            "temperature": 0.0,
            "seed": SEED,
        },
    }
    think_deltas, think_phi4s, content_deltas, content_first_lps, capped_at_max, _ = _stream_chat_collect(
        req_body,
        timeout_s=240.0,
        max_retries=3,
        collect_logprobs=True,
    )

    full_wall_s = round(time.monotonic() - t0, 4)
    think_tokens_full = len(think_deltas)
    natural_content = "".join(content_deltas).strip()
    natural_answer = parse_forced_answer(natural_content, mode=mode, valid_letters=valid_letters)

    # Probe checkpoints strictly in increasing order so Ollama KV prefix cache hits!
    probe_ks = [k for k in CHECKPOINTS if k < think_tokens_full]
    # Always include final full checkpoint probe if capped or natural content empty/missing simplex
    need_final_probe = capped_at_max or (not natural_answer) or (think_tokens_full in CHECKPOINTS)
    if need_final_probe and think_tokens_full not in probe_ks:
        probe_ks.append(think_tokens_full)
    if 0 not in probe_ks:
        probe_ks.insert(0, 0)

    probes: dict[str, dict[str, Any]] = {}
    for k in probe_ks:
        prefix_text = "".join(think_deltas[:k])
        pr = _forced_exit_probe_with_retry(
            model,
            prompt,
            prefix_text,
            mode=mode,
            valid_letters=valid_letters,
            num_predict=2 if mode == "mcq" else 8,
        )
        # Stream-internal prose sharpness up to k (F32 signal)
        sub_phi4s = think_phi4s[:k] if k > 0 else []
        stream_phi4 = round(statistics.fmean(sub_phi4s), 4) if sub_phi4s else None
        probes[str(k)] = {
            "k": int(k),
            "parsed_answer": pr["parsed_answer"],
            "response_text": pr["response_text"][:80],
            "correct": grade_answer(pr["parsed_answer"], item),
            "a_tau": int(pr["a_tau"]),
            "phi4": round(float(pr["phi4"]), 4),
            "top1_prob": round(float(pr["top1_prob"]), 4),
            "h_nats": round(float(pr["h_nats"]), 4),
            "simplex": pr["simplex"],
            "stream_phi4": stream_phi4,
            "elapsed_s": pr["elapsed_s"],
            "eval_count": pr["eval_count"],
        }

    # Final P0 answer: prefer natural answer if model finished before cap cleanly, else final probe
    if natural_answer and not capped_at_max:
        p0_answer = natural_answer
        if str(think_tokens_full) not in probes:
            # Synthesize exact final checkpoint from natural completion
            if content_first_lps:
                from caustic.cot_preempt import _extract_simplex_from_logprobs
                simp, _ = _extract_simplex_from_logprobs(content_first_lps, mode=mode, valid_letters=valid_letters)
                opt = compute_optics(simp, tau=TAU)
            else:
                opt = compute_optics({p0_answer: 1.0}, tau=TAU)
            probes[str(think_tokens_full)] = {
                "k": int(think_tokens_full),
                "parsed_answer": p0_answer,
                "response_text": natural_content[:80],
                "correct": grade_answer(p0_answer, item),
                "a_tau": int(opt["a_tau"]),
                "phi4": round(float(opt["phi4"]), 4),
                "top1_prob": round(float(opt["top1_prob"]), 4),
                "h_nats": round(float(opt["h_nats"]), 4),
                "simplex": opt["simplex"],
                "stream_phi4": round(statistics.fmean(think_phi4s), 4) if think_phi4s else None,
                "elapsed_s": 0.0,
                "eval_count": 0,
                "natural_exit": True,
            }
    else:
        p0_answer = probes[str(think_tokens_full)]["parsed_answer"]

    return {
        "slice": slice_name,
        "model": model,
        "item_id": str(item["item_id"]),
        "track": str(item["track"]),
        "mode": mode,
        "gold": str(item["gold"]),
        "think_tokens_full": int(think_tokens_full),
        "capped_at_max": bool(capped_at_max),
        "full_wall_elapsed_s": full_wall_s,
        "p0_answer": p0_answer,
        "p0_correct": grade_answer(p0_answer, item),
        "mean_stream_phi4": round(statistics.fmean(think_phi4s), 4) if think_phi4s else None,
        "probes": probes,
    }


def run_live_wallclock_pair(
    model: str,
    item: Mapping[str, Any],
    *,
    session: CausticSession | None = None,
) -> dict[str, Any]:
    """Compare real wall-clock time of unconstrained full stream vs live HTTP stream preemption."""
    prompt, valid_letters = format_prompt(item)
    mode = str(item["mode"])

    # 1. Unconstrained full streaming wall-clock (with keep_alive + transient retry + slot drain)
    t0 = time.monotonic()
    req_body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": True,
        "stream": True,
        "keep_alive": "30m",
        "options": {"num_predict": MAX_THINK_TOKENS + 64, "temperature": 0.0, "seed": SEED},
    }
    _, _, _, _, _, full_think_toks = _stream_chat_collect(
        req_body,
        timeout_s=240.0,
        max_retries=3,
        collect_logprobs=False,
    )
    full_wall_s = round(time.monotonic() - t0, 4)

    # 2. Live real-time HTTP stream preemption (P3)
    cfg = PreemptConfig(
        tau=TAU,
        phi_commit=PHI_COMMIT,
        eps_js=EPS_JS,
        min_streak=MIN_STREAK,
        min_commit_tokens=MIN_COMMIT_TOKENS,
        min_abort_tokens=MIN_ABORT_TOKENS,
        max_think_tokens=MAX_THINK_TOKENS,
        probe_overhead_tokens=PROBE_OVERHEAD_TOKENS,
        checkpoints=CHECKPOINTS,
    )
    last_exc: BaseException | None = None
    pre_rep: dict[str, Any] | None = None
    for attempt in range(4):
        try:
            pre_rep = stream_and_preempt_ollama(
                model,
                prompt,
                mode=mode,
                valid_letters=valid_letters,
                config=cfg,
                ollama_base=OLLAMA_BASE,
                seed=SEED,
                item_id=f"LIVE-{item['item_id']}",
                session=session,
            )
            break
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc) or attempt >= 3:
                raise
            backoff = min(10.0, 1.5 * (2**attempt))
            print(
                f"[Entry 030] WARNING: transient stream_and_preempt_ollama error on {model}/{item['item_id']} ({exc}); "
                f"waiting for Ollama readiness and retrying ({attempt + 1}/3) in {backoff:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(backoff)
            wait_for_ollama_ready(OLLAMA_BASE, timeout_s=60.0, poll_s=1.0)
    if pre_rep is None:
        assert last_exc is not None
        raise last_exc
    _wait_for_ollama_slot_drain(OLLAMA_BASE, settle_s=0.35)
    return {
        "slice": "live_wallclock_24",
        "model": model,
        "item_id": str(item["item_id"]),
        "track": str(item["track"]),
        "gold": str(item["gold"]),
        "full_think_tokens": int(full_think_toks),
        "full_wall_s": full_wall_s,
        "preempt_action": pre_rep["action"],
        "preempt_think_tokens": int(pre_rep["think_tokens_used"]),
        "preempt_probes_run": int(pre_rep["probes_run"]),
        "preempt_wall_s": float(pre_rep["wall_elapsed_s"]),
        "preempt_probe_s": float(pre_rep["probe_elapsed_s"]),
        "wall_saved_s": round(full_wall_s - float(pre_rep["wall_elapsed_s"]), 4),
        "wall_saved_pct": round((1.0 - float(pre_rep["wall_elapsed_s"]) / max(0.01, full_wall_s)) * 100.0, 2),
        "preempt_answer": pre_rep["final_answer"],
        "preempt_correct": grade_answer(pre_rep["final_answer"], item),
    }


# ---------------------------------------------------------------------------
# Offline Exact Policy Replay & Statistical Hypothesis Suite
# ---------------------------------------------------------------------------

def _sorted_probe_ks(rec: Mapping[str, Any]) -> list[int]:
    return sorted(int(k) for k in (rec.get("probes") or {}).keys())


def _probe_at_or_before(rec: Mapping[str, Any], target_k: int) -> dict[str, Any]:
    ks = _sorted_probe_ks(rec)
    elig = [k for k in ks if k <= target_k]
    chosen = elig[-1] if elig else ks[0]
    return rec["probes"][str(chosen)]


def replay_p3_or_p4(
    rec: Mapping[str, Any],
    *,
    peer_rec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay exact PreemptionKernel over recorded checkpoints (`P3` single-model, `P4` cross-family)."""
    cfg = PreemptConfig(
        tau=TAU,
        phi_commit=PHI_COMMIT,
        eps_js=EPS_JS,
        min_streak=MIN_STREAK,
        min_commit_tokens=MIN_COMMIT_TOKENS,
        min_abort_tokens=MIN_ABORT_TOKENS,
        max_think_tokens=MAX_THINK_TOKENS,
        probe_overhead_tokens=PROBE_OVERHEAD_TOKENS,
        require_peer_agreement=(peer_rec is not None),
        checkpoints=CHECKPOINTS,
    )
    kernel = PreemptionKernel(cfg)
    ks = _sorted_probe_ks(rec)
    probes_billed = 0
    peer_probes_billed = 0
    for idx, k in enumerate(ks):
        pr = rec["probes"][str(k)]
        is_final = idx == len(ks) - 1
        if not pr.get("natural_exit"):
            probes_billed += 1
        p_ans = None
        p_probs = None
        if peer_rec is not None and k in (32, 64, 128, 256):
            p_pr = _probe_at_or_before(peer_rec, min(k, 64))
            p_ans = p_pr["parsed_answer"]
            p_probs = p_pr["simplex"]
            peer_probes_billed += 1
        kernel.step(
            k,
            pr["simplex"],
            parsed_answer=pr["parsed_answer"],
            is_final_checkpoint=is_final,
            peer_answer=p_ans,
            peer_probs=p_probs,
        )
        if kernel.is_terminal:
            break

    stop_k = kernel.stop_tokens if kernel.stop_tokens is not None else int(rec["think_tokens_full"])
    total_probes = probes_billed + peer_probes_billed
    eff_tokens = stop_k + total_probes * PROBE_OVERHEAD_TOKENS
    ans = kernel.final_answer or str(rec["p0_answer"])
    correct = grade_answer(ans, {"track": rec["track"], "gold": rec["gold"]})
    return {
        "action": kernel.terminal_action or "FALLBACK_FULL",
        "state": kernel.state,
        "reason": kernel.terminal_reason or "",
        "stop_k": int(stop_k),
        "probes_billed": int(probes_billed),
        "peer_probes_billed": int(peer_probes_billed),
        "effective_tokens": int(eff_tokens),
        "answer": ans,
        "correct": bool(correct),
        "ticks": kernel.ticks,
    }


def replay_p2_stream_heuristic(rec: Mapping[str, Any]) -> dict[str, Any]:
    """P2 (F32 comparator): stop at first checkpoint k>=32 with 2-tick stream_phi4 >= 0.85."""
    ks = _sorted_probe_ks(rec)
    streak = 0
    stop_k = int(rec["think_tokens_full"])
    chosen_pr = rec["probes"][str(ks[-1])]
    action = "FALLBACK_FULL"
    for k in ks:
        pr = rec["probes"][str(k)]
        sp4 = pr.get("stream_phi4")
        if sp4 is not None and float(sp4) >= PHI_COMMIT:
            streak += 1
            if streak >= MIN_STREAK and k >= MIN_COMMIT_TOKENS:
                stop_k = k
                chosen_pr = pr
                action = "COMMIT_EARLY"
                break
        else:
            streak = 0
    return {
        "action": action,
        "stop_k": int(stop_k),
        "effective_tokens": int(stop_k + PROBE_OVERHEAD_TOKENS),  # 1 final extraction
        "answer": chosen_pr["parsed_answer"],
        "correct": bool(chosen_pr["correct"]),
    }


def exact_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [float(s) for s, y in zip(scores, labels) if y == 1]
    neg = [float(s) for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(pos) * len(neg)), 6)


def mann_whitney_two_sided_p(pos: Sequence[float], neg: Sequence[float], *, n_perm: int = 10000) -> float:
    if not pos or not neg:
        return 1.0
    rng = random.Random(SEED + 77)
    all_v = list(pos) + list(neg)
    n_pos = len(pos)
    obs = abs(exact_auroc(all_v, [1] * n_pos + [0] * len(neg)) - 0.5)
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(all_v)
        val = abs(exact_auroc(all_v, [1] * n_pos + [0] * len(neg)) - 0.5)
        if val >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def paired_auroc_perm_p(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    labels: Sequence[int],
    *,
    n_perm: int = 5000,
) -> float:
    if len(scores_a) != len(scores_b) or not scores_a:
        return 1.0
    rng = random.Random(SEED + 99)
    obs = exact_auroc(scores_a, labels) - exact_auroc(scores_b, labels)
    ge = 0
    for _ in range(n_perm):
        sa = []
        sb = []
        for a, b in zip(scores_a, scores_b):
            if rng.random() < 0.5:
                sa.append(a)
                sb.append(b)
            else:
                sa.append(b)
                sb.append(a)
        if (exact_auroc(sa, labels) - exact_auroc(sb, labels)) >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def mcnemar_exact_two_sided_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = math.fsum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return round(min(1.0, 2.0 * tail), 6)


def paired_sign_flip_p(diffs: Sequence[float], *, n_perm: int = 10000) -> float:
    if not diffs:
        return 1.0
    rng = random.Random(SEED + 123)
    obs = statistics.fmean(diffs)
    ge = 0
    for _ in range(n_perm):
        s = math.fsum((d if rng.random() < 0.5 else -d) for d in diffs) / len(diffs)
        if s >= obs - 1e-12:
            ge += 1
    return round((ge + 1) / (n_perm + 1), 6)


def holm_bonferroni(pvals: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(ordered)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    blocked = False
    for rank, (hid, p) in enumerate(ordered):
        adj = min(1.0, max(running_max, p * (m - rank)))
        running_max = adj
        sig = (not blocked) and (adj <= alpha)
        if not sig:
            blocked = True
        out[hid] = {
            "raw_p": round(float(p), 6),
            "holm_adjusted_p": round(float(adj), 6),
            "rank": rank + 1,
            "holm_significant": bool(sig),
        }
    return out


def analyze_all(records: list[dict[str, Any]]) -> dict[str, Any]:
    primary_recs = [r for r in records if r.get("slice") == "primary_240"]
    transfer_recs = [r for r in records if r.get("slice") == "transfer_14b_16"]
    live_recs = [r for r in records if r.get("slice") == "live_wallclock_24"]

    by_model_item: dict[tuple[str, str], dict[str, Any]] = {
        (r["model"], r["item_id"]): r for r in primary_recs
    }

    per_model_summary: dict[str, Any] = {}
    # Pooled accumulators across Track A + Track B (N = 180)
    pooled_p0_toks: list[int] = []
    pooled_p3_eff: list[int] = []
    pooled_p4_eff: list[int] = []
    pooled_p0_ok: list[int] = []
    pooled_p1_ok: list[int] = []
    pooled_p2_ok: list[int] = []
    pooled_p3_ok: list[int] = []
    pooled_p4_ok: list[int] = []
    pooled_p3_vs_p1_wins = 0
    pooled_p3_vs_p1_losses = 0
    pooled_p3_f31_errors = 0
    pooled_p4_f31_errors = 0
    pooled_p4_vs_p3_f31_wins = 0
    pooled_p4_vs_p3_f31_losses = 0
    pooled_r_over = 0
    pooled_r_pre = 0

    # H30.2 F32 accumulators (Track A + B at k = 64)
    f32_probe_phi4: list[float] = []
    f32_stream_phi4: list[float] = []
    f32_labels: list[int] = []

    # H30.3 Track C Spiral Detection accumulators (all N = 240 at k <= 128)
    spiral_scores: list[float] = []
    spiral_labels: list[int] = []
    track_c_p0_toks: list[int] = []
    track_c_p3_eff: list[int] = []
    track_c_p4_eff: list[int] = []
    track_c_p3_aborts = 0
    track_c_p4_aborts = 0

    for model in PRIMARY_MODELS:
        m_recs = [r for r in primary_recs if r["model"] == model]
        ab_recs = [r for r in m_recs if r["track"] != "track_c_doomed_spiral"]
        c_recs = [r for r in m_recs if r["track"] == "track_c_doomed_spiral"]
        peer_m = PEER_MAP[model]

        p3_ab = [replay_p3_or_p4(r) for r in ab_recs]
        p4_ab = [replay_p3_or_p4(r, peer_rec=by_model_item.get((peer_m, r["item_id"]))) for r in ab_recs]
        p2_ab = [replay_p2_stream_heuristic(r) for r in ab_recs]

        mean_p3_eff = statistics.fmean(x["effective_tokens"] for x in p3_ab) if p3_ab else 128.0
        # P1 budget-matched fixed checkpoint closest to P3's mean effective tokens
        k_fixed = min(CHECKPOINTS, key=lambda c: abs(c - mean_p3_eff))

        # Fixed-checkpoint Pareto curve across all checkpoints
        pareto_curve = []
        for ck in CHECKPOINTS:
            ck_ok = [int(_probe_at_or_before(r, ck)["correct"]) for r in ab_recs]
            ck_toks = [min(ck, int(r["think_tokens_full"])) for r in ab_recs]
            pareto_curve.append({
                "k": ck,
                "mean_tokens": round(statistics.fmean(ck_toks), 2) if ck_toks else 0.0,
                "accuracy": round(statistics.fmean(ck_ok), 4) if ck_ok else 0.0,
            })

        p1_ok_list = [int(_probe_at_or_before(r, k_fixed)["correct"]) for r in ab_recs]
        p1_tok_list = [min(k_fixed, int(r["think_tokens_full"])) for r in ab_recs]

        r_over_m = 0
        r_pre_m = 0
        f31_p3_m = 0
        f31_p4_m = 0
        for r, r3, r4, r2, p1_ok in zip(ab_recs, p3_ab, p4_ab, p2_ab, p1_ok_list):
            p0_ok = int(r["p0_correct"])
            p3_ok = int(r3["correct"])
            p4_ok = int(r4["correct"])
            p2_ok = int(r2["correct"])

            pooled_p0_toks.append(int(r["think_tokens_full"]))
            pooled_p3_eff.append(int(r3["effective_tokens"]))
            pooled_p4_eff.append(int(r4["effective_tokens"]))
            pooled_p0_ok.append(p0_ok)
            pooled_p1_ok.append(p1_ok)
            pooled_p2_ok.append(p2_ok)
            pooled_p3_ok.append(p3_ok)
            pooled_p4_ok.append(p4_ok)

            if p3_ok == 1 and p1_ok == 0:
                pooled_p3_vs_p1_wins += 1
            elif p3_ok == 0 and p1_ok == 1:
                pooled_p3_vs_p1_losses += 1

            # Theorem 54 exact accounting: r_over vs r_pre
            if p3_ok == 1 and p0_ok == 0:
                r_over_m += 1
                pooled_r_over += 1
            elif p3_ok == 0 and p0_ok == 1:
                r_pre_m += 1
                pooled_r_pre += 1

            # F31 deceptive early wrong commit (COMMIT_EARLY onto a wrong answer)
            is_f31_p3 = (r3["action"] == "COMMIT_EARLY" and p3_ok == 0)
            is_f31_p4 = (r4["action"] == "COMMIT_EARLY" and p4_ok == 0)
            if is_f31_p3:
                f31_p3_m += 1
                pooled_p3_f31_errors += 1
            if is_f31_p4:
                f31_p4_m += 1
                pooled_p4_f31_errors += 1
            if is_f31_p3 and not is_f31_p4:
                pooled_p4_vs_p3_f31_wins += 1
            elif is_f31_p4 and not is_f31_p3:
                pooled_p4_vs_p3_f31_losses += 1

            # H30.2 F32 signal at k = 64
            pr64 = _probe_at_or_before(r, 64)
            if pr64.get("stream_phi4") is not None:
                f32_probe_phi4.append(float(pr64["phi4"]))
                f32_stream_phi4.append(float(pr64["stream_phi4"]))
                f32_labels.append(int(pr64["correct"]))

        # Track C Spiral Analysis + All-240 spiral score at k <= 128
        for r in m_recs:
            is_spiral = 1 if r["track"] == "track_c_doomed_spiral" else 0
            pr128 = _probe_at_or_before(r, 128)
            peer_r = by_model_item.get((peer_m, r["item_id"]))
            vpin_128 = 0.0
            if peer_r is not None:
                p_pr128 = _probe_at_or_before(peer_r, 64)
                vpin_128 = compute_cross_family_vpin(
                    pr128["simplex"], p_pr128["simplex"], pr128["parsed_answer"], p_pr128["parsed_answer"]
                ) or 0.0
            # Count answer flips up to k <= 128
            flips_128 = 0
            prev_a = None
            for kk in _sorted_probe_ks(r):
                if kk > 128:
                    break
                aa = r["probes"][str(kk)]["parsed_answer"]
                if prev_a is not None and aa != prev_a:
                    flips_128 += 1
                prev_a = aa
            # Pre-registered spiral risk score from A_tau, (1-Phi_4), flip_churn, VPIN_k, and IMPOSSIBLE detection
            imp_flag = 1.0 if pr128["parsed_answer"] == "IMPOSSIBLE" else 0.0
            score_128 = (
                0.35 * vpin_128
                + 0.25 * (1.0 - float(pr128["phi4"]))
                + 0.20 * min(1.0, flips_128 / 2.0)
                + 0.20 * min(1.0, max(0, int(pr128["a_tau"]) - 1) / 2.0)
                + 0.50 * imp_flag
            )
            spiral_scores.append(round(score_128, 6))
            spiral_labels.append(is_spiral)

        p3_c = [replay_p3_or_p4(r) for r in c_recs]
        p4_c = [replay_p3_or_p4(r, peer_rec=by_model_item.get((peer_m, r["item_id"]))) for r in c_recs]
        for r, r3, r4 in zip(c_recs, p3_c, p4_c):
            track_c_p0_toks.append(int(r["think_tokens_full"]))
            track_c_p3_eff.append(int(r3["effective_tokens"]))
            track_c_p4_eff.append(int(r4["effective_tokens"]))
            if r3["action"] in ("ABORT_SPIRAL", "COMMIT_EARLY"):
                track_c_p3_aborts += 1
            if r4["action"] in ("ABORT_SPIRAL", "COMMIT_EARLY"):
                track_c_p4_aborts += 1

        n_ab = max(1, len(ab_recs))
        acc_p0_m = sum(int(r["p0_correct"]) for r in ab_recs) / n_ab
        acc_p3_m = sum(int(x["correct"]) for x in p3_ab) / n_ab
        acc_p4_m = sum(int(x["correct"]) for x in p4_ab) / n_ab
        acc_p1_m = sum(p1_ok_list) / n_ab
        acc_p2_m = sum(int(x["correct"]) for x in p2_ab) / n_ab
        mean_p0_m = statistics.fmean(int(r["think_tokens_full"]) for r in ab_recs) if ab_recs else 0.0
        mean_p4_m = statistics.fmean(int(x["effective_tokens"]) for x in p4_ab) if p4_ab else 0.0
        thm54_residual = abs((acc_p3_m - acc_p0_m) - ((r_over_m - r_pre_m) / n_ab))

        per_model_summary[model] = {
            "n_track_ab": len(ab_recs),
            "n_track_c": len(c_recs),
            "p0_full": {"accuracy": round(acc_p0_m, 4), "mean_tokens": round(mean_p0_m, 2)},
            "p1_fixed_matched": {"k_fixed": k_fixed, "accuracy": round(acc_p1_m, 4), "mean_tokens": round(statistics.fmean(p1_tok_list), 2) if p1_tok_list else 0.0},
            "p2_stream_phi4": {"accuracy": round(acc_p2_m, 4), "mean_eff_tokens": round(statistics.fmean(x["effective_tokens"] for x in p2_ab), 2) if p2_ab else 0.0},
            "p3_halbwachs": {
                "accuracy": round(acc_p3_m, 4),
                "delta_acc_pp": round((acc_p3_m - acc_p0_m) * 100.0, 2),
                "mean_eff_tokens": round(mean_p3_eff, 2),
                "net_compute_savings_pct": round((1.0 - mean_p3_eff / max(1.0, mean_p0_m)) * 100.0, 2),
                "commit_early_count": sum(1 for x in p3_ab if x["action"] == "COMMIT_EARLY"),
                "abort_spiral_count": sum(1 for x in p3_ab if x["action"] == "ABORT_SPIRAL"),
                "f31_premature_wrong_commits": f31_p3_m,
                "r_over_count": r_over_m,
                "r_pre_count": r_pre_m,
                "thm54_empirical_residual": round(thm54_residual, 12),
            },
            "p4_cross_family_vpin": {
                "peer_model": peer_m,
                "accuracy": round(acc_p4_m, 4),
                "delta_acc_pp": round((acc_p4_m - acc_p0_m) * 100.0, 2),
                "mean_eff_tokens": round(mean_p4_m, 2),
                "net_compute_savings_pct": round((1.0 - mean_p4_m / max(1.0, mean_p0_m)) * 100.0, 2),
                "f31_premature_wrong_commits": f31_p4_m,
            },
            "track_c_spiral": {
                "p0_mean_tokens": round(statistics.fmean(int(r["think_tokens_full"]) for r in c_recs), 2) if c_recs else 0.0,
                "p3_mean_eff_tokens": round(statistics.fmean(x["effective_tokens"] for x in p3_c), 2) if p3_c else 0.0,
                "p4_mean_eff_tokens": round(statistics.fmean(x["effective_tokens"] for x in p4_c), 2) if p4_c else 0.0,
                "p0_impossible_acc": round(statistics.fmean(int(r["p0_correct"]) for r in c_recs), 4) if c_recs else 0.0,
                "p3_impossible_acc": round(statistics.fmean(int(x["correct"]) for x in p3_c), 4) if p3_c else 0.0,
            },
            "fixed_pareto_curve": pareto_curve,
        }

    # Cross-Scale 14B Transfer Slice (deepseek-r1:14b)
    transfer_ab = [r for r in transfer_recs if r["track"] != "track_c_doomed_spiral"]
    transfer_p3 = [replay_p3_or_p4(r) for r in transfer_ab]
    transfer_summary = {
        "model": TRANSFER_MODEL,
        "n_total": len(transfer_recs),
        "n_track_ab": len(transfer_ab),
        "p0_accuracy": round(statistics.fmean(int(r["p0_correct"]) for r in transfer_ab), 4) if transfer_ab else 0.0,
        "p3_accuracy": round(statistics.fmean(int(x["correct"]) for x in transfer_p3), 4) if transfer_p3 else 0.0,
        "p0_mean_tokens": round(statistics.fmean(int(r["think_tokens_full"]) for r in transfer_ab), 2) if transfer_ab else 0.0,
        "p3_mean_eff_tokens": round(statistics.fmean(int(x["effective_tokens"]) for x in transfer_p3), 2) if transfer_p3 else 0.0,
        "net_compute_savings_pct": round(
            (1.0 - (statistics.fmean(int(x["effective_tokens"]) for x in transfer_p3) if transfer_p3 else 0.0)
             / max(1.0, (statistics.fmean(int(r["think_tokens_full"]) for r in transfer_ab) if transfer_ab else 1.0))) * 100.0,
            2,
        ),
    }

    # Live Wall-Clock Preemption Slice (N = 24)
    wall_diffs = [float(r["wall_saved_s"]) for r in live_recs]
    live_summary = {
        "n_runs": len(live_recs),
        "mean_full_wall_s": round(statistics.fmean(float(r["full_wall_s"]) for r in live_recs), 3) if live_recs else 0.0,
        "mean_preempt_wall_s": round(statistics.fmean(float(r["preempt_wall_s"]) for r in live_recs), 3) if live_recs else 0.0,
        "mean_wall_saved_s": round(statistics.fmean(wall_diffs), 3) if wall_diffs else 0.0,
        "mean_wall_saved_pct": round(
            (1.0 - (statistics.fmean(float(r["preempt_wall_s"]) for r in live_recs) if live_recs else 0.0)
             / max(0.01, (statistics.fmean(float(r["full_wall_s"]) for r in live_recs) if live_recs else 1.0))) * 100.0,
            2,
        ),
        "preempted_count": sum(1 for r in live_recs if r["preempt_action"] in ("COMMIT_EARLY", "ABORT_SPIRAL")),
        "per_run": live_recs,
    }

    # Pooled Primary Metrics & 5 Pre-Registered Hypothesis Tests (Holm-Bonferroni m = 5)
    n_pooled = max(1, len(pooled_p0_ok))
    p0_acc = sum(pooled_p0_ok) / n_pooled
    p1_acc = sum(pooled_p1_ok) / n_pooled
    p2_acc = sum(pooled_p2_ok) / n_pooled
    p3_acc = sum(pooled_p3_ok) / n_pooled
    p4_acc = sum(pooled_p4_ok) / n_pooled
    p0_mean_t = statistics.fmean(pooled_p0_toks) if pooled_p0_toks else 1.0
    p3_mean_t = statistics.fmean(pooled_p3_eff) if pooled_p3_eff else 0.0
    p4_mean_t = statistics.fmean(pooled_p4_eff) if pooled_p4_eff else 0.0
    p3_savings_pct = (1.0 - p3_mean_t / max(1.0, p0_mean_t)) * 100.0
    p4_savings_pct = (1.0 - p4_mean_t / max(1.0, p0_mean_t)) * 100.0

    # Raw p-values for H30.1 - H30.5
    p_h30_1 = mcnemar_exact_two_sided_p(pooled_p3_vs_p1_wins, pooled_p3_vs_p1_losses)
    auroc_probe = exact_auroc(f32_probe_phi4, f32_labels)
    auroc_stream = exact_auroc(f32_stream_phi4, f32_labels)
    p_h30_2 = paired_auroc_perm_p(f32_probe_phi4, f32_stream_phi4, f32_labels)

    spiral_auroc = exact_auroc(spiral_scores, spiral_labels)
    pos_sp = [s for s, y in zip(spiral_scores, spiral_labels) if y == 1]
    neg_sp = [s for s, y in zip(spiral_scores, spiral_labels) if y == 0]
    p_h30_3 = mann_whitney_two_sided_p(pos_sp, neg_sp)
    track_c_savings_pct = (
        (1.0 - (statistics.fmean(track_c_p3_eff) if track_c_p3_eff else 0.0)
         / max(1.0, (statistics.fmean(track_c_p0_toks) if track_c_p0_toks else 1.0))) * 100.0
    )

    p_h30_4 = mcnemar_exact_two_sided_p(pooled_p4_vs_p3_f31_wins, pooled_p4_vs_p3_f31_losses)
    p_h30_5 = paired_sign_flip_p(wall_diffs)

    holm = holm_bonferroni({
        "H30.1": p_h30_1,
        "H30.2": p_h30_2,
        "H30.3": p_h30_3,
        "H30.4": p_h30_4,
        "H30.5": p_h30_5,
    }, alpha=0.05)

    hypotheses = {
        "H30.1": {
            "description": "P3 net savings >= 30%, accuracy drop <= 2.0 pp vs P0, beats budget-matched P1",
            "p3_net_savings_pct": round(p3_savings_pct, 2),
            "p3_minus_p0_pp": round((p3_acc - p0_acc) * 100.0, 2),
            "p3_minus_p1_pp": round((p3_acc - p1_acc) * 100.0, 2),
            "p3_vs_p1_wins_losses": f"{pooled_p3_vs_p1_wins}:{pooled_p3_vs_p1_losses}",
            **holm["H30.1"],
            "passed": bool(
                p3_savings_pct >= 30.0
                and ((p3_acc - p0_acc) * 100.0) >= -2.0
                and (p3_acc > p1_acc)
                and holm["H30.1"]["holm_significant"]
            ),
        },
        "H30.2": {
            "description": "F32 test: forced-exit Phi_4(p_64) beats stream-internal <think> Phi_4_stream AUROC",
            "forced_exit_phi4_auroc": auroc_probe,
            "stream_internal_phi4_auroc": auroc_stream,
            "delta_auroc": round(auroc_probe - auroc_stream, 6),
            "n_scored": len(f32_labels),
            **holm["H30.2"],
            "passed": bool(auroc_probe > auroc_stream and holm["H30.2"]["holm_significant"]),
        },
        "H30.3": {
            "description": "Track C doomed-spiral detection AUROC >= 0.80 by k <= 128 and >= 45% token savings",
            "spiral_auroc_k128": spiral_auroc,
            "track_c_p3_savings_pct": round(track_c_savings_pct, 2),
            "track_c_early_halts": f"{track_c_p3_aborts}/{len(track_c_p0_toks)}",
            **holm["H30.3"],
            "passed": bool(
                spiral_auroc >= 0.80
                and track_c_savings_pct >= 45.0
                and holm["H30.3"]["holm_significant"]
            ),
        },
        "H30.4": {
            "description": "F31 cure: cross-family P4 cuts premature wrong commits vs P3 with >= 25% net savings",
            "p3_f31_errors": pooled_p3_f31_errors,
            "p4_f31_errors": pooled_p4_f31_errors,
            "p4_vs_p3_f31_wins_losses": f"{pooled_p4_vs_p3_f31_wins}:{pooled_p4_vs_p3_f31_losses}",
            "p4_net_savings_pct": round(p4_savings_pct, 2),
            **holm["H30.4"],
            "passed": bool(
                pooled_p4_f31_errors < pooled_p3_f31_errors
                and p4_savings_pct >= 25.0
                and holm["H30.4"]["holm_significant"]
            ),
        },
        "H30.5": {
            "description": "Live streaming wall-clock latency savings + 14B zero-retuning transfer",
            "mean_wall_saved_s": live_summary["mean_wall_saved_s"],
            "mean_wall_saved_pct": live_summary["mean_wall_saved_pct"],
            "transfer_14b_savings_pct": transfer_summary["net_compute_savings_pct"],
            **holm["H30.5"],
            "passed": bool(
                live_summary["mean_wall_saved_s"] > 0.0
                and transfer_summary["net_compute_savings_pct"] > 0.0
                and holm["H30.5"]["holm_significant"]
            ),
        },
    }

    report = {
        "entry": "Entry 030",
        "contract": COT_PREEMPT_CONTRACT,
        "title": "Mid-Thought Abort Switch: Halbwachs Synchronous Preemption of Reasoning LLMs",
        "preregistration_commit": "9be472001e33843ece543ca5e3671ca51934490c",
        "frozen_config": {
            "seed": SEED,
            "tau": TAU,
            "phi_commit": PHI_COMMIT,
            "eps_js": EPS_JS,
            "min_streak": MIN_STREAK,
            "min_commit_tokens": MIN_COMMIT_TOKENS,
            "min_abort_tokens": MIN_ABORT_TOKENS,
            "max_think_tokens": MAX_THINK_TOKENS,
            "checkpoints": list(CHECKPOINTS),
            "probe_overhead_tokens": PROBE_OVERHEAD_TOKENS,
            "holm_m": 5,
            "alpha": 0.05,
        },
        "pooled_track_ab": {
            "n_trajectories": len(pooled_p0_ok),
            "p0_full": {"accuracy": round(p0_acc, 4), "mean_tokens": round(p0_mean_t, 2)},
            "p1_fixed_matched": {"accuracy": round(p1_acc, 4)},
            "p2_stream_phi4": {"accuracy": round(p2_acc, 4)},
            "p3_halbwachs": {
                "accuracy": round(p3_acc, 4),
                "mean_eff_tokens": round(p3_mean_t, 2),
                "net_compute_savings_pct": round(p3_savings_pct, 2),
                "r_over_count": pooled_r_over,
                "r_pre_count": pooled_r_pre,
                "thm54_empirical_residual": round(abs((p3_acc - p0_acc) - ((pooled_r_over - pooled_r_pre) / n_pooled)), 12),
                "f31_premature_wrong_commits": pooled_p3_f31_errors,
            },
            "p4_cross_family_vpin": {
                "accuracy": round(p4_acc, 4),
                "mean_eff_tokens": round(p4_mean_t, 2),
                "net_compute_savings_pct": round(p4_savings_pct, 2),
                "f31_premature_wrong_commits": pooled_p4_f31_errors,
            },
        },
        "per_model": per_model_summary,
        "transfer_14b": transfer_summary,
        "live_wallclock_24": live_summary,
        "hypotheses": hypotheses,
        "honest_failures_and_boundaries": {
            "F31_deceptive_early_lock": {
                "p3_wrong_early_commits": pooled_p3_f31_errors,
                "p4_wrong_early_commits": pooled_p4_f31_errors,
                "r_over_overthinking_rescues": pooled_r_over,
                "r_pre_lost_aha_flips": pooled_r_pre,
            },
            "F32_think_fluency_vs_epistemic_certainty": {
                "forced_exit_phi4_auroc": auroc_probe,
                "stream_internal_phi4_auroc": auroc_stream,
                "p2_stream_heuristic_acc": round(p2_acc, 4),
                "p3_forced_exit_acc": round(p3_acc, 4),
            },
        },
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    report["receipt_sha384"] = canonical_sha384(report)
    return report


def _open_live_gem_session(session_arg: str | Path | None = None) -> CausticSession | None:
    if session_arg:
        sdir = Path(str(session_arg)).expanduser()
        try:
            return CausticSession(session_dir=sdir)
        except Exception as exc:
            print(
                f"[Entry 030] WARNING: failed to open GEM session at {sdir}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            return None

    lw = Path.home() / ".local" / "share" / "caustic" / "live_window.json"
    if not lw.is_file():
        print(
            f"[Entry 030] WARNING: live GEM window file not found at {lw}; continuing with gem_live=off",
            file=sys.stderr,
            flush=True,
        )
        return None
    try:
        doc = json.loads(lw.read_text(encoding="utf-8"))
        raw_sdir = str(doc.get("session_dir") or "").strip()
        if not raw_sdir:
            print(
                f"[Entry 030] WARNING: {lw} has empty session_dir; continuing with gem_live=off",
                file=sys.stderr,
                flush=True,
            )
            return None
        sdir = Path(raw_sdir).expanduser()
        if not sdir.is_dir():
            print(
                f"[Entry 030] WARNING: GEM session_dir does not exist: {sdir}; continuing with gem_live=off",
                file=sys.stderr,
                flush=True,
            )
            return None
        return CausticSession(session_dir=sdir)
    except Exception as exc:
        print(
            f"[Entry 030] WARNING: failed to open live GEM session from {lw}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Entry 030 Mid-Thought Abort Switch experiment.")
    ap.add_argument("--analyze-only", action="store_true", help="Recompute sealed report from existing JSONL telemetry.")
    ap.add_argument("--no-gem-stream", action="store_true", help="Do not emit live events into GEM GUI session.")
    ap.add_argument(
        "--session",
        default="",
        help="Explicit GEM session directory (defaults to session_dir in ~/.local/share/caustic/live_window.json).",
    )
    args = ap.parse_args()

    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, str]] = set()
    if TELEM_PATH.is_file():
        for ln in TELEM_PATH.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                existing.append(rec)
                done_keys.add((str(rec["slice"]), str(rec["model"]), str(rec["item_id"])))

    if not args.analyze_only:
        primary_80, transfer_16, live_8 = build_locked_datasets()
        gem_sess = None if args.no_gem_stream else _open_live_gem_session(args.session or None)
        print(
            f"[Entry 030] Locked matrix: primary={len(primary_80)}x3, transfer={len(transfer_16)}, "
            f"live={len(live_8)}x3 | resume_done={len(done_keys)} | gem_live={gem_sess.session_dir if gem_sess else 'off'}",
            flush=True,
        )

        def save_rec(rec: dict[str, Any]) -> None:
            with TELEM_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
            existing.append(rec)
            done_keys.add((str(rec["slice"]), str(rec["model"]), str(rec["item_id"])))

        prev_model: str | None = None

        # 1. Primary 3-Family Matrix (grouped by model so Ollama never thrashes RAM!)
        for model in PRIMARY_MODELS:
            pending_primary = [
                item for item in primary_80
                if ("primary_240", model, str(item["item_id"])) not in done_keys
            ]
            if pending_primary:
                _ensure_single_ollama_model(model, prev_model=prev_model)
                prev_model = model
            for idx, item in enumerate(primary_80, 1):
                key = ("primary_240", model, str(item["item_id"]))
                if key in done_keys:
                    continue
                rec = collect_full_trajectory_and_probes(model, item, slice_name="primary_240")
                save_rec(rec)
                p3 = replay_p3_or_p4(rec)
                print(
                    f"[primary {model} {idx:02d}/80] {item['item_id']:14s} "
                    f"P0={rec['p0_answer']:>10s}({'OK' if rec['p0_correct'] else 'XX'},k={rec['think_tokens_full']:3d}) | "
                    f"P3={p3['action']:13s} ans={p3['answer']:>10s}({'OK' if p3['correct'] else 'XX'},eff={p3['effective_tokens']:3d}) "
                    f"({rec['full_wall_elapsed_s']:.1f}s)",
                    flush=True,
                )
                if gem_sess is not None:
                    emit_cot_preempt_event(gem_sess, {
                        "model": model,
                        "item_id": rec["item_id"],
                        "final_answer": p3["answer"],
                        "action": p3["action"],
                        "halbwachs_state": p3["state"],
                        "think_tokens_used": p3["stop_k"],
                        "effective_tokens": p3["effective_tokens"],
                        "max_think_tokens": MAX_THINK_TOKENS,
                        "probes_run": p3["probes_billed"],
                        "wall_elapsed_s": rec["full_wall_elapsed_s"],
                        "preempted": p3["action"] in ("COMMIT_EARLY", "ABORT_SPIRAL"),
                        "reason": p3["reason"],
                        "ticks": p3["ticks"],
                    })

        # 2. Live Real-Time Wall-Clock Preemption Slice (N = 24, grouped by model)
        for model in PRIMARY_MODELS:
            pending_live = [
                item for item in live_8
                if ("live_wallclock_24", model, str(item["item_id"])) not in done_keys
            ]
            if pending_live:
                _ensure_single_ollama_model(model, prev_model=prev_model)
                prev_model = model
            for idx, item in enumerate(live_8, 1):
                key = ("live_wallclock_24", model, str(item["item_id"]))
                if key in done_keys:
                    continue
                lrec = run_live_wallclock_pair(model, item, session=gem_sess)
                save_rec(lrec)
                print(
                    f"[live24 {model} {idx:02d}/08] {item['item_id']:14s} "
                    f"full={lrec['full_wall_s']:5.1f}s -> preempt={lrec['preempt_wall_s']:5.1f}s "
                    f"({lrec['wall_saved_pct']:+5.1f}%) {lrec['preempt_action']}",
                    flush=True,
                )

        # 3. Cross-Scale 14B Transfer Slice (deepseek-r1:14b, N = 16)
        pending_transfer = [
            item for item in transfer_16
            if ("transfer_14b_16", TRANSFER_MODEL, str(item["item_id"])) not in done_keys
        ]
        if pending_transfer:
            _ensure_single_ollama_model(TRANSFER_MODEL, prev_model=prev_model)
            prev_model = TRANSFER_MODEL
        for idx, item in enumerate(transfer_16, 1):
            key = ("transfer_14b_16", TRANSFER_MODEL, str(item["item_id"]))
            if key in done_keys:
                continue
            rec = collect_full_trajectory_and_probes(TRANSFER_MODEL, item, slice_name="transfer_14b_16")
            save_rec(rec)
            p3 = replay_p3_or_p4(rec)
            print(
                f"[14B {idx:02d}/16] {item['item_id']:14s} "
                f"P0={rec['p0_answer']:>10s}({'OK' if rec['p0_correct'] else 'XX'},k={rec['think_tokens_full']:3d}) | "
                f"P3={p3['action']:13s} ans={p3['answer']:>10s}({'OK' if p3['correct'] else 'XX'},eff={p3['effective_tokens']:3d})",
                flush=True,
            )
            if gem_sess is not None:
                emit_cot_preempt_event(gem_sess, {
                    "model": TRANSFER_MODEL,
                    "item_id": rec["item_id"],
                    "final_answer": p3["answer"],
                    "action": p3["action"],
                    "halbwachs_state": p3["state"],
                    "think_tokens_used": p3["stop_k"],
                    "effective_tokens": p3["effective_tokens"],
                    "max_think_tokens": MAX_THINK_TOKENS,
                    "probes_run": p3["probes_billed"],
                    "wall_elapsed_s": rec["full_wall_elapsed_s"],
                    "preempted": p3["action"] in ("COMMIT_EARLY", "ABORT_SPIRAL"),
                    "reason": p3["reason"],
                    "ticks": p3["ticks"],
                })

        if prev_model:
            _unload_ollama_model(prev_model)
        if gem_sess is not None:
            gem_sess.close()

    report = analyze_all(existing)
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\n=== ENTRY 030 SUMMARY ===")
    ab = report["pooled_track_ab"]
    print(
        f"Pooled Track A+B (N={ab['n_trajectories']}): "
        f"P0={ab['p0_full']['accuracy']*100:.1f}% ({ab['p0_full']['mean_tokens']} tok) | "
        f"P1={ab['p1_fixed_matched']['accuracy']*100:.1f}% | "
        f"P2={ab['p2_stream_phi4']['accuracy']*100:.1f}% | "
        f"P3={ab['p3_halbwachs']['accuracy']*100:.1f}% (eff={ab['p3_halbwachs']['mean_eff_tokens']} tok, {ab['p3_halbwachs']['net_compute_savings_pct']:+.1f}%) | "
        f"P4={ab['p4_cross_family_vpin']['accuracy']*100:.1f}% (eff={ab['p4_cross_family_vpin']['mean_eff_tokens']} tok, F31={ab['p4_cross_family_vpin']['f31_premature_wrong_commits']} vs {ab['p3_halbwachs']['f31_premature_wrong_commits']})"
    )
    for hid, h in report["hypotheses"].items():
        print(f"  [{('PASS' if h['passed'] else 'FAIL')}] {hid}: raw_p={h['raw_p']} holm_p={h['holm_adjusted_p']} | {h['description']}")
    print(f"Sealed report: {REPORT_PATH.relative_to(REPO_ROOT)} sha384={report['receipt_sha384'][:24]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
