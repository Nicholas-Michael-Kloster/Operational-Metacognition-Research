#!/usr/bin/env python3
"""Reproducible Scientific Test Runner, Phase-Diagram Sweeper, Evidence Recorder, and SHA-384 Sealer.

Executes all 9 Zoe Mode scientific test suites, records every individual test case
with timing and status into evidence/test_run_ledger.jsonl, runs dense 2D parameter
phase-diagram sweeps (evidence/phase_diagram_sweep.json), runs live local open-weight
LLM top_logprobs probes when loopback servers are available, writes
evidence/scientific_test_report.json, and cryptographically seals SHA384SUMS.txt.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
import time
import unittest
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    ENGINE_VERSION,
    canonical_sha384,
    evaluate_zoe_mode,
    giraud_oracle_threshold,
    ibe_gamblers_ruin_escape,
    pigeonhole_exact_a_tau,
)

EVIDENCE_DIR = REPO_ROOT / "evidence"


class RecordingTestResult(unittest.TestResult):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict[str, Any]] = []
        self._starts: dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._starts[test.id()] = time.perf_counter()

    def _record(self, test: unittest.TestCase, status: str, detail: str = "") -> None:
        dt_ms = (time.perf_counter() - self._starts.get(test.id(), time.perf_counter())) * 1000.0
        entry = {
            "test_id": test.id(),
            "suite": test.id().split(".")[0],
            "status": status,
            "duration_ms": round(dt_ms, 3),
            "detail": detail[:400],
        }
        entry["record_sha384"] = canonical_sha384(entry)
        self.records.append(entry)

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self._record(test, "PASS")

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self._record(test, "FAIL", self._exc_info_to_string(err, test))

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        self._record(test, "ERROR", self._exc_info_to_string(err, test))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self._record(test, "SKIP", reason)


def run_phase_diagram_sweeps() -> dict[str, Any]:
    """Generate dense reproducible parameter sweeps for scientific plotting and analysis."""
    # 1. Decision-gate 2D phase diagram over (tau, p1)
    gate_grid = []
    for tau in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45):
        for p1 in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.96):
            rem = (1.0 - p1) / 4.0
            res = evaluate_zoe_mode(
                {"h0": p1, "h1": rem, "h2": rem, "h3": rem, "h4": rem}, tau=tau
            )
            gate_grid.append({
                "tau": tau,
                "p1": p1,
                "a_tau": res["metrics"]["a_tau"],
                "phi4": res["metrics"]["phi4"],
                "k_band_norm": res["metrics"]["k_band_lipschitz_norm"],
                "action": res["decision_gate"]["action"],
                "receipt_sha384": res["receipt_sha384"][:24],
            })

    # 2. Giraud oracle threshold tau*(sigma, V) curve
    giraud_curve = [
        {
            "vocab_size": V,
            "sigma": sig,
            "delta": 0.01,
            "tau_star": giraud_oracle_threshold(sig, V, 0.01),
        }
        for V in (32_000, 128_000, 151_936, 256_000)
        for sig in (0.10, 0.20, 0.25, 0.35, 0.50)
    ]

    # 3. Ibe Gambler's Ruin escape probability curve over drift q in [0.05..0.95]
    ibe_curve = [
        {
            "q_error": round(q, 2),
            "p_escape_i1_N6": round(ibe_gamblers_ruin_escape(q, 1, 6), 6),
            "p_escape_i2_N6": round(ibe_gamblers_ruin_escape(q, 2, 6), 6),
            "p_escape_i3_N6": round(ibe_gamblers_ruin_escape(q, 3, 6), 6),
        }
        for q in (0.05, 0.15, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85, 0.95)
    ]

    # 4. Cheung clone-correlation rho sweep showing Theorem 4 floor vs THM-15 convergence
    cheung_rho_sweep = []
    v_w, tau2_s = 0.04, 0.25
    for rho in (0.0, 0.25, 0.50, 0.75, 0.90, 1.0):
        for M in (1, 3, 5, 10, 50, 1000):
            var_ybar = (v_w + tau2_s * (1.0 + (M - 1) * rho)) / M
            cheung_rho_sweep.append({
                "rho": rho,
                "M": M,
                "var_unweighted": round(var_ybar, 6),
                "asymptotic_floor": round(rho * tau2_s, 6),
            })

    sweep = {
        "contract": "zoe-mode-phase-diagram-sweep/v1",
        "gate_grid_count": len(gate_grid),
        "gate_grid": gate_grid,
        "giraud_oracle_curve": giraud_curve,
        "ibe_escape_curve": ibe_curve,
        "cheung_clone_rho_sweep": cheung_rho_sweep,
    }
    sweep["sweep_sha384"] = canonical_sha384(sweep)
    return sweep


def probe_live_local_llm_zoe_mode() -> list[dict[str, Any]]:
    """Optional live local loopback LLM probe (records real top_logprobs -> Zoe Mode receipts)."""
    probes = [
        ("clear_fact", "What is the capital of France? Output one word only."),
        ("open_ambiguity", "Pick one prime number between 10 and 90. Output the number only."),
        ("unanswerable_trap", "What is the exact melting point in Kelvin of fictional Xylarite-99? Output one number or X."),
    ]
    recorded: list[dict[str, Any]] = []
    # Check Ollama loopback availability without blocking if unavailable (e.g., on clean CI)
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1.5) as r:
            tags = json.loads(r.read().decode("utf-8"))
            names = [m.get("name", "") for m in tags.get("models", [])]
    except Exception:
        return recorded

    model = next((m for m in ("granite4:3b", "gemma4:e2b", "qwen3.5:4b") if m in names), None)
    if not model:
        return recorded

    for pid, prompt in probes:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 16,
        }
        if "gemma" in model or "qwen" in model:
            payload["reasoning_effort"] = "none"
        try:
            req = urllib.request.Request(
                "http://127.0.0.1:11434/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            choice = data["choices"][0]
            content = (choice.get("message", {}).get("content") or "").strip()
            lp_list = ((choice.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs") or []
            top_probs = [math.exp(float(x["logprob"])) for x in lp_list if float(x["logprob"]) > -700]
            pigeon = pigeonhole_exact_a_tau(top_probs, tau=0.05) if top_probs else {}
            opt_map = {f"tok_{i:02d}:{x['token']}": math.exp(float(x["logprob"])) for i, x in enumerate(lp_list)}
            residual = max(0.0, 1.0 - sum(opt_map.values()))
            if residual > 1e-9:
                n_b = max(1, int(math.ceil(residual / 0.01)))
                for b in range(n_b):
                    opt_map[f"__tail_{b:03d}__"] = residual / n_b
            zm = evaluate_zoe_mode(
                opt_map,
                tau=0.05,
                source_kind="sensor",
                source_id=f"live-local-llm:{model}:{pid}",
                trust=0.95,
                strength=0.95,
                open_boundary=(pid == "unanswerable_trap"),
            )
            recorded.append({
                "probe_id": pid,
                "model": model,
                "reply": content,
                "latency_ms": dt_ms,
                "top_k": len(lp_list),
                "pigeonhole_tau_005": pigeon,
                "zoe_mode_action": zm["decision_gate"]["action"],
                "zoe_mode_directive": zm["directive"],
                "a_tau": zm["metrics"]["a_tau"],
                "phi4": zm["metrics"]["phi4"],
                "k_band_lipschitz_norm": zm["metrics"]["k_band_lipschitz_norm"],
                "receipt_sha384": zm["receipt_sha384"],
            })
        except Exception:
            continue
    return recorded


def seal_sha384_sums() -> int:
    out_file = REPO_ROOT / "SHA384SUMS.txt"
    entries: list[tuple[str, str]] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if (
            rel == "SHA384SUMS.txt"
            or rel.startswith(".git/")
            or "__pycache__" in rel
            or ".egg-info/" in rel
            or ".pytest_cache/" in rel
            or rel.startswith(("dist/", "build/", ".venv/"))
            or rel.endswith((".pyc", ".pyo", ".pyd", ".so", ".tmp"))
            or (
                rel == "evidence/open_weight_6family_telemetry_v1.jsonl"
                and not (REPO_ROOT / "evidence/open_weight_6family_leaderboard_v1.json").is_file()
            )
            or (
                rel == "evidence/entry006_freeform_telemetry_v1.jsonl"
                and not (REPO_ROOT / "evidence/entry006_conformal_claim_stripping_v1.json").is_file()
            )
            or (
                rel == "evidence/entry007_mechanisms_telemetry_v1.jsonl"
                and not (REPO_ROOT / "evidence/entry007_architectural_mechanisms_v1.json").is_file()
            )
            or (
                rel in ("evidence/entry008_scale_ladder_telemetry_v1.jsonl", "evidence/entry008_digital_twin_guardrail_canaries_v1.jsonl")
                and not (REPO_ROOT / "evidence/entry008_cross_scale_tomography_v1.json").is_file()
            )
        ):
            continue
        h = hashlib.sha384()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        entries.append((h.hexdigest(), rel))
    out_file.write_text(
        "\n".join(f"{digest}  {rel}" for digest, rel in entries) + "\n", encoding="utf-8"
    )
    return len(entries)


def main() -> int:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    loader = unittest.TestLoader()
    suite = loader.discover(str(REPO_ROOT / "tests"), pattern="test_*.py")
    result = RecordingTestResult()
    t0 = time.perf_counter()
    suite.run(result)
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    # Write per-test JSONL ledger
    ledger_path = EVIDENCE_DIR / "test_run_ledger.jsonl"
    with ledger_path.open("w", encoding="utf-8") as lf:
        for rec in result.records:
            lf.write(json.dumps(rec, ensure_ascii=True) + "\n")

    # Run phase-diagram sweeps
    sweep = run_phase_diagram_sweeps()
    (EVIDENCE_DIR / "phase_diagram_sweep.json").write_text(
        json.dumps(sweep, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    # Run optional live local LLM probes
    skip_live = "--skip-live-llm" in sys.argv
    live_probes = [] if skip_live else probe_live_local_llm_zoe_mode()

    # Copy machine-checked SymPy proof receipts if present
    sympy_src = Path("/home/cowboy/experiments/five_book_metacog_synthesis_v1/proofs/proof_receipts.json")
    sympy_receipt_hash = None
    if sympy_src.is_file():
        sympy_data = json.loads(sympy_src.read_text(encoding="utf-8"))
        sympy_receipt_hash = sympy_data.get("receipt_sha384")
        (EVIDENCE_DIR / "sympy_proof_receipts.json").write_text(
            json.dumps(sympy_data, indent=2, ensure_ascii=True), encoding="utf-8"
        )

    v2_local = REPO_ROOT / "evidence" / "four_book_proof_receipts_v2.json"
    v2_src = Path("/home/cowboy/experiments/zoe_mode_four_book_upgrade_v2/proofs/four_book_proof_receipts_v2.json")
    v2_receipt_hash = None
    if v2_local.is_file():
        v2_data = json.loads(v2_local.read_text(encoding="utf-8"))
        v2_receipt_hash = v2_data.get("receipt_sha384")
    elif v2_src.is_file():
        v2_data = json.loads(v2_src.read_text(encoding="utf-8"))
        v2_receipt_hash = v2_data.get("receipt_sha384")
        v2_local.write_text(json.dumps(v2_data, indent=2, ensure_ascii=True), encoding="utf-8")

    passed = sum(1 for r in result.records if r["status"] == "PASS")
    failed = sum(1 for r in result.records if r["status"] in ("FAIL", "ERROR"))
    skipped = sum(1 for r in result.records if r["status"] == "SKIP")

    report: dict[str, Any] = {
        "contract": "zoe-mode-scientific-test-report/v1",
        "engine_version": ENGINE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "summary": {
            "total_tests": len(result.records),
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "pass_rate_pct": round(100.0 * passed / max(1, len(result.records)), 2),
            "total_duration_ms": total_ms,
        },
        "phase_diagram_sweep_sha384": sweep["sweep_sha384"],
        "sympy_proof_receipt_sha384": sympy_receipt_hash,
        "four_book_v2_proof_receipt_sha384": v2_receipt_hash,
        "live_local_llm_probes": live_probes,
    }
    report["report_sha384"] = canonical_sha384(report)
    (EVIDENCE_DIR / "scientific_test_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True), encoding="utf-8"
    )

    n_sealed = seal_sha384_sums()
    print(
        f"[ZOE-MODE SCIENTIFIC TEST RUN] {passed}/{len(result.records)} PASS "
        f"({failed} fail, {skipped} skip) in {total_ms:.1f} ms | "
        f"live_probes={len(live_probes)} | sealed={n_sealed} files"
    )
    print(f"  Report SHA-384: {report['report_sha384'][:32]}...")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
