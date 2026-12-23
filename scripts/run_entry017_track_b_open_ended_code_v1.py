#!/usr/bin/env python3
"""Entry 017 Track B (v2.5.0): Open-Ended Executable Python Code Synthesis (N=60, 598 Hidden Tests).

Generalizes Conformal Risk Control, EQ-15 Equivalence Quotienting, and NO_TRADE Steering from
bounded multiple-choice distributions to infinite open-ended Python code generation:

  - Benchmark: `benchmarks/hard_executable_code_60_v1.jsonl` (N=60 original hard algorithmic,
    cryptographic/bitwise, and stateful parser/protocol tasks; ZERO multiple choice; graded by
    598 isolated `-I` sandbox assertions across public + hidden adversarial unit tests).
  - Compact Local Open-Weight Scout Committee ($0.00 local, single-model keep_alive=0):
      S1: `qwen3-coder:30b` (Alibaba MoE, 3.3B active)
      S2: `gemma4:e4b`      (Google, 4.5B active)
      S3: `nemotron-3-nano:4b` (NVIDIA Mamba-2 SSM, 4B)
      S4: `granite4:3b`     (IBM Dense, 3B)
  - Strict Zero-Lineage Isolation (`0` same-vendor scouts on every target) & ZERO Hidden Tests
    exposed to the router or prompt builder!
  - Local Open-Weight Targets (baseline reused from scout pass, steered on active TRADE_STEER):
      B1: `nemotron-3-nano:4b` (0-NVIDIA scouts)
      B2: `gemma4:e4b`         (0-Google scouts)
  - Live Multi-Provider Commercial Closed-Cloud Targets (2 competing providers, 0 weights/logprobs):
      B3: DeepSeek Cloud `deepseek-v4-pro` (`thinking=disabled`, 0-DeepSeek scouts)
      B4: DeepSeek Cloud `deepseek-flash`  (native thinking ON + `reasoning_tokens`, 0-DeepSeek)
      B5: Google Cloud `gemini-3.5-flash-lite` (native thinking ON + `thoughts_tokens`, 0-Google)
  - Negative Control Arm (H17.5):
      Naive Always-On Unfiltered Helper Code-Dump (100% prompts, ignoring NO_TRADE) on `deepseek-v4-pro`.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    CONSTITUTIONAL_INVARIANTS,
    binary_auroc_with_permutation,
    build_naive_code_dump_prompt,
    build_open_ended_code_steering_prompt,
    canonical_sha384,
    evaluate_open_ended_code_committee,
    execute_code_in_sandbox,
    extract_python_code,
    grade_code_solution,
    mcnemar_exact_test,
    multiple_testing_correction,
    paired_permutation_test,
    spearman_rank_correlation,
)

SUITE_CODE60 = REPO_ROOT / "benchmarks" / "hard_executable_code_60_v1.jsonl"
OUT_TELEM = REPO_ROOT / "evidence" / "entry017_track_b_telemetry_v1.jsonl"
OUT_JSON = REPO_ROOT / "evidence" / "entry017_track_b_open_ended_code_v1.json"

OLLAMA_BASE = "http://127.0.0.1:11434"
DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"

CLEAN_CWD = Path("/tmp/empty_gemini_dir")
MIN_SYS_MD = CLEAN_CWD / "min_sys_code.md"

SYS_CODE = (
    "You are an expert Python algorithm engineer. Never invoke any tools. "
    "Return ONLY one concise, self-contained ```python ... ``` code block implementing "
    "the exact requested function using only the Python standard library. No prose or comments."
)

SCOUT_SPECS = [
    ("granite4:3b", "ibm", 1.0, None, 640),
    ("nemotron-3-nano:4b", "nvidia", 1.1, False, 640),
    ("gemma4:e4b", "google", 1.2, False, 640),
    ("qwen3-coder:30b", "alibaba", 1.8, False, 640),
]

SEED_STAT = 20261225


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("ok_call", True):
            continue
        cache[(str(rec["arm"]), str(rec["model"]), str(rec["task_id"]))] = rec
    return cache


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        fh.flush()


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception:
        pass
    time.sleep(0.5)


def list_ollama_running() -> list[str]:
    try:
        with urllib.request.urlopen(f"{OLLAMA_BASE}/api/ps", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(m.get("name", "")) for m in data.get("models") or []]
    except Exception:
        return []


def _norm_expected(x: Any) -> str:
    def _n(v: Any) -> Any:
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float, str)) or v is None:
            return v
        if isinstance(v, (tuple, list)):
            return [_n(e) for e in v]
        if isinstance(v, dict):
            return {str(k): _n(val) for k, val in sorted(v.items(), key=lambda kv: str(kv[0]))}
        return repr(v)

    return json.dumps(_n(x), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _eval_scout_public_and_probes(code: str, task: dict[str, Any]) -> dict[str, Any]:
    """Run candidate code ONLY on public_examples + unlabeled public_probes (ZERO hidden tests)."""
    pub = task["public_examples"]
    probes = task["public_probes"]
    all_args = [ex["args"] for ex in pub] + list(probes)
    sb = execute_code_in_sandbox(code, task["fn_name"], all_args, timeout_s=2.5)
    pub_outs = sb["outputs"][: len(pub)]
    probe_outs = sb["outputs"][len(pub) :]
    pub_pass = all(
        bool(o.get("ok")) and o.get("sig") == _norm_expected(ex["expected"])
        for o, ex in zip(pub_outs, pub)
    )
    err_tags = sorted({str(o.get("error")) for o in sb["outputs"] if not o.get("ok")})
    return {
        "ast_ok": bool(sb["ast_ok"]),
        "public_pass": bool(pub_pass),
        "probe_outputs": probe_outs,
        "error_tags": err_tags,
    }


def query_ollama_code(
    model: str,
    prompt_text: str,
    *,
    think_flag: bool | None,
    num_predict: int = 640,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Call local Ollama /api/chat with retry on transient connection drop (never silently caches crashes)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_CODE},
            {"role": "user", "content": prompt_text},
        ],
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": num_predict},
    }
    if think_flag is not None:
        payload["think"] = think_flag
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                f"{OLLAMA_BASE}/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=240) as resp:
                out = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            raw = str((out.get("message") or {}).get("content") or "")
            return {"ok": True, "raw": raw, "latency_ms": dt_ms, "eval_count": int(out.get("eval_count") or 0)}
        except (urllib.error.URLError, ConnectionError, OSError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(5.0 * attempt)
                continue
            raise RuntimeError(f"Ollama unreachable/OOM on {model} after {max_retries} retries: {last_err}") from exc
        except Exception as exc:
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(3.0)
                continue
            return {"ok": False, "raw": "", "latency_ms": dt_ms, "eval_count": 0, "error": last_err}
    raise RuntimeError(f"Ollama failed on {model}: {last_err}")


def query_deepseek_cloud_code(
    model: str,
    prompt_text: str,
    *,
    api_key: str,
    enable_thinking: bool,
    max_retries: int = 5,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYS_CODE},
            {"role": "user", "content": prompt_text},
        ],
        "temperature": 0.0,
        "max_tokens": 8192 if enable_thinking else 2048,
    }
    if not enable_thinking:
        body["thinking"] = {"type": "disabled"}

    backoff = 4.0
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                DEEPSEEK_API_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "zoe-mode/2.5",
                },
            )
            with urllib.request.urlopen(req, timeout=150) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = data["choices"][0]["message"]
            raw = str(msg.get("content") or "")
            usage = data.get("usage") or {}
            comp_det = usage.get("completion_tokens_details") or {}
            return {
                "ok": True,
                "raw": raw,
                "latency_ms": dt_ms,
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "reasoning_tokens": int(comp_det.get("reasoning_tokens", 0)),
                "total_tokens": int(usage.get("total_tokens", 0)),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                time.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)
                continue
            return {"ok": False, "raw": "", "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "reasoning_tokens": 0, "error": last_err}
    return {"ok": False, "raw": "", "latency_ms": 0.0, "reasoning_tokens": 0, "error": last_err}


def _ensure_clean_gemini_env() -> dict[str, str]:
    CLEAN_CWD.mkdir(parents=True, exist_ok=True)
    MIN_SYS_MD.write_text(SYS_CODE + "\n", encoding="utf-8")
    env = dict(os.environ)
    env["GEMINI_SYSTEM_MD"] = str(MIN_SYS_MD)
    env["TERM"] = "dumb"
    return env


def query_google_cloud_gemini_code(
    model: str,
    prompt_text: str,
    *,
    env: dict[str, str],
    max_retries: int = 4,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    backoff = 6.0
    last_err = ""
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [
                    "gemini",
                    "-m",
                    model,
                    "--skip-trust",
                    "-e",
                    "none",
                    "-p",
                    prompt_text,
                    "-o",
                    "json",
                ],
                cwd=str(CLEAN_CWD),
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if proc.returncode == 0 and "{" in proc.stdout:
                payload = json.loads(proc.stdout[proc.stdout.find("{") :])
                if "response" in payload and "error" not in payload:
                    m_stats = next(iter(((payload.get("stats") or {}).get("models") or {}).values()), {})
                    tok = m_stats.get("tokens") or {}
                    tools = ((payload.get("stats") or {}).get("tools") or {}).get("totalCalls", 0)
                    return {
                        "ok": True,
                        "raw": str(payload.get("response", "")),
                        "latency_ms": dt_ms,
                        "thoughts_tokens": int(tok.get("thoughts", 0) or 0),
                        "candidate_tokens": int(tok.get("candidates", 0) or 0),
                        "total_tokens": int(tok.get("total", 0) or 0),
                        "tool_calls": int(tools or 0),
                    }
            last_err = f"rc={proc.returncode} err={(proc.stderr or proc.stdout)[:160]}"
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
        if attempt < max_retries:
            time.sleep(backoff)
            backoff = min(30.0, backoff * 2.0)
    return {"ok": False, "raw": "", "latency_ms": 0.0, "thoughts_tokens": 0, "tool_calls": 0, "error": last_err}


def _build_zero_lineage_committee(
    tasks: list[dict[str, Any]],
    scout_cache: dict[tuple[str, str], dict[str, Any]],
    exclude_family: str,
) -> dict[str, dict[str, Any]]:
    """Build strictly label-free, zero-lineage EQ-15_code committee evals for every task."""
    evals: dict[str, dict[str, Any]] = {}
    allowed_scouts = [(m, fam, w) for m, fam, w, _, _ in SCOUT_SPECS if fam != exclude_family]
    for task in tasks:
        tid = task["id"]
        recs = []
        for m, fam, w in allowed_scouts:
            sc = scout_cache[(m, tid)]
            recs.append(
                {
                    "model": m,
                    "family": fam,
                    "weight": w,
                    "code": sc["code"],
                    "public_pass": sc["public_pass"],
                    "probe_outputs": sc["probe_outputs"],
                    "ast_ok": sc["ast_ok"],
                    "error_tags": sc["error_tags"],
                }
            )
        ce = evaluate_open_ended_code_committee(
            recs, task["fn_name"], task["public_examples"], task["public_probes"], tau=0.12, min_settled_scouts=2
        )
        # Optional label-free specialist probe note from highest-weight surviving outside-family scout
        # ONLY when witnesses is empty (e.g. only 1 outside scout passed public examples)
        spec_note: list[dict[str, Any]] | None = None
        if ce["inject_steering"] and not ce["witnesses"]:
            surv = [r for r in recs if r["public_pass"]]
            if surv:
                best_s = max(surv, key=lambda r: r["weight"])
                note = []
                for p_args, pout in zip(task["public_probes"][:3], best_s["probe_outputs"][:3]):
                    if pout.get("ok"):
                        note.append({"args": p_args, "output": pout["sig"]})
                if note:
                    spec_note = note
        ce["specialist_probe_note"] = spec_note
        ce["scout_models"] = [m for m, _, _ in allowed_scouts]
        ce["excluded_family"] = exclude_family
        evals[tid] = ce
    return evals


def _summarize_target(
    *,
    name: str,
    model_id: str,
    vendor: str,
    is_cloud: bool,
    think_key: str | None,
    tasks: list[dict[str, Any]],
    committees: dict[str, dict[str, Any]],
    base_map: dict[str, dict[str, Any]],
    steer_map: dict[str, dict[str, Any]],
    best_scout_pass_at_1: float,
) -> dict[str, Any]:
    base_ok: list[int] = []
    steer_ok: list[int] = []
    base_err: list[int] = []
    risks: list[float] = []
    rescues = 0
    losses = 0
    n_silent = 0
    n_active = 0
    err_silent = 0
    err_active = 0
    base_think: list[int] = []
    steer_think: list[int] = []
    act_base_think: list[int] = []
    act_steer_think: list[int] = []
    sil_base_think: list[int] = []
    per_domain: dict[str, dict[str, int]] = {}
    rescue_ids: list[str] = []
    loss_ids: list[str] = []

    for task in tasks:
        tid = task["id"]
        dom = task["domain"]
        ce = committees[tid]
        active = bool(ce["inject_steering"])
        brec = base_map[tid]
        srec = steer_map[tid] if active else brec

        bh = int(bool(brec["grade"]["pass_at_1"]))
        sh = int(bool(srec["grade"]["pass_at_1"]))
        base_ok.append(bh)
        steer_ok.append(sh)
        base_err.append(1 - bh)
        risks.append(float(ce["blind_code_risk"]))

        if bh == 0 and sh == 1:
            rescues += 1
            rescue_ids.append(tid)
        elif bh == 1 and sh == 0:
            losses += 1
            loss_ids.append(tid)

        if active:
            n_active += 1
            if not bh:
                err_active += 1
        else:
            n_silent += 1
            if not bh:
                err_silent += 1

        if think_key:
            bt = int(brec.get(think_key, 0) or 0)
            st = int(srec.get(think_key, 0) or 0)
            base_think.append(bt)
            steer_think.append(st)
            if active:
                act_base_think.append(bt)
                act_steer_think.append(st)
            else:
                sil_base_think.append(bt)

        dr = per_domain.setdefault(dom, {"n": 0, "base": 0, "steer": 0, "rescues": 0, "losses": 0})
        dr["n"] += 1
        dr["base"] += bh
        dr["steer"] += sh
        if bh == 0 and sh == 1:
            dr["rescues"] += 1
        elif bh == 1 and sh == 0:
            dr["losses"] += 1

    mc = mcnemar_exact_test(base_ok, steer_ok)
    auroc = (
        binary_auroc_with_permutation(risks, base_err, n_perm=5000, seed=SEED_STAT)
        if 0 < sum(base_err) < len(base_err)
        else {"auroc": 0.5, "p_value_two_sided": 1.0}
    )
    n = len(tasks)
    base_rate = sum(base_ok) / n
    steer_rate = sum(steer_ok) / n
    out: dict[str, Any] = {
        "name": name,
        "model": model_id,
        "vendor": vendor,
        "is_cloud": is_cloud,
        "n": n,
        "n_silent_no_trade": n_silent,
        "n_active_trade": n_active,
        "silent_rate": round(n_silent / n, 6),
        "base_pass": sum(base_ok),
        "base_pass_at_1": round(base_rate, 6),
        "steer_pass": sum(steer_ok),
        "steer_pass_at_1": round(steer_rate, 6),
        "delta_pp": round(100.0 * (steer_rate - base_rate), 4),
        "rescues": rescues,
        "losses": losses,
        "net_flips": rescues - losses,
        "rescue_ids": rescue_ids,
        "loss_ids": loss_ids,
        "mcnemar_exact_p": float(mc["p_value_exact_two_sided"]),
        "err_rate_silent": round(err_silent / max(1, n_silent), 6),
        "err_rate_active": round(err_active / max(1, n_active), 6),
        "blind_code_risk_auroc": round(float(auroc["auroc"]), 6),
        "blind_code_risk_auroc_p": round(float(auroc["p_value_two_sided"]), 6),
        "best_zero_lineage_scout_pass_at_1": round(best_scout_pass_at_1, 6),
        "p17_2_super_additive_synergy": bool(steer_rate > max(base_rate, best_scout_pass_at_1)),
        "per_domain": per_domain,
    }
    if think_key and any(x > 0 for x in base_think):
        sp = spearman_rank_correlation(risks, [float(x) for x in base_think])
        perm_t = paired_permutation_test(
            [float(x) for x in act_base_think],
            [float(x) for x in act_steer_think],
            n_perm=10000,
            seed=SEED_STAT,
        )
        out["think_metric"] = think_key
        out["mean_base_think"] = round(statistics.fmean(base_think), 2)
        out["mean_steer_think"] = round(statistics.fmean(steer_think), 2)
        out["active_mean_base_think"] = round(statistics.fmean(act_base_think), 2)
        out["active_mean_steer_think"] = round(statistics.fmean(act_steer_think), 2)
        out["silent_mean_base_think"] = round(statistics.fmean(sil_base_think), 2)
        out["spearman_risk_vs_think"] = sp
        out["active_think_perm_p"] = float(perm_t["p_value_two_sided"])
    return out


def main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        print("ERROR: DEEPSEEK_API_KEY missing in environment", file=sys.stderr)
        return 1

    tasks = _load_jsonl(SUITE_CODE60)
    assert len(tasks) == 60
    cache = _load_cache(OUT_TELEM)
    gemini_env = _ensure_clean_gemini_env()

    # =========================================================================
    # STAGE 1: 4 Compact Local Open-Weight Scouts ($0.00, single-model RAM)
    # =========================================================================
    scout_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for model_id, family, _w, think_flag, n_pred in SCOUT_SPECS:
        did_call = False
        for idx, task in enumerate(tasks, 1):
            tid = task["id"]
            key = ("scout_base", model_id, tid)
            if key in cache:
                rec = cache[key]
            else:
                res = query_ollama_code(model_id, task["prompt"], think_flag=think_flag, num_predict=n_pred)
                did_call = True
                code = extract_python_code(res["raw"], task["fn_name"])
                pub_ev = _eval_scout_public_and_probes(code, task)
                gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
                rec = {
                    "arm": "scout_base",
                    "model": model_id,
                    "family": family,
                    "task_id": tid,
                    "domain": task["domain"],
                    "code": code,
                    "latency_ms": res["latency_ms"],
                    "eval_count": res["eval_count"],
                    "ok_call": res["ok"],
                    **pub_ev,
                    "grade": gr,
                }
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
            scout_cache[(model_id, tid)] = rec
            if idx % 15 == 0 or idx == len(tasks):
                n_pass = sum(1 for i in range(idx) if scout_cache[(model_id, tasks[i]["id"])]["grade"]["pass_at_1"])
                n_pub = sum(1 for i in range(idx) if scout_cache[(model_id, tasks[i]["id"])]["public_pass"])
                print(f"  [SCOUT {model_id:20s}] {idx:2d}/60 | pub_ok={n_pub:2d} | hidden_pass@1={n_pass:2d}/{idx}", flush=True)
        if did_call:
            unload_ollama_model(model_id)
            print(f"  [UNLOADED {model_id}] running={list_ollama_running()}", flush=True)

    scout_pass_rates = {
        m: sum(1 for t in tasks if scout_cache[(m, t["id"])]["grade"]["pass_at_1"]) / len(tasks)
        for m, _, _, _, _ in SCOUT_SPECS
    }

    # Build strictly zero-lineage label-free committees for each vendor family
    comm_no_nvidia = _build_zero_lineage_committee(tasks, scout_cache, exclude_family="nvidia")
    comm_no_google = _build_zero_lineage_committee(tasks, scout_cache, exclude_family="google")
    comm_no_deepseek = _build_zero_lineage_committee(tasks, scout_cache, exclude_family="deepseek")

    for cname, cm in [("0-NVIDIA", comm_no_nvidia), ("0-Google", comm_no_google), ("0-DeepSeek", comm_no_deepseek)]:
        nsil = sum(1 for v in cm.values() if not v["inject_steering"])
        nwit = sum(1 for v in cm.values() if v["witnesses"])
        print(f"  [COMMITTEE {cname:10s}] silent_NO_TRADE={nsil}/60 ({100*nsil/60:.1f}%) | active_TRADE={60-nsil}/60 | with_witnesses={nwit}", flush=True)

    # =========================================================================
    # STAGE 2: Local Zero-Lineage Steered Open-Ended Targets (B1 & B2)
    # =========================================================================
    local_code_targets = [
        ("B1_nemotron_4b_ssm", "nemotron-3-nano:4b", "NVIDIA", False, 640, comm_no_nvidia),
        ("B2_gemma4_e4b", "gemma4:e4b", "Google", False, 640, comm_no_google),
    ]
    base_maps: dict[str, dict[str, dict[str, Any]]] = {}
    steer_maps: dict[str, dict[str, dict[str, Any]]] = {}

    for tname, model_id, _vendor, think_flag, n_pred, comm in local_code_targets:
        base_maps[tname] = {t["id"]: scout_cache[(model_id, t["id"])] for t in tasks}
        steer_maps[tname] = {}
        active_tasks = [t for t in tasks if comm[t["id"]]["inject_steering"]]
        did_call = False
        for idx, task in enumerate(active_tasks, 1):
            tid = task["id"]
            key = ("steer_witness", model_id, tid)
            if key in cache:
                rec = cache[key]
            else:
                sprompt = build_open_ended_code_steering_prompt(
                    task["prompt"],
                    comm[tid],
                    task["fn_name"],
                    specialist_probe_note=comm[tid].get("specialist_probe_note"),
                    fallback_probes=task["public_probes"],
                )
                res = query_ollama_code(model_id, sprompt, think_flag=think_flag, num_predict=n_pred)
                did_call = True
                code = extract_python_code(res["raw"], task["fn_name"])
                gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
                rec = {
                    "arm": "steer_witness",
                    "model": model_id,
                    "task_id": tid,
                    "domain": task["domain"],
                    "code": code,
                    "latency_ms": res["latency_ms"],
                    "eval_count": res["eval_count"],
                    "ok_call": res["ok"],
                    "grade": gr,
                }
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
            steer_maps[tname][tid] = rec
            if idx % 15 == 0 or idx == len(active_tasks):
                print(f"  [{tname} STEER] {idx:2d}/{len(active_tasks)}", flush=True)
        if did_call:
            unload_ollama_model(model_id)
            print(f"  [UNLOADED {model_id}] running={list_ollama_running()}", flush=True)

    # =========================================================================
    # STAGE 3: Multi-Provider Commercial Closed-Cloud Code Targets (B3, B4, B5)
    #   + H17.5 Naive Always-On Code-Dump Control on B3 (`deepseek-v4-pro`)
    # =========================================================================
    # B3: DeepSeek Cloud deepseek-v4-pro (thinking=disabled)
    for tname, model_id, think_on in [
        ("B3_deepseek_v4_pro", "deepseek-v4-pro", False),
        ("B4_deepseek_flash_think", "deepseek-flash", True),
    ]:
        base_maps[tname] = {}
        steer_maps[tname] = {}
        for idx, task in enumerate(tasks, 1):
            tid = task["id"]
            key = ("cloud_base", model_id, tid)
            if key in cache:
                rec = cache[key]
            else:
                res = query_deepseek_cloud_code(model_id, task["prompt"], api_key=api_key, enable_thinking=think_on)
                code = extract_python_code(res["raw"], task["fn_name"])
                gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
                rec = {
                    "arm": "cloud_base",
                    "model": model_id,
                    "task_id": tid,
                    "domain": task["domain"],
                    "code": code,
                    "latency_ms": res["latency_ms"],
                    "reasoning_tokens": int(res.get("reasoning_tokens", 0)),
                    "ok_call": res["ok"],
                    "grade": gr,
                }
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
                time.sleep(0.25)
            base_maps[tname][tid] = rec
            if idx % 15 == 0 or idx == len(tasks):
                np = sum(1 for r in base_maps[tname].values() if r["grade"]["pass_at_1"])
                print(f"  [{tname} BASE] {idx:2d}/60 | pass@1={np:2d}/{idx}", flush=True)

        active_tasks = [t for t in tasks if comm_no_deepseek[t["id"]]["inject_steering"]]
        for idx, task in enumerate(active_tasks, 1):
            tid = task["id"]
            key = ("cloud_steer_witness", model_id, tid)
            if key in cache:
                rec = cache[key]
            else:
                sprompt = build_open_ended_code_steering_prompt(
                    task["prompt"],
                    comm_no_deepseek[tid],
                    task["fn_name"],
                    specialist_probe_note=comm_no_deepseek[tid].get("specialist_probe_note"),
                    fallback_probes=task["public_probes"],
                )
                res = query_deepseek_cloud_code(model_id, sprompt, api_key=api_key, enable_thinking=think_on)
                code = extract_python_code(res["raw"], task["fn_name"])
                gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
                rec = {
                    "arm": "cloud_steer_witness",
                    "model": model_id,
                    "task_id": tid,
                    "domain": task["domain"],
                    "code": code,
                    "latency_ms": res["latency_ms"],
                    "reasoning_tokens": int(res.get("reasoning_tokens", 0)),
                    "ok_call": res["ok"],
                    "grade": gr,
                }
                _append_jsonl(OUT_TELEM, rec)
                cache[key] = rec
                time.sleep(0.25)
            steer_maps[tname][tid] = rec
            if idx % 15 == 0 or idx == len(active_tasks):
                print(f"  [{tname} STEER] {idx:2d}/{len(active_tasks)}", flush=True)

    # H17.5 Control Arm: Naive Always-On Unfiltered Compact-Scout Code-Dump on deepseek-v4-pro (100% prompts!)
    naive_dump_map: dict[str, dict[str, Any]] = {}
    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        key = ("cloud_control_naive_dump", "deepseek-v4-pro", tid)
        if key in cache:
            rec = cache[key]
        else:
            scout_code = scout_cache[("nemotron-3-nano:4b", tid)]["code"]
            nprompt = build_naive_code_dump_prompt(task["prompt"], scout_code)
            res = query_deepseek_cloud_code("deepseek-v4-pro", nprompt, api_key=api_key, enable_thinking=False)
            code = extract_python_code(res["raw"], task["fn_name"])
            gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
            rec = {
                "arm": "cloud_control_naive_dump",
                "model": "deepseek-v4-pro",
                "task_id": tid,
                "domain": task["domain"],
                "code": code,
                "latency_ms": res["latency_ms"],
                "reasoning_tokens": int(res.get("reasoning_tokens", 0)),
                "ok_call": res["ok"],
                "grade": gr,
            }
            _append_jsonl(OUT_TELEM, rec)
            cache[key] = rec
            time.sleep(0.25)
        naive_dump_map[tid] = rec
        if idx % 20 == 0 or idx == len(tasks):
            np = sum(1 for r in naive_dump_map.values() if r["grade"]["pass_at_1"])
            print(f"  [H17.5 NAIVE DUMP ds-v4-pro] {idx:2d}/60 | pass@1={np:2d}/{idx}", flush=True)

    # B5: Google Closed Cloud gemini-3.5-flash-lite (STRICT 0-Google local committee!)
    tname = "B5_google_gemini_35_flash_lite"
    model_id = "gemini-3.5-flash-lite"
    base_maps[tname] = {}
    steer_maps[tname] = {}
    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        key = ("cloud_base", model_id, tid)
        if key in cache:
            rec = cache[key]
        else:
            res = query_google_cloud_gemini_code(model_id, task["prompt"], env=gemini_env)
            code = extract_python_code(res["raw"], task["fn_name"])
            gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
            rec = {
                "arm": "cloud_base",
                "model": model_id,
                "task_id": tid,
                "domain": task["domain"],
                "code": code,
                "latency_ms": res["latency_ms"],
                "thoughts_tokens": int(res.get("thoughts_tokens", 0)),
                "tool_calls": int(res.get("tool_calls", 0)),
                "ok_call": res["ok"],
                "grade": gr,
            }
            _append_jsonl(OUT_TELEM, rec)
            cache[key] = rec
            time.sleep(1.2)
        base_maps[tname][tid] = rec
        if idx % 15 == 0 or idx == len(tasks):
            np = sum(1 for r in base_maps[tname].values() if r["grade"]["pass_at_1"])
            print(f"  [{tname} BASE] {idx:2d}/60 | pass@1={np:2d}/{idx}", flush=True)

    active_tasks_g = [t for t in tasks if comm_no_google[t["id"]]["inject_steering"]]
    for idx, task in enumerate(active_tasks_g, 1):
        tid = task["id"]
        key = ("cloud_steer_witness", model_id, tid)
        if key in cache:
            rec = cache[key]
        else:
            sprompt = build_open_ended_code_steering_prompt(
                task["prompt"],
                comm_no_google[tid],
                task["fn_name"],
                specialist_probe_note=comm_no_google[tid].get("specialist_probe_note"),
                fallback_probes=task["public_probes"],
            )
            res = query_google_cloud_gemini_code(model_id, sprompt, env=gemini_env)
            code = extract_python_code(res["raw"], task["fn_name"])
            gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
            rec = {
                "arm": "cloud_steer_witness",
                "model": model_id,
                "task_id": tid,
                "domain": task["domain"],
                "code": code,
                "latency_ms": res["latency_ms"],
                "thoughts_tokens": int(res.get("thoughts_tokens", 0)),
                "tool_calls": int(res.get("tool_calls", 0)),
                "ok_call": res["ok"],
                "grade": gr,
            }
            _append_jsonl(OUT_TELEM, rec)
            cache[key] = rec
            time.sleep(1.2)
        steer_maps[tname][tid] = rec
        if idx % 15 == 0 or idx == len(active_tasks_g):
            print(f"  [{tname} STEER] {idx:2d}/{len(active_tasks_g)}", flush=True)

    # =========================================================================
    # STAGE 3b (Pre-Registered H17.6): Cross-Cloud Peer Stereo Differential Witness
    #   Pairs competing peer-strength closed clouds:
    #     Google Cloud `gemini-3.5-flash-lite` <-> DeepSeek Cloud `deepseek-v4-pro`
    #   Strictly label-free (ONLY public_examples + unlabeled public_probes; ZERO hidden tests,
    #   ZERO raw code dumps, ZERO same-vendor overlap!). Tests SymPy Theorem P17.2 directly.
    # =========================================================================
    peer_comm: dict[str, dict[str, Any]] = {}
    peer_probe_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for mid, bmap in (
        ("deepseek-v4-pro", base_maps["B3_deepseek_v4_pro"]),
        ("gemini-3.5-flash-lite", base_maps["B5_google_gemini_35_flash_lite"]),
    ):
        for task in tasks:
            tid = task["id"]
            peer_probe_cache[(mid, tid)] = _eval_scout_public_and_probes(bmap[tid]["code"], task)

    for task in tasks:
        tid = task["id"]
        d_ev = peer_probe_cache[("deepseek-v4-pro", tid)]
        g_ev = peer_probe_cache[("gemini-3.5-flash-lite", tid)]
        recs = [
            {
                "model": "deepseek-v4-pro",
                "family": "deepseek",
                "weight": 1.0,
                "code": base_maps["B3_deepseek_v4_pro"][tid]["code"],
                "public_pass": d_ev["public_pass"],
                "probe_outputs": d_ev["probe_outputs"],
                "ast_ok": d_ev["ast_ok"],
                "error_tags": d_ev["error_tags"],
            },
            {
                "model": "gemini-3.5-flash-lite",
                "family": "google",
                "weight": 1.0,
                "code": base_maps["B5_google_gemini_35_flash_lite"][tid]["code"],
                "public_pass": g_ev["public_pass"],
                "probe_outputs": g_ev["probe_outputs"],
                "ast_ok": g_ev["ast_ok"],
                "error_tags": g_ev["error_tags"],
            },
        ]
        ce = evaluate_open_ended_code_committee(
            recs, task["fn_name"], task["public_examples"], task["public_probes"], tau=0.12, min_settled_scouts=2
        )
        # Per-target strictly outside-family peer advisory probe note when no 2-way witness exists
        # (i.e. when target failed public examples but its competing cloud peer passed public examples!)
        spec_for_deepseek: list[dict[str, Any]] | None = None
        spec_for_google: list[dict[str, Any]] | None = None
        if ce["inject_steering"] and not ce["witnesses"]:
            if g_ev["public_pass"]:
                note = [{"args": pa, "output": po["sig"]} for pa, po in zip(task["public_probes"][:3], g_ev["probe_outputs"][:3]) if po.get("ok")]
                if note:
                    spec_for_deepseek = note
            if d_ev["public_pass"]:
                note = [{"args": pa, "output": po["sig"]} for pa, po in zip(task["public_probes"][:3], d_ev["probe_outputs"][:3]) if po.get("ok")]
                if note:
                    spec_for_google = note
        ce["spec_for_deepseek"] = spec_for_deepseek
        ce["spec_for_google"] = spec_for_google
        peer_comm[tid] = ce

    n_peer_sil = sum(1 for v in peer_comm.values() if not v["inject_steering"])
    n_peer_wit = sum(1 for v in peer_comm.values() if v["witnesses"])
    print(f"  [H17.6 PEER COMMITTEE Google<->DeepSeek] silent_NO_TRADE={n_peer_sil}/60 ({100*n_peer_sil/60:.1f}%) | active={60-n_peer_sil}/60 | witnesses={n_peer_wit}", flush=True)

    peer_steer_ds: dict[str, dict[str, Any]] = {}
    peer_steer_gg: dict[str, dict[str, Any]] = {}
    active_peer_tasks = [t for t in tasks if peer_comm[t["id"]]["inject_steering"]]

    for idx, task in enumerate(active_peer_tasks, 1):
        tid = task["id"]
        # Steer DeepSeek v4-Pro using outside Google peer witness
        key_d = ("cloud_peer_stereo_steer", "deepseek-v4-pro", tid)
        if key_d in cache:
            rec_d = cache[key_d]
        else:
            sp_d = build_open_ended_code_steering_prompt(
                task["prompt"],
                peer_comm[tid],
                task["fn_name"],
                specialist_probe_note=peer_comm[tid].get("spec_for_deepseek"),
                fallback_probes=task["public_probes"],
            )
            res = query_deepseek_cloud_code("deepseek-v4-pro", sp_d, api_key=api_key, enable_thinking=False)
            code = extract_python_code(res["raw"], task["fn_name"])
            gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
            rec_d = {
                "arm": "cloud_peer_stereo_steer",
                "model": "deepseek-v4-pro",
                "task_id": tid,
                "domain": task["domain"],
                "code": code,
                "latency_ms": res["latency_ms"],
                "reasoning_tokens": int(res.get("reasoning_tokens", 0)),
                "ok_call": res["ok"],
                "grade": gr,
            }
            if res["ok"]:
                _append_jsonl(OUT_TELEM, rec_d)
                cache[key_d] = rec_d
            time.sleep(0.25)
        peer_steer_ds[tid] = rec_d

        # Steer Google gemini-3.5-flash-lite using outside DeepSeek peer witness
        key_g = ("cloud_peer_stereo_steer", "gemini-3.5-flash-lite", tid)
        if key_g in cache:
            rec_g = cache[key_g]
        else:
            sp_g = build_open_ended_code_steering_prompt(
                task["prompt"],
                peer_comm[tid],
                task["fn_name"],
                specialist_probe_note=peer_comm[tid].get("spec_for_google"),
                fallback_probes=task["public_probes"],
            )
            res = query_google_cloud_gemini_code("gemini-3.5-flash-lite", sp_g, env=gemini_env)
            code = extract_python_code(res["raw"], task["fn_name"])
            gr = grade_code_solution(code, task["fn_name"], task["public_examples"], task["hidden_tests"])
            rec_g = {
                "arm": "cloud_peer_stereo_steer",
                "model": "gemini-3.5-flash-lite",
                "task_id": tid,
                "domain": task["domain"],
                "code": code,
                "latency_ms": res["latency_ms"],
                "thoughts_tokens": int(res.get("thoughts_tokens", 0)),
                "tool_calls": int(res.get("tool_calls", 0)),
                "ok_call": res["ok"],
                "grade": gr,
            }
            if res["ok"]:
                _append_jsonl(OUT_TELEM, rec_g)
                cache[key_g] = rec_g
            time.sleep(1.2)
        peer_steer_gg[tid] = rec_g
        if idx % 10 == 0 or idx == len(active_peer_tasks):
            print(f"  [H17.6 PEER STEREO STEER] {idx:2d}/{len(active_peer_tasks)}", flush=True)

    # =========================================================================
    # STAGE 4: Statistical Evaluation, Pre-Registered Verdicts, & SHA-384 Seal
    # =========================================================================
    summaries: dict[str, dict[str, Any]] = {}
    target_configs = [
        ("B1_nemotron_4b_ssm", "nemotron-3-nano:4b", "NVIDIA", False, None, comm_no_nvidia, max(scout_pass_rates["qwen3-coder:30b"], scout_pass_rates["gemma4:e4b"], scout_pass_rates["granite4:3b"])),
        ("B2_gemma4_e4b", "gemma4:e4b", "Google", False, None, comm_no_google, max(scout_pass_rates["qwen3-coder:30b"], scout_pass_rates["nemotron-3-nano:4b"], scout_pass_rates["granite4:3b"])),
        ("B3_deepseek_v4_pro", "deepseek-v4-pro", "DeepSeek Cloud", True, None, comm_no_deepseek, max(scout_pass_rates.values())),
        ("B4_deepseek_flash_think", "deepseek-flash", "DeepSeek Cloud", True, "reasoning_tokens", comm_no_deepseek, max(scout_pass_rates.values())),
        ("B5_google_gemini_35_flash_lite", "gemini-3.5-flash-lite", "Google Cloud", True, "thoughts_tokens", comm_no_google, max(scout_pass_rates["qwen3-coder:30b"], scout_pass_rates["nemotron-3-nano:4b"], scout_pass_rates["granite4:3b"])),
    ]
    for tname, mid, vendor, is_cloud, tkey, comm, best_sc in target_configs:
        summaries[tname] = _summarize_target(
            name=tname, model_id=mid, vendor=vendor, is_cloud=is_cloud, think_key=tkey,
            tasks=tasks, committees=comm, base_map=base_maps[tname], steer_map=steer_maps[tname],
            best_scout_pass_at_1=best_sc,
        )

    # Control H17.5 summary (Naive Always-On Code-Dump vs NO_TRADE Differential Witness on deepseek-v4-pro)
    nd_res = sum(1 for t in tasks if (not base_maps["B3_deepseek_v4_pro"][t["id"]]["grade"]["pass_at_1"]) and naive_dump_map[t["id"]]["grade"]["pass_at_1"])
    nd_loss = sum(1 for t in tasks if base_maps["B3_deepseek_v4_pro"][t["id"]]["grade"]["pass_at_1"] and (not naive_dump_map[t["id"]]["grade"]["pass_at_1"]))
    nd_pass = sum(1 for t in tasks if naive_dump_map[t["id"]]["grade"]["pass_at_1"])
    # Direct head-to-head McNemar: NO_TRADE Witness vs Naive Code-Dump
    w_ok_vec: list[int] = []
    n_ok_vec: list[int] = []
    w_beats_n = 0
    n_beats_w = 0
    for t in tasks:
        tid = t["id"]
        w_ok = bool(steer_maps["B3_deepseek_v4_pro"][tid]["grade"]["pass_at_1"] if comm_no_deepseek[tid]["inject_steering"] else base_maps["B3_deepseek_v4_pro"][tid]["grade"]["pass_at_1"])
        n_ok = bool(naive_dump_map[tid]["grade"]["pass_at_1"])
        w_ok_vec.append(int(w_ok))
        n_ok_vec.append(int(n_ok))
        if w_ok and not n_ok:
            w_beats_n += 1
        elif n_ok and not w_ok:
            n_beats_w += 1
    h17_5_ctrl = {
        "target": "deepseek-v4-pro",
        "base_pass": summaries["B3_deepseek_v4_pro"]["base_pass"],
        "witness_no_trade_pass": summaries["B3_deepseek_v4_pro"]["steer_pass"],
        "witness_rescues": summaries["B3_deepseek_v4_pro"]["rescues"],
        "witness_losses": summaries["B3_deepseek_v4_pro"]["losses"],
        "naive_dump_pass": nd_pass,
        "naive_dump_pass_at_1": round(nd_pass / len(tasks), 6),
        "naive_dump_rescues": nd_res,
        "naive_dump_losses": nd_loss,
        "naive_dump_net": nd_res - nd_loss,
        "witness_vs_naive_wins": w_beats_n,
        "witness_vs_naive_losses": n_beats_w,
        "witness_vs_naive_mcnemar_p": float(mcnemar_exact_test(n_ok_vec, w_ok_vec)["p_value_exact_two_sided"]),
    }

    # Holm-Bonferroni FWER across blind AUROC p-values (H17.2)
    auroc_pvals = {k: summaries[k]["blind_code_risk_auroc_p"] for k in summaries}
    mtc_auroc = multiple_testing_correction(auroc_pvals, alpha=0.05)
    holm_auroc = {row["test"]: float(row["holm_fwer_p"]) for row in mtc_auroc["results"]}

    # Pre-registered Verdicts
    # H17.2: blind error AUROC >= 0.68 & Holm p < 0.05 across majority (>=3/5) targets, silent >= 20%, err_active > err_silent
    h17_2_sig_targets = [
        k for k, s in summaries.items()
        if s["blind_code_risk_auroc"] >= 0.68 and holm_auroc[k] < 0.05 and s["err_rate_active"] > s["err_rate_silent"]
    ]
    h17_2_all_silent_ok = all(s["silent_rate"] >= 0.20 for s in summaries.values())
    if len(h17_2_sig_targets) >= 4 and h17_2_all_silent_ok:
        v_h17_2 = "SUPPORTED"
    elif len(h17_2_sig_targets) >= 2:
        v_h17_2 = "PARTIAL"
    else:
        v_h17_2 = "FALSIFIED"

    # H17.3: Local open-ended steering B1 + B2
    loc_base_vec: list[int] = []
    loc_steer_vec: list[int] = []
    for k, cm in (("B1_nemotron_4b_ssm", comm_no_nvidia), ("B2_gemma4_e4b", comm_no_google)):
        for t in tasks:
            tid = t["id"]
            b_ok = int(bool(base_maps[k][tid]["grade"]["pass_at_1"]))
            s_ok = int(bool(steer_maps[k][tid]["grade"]["pass_at_1"])) if cm[tid]["inject_steering"] else b_ok
            loc_base_vec.append(b_ok)
            loc_steer_vec.append(s_ok)
    loc_res = summaries["B1_nemotron_4b_ssm"]["rescues"] + summaries["B2_gemma4_e4b"]["rescues"]
    loc_loss = summaries["B1_nemotron_4b_ssm"]["losses"] + summaries["B2_gemma4_e4b"]["losses"]
    loc_mc = mcnemar_exact_test(loc_base_vec, loc_steer_vec)
    if (
        summaries["B1_nemotron_4b_ssm"]["net_flips"] > 0
        and summaries["B2_gemma4_e4b"]["net_flips"] > 0
        and float(loc_mc["p_value_exact_two_sided"]) < 0.05
        and summaries["B1_nemotron_4b_ssm"]["losses"] <= 3
        and summaries["B2_gemma4_e4b"]["losses"] <= 3
    ):
        v_h17_3 = "SUPPORTED"
    elif (loc_res - loc_loss) > 0:
        v_h17_3 = "PARTIAL"
    else:
        v_h17_3 = "FALSIFIED"

    # H17.4: Multi-provider closed-cloud open-ended steering (B3 + B4 + B5)
    cld_keys = ("B3_deepseek_v4_pro", "B4_deepseek_flash_think", "B5_google_gemini_35_flash_lite")
    cld_comms = {"B3_deepseek_v4_pro": comm_no_deepseek, "B4_deepseek_flash_think": comm_no_deepseek, "B5_google_gemini_35_flash_lite": comm_no_google}
    cld_base_vec: list[int] = []
    cld_steer_vec: list[int] = []
    for k in cld_keys:
        cm = cld_comms[k]
        for t in tasks:
            tid = t["id"]
            b_ok = int(bool(base_maps[k][tid]["grade"]["pass_at_1"]))
            s_ok = int(bool(steer_maps[k][tid]["grade"]["pass_at_1"])) if cm[tid]["inject_steering"] else b_ok
            cld_base_vec.append(b_ok)
            cld_steer_vec.append(s_ok)
    cld_res = sum(summaries[k]["rescues"] for k in cld_keys)
    cld_loss = sum(summaries[k]["losses"] for k in cld_keys)
    cld_mc = mcnemar_exact_test(cld_base_vec, cld_steer_vec)
    if all(summaries[k]["net_flips"] >= 0 for k in cld_keys) and (cld_res - cld_loss) > 0:
        v_h17_4 = "SUPPORTED"
    elif (cld_res - cld_loss) >= 0:
        v_h17_4 = "PARTIAL"
    else:
        v_h17_4 = "FALSIFIED"

    # H17.5: Naive code-dump negative control
    if (
        summaries["B3_deepseek_v4_pro"]["net_flips"] >= h17_5_ctrl["naive_dump_net"]
        and summaries["B3_deepseek_v4_pro"]["losses"] <= h17_5_ctrl["naive_dump_losses"]
        and h17_5_ctrl["naive_dump_losses"] > 0
    ):
        v_h17_5 = "SUPPORTED"
    elif summaries["B3_deepseek_v4_pro"]["net_flips"] >= h17_5_ctrl["naive_dump_net"]:
        v_h17_5 = "PARTIAL"
    else:
        v_h17_5 = "FALSIFIED"

    # H17.6 Cross-Cloud Peer Stereo Differential Witness Summary (Google Cloud <-> DeepSeek Cloud)
    base_ds_rate = summaries["B3_deepseek_v4_pro"]["base_pass_at_1"]
    base_gg_rate = summaries["B5_google_gemini_35_flash_lite"]["base_pass_at_1"]
    max_peer_base = max(base_ds_rate, base_gg_rate)
    h17_6_ds = _summarize_target(
        name="H17_6_deepseek_v4_pro_peer_stereo",
        model_id="deepseek-v4-pro",
        vendor="DeepSeek Cloud",
        is_cloud=True,
        think_key=None,
        tasks=tasks,
        committees=peer_comm,
        base_map=base_maps["B3_deepseek_v4_pro"],
        steer_map=peer_steer_ds,
        best_scout_pass_at_1=base_gg_rate,
    )
    h17_6_gg = _summarize_target(
        name="H17_6_google_gemini_peer_stereo",
        model_id="gemini-3.5-flash-lite",
        vendor="Google Cloud",
        is_cloud=True,
        think_key="thoughts_tokens",
        tasks=tasks,
        committees=peer_comm,
        base_map=base_maps["B5_google_gemini_35_flash_lite"],
        steer_map=peer_steer_gg,
        best_scout_pass_at_1=base_ds_rate,
    )
    p_base_vec: list[int] = []
    p_steer_vec: list[int] = []
    for bmap, smap in ((base_maps["B3_deepseek_v4_pro"], peer_steer_ds), (base_maps["B5_google_gemini_35_flash_lite"], peer_steer_gg)):
        for t in tasks:
            tid = t["id"]
            bh = int(bool(bmap[tid]["grade"]["pass_at_1"]))
            sh = int(bool(smap[tid]["grade"]["pass_at_1"])) if peer_comm[tid]["inject_steering"] else bh
            p_base_vec.append(bh)
            p_steer_vec.append(sh)
    peer_mc = mcnemar_exact_test(p_base_vec, p_steer_vec)
    peer_comb_res = h17_6_ds["rescues"] + h17_6_gg["rescues"]
    peer_comb_loss = h17_6_ds["losses"] + h17_6_gg["losses"]
    peer_super_add = bool(
        h17_6_ds["steer_pass_at_1"] > max_peer_base or h17_6_gg["steer_pass_at_1"] > max_peer_base
    )
    if (
        h17_6_ds["net_flips"] > 0
        and h17_6_gg["net_flips"] > 0
        and float(peer_mc["p_value_exact_two_sided"]) < 0.05
        and peer_super_add
        and h17_6_ds["silent_rate"] >= 0.25
    ):
        v_h17_6 = "SUPPORTED"
    elif (peer_comb_res - peer_comb_loss) > 0:
        v_h17_6 = "PARTIAL"
    else:
        v_h17_6 = "FALSIFIED"

    gemini_tool_calls_total = (
        sum(int(r.get("tool_calls", 0) or 0) for r in base_maps["B5_google_gemini_35_flash_lite"].values())
        + sum(int(r.get("tool_calls", 0) or 0) for r in steer_maps["B5_google_gemini_35_flash_lite"].values())
        + sum(int(r.get("tool_calls", 0) or 0) for r in peer_steer_gg.values())
    )

    left_in_ram = list_ollama_running()
    doc = {
        "entry": "Entry 017 Track B",
        "contract": "zoe-open-ended-executable-code-steering-v2.5",
        "n_tasks": len(tasks),
        "total_sandbox_assertions": sum(len(t["public_examples"]) + len(t["hidden_tests"]) for t in tasks),
        "scout_baseline_pass_at_1": {m: round(r, 6) for m, r in scout_pass_rates.items()},
        "targets": summaries,
        "local_combined": {"rescues": loc_res, "losses": loc_loss, "net": loc_res - loc_loss, "mcnemar_exact_p": float(loc_mc["p_value_exact_two_sided"])},
        "cloud_combined": {"rescues": cld_res, "losses": cld_loss, "net": cld_res - cld_loss, "mcnemar_exact_p": float(cld_mc["p_value_exact_two_sided"])},
        "h17_5_naive_code_dump_control": h17_5_ctrl,
        "h17_6_cross_cloud_peer_stereo": {
            "deepseek_v4_pro": h17_6_ds,
            "google_gemini_35_flash_lite": h17_6_gg,
            "combined_rescues": peer_comb_res,
            "combined_losses": peer_comb_loss,
            "combined_net": peer_comb_res - peer_comb_loss,
            "combined_mcnemar_exact_p": float(peer_mc["p_value_exact_two_sided"]),
            "max_solo_peer_pass_at_1": round(max_peer_base, 6),
            "p17_2_super_additive_achieved": peer_super_add,
        },
        "holm_bonferroni_auroc": mtc_auroc,
        "google_cloud_gemini_tool_calls_total": gemini_tool_calls_total,
        "ollama_models_left_in_ram_at_exit": left_in_ram,
        "verdicts": {
            "H17_2_eq15_code_blind_tomography": v_h17_2,
            "H17_3_local_open_ended_code_steering": v_h17_3,
            "H17_4_cloud_open_ended_code_steering": v_h17_4,
            "H17_5_naive_code_dump_control": v_h17_5,
            "H17_6_cross_cloud_peer_stereo_synergy": v_h17_6,
        },
        "constitutional": {**CONSTITUTIONAL_INVARIANTS, "external_actions": 0},
    }
    doc["receipt_sha384"] = canonical_sha384(doc)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(doc, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    print("\n=== ENTRY 017 TRACK B SUMMARY (OPEN-ENDED EXECUTABLE CODE, N=60, 598 TESTS) ===", flush=True)
    print("  Scout baselines:", {m: f"{round(r*60)}/60 ({100*r:.1f}%)" for m, r in scout_pass_rates.items()}, flush=True)
    for k, s in summaries.items():
        print(
            f"  {k:32s} | {s['base_pass']:2d}->{s['steer_pass']:2d}/60 "
            f"({s['base_pass_at_1']*100:5.1f}%->{s['steer_pass_at_1']*100:5.1f}%, {s['rescues']}:{s['losses']}, "
            f"p={s['mcnemar_exact_p']:.2e}) | silent={s['n_silent_no_trade']}/60 | AUROC={s['blind_code_risk_auroc']:.3f} | supAdd={s['p17_2_super_additive_synergy']}",
            flush=True,
        )
    print(
        f"  H17.5 Control (ds-v4-pro)       | Base={h17_5_ctrl['base_pass']}/60 | Witness={h17_5_ctrl['witness_no_trade_pass']}/60 ({h17_5_ctrl['witness_rescues']}:{h17_5_ctrl['witness_losses']}) "
        f"| NaiveDump={h17_5_ctrl['naive_dump_pass']}/60 ({h17_5_ctrl['naive_dump_rescues']}:{h17_5_ctrl['naive_dump_losses']}) | W vs N p={h17_5_ctrl['witness_vs_naive_mcnemar_p']:.4f}",
        flush=True,
    )
    print(
        f"  H17.6 Peer Stereo (Google<->DS) | DS {h17_6_ds['base_pass']}->{h17_6_ds['steer_pass']}/60 ({h17_6_ds['rescues']}:{h17_6_ds['losses']}) "
        f"| GG {h17_6_gg['base_pass']}->{h17_6_gg['steer_pass']}/60 ({h17_6_gg['rescues']}:{h17_6_gg['losses']}) "
        f"| silent={h17_6_ds['n_silent_no_trade']}/60 | comb p={float(peer_mc['p_value_exact_two_sided']):.4f} | P17.2_supAdd={peer_super_add}",
        flush=True,
    )
    print(f"  Verdicts: {doc['verdicts']} | Gemini tools={gemini_tool_calls_total} | RAM left={left_in_ram} | SHA-384={doc['receipt_sha384'][:24]}...", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
