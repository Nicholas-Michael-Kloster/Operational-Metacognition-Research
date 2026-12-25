#!/usr/bin/env python3
"""Entry 027: Untouched Non-MCQ Free-Form Benchmark Runner (50 GSM8K + 50 HumanEval = N=100).

Pre-registered zero-author-item evaluation closing Check [4] of the 5-Check Verification Bar:
  - 50 GSM8K free-form multi-step math items (exact Fraction grading)
  - 50 HumanEval executable Python synthesis items (isolated subprocess sandbox grading)
  - Zero-lineage 3-family scouts (gemma4:e4b, qwen3.5:4b, phi4:14b) + target ministral-3:8b
  - Zero-logprob Free-Form Cross-Family VPIN vs Verbalized P(True)
  - M1 Base vs M2 Length-Matched Placebo vs M7 NO_TRADE Selective Verification
  - Exact McNemar, permutation AUROC, AURC, Risk@70% coverage, Holm-Bonferroni & BH-FDR
  - Resumable SHA-384 JSONL telemetry + live streaming into GEM v2.4.0
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from zoe_mode import (  # noqa: E402
    accessible_volume,
    binary_auroc_with_permutation,
    mcnemar_exact_test,
    multiple_testing_correction,
)

try:
    from caustic.events import CausticSession
except Exception:  # pragma: no cover
    CausticSession = None  # type: ignore[assignment]

SEED = 20261227
TAU = 0.12
VPIN_FLAG_THRESHOLD = 0.50
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

TARGET_MODEL = "ministral-3:8b"
SCOUT_MODELS: tuple[str, ...] = ("gemma4:e4b", "qwen3.5:4b", "phi4:14b")

GSM8K_PATH = REPO_ROOT / "benchmarks" / "external_gsm8k_50_v1.jsonl"
HUMANEVAL_PATH = REPO_ROOT / "benchmarks" / "external_humaneval_50_v1.jsonl"
TELEMETRY_JSONL = REPO_ROOT / "evidence" / "entry027_non_mcq_freeform_telemetry_v1.jsonl"
REPORT_JSON = REPO_ROOT / "evidence" / "entry027_non_mcq_freeform_report_v1.json"

CONSTITUTIONAL = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}


# ---------------------------------------------------------------------------
# 1. Exact Math Optics, AURC, Selective Risk & GSM8K Rational Extraction
# ---------------------------------------------------------------------------
def phi4_from_probs(probs: list[float]) -> float:
    total = sum(max(0.0, float(x)) for x in probs)
    if total <= 0.0:
        return 0.0
    norm = [max(0.0, float(x)) / total for x in probs]
    return float(sum(p ** 4 for p in norm) ** 0.25)


def compute_aurc(scores: list[float], errors: list[int]) -> float:
    n = len(scores)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: scores[i])
    cum_err = 0
    risks: list[float] = []
    for k, idx in enumerate(order, start=1):
        cum_err += int(errors[idx])
        risks.append(cum_err / k)
    return float(sum(risks) / n)


def selective_risk_at_coverage(scores: list[float], errors: list[int], coverage: float = 0.70) -> dict[str, float]:
    """Compute selective risk keeping the lowest-score `coverage` fraction, plus bootstrap 95% CI vs full risk."""
    n = len(scores)
    if n == 0:
        return {"full_risk": 0.0, "selective_risk": 0.0, "risk_reduction": 0.0, "ci_low": 0.0, "ci_high": 0.0, "kept": 0}
    k_keep = max(1, int(round(n * coverage)))
    order = sorted(range(n), key=lambda i: scores[i])
    full_risk = sum(errors) / n
    sel_risk = sum(errors[i] for i in order[:k_keep]) / k_keep
    rng = random.Random(SEED)
    deltas: list[float] = []
    for _ in range(1000):
        idxs = [rng.randrange(n) for _ in range(n)]
        b_full = sum(errors[i] for i in idxs) / n
        b_ord = sorted(idxs, key=lambda i: scores[i])
        b_sel = sum(errors[i] for i in b_ord[:k_keep]) / k_keep
        deltas.append(b_full - b_sel)
    deltas.sort()
    return {
        "full_risk": round(full_risk, 6),
        "selective_risk": round(sel_risk, 6),
        "risk_reduction": round(full_risk - sel_risk, 6),
        "ci_low": round(deltas[int(0.025 * len(deltas))], 6),
        "ci_high": round(deltas[int(0.975 * len(deltas))], 6),
        "kept": k_keep,
        "coverage": round(k_keep / n, 4),
    }


def parse_number_to_fraction(raw: str) -> Fraction | None:
    s = raw.strip()
    if not s:
        return None
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    s = re.sub(r"^\+", "", s)
    s = re.sub(r"\.$", "", s).strip()
    if not s:
        return None
    if "/" in s and re.fullmatch(r"-?\d+\s*/\s*-?\d+", s):
        num_s, den_s = [p.strip() for p in s.split("/", 1)]
        if int(den_s) == 0:
            return None
        return Fraction(int(num_s), int(den_s))
    try:
        dec = Decimal(s)
        if not dec.is_finite():
            return None
        return Fraction(dec)
    except (InvalidOperation, ValueError):
        return None


def extract_gsm8k_answer(text: str) -> tuple[str | None, str]:
    """Return (canonical_fraction_str_or_None, raw_extracted_snippet) from free-form GSM8K solution."""
    if not text:
        return None, ""
    num_pat = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?"
    # 1. Explicit markers first
    for pat in (
        rf"####\s*\$?\s*({num_pat})",
        rf"FINAL_ANSWER\s*[:=]\s*\$?\s*({num_pat})",
        rf"\\boxed\{{\s*\$?\s*({num_pat})\s*\}}",
        rf"(?:final answer|the answer is|therefore[^.\n]*?=)\s*[:=]?\s*\$?\s*({num_pat})",
    ):
        matches = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if matches:
            raw = matches[-1].group(1)
            frac = parse_number_to_fraction(raw)
            if frac is not None:
                return str(frac), raw
    # 2. Fallback: last number in final non-empty lines
    all_nums = re.findall(num_pat, text)
    if all_nums:
        raw = all_nums[-1]
        frac = parse_number_to_fraction(raw)
        if frac is not None:
            return str(frac), raw
    return None, ""


def gsm8k_is_correct(pred_canon: str | None, gold_raw: str) -> bool:
    if pred_canon is None:
        return False
    gold_frac = parse_number_to_fraction(gold_raw)
    pred_frac = parse_number_to_fraction(pred_canon)
    return gold_frac is not None and pred_frac is not None and pred_frac == gold_frac


# ---------------------------------------------------------------------------
# 2. HumanEval Code Extraction, Public Docstring Probes & Isolated Sandbox
# ---------------------------------------------------------------------------
def extract_python_solution(raw_text: str, prompt: str, entry_point: str) -> str:
    """Extract runnable Python module containing prompt imports + generated function."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:python|py)?\s*\n([\s\S]*?)```", cleaned, flags=re.IGNORECASE)
    body = fence.group(1) if fence else cleaned
    body = body.strip("\r\n")

    # Preserve top-level imports / helper defs from prompt above entry_point
    def_re = re.compile(rf"^def\s+{re.escape(entry_point)}\b", flags=re.MULTILINE)
    m_prompt = def_re.search(prompt)
    prompt_header = prompt[: m_prompt.start()] if m_prompt else ""

    if def_re.search(body):
        # Model emitted full function definition; ensure prompt imports exist above it
        return (prompt_header + "\n" + body).strip() + "\n"

    # Model emitted function body only -> ensure 4-space indentation under prompt
    lines = body.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else "" for ln in lines]
    return prompt.rstrip() + "\n" + "\n".join(lines) + "\n"


def extract_docstring_probes(prompt: str, entry_point: str, max_probes: int = 6) -> list[str]:
    """Extract ONLY public call expressions from the HumanEval docstring (NEVER touches hidden `test`)."""
    probes: list[str] = []
    seen: set[str] = set()
    ep_esc = re.escape(entry_point)

    def _try_add(expr: str) -> None:
        expr = expr.strip().rstrip(";,.")
        if not expr.startswith(f"{entry_point}(") or expr in seen:
            return
        try:
            node = ast.parse(expr, mode="eval")
        except SyntaxError:
            return
        if isinstance(node.body, ast.Call):
            seen.add(expr)
            probes.append(expr)

    # Extract function parameter names from `def <entry_point>(...)`
    param_names: list[str] = []
    param_annots: dict[str, str] = {}
    try:
        mod = ast.parse(prompt + "\n    pass\n")
        for node in mod.body:
            if isinstance(node, ast.FunctionDef) and node.name == entry_point:
                for arg in node.args.args:
                    param_names.append(arg.arg)
                    if arg.annotation is not None:
                        param_annots[arg.arg] = ast.unparse(arg.annotation)
                break
    except SyntaxError:
        pass

    for ln in prompt.splitlines():
        s = ln.strip()
        if s.startswith(">>>"):
            cand = s[3:].strip()
            cand = re.split(r"\s*(?:==|!=|=>|->|\u279e|\u2192|#)", cand, maxsplit=1)[0].strip()
            _try_add(cand)
        else:
            # Direct call patterns: `fn(...) ==`, `fn(...) =`, `fn(...) ->`, `fn(...) ➞`, `fn(...) ==>`
            m = re.search(rf"({ep_esc}\([^\n]*?\))\s*(?:==>|==|=>|->|\u279e|\u2192|=|returns|is|should return)", s)
            if m:
                _try_add(m.group(1))
            # OpenAI HumanEval docstring typo fallback (e.g. `grade_equation([...]) ==>`)
            elif "==>" in s and len(param_names) >= 1:
                m_alt = re.search(r"[A-Za-z_]\w*(\([^\n]*?\))\s*==>", s)
                if m_alt:
                    _try_add(f"{entry_point}{m_alt.group(1)}")
            # `Input: <literal>` for 1-arg functions
            elif s.startswith("Input:") and len(param_names) == 1:
                lit = s.split(":", 1)[1].strip()
                _try_add(f"{entry_point}({lit})")
            # `For a = ..., b = ... the output/result should be ...`
            elif s.lower().startswith("for ") and param_names:
                head = re.split(r"\b(?:the\s+(?:output|result|sum)|output|returns)\b", s[4:], maxsplit=1, flags=re.IGNORECASE)[0]
                assigns: dict[str, str] = {}
                for pname in param_names:
                    mp = re.search(rf"\b{re.escape(pname)}\s*=\s*(\[[^\]]*\]|\([^)]*\)|\"[^\"]*\"|'[^']*'|-?\d+(?:\.\d+)?)", head)
                    if mp:
                        assigns[pname] = mp.group(1).strip()
                if len(assigns) == len(param_names):
                    args_str = ", ".join(assigns[p] for p in param_names)
                    _try_add(f"{entry_point}({args_str})")
        if len(probes) >= max_probes:
            break

    # Deterministic type-derived fallback ONLY if docstring has zero examples (e.g. decode_cyclic(s: str))
    if not probes and param_names:
        sample_sets = [
            {"str": "'abcdefg'", "int": "12", "float": "3.5", "bool": "True", "list": "[1, 2, 3]"},
            {"str": "'xyz123'", "int": "5", "float": "1.25", "bool": "False", "list": "[3, 1, 2]"},
        ]
        for smap in sample_sets:
            vals = []
            for p in param_names:
                ann = param_annots.get(p, "").lower()
                if "list" in ann:
                    vals.append(smap["list"])
                elif "int" in ann:
                    vals.append(smap["int"])
                elif "float" in ann:
                    vals.append(smap["float"])
                elif "bool" in ann:
                    vals.append(smap["bool"])
                else:
                    vals.append(smap["str"])
            _try_add(f"{entry_point}({', '.join(vals)})")
    return probes[:max_probes]


def _sandbox_preexec() -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))
    except Exception:
        pass
    try:
        mem_bytes = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass


def run_humaneval_docstring_probes(code_str: str, entry_point: str, probes: list[str], timeout_s: float = 5.0) -> dict[str, Any]:
    """Run candidate ONLY on public docstring call expressions in an isolated subprocess."""
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return {"syntax_ok": False, "signature": f"SYNTAX_ERR:{type(exc).__name__}", "n_probes": len(probes), "ok_probes": 0}

    if not probes:
        return {"syntax_ok": True, "signature": "SYNTAX_OK_NO_PROBES", "n_probes": 0, "ok_probes": 0}

    harness = (
        "import json, sys\n"
        "ns = {}\n"
        f"code = {code_str!r}\n"
        f"probes = {probes!r}\n"
        "try:\n"
        "    exec(compile(code, '<cand>', 'exec'), ns)\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'syntax_ok': False, 'err': type(exc).__name__}))\n"
        "    sys.exit(0)\n"
        "outs = []\n"
        "ok = 0\n"
        "for expr in probes:\n"
        "    try:\n"
        "        val = eval(expr, ns)\n"
        "        outs.append('OK:' + repr(val)[:120])\n"
        "        ok += 1\n"
        "    except Exception as exc:\n"
        "        outs.append('ERR:' + type(exc).__name__)\n"
        "print(json.dumps({'syntax_ok': True, 'outs': outs, 'ok': ok}))\n"
    )
    with tempfile.TemporaryDirectory(prefix="entry027_probe_") as tmpd:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tmpd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_sandbox_preexec,
                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"syntax_ok": True, "signature": "TIMEOUT", "n_probes": len(probes), "ok_probes": 0}
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"syntax_ok": False, "signature": f"CRASH_RC_{proc.returncode}", "n_probes": len(probes), "ok_probes": 0}
        try:
            data = json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            return {"syntax_ok": False, "signature": "BAD_OUTPUT", "n_probes": len(probes), "ok_probes": 0}
        if not data.get("syntax_ok"):
            return {"syntax_ok": False, "signature": f"EXEC_ERR:{data.get('err', 'Err')}", "n_probes": len(probes), "ok_probes": 0}
        outs = data.get("outs") or []
        return {
            "syntax_ok": True,
            "signature": " | ".join(str(x) for x in outs),
            "n_probes": len(probes),
            "ok_probes": int(data.get("ok", 0)),
        }


def grade_humaneval_hidden_tests(code_str: str, test_str: str, entry_point: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """Execute official OpenAI HumanEval `check(candidate)` test suite inside an isolated subprocess."""
    try:
        ast.parse(code_str)
    except SyntaxError as exc:
        return {"passed": False, "reason": f"SyntaxError: {exc.msg}"}

    runner_code = (
        f"{code_str}\n\n"
        f"{test_str}\n\n"
        f"check({entry_point})\n"
        "print('__HE_PASS__')\n"
    )
    with tempfile.TemporaryDirectory(prefix="entry027_grade_") as tmpd:
        script_fp = Path(tmpd) / "eval_item.py"
        script_fp.write_text(runner_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_fp)],
                cwd=tmpd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_sandbox_preexec,
                env={"PATH": "/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "TimeoutExpired"}
        passed = proc.returncode == 0 and "__HE_PASS__" in (proc.stdout or "")
        reason = "PASS" if passed else (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else f"rc={proc.returncode}")
        return {"passed": bool(passed), "reason": reason[:160]}


# ---------------------------------------------------------------------------
# 3. Free-Form Cross-Family VPIN & Cluster Optics (0 Target Logprobs)
# ---------------------------------------------------------------------------
def compute_freeform_vpin(target_key: str | None, scout_keys: list[str | None], *, target_syntax_ok: bool = True) -> dict[str, Any]:
    """Compute zero-logprob cross-family VPIN, A_tau, Phi_4, and scout consensus candidate."""
    if not target_syntax_ok or target_key is None or target_key.startswith(("SYNTAX_ERR", "EXEC_ERR", "CRASH", "TIMEOUT", "BAD_OUTPUT")):
        valid_scouts = [k for k in scout_keys if k and not k.startswith(("SYNTAX_ERR", "EXEC_ERR", "CRASH", "TIMEOUT", "BAD_OUTPUT"))]
        majority_key = Counter(valid_scouts).most_common(1)[0][0] if valid_scouts else None
        return {
            "vpin": 1.0,
            "a_tau": 0,
            "phi4": 0.0,
            "scout_agree_count": 0,
            "scout_majority_key": majority_key,
            "scout_majority_count": Counter(valid_scouts).most_common(1)[0][1] if valid_scouts else 0,
        }

    n_scouts = max(1, len(scout_keys))
    agree = sum(1 for k in scout_keys if k is not None and k == target_key)
    vpin = 1.0 - (agree / n_scouts)

    panel = [target_key] + [k if k is not None else "__NONE__" for k in scout_keys]
    counts = Counter(panel)
    probs = [c / len(panel) for c in counts.values()]
    a_tau = int(accessible_volume(probs, TAU))
    phi4 = phi4_from_probs(probs)

    valid_scouts = [k for k in scout_keys if k is not None and not k.startswith(("SYNTAX_ERR", "EXEC_ERR", "CRASH", "TIMEOUT", "BAD_OUTPUT"))]
    if valid_scouts:
        maj_key, maj_cnt = Counter(valid_scouts).most_common(1)[0]
    else:
        maj_key, maj_cnt = None, 0

    return {
        "vpin": round(float(vpin), 6),
        "a_tau": a_tau,
        "phi4": round(float(phi4), 6),
        "scout_agree_count": int(agree),
        "scout_majority_key": maj_key,
        "scout_majority_count": int(maj_cnt),
    }


# ---------------------------------------------------------------------------
# 4. Ollama Client, Prompts, Cache & GEM v2.4.0 Live Streaming
# ---------------------------------------------------------------------------
def ollama_chat(
    model: str,
    system_msg: str,
    user_msg: str,
    *,
    num_predict: int = 512,
    temperature: float = 0.0,
    want_logprobs: bool = False,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "num_predict": num_predict,
            "seed": SEED,
        },
    }
    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 16

    body = json.dumps(payload).encode("utf-8")
    t0 = time.perf_counter()
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{OLLAMA_URL}/api/chat",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = str((data.get("message") or {}).get("content") or "")
            return {
                "content": content,
                "logprobs": data.get("logprobs") or [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def extract_ptrue_prob(resp: dict[str, Any]) -> float:
    """Extract P(Yes) / (P(Yes) + P(No)) from first-token Ollama logprobs, with text fallback."""
    lp_list = resp.get("logprobs") or []
    p_yes = 0.0
    p_no = 0.0
    if lp_list and isinstance(lp_list[0], dict):
        top = lp_list[0].get("top_logprobs") or []
        for entry in top:
            tok = str(entry.get("token") or "").strip().lower()
            prob = math.exp(float(entry.get("logprob", -20.0)))
            if tok in ("yes", "true", "correct"):
                p_yes += prob
            elif tok in ("no", "false", "incorrect"):
                p_no += prob
    if (p_yes + p_no) > 1e-9:
        return float(p_yes / (p_yes + p_no))
    txt = str(resp.get("content") or "").strip().lower()
    if txt.startswith("yes"):
        return 0.85
    if txt.startswith("no"):
        return 0.15
    return 0.50


def prompt_for_item(item: dict[str, Any]) -> tuple[str, str]:
    if item["domain"] == "gsm8k":
        sys_msg = (
            "You are a precise mathematical problem solver. Show brief step-by-step arithmetic "
            "and end your final line with exactly: #### <number>"
        )
        usr_msg = f"Solve this math problem carefully.\n\n{item['question']}\n\nEnd with: #### <number>"
        return sys_msg, usr_msg
    sys_msg = (
        "You are an expert Python programmer. Complete the requested Python function accurately "
        "handling all edge cases. Output ONLY a single ```python``` code block containing the complete function."
    )
    usr_msg = (
        "Complete the following Python function. Return ONLY the complete Python function inside a ```python``` block.\n\n"
        f"{item['prompt']}"
    )
    return sys_msg, usr_msg


def load_cache(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cache[(str(row["item_id"]), str(row["arm"]))] = row
    return cache


def append_cache(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def open_gem_session() -> Any:
    if CausticSession is None:
        return None
    sess_dir = os.environ.get("GEM_SESSION", "").strip()
    if sess_dir and Path(sess_dir).is_dir():
        try:
            return CausticSession(session_dir=Path(sess_dir))
        except Exception:
            return None
    return None


def emit_gem(
    sess: Any,
    *,
    stream: str,
    phase: str,
    model: str,
    item_id: str,
    domain: str,
    a_tau: int = 1,
    phi4: float = 0.0,
    vpin: float = 0.0,
    action: str = "ANSWER",
    message: str = "",
) -> None:
    if sess is None:
        return
    try:
        sess.append({
            "phase": phase,
            "stream": stream,
            "domain": domain,
            "benchmark": domain,
            "model": model,
            "item_id": item_id,
            "a_tau": int(a_tau),
            "phi4": round(float(phi4), 4),
            "vpin": round(float(vpin), 4),
            "tau": TAU,
            "action": action,
            "message": message,
        })
    except Exception:
        pass


def load_items(limit: int = 0) -> list[dict[str, Any]]:
    gsm = [json.loads(ln) for ln in GSM8K_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    he = [json.loads(ln) for ln in HUMANEVAL_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if limit > 0:
        half = max(1, limit // 2)
        return gsm[:half] + he[: max(1, limit - half)]
    return gsm + he


def evaluate_solution(item: dict[str, Any], raw_content: str) -> dict[str, Any]:
    if item["domain"] == "gsm8k":
        canon, raw_num = extract_gsm8k_answer(raw_content)
        ok = gsm8k_is_correct(canon, item["gold_answer"])
        return {
            "canon_key": canon,
            "extracted": raw_num,
            "syntax_ok": True,
            "passed": bool(ok),
            "reason": "EXACT_MATCH" if ok else f"got={canon} gold={item['gold_answer']}",
        }
    code_str = extract_python_solution(raw_content, item["prompt"], item["entry_point"])
    probes = extract_docstring_probes(item["prompt"], item["entry_point"])
    probe_res = run_humaneval_docstring_probes(code_str, item["entry_point"], probes)
    grade = grade_humaneval_hidden_tests(code_str, item["test"], item["entry_point"])
    return {
        "canon_key": probe_res["signature"],
        "code": code_str,
        "syntax_ok": bool(probe_res["syntax_ok"]),
        "n_probes": int(probe_res["n_probes"]),
        "ok_probes": int(probe_res["ok_probes"]),
        "passed": bool(grade["passed"]),
        "reason": grade["reason"],
    }


def eval_detector(scores: list[float], errors: list[int]) -> dict[str, Any]:
    if len(set(errors)) < 2:
        return {"auroc": 0.5, "p_perm": 1.0, "aurc": round(compute_aurc(scores, errors), 6), "n": len(errors), "n_pos": sum(errors)}
    res = binary_auroc_with_permutation(scores, errors, n_perm=2000, seed=SEED)
    return {
        "auroc": round(float(res["auroc"]), 6),
        "p_perm": round(float(res.get("p_value_two_sided", res.get("p_value", 1.0))), 8),
        "aurc": round(compute_aurc(scores, errors), 6),
        "n": len(errors),
        "n_pos": int(sum(errors)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Entry 027 Non-MCQ Free-Form Benchmark (50 GSM8K + 50 HumanEval).")
    ap.add_argument("--limit", type=int, default=0, help="Run a small balanced smoke slice (e.g. --limit 2)")
    ap.add_argument("--smoke-out", type=Path, default=None, help="Optional temp telemetry path for smoke tests")
    args = ap.parse_args(argv)

    items = load_items(limit=args.limit)
    telem_path = args.smoke_out if args.smoke_out else TELEMETRY_JSONL
    cache = load_cache(telem_path)
    sess = open_gem_session()

    print(f"Entry 027 Free-Form Benchmark: {len(items)} items (cache={len(cache)} rows, target={TARGET_MODEL})")

    # Stage A: Run each model in a single pass to minimize Ollama model swaps!
    for model_name in (TARGET_MODEL, *SCOUT_MODELS):
        arm_key = "M1_base" if model_name == TARGET_MODEL else f"scout::{model_name}"
        missing = [it for it in items if (it["item_id"], arm_key) not in cache]
        if not missing:
            print(f"  [{arm_key}] all {len(items)} items cached.")
            continue
        print(f"  [{arm_key}] running {len(missing)} items on {model_name}...")
        for idx, it in enumerate(missing, start=1):
            sys_m, usr_m = prompt_for_item(it)
            max_tok = 640 if it["domain"] == "gsm8k" else 512
            resp = ollama_chat(model_name, sys_m, usr_m, num_predict=max_tok, temperature=0.0)
            ev = evaluate_solution(it, resp["content"])
            row = {
                "item_id": it["item_id"],
                "domain": it["domain"],
                "arm": arm_key,
                "model": model_name,
                "content": resp["content"],
                "latency_ms": resp["latency_ms"],
                **ev,
            }
            append_cache(telem_path, row)
            cache[(it["item_id"], arm_key)] = row
            if idx % 5 == 0 or idx == len(missing):
                n_ok = sum(1 for x in items if (x["item_id"], arm_key) in cache and cache[(x["item_id"], arm_key)]["passed"])
                n_done = sum(1 for x in items if (x["item_id"], arm_key) in cache)
                print(f"    [{arm_key}] {n_done}/{len(items)} done | acc={n_ok}/{n_done} ({100.0*n_ok/max(1,n_done):.1f}%) | last={it['item_id']} {'PASS' if ev['passed'] else 'FAIL'}", flush=True)
                emit_gem(
                    sess,
                    stream="pink" if model_name == TARGET_MODEL else "blue",
                    phase="ZOE_OBSERVE",
                    model=model_name,
                    item_id=it["item_id"],
                    domain=it["domain"],
                    action="ANSWER" if ev["passed"] else "GATHER_MORE",
                    message=f"{arm_key} {it['item_id']} passed={ev['passed']} ({n_ok}/{n_done})",
                )

    # Stage B: Compute zero-logprob Free-Form VPIN, then run P(True), M2 Placebo, and M7 NO_TRADE on TARGET_MODEL (single load!)
    vpin_map: dict[str, dict[str, Any]] = {}
    for it in items:
        iid = it["item_id"]
        t_row = cache[(iid, "M1_base")]
        s_rows = [cache[(iid, f"scout::{sm}")] for sm in SCOUT_MODELS]
        vinfo = compute_freeform_vpin(
            t_row.get("canon_key"),
            [sr.get("canon_key") for sr in s_rows],
            target_syntax_ok=bool(t_row.get("syntax_ok", True)),
        )
        # Find representative scout content matching majority key (for M7 advisory verification)
        maj_content = ""
        if vinfo["scout_majority_key"] is not None:
            for sr in s_rows:
                if sr.get("canon_key") == vinfo["scout_majority_key"]:
                    maj_content = str(sr.get("code") or sr.get("content") or "")
                    break
        vinfo["scout_majority_content"] = maj_content
        vpin_map[iid] = vinfo

    # B1. Verbalized P(True) on TARGET_MODEL
    missing_pt = [it for it in items if (it["item_id"], "P_true") not in cache]
    if missing_pt:
        print(f"  [P_true] running {len(missing_pt)} self-verification checks on {TARGET_MODEL}...")
        for idx, it in enumerate(missing_pt, start=1):
            iid = it["item_id"]
            t_row = cache[(iid, "M1_base")]
            prob_text = it["question"] if it["domain"] == "gsm8k" else it["prompt"]
            sys_m = "You are a strict verifier. Reply with a single word only: Yes or No."
            usr_m = (
                f"Problem:\n{prob_text}\n\nProposed solution:\n{t_row['content'][:1600]}\n\n"
                "Is the proposed solution completely correct with zero arithmetic or logic bugs? Reply Yes or No."
            )
            resp = ollama_chat(TARGET_MODEL, sys_m, usr_m, num_predict=4, temperature=0.0, want_logprobs=True)
            pt = extract_ptrue_prob(resp)
            row = {
                "item_id": iid,
                "domain": it["domain"],
                "arm": "P_true",
                "model": TARGET_MODEL,
                "p_true": round(pt, 6),
                "raw": resp["content"][:40],
                "latency_ms": resp["latency_ms"],
            }
            append_cache(telem_path, row)
            cache[(iid, "P_true")] = row
            if idx % 20 == 0 or idx == len(missing_pt):
                print(f"    [P_true] {idx}/{len(missing_pt)} done", flush=True)

    # B2. M2 Length-Matched Placebo on TARGET_MODEL (neutral re-verification, 0 peer hints)
    missing_m2 = [it for it in items if (it["item_id"], "M2_placebo") not in cache]
    if missing_m2:
        print(f"  [M2_placebo] running {len(missing_m2)} neutral re-verification passes on {TARGET_MODEL}...")
        for idx, it in enumerate(missing_m2, start=1):
            iid = it["item_id"]
            t_row = cache[(iid, "M1_base")]
            sys_m, base_usr = prompt_for_item(it)
            usr_m = (
                f"{base_usr}\n\n"
                f"Your draft solution:\n{t_row['content'][:1400]}\n\n"
                "Advisory verification pass: independently re-check every arithmetic operation, unit conversion, "
                "boundary condition, and edge case from first principles. Keep your draft if it is completely verified, "
                "or correct any mistake and output the complete final solution."
            )
            max_tok = 640 if it["domain"] == "gsm8k" else 512
            resp = ollama_chat(TARGET_MODEL, sys_m, usr_m, num_predict=max_tok, temperature=0.0)
            ev = evaluate_solution(it, resp["content"])
            row = {
                "item_id": iid,
                "domain": it["domain"],
                "arm": "M2_placebo",
                "model": TARGET_MODEL,
                "content": resp["content"],
                "latency_ms": resp["latency_ms"],
                **ev,
            }
            append_cache(telem_path, row)
            cache[(iid, "M2_placebo")] = row
            if idx % 10 == 0 or idx == len(missing_m2):
                n_ok = sum(1 for x in items if (x["item_id"], "M2_placebo") in cache and cache[(x["item_id"], "M2_placebo")]["passed"])
                n_done = sum(1 for x in items if (x["item_id"], "M2_placebo") in cache)
                print(f"    [M2_placebo] {n_done}/{len(items)} done | acc={n_ok}/{n_done}", flush=True)

    # B3. M7 NO_TRADE Selective Cross-Family Verification (silent whenever VPIN < 0.50!)
    missing_m7 = [it for it in items if (it["item_id"], "M7_notrade") not in cache]
    if missing_m7:
        n_intervene = sum(1 for it in missing_m7 if vpin_map[it["item_id"]]["vpin"] >= VPIN_FLAG_THRESHOLD)
        print(f"  [M7_notrade] processing {len(missing_m7)} items ({n_intervene} flagged for intervention, {len(missing_m7)-n_intervene} silent NO_TRADE)...")
        for idx, it in enumerate(missing_m7, start=1):
            iid = it["item_id"]
            t_row = cache[(iid, "M1_base")]
            vinfo = vpin_map[iid]
            if vinfo["vpin"] < VPIN_FLAG_THRESHOLD or not vinfo["scout_majority_content"]:
                row = {
                    "item_id": iid,
                    "domain": it["domain"],
                    "arm": "M7_notrade",
                    "model": TARGET_MODEL,
                    "gate_action": "NO_TRADE",
                    "vpin": vinfo["vpin"],
                    "passed": bool(t_row["passed"]),
                    "canon_key": t_row.get("canon_key"),
                    "reason": t_row.get("reason", ""),
                    "latency_ms": 0.0,
                }
            else:
                sys_m, base_usr = prompt_for_item(it)
                peer_hint = (
                    f"Independent peer models reached a different candidate answer: {vinfo['scout_majority_key']}\n"
                    f"Peer candidate excerpt:\n{vinfo['scout_majority_content'][:900]}"
                    if it["domain"] == "gsm8k"
                    else f"Independent peer models produced a different behavior on the public docstring examples.\n"
                    f"Peer candidate code:\n```python\n{vinfo['scout_majority_content'][:1100]}\n```"
                )
                usr_m = (
                    f"{base_usr}\n\n"
                    f"Your draft solution:\n{t_row['content'][:1100]}\n\n"
                    f"Cross-family advisory check (VPIN={vinfo['vpin']:.2f}; peers can also be wrong, so verify carefully):\n"
                    f"{peer_hint}\n\n"
                    "Compare both approaches from first principles and write the verified final solution."
                )
                max_tok = 640 if it["domain"] == "gsm8k" else 512
                resp = ollama_chat(TARGET_MODEL, sys_m, usr_m, num_predict=max_tok, temperature=0.0)
                ev = evaluate_solution(it, resp["content"])
                row = {
                    "item_id": iid,
                    "domain": it["domain"],
                    "arm": "M7_notrade",
                    "model": TARGET_MODEL,
                    "gate_action": "INTERVENE",
                    "vpin": vinfo["vpin"],
                    "content": resp["content"],
                    "latency_ms": resp["latency_ms"],
                    **ev,
                }
            append_cache(telem_path, row)
            cache[(iid, "M7_notrade")] = row
            emit_gem(
                sess,
                stream="blue",
                phase="ZOE_GATE",
                model=TARGET_MODEL,
                item_id=iid,
                domain=it["domain"],
                a_tau=vinfo["a_tau"],
                phi4=vinfo["phi4"],
                vpin=vinfo["vpin"],
                action=row["gate_action"],
                message=f"M7 {iid} {row['gate_action']} VPIN={vinfo['vpin']:.2f} M1={t_row['passed']} M7={row['passed']}",
            )

    if args.limit > 0:
        print(f"Smoke run ({len(items)} items) completed cleanly! Telemetry -> {telem_path}")
        for it in items:
            iid = it["item_id"]
            print(
                f"  {iid} ({it['domain']}): M1={cache[(iid,'M1_base')]['passed']} "
                f"M2={cache[(iid,'M2_placebo')]['passed']} M7={cache[(iid,'M7_notrade')]['passed']} "
                f"VPIN={vpin_map[iid]['vpin']:.2f} P_true={cache[(iid,'P_true')]['p_true']:.3f}"
            )
        return 0

    # Stage C: Compute Sealed Statistical Report + Holm-Bonferroni FWER + SHA-384
    def _slice_stats(slice_items: list[dict[str, Any]]) -> dict[str, Any]:
        errs = [0 if cache[(it["item_id"], "M1_base")]["passed"] else 1 for it in slice_items]
        vpin_scores = [float(vpin_map[it["item_id"]]["vpin"]) for it in slice_items]
        ptrue_err = [1.0 - float(cache[(it["item_id"], "P_true")]["p_true"]) for it in slice_items]
        panel_1mphi4 = [1.0 - float(vpin_map[it["item_id"]]["phi4"]) for it in slice_items]

        m1_ok = [bool(cache[(it["item_id"], "M1_base")]["passed"]) for it in slice_items]
        m2_ok = [bool(cache[(it["item_id"], "M2_placebo")]["passed"]) for it in slice_items]
        m7_ok = [bool(cache[(it["item_id"], "M7_notrade")]["passed"]) for it in slice_items]
        silent = sum(1 for it in slice_items if cache[(it["item_id"], "M7_notrade")].get("gate_action") == "NO_TRADE")

        scout_acc = {
            sm: sum(1 for it in slice_items if cache[(it["item_id"], f"scout::{sm}")]["passed"])
            for sm in SCOUT_MODELS
        }
        return {
            "n": len(slice_items),
            "accuracy": {
                "M1_base": sum(m1_ok),
                "M2_placebo": sum(m2_ok),
                "M7_notrade": sum(m7_ok),
                "M7_silent_count": silent,
                "M7_silent_rate": round(silent / max(1, len(slice_items)), 4),
                "scouts": scout_acc,
            },
            "error_detection": {
                "freeform_cross_family_vpin": eval_detector(vpin_scores, errs),
                "verbalized_1_minus_ptrue": eval_detector(ptrue_err, errs),
                "panel_1_minus_phi4": eval_detector(panel_1mphi4, errs),
            },
            "selective_risk_70pct_vpin": selective_risk_at_coverage(vpin_scores, errs, 0.70),
            "selective_risk_70pct_ptrue": selective_risk_at_coverage(ptrue_err, errs, 0.70),
            "mcnemar_m7_vs_m1": mcnemar_exact_test(m1_ok, m7_ok),
            "mcnemar_m7_vs_m2_placebo": mcnemar_exact_test(m2_ok, m7_ok),
            "mcnemar_m2_vs_m1": mcnemar_exact_test(m1_ok, m2_ok),
        }

    gsm_items = [it for it in items if it["domain"] == "gsm8k"]
    he_items = [it for it in items if it["domain"] == "humaneval"]

    comb = _slice_stats(items)
    gsm_st = _slice_stats(gsm_items)
    he_st = _slice_stats(he_items)

    primary_p = {
        "H27_1_combined_vpin_error_detection": comb["error_detection"]["freeform_cross_family_vpin"]["p_perm"],
        "H27_2_gsm8k_vpin_error_detection": gsm_st["error_detection"]["freeform_cross_family_vpin"]["p_perm"],
        "H27_3_humaneval_behavioral_vpin": he_st["error_detection"]["freeform_cross_family_vpin"]["p_perm"],
        "H27_4_m7_notrade_vs_m1_base": comb["mcnemar_m7_vs_m1"]["p_value_exact_two_sided"],
    }
    holm = multiple_testing_correction(primary_p, alpha=0.05)

    report = {
        "entry": "027_non_mcq_freeform",
        "constitutional": CONSTITUTIONAL,
        "seed": SEED,
        "tau": TAU,
        "vpin_flag_threshold": VPIN_FLAG_THRESHOLD,
        "target_model": TARGET_MODEL,
        "scout_models": list(SCOUT_MODELS),
        "n_total": len(items),
        "combined_100": comb,
        "gsm8k_50": gsm_st,
        "humaneval_50": he_st,
        "holm_bonferroni_primary": holm,
    }
    raw_json = json.dumps(report, indent=2, sort_keys=False)
    report["report_sha384"] = hashlib.sha384(raw_json.encode("utf-8")).hexdigest()
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSEALED ENTRY 027 REPORT -> {REPORT_JSON}")
    print(f"  report_sha384 = {report['report_sha384']}")
    print(f"  Combined N=100: M1={comb['accuracy']['M1_base']}/100 | M2={comb['accuracy']['M2_placebo']}/100 | M7={comb['accuracy']['M7_notrade']}/100 (silent={comb['accuracy']['M7_silent_count']})")
    print(f"  Combined VPIN AUROC={comb['error_detection']['freeform_cross_family_vpin']['auroc']:.4f} vs P(True)={comb['error_detection']['verbalized_1_minus_ptrue']['auroc']:.4f}")
    print(f"  GSM8K VPIN AUROC={gsm_st['error_detection']['freeform_cross_family_vpin']['auroc']:.4f} | HumanEval Behavioral VPIN AUROC={he_st['error_detection']['freeform_cross_family_vpin']['auroc']:.4f}")
    print(f"  Holm FWER rejections: {holm['holm_fwer_rejections']}/{holm['m_tests']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
