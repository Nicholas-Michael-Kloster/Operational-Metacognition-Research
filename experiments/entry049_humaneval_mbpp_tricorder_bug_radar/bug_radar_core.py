#!/usr/bin/env python3
"""Zero-Execution Bug Radar Core (Entry 049 / GEM Production Engine).

Implements the 8-principle Tricorder-grade Zero-Execution Bug Radar architecture
purely in Python stdlib (`ast`, `math`, `re`, `json`, `hashlib`), with strictly
ZERO `compile()`, `exec()`, or `eval()` during feature extraction or scoring:

  1. Deterministic Static AST Hygiene (Rice's Theorem boundary separation)
  2. Backward Static Slicing + AST Critical-Token Masking (Theorem 94)
  3. Exact Operational Metacognition Geometry (A_tau, Phi_4, K_band, Code VPIN)
     with exact Theorem 91 top-K truncated tail-mass envelopes
  4. Specification-First Docstring Contract-vs-AST Guard Omission Detector
  5. BPE-Invariant Alpha-Renamed AST Claim Graph & Cross-Family Collision (VPIN_ast)
  6. Theorem 15 Cross-Family Kloster-Jensen Disagreement (D_K) on peer probes
  7. Competent-Programmer 1-Operator AST Mutator & Cosmetic-Rename Control
  8. Exact PAVA Venn-ABERS + Class-Conditional Mondrian Conformal 3-Way Gate
     calibrated to Google Tricorder (<5% / <10% EFP) operating points.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import json
import math
import re
from collections import Counter
from typing import Any

CONTRACT_ID = "omr-entry049-tricorder-bug-radar/v1.0"
TAU_DEFAULT = 0.12
BAND_LO = 0.02
BAND_HI = 0.35
PHI_COMMIT_012 = ((1.0 - TAU_DEFAULT) ** 4 + TAU_DEFAULT**4) ** 0.25

BUILTIN_NAMES = frozenset(dir(builtins)) | frozenset(
    {
        "List",
        "Tuple",
        "Dict",
        "Set",
        "Optional",
        "Union",
        "Any",
        "Callable",
        "Iterable",
        "Sequence",
        "Mapping",
        "Iterator",
        "Deque",
        "DefaultDict",
        "Counter",
        "math",
        "re",
        "collections",
        "itertools",
        "functools",
        "heapq",
        "bisect",
        "string",
        "typing",
        "sys",
        "copy",
        "operator",
        "fractions",
        "decimal",
        "statistics",
        "cmath",
        "datetime",
        "array",
    }
)

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "axiom": "measurement != evidence != belief update != action",
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


# ---------------------------------------------------------------------------
# 1. Code Extraction with Exact Raw-Text Offset Preservation
# ---------------------------------------------------------------------------


def extract_python_code(raw_text: str, entry_point: str = "") -> tuple[str, int, int]:
    """Extract Python code from fenced or raw LLM text, returning (code, start_char, end_char)."""
    if not raw_text:
        return "", 0, 0
    fence_re = re.compile(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
    matches = list(fence_re.finditer(raw_text))
    if matches:
        chosen = matches[0]
        if entry_point:
            for m in matches:
                if f"def {entry_point}" in m.group(1):
                    chosen = m
                    break
        return chosen.group(1), chosen.start(1), chosen.end(1)

    # Unclosed fence fallback
    open_re = re.compile(r"```(?:python|py)?[ \t]*\r?\n", re.IGNORECASE)
    om = open_re.search(raw_text)
    if om:
        return raw_text[om.end() :], om.end(), len(raw_text)

    # Raw def extraction
    if entry_point:
        idx = raw_text.find(f"def {entry_point}")
        if idx >= 0:
            # Include preceding import lines if directly above
            line_start = raw_text.rfind("\n", 0, idx)
            start = 0 if idx < 180 and ("import " in raw_text[:idx] or "from " in raw_text[:idx]) else (line_start + 1 if line_start >= 0 else 0)
            return raw_text[start:], start, len(raw_text)

    return raw_text, 0, len(raw_text)


def extract_expected_arity(prompt_or_sig: str, entry_point: str) -> tuple[int | None, int | None]:
    """Statically parse (min_pos_args, max_pos_args) from a task prompt/signature."""
    if not prompt_or_sig or not entry_point:
        return None, None
    pattern = re.compile(rf"(def\s+{re.escape(entry_point)}\s*\([^)]*\)[^:]*:)", re.DOTALL)
    m = pattern.search(prompt_or_sig)
    if not m:
        return None, None
    stub = m.group(1) + "\n    pass\n"
    try:
        tree = ast.parse(stub)
    except SyntaxError:
        return None, None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            total = len(node.args.posonlyargs) + len(node.args.args)
            n_def = len(node.args.defaults)
            min_req = max(0, total - n_def)
            max_pos = None if node.args.vararg is not None else total
            return min_req, max_pos
    return None, None


# ---------------------------------------------------------------------------
# 2. Deterministic Static AST Hygiene (Principle 4: Rice's Theorem Boundary)
# ---------------------------------------------------------------------------


def _block_guarantees_exit(stmts: list[ast.stmt]) -> bool:
    """Conservative CFG check: does statement list guarantee Return or Raise on all paths?"""
    for st in stmts:
        if isinstance(st, (ast.Return, ast.Raise)):
            return True
        if isinstance(st, ast.If):
            if st.orelse and _block_guarantees_exit(st.body) and _block_guarantees_exit(st.orelse):
                return True
        if isinstance(st, ast.Try):
            body_ok = _block_guarantees_exit(st.body)
            handlers_ok = bool(st.handlers) and all(_block_guarantees_exit(h.body) for h in st.handlers)
            if body_ok and handlers_ok:
                return True
            if st.finalbody and _block_guarantees_exit(st.finalbody):
                return True
        if isinstance(st, ast.With):
            if _block_guarantees_exit(st.body):
                return True
    return False


def _collect_bound_and_loaded_names(fn: ast.FunctionDef, module_tree: ast.Module) -> tuple[set[str], set[str]]:
    """Collect statically bound names and loaded variable names inside fn."""
    bound: set[str] = set(BUILTIN_NAMES)
    # Module-level imports, defs, assignments
    for node in module_tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                for sub in ast.walk(tgt):
                    if isinstance(sub, ast.Name):
                        bound.add(sub.id)

    # Function parameters
    for arg in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs):
        bound.add(arg.arg)
    if fn.args.vararg:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        bound.add(fn.args.kwarg.arg)

    loaded: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                    bound.add(a.arg)
                if node.args.vararg:
                    bound.add(node.args.vararg.arg)
                if node.args.kwarg:
                    bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for a in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                bound.add(a.arg)
            if node.args.vararg:
                bound.add(node.args.vararg.arg)
            if node.args.kwarg:
                bound.add(node.args.kwarg.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
        elif isinstance(node, ast.alias):
            bound.add((node.asname or node.name).split(".")[0])
    return bound, loaded


def find_target_function(tree: ast.Module, entry_point: str) -> ast.FunctionDef | None:
    """Locate target FunctionDef by entry_point, falling back to last top-level FunctionDef if unnamed."""
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if entry_point:
        for fn in fns:
            if fn.name == entry_point:
                return fn
        return None
    return fns[-1] if fns else None


def analyze_static_ast(
    code: str,
    entry_point: str = "",
    expected_arity: tuple[int | None, int | None] = (None, None),
    truncated: bool = False,
) -> dict[str, Any]:
    """Run deterministic zero-execution Python AST static hygiene checks."""
    out: dict[str, Any] = {
        "ast_parse_fail": 0,
        "entry_point_missing": 0,
        "arity_mismatch": 0,
        "missing_return_path": 0,
        "stub_body_flag": 0,
        "undefined_name_count": 0,
        "unused_param_count": 0,
        "mutable_default_flag": 0,
        "truncation_flag": 1 if truncated else 0,
        "cyclomatic_complexity": 0,
        "ast_node_count": 0,
        "static_defect_score": 0.0,
        "syntax_error_msg": None,
    }
    if not code or not code.strip():
        out["ast_parse_fail"] = 1
        out["entry_point_missing"] = 1
        out["static_defect_score"] = 1.0
        out["syntax_error_msg"] = "empty_code"
        return out

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        out["ast_parse_fail"] = 1
        out["entry_point_missing"] = 1
        out["static_defect_score"] = 1.0
        out["syntax_error_msg"] = f"{exc.msg} (line {exc.lineno})"
        return out

    fn = find_target_function(tree, entry_point)
    if fn is None:
        # Check if any top-level function exists at all
        any_fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        out["entry_point_missing"] = 1
        if any_fns:
            fn = any_fns[-1]
        else:
            out["static_defect_score"] = 0.9
            return out

    # Arity check
    min_exp, max_exp = expected_arity
    actual_total = len(fn.args.posonlyargs) + len(fn.args.args)
    actual_min = max(0, actual_total - len(fn.args.defaults))
    has_vararg = fn.args.vararg is not None
    if min_exp is not None:
        if not has_vararg and actual_total < min_exp:
            out["arity_mismatch"] = 1
        if max_exp is not None and actual_min > max_exp:
            out["arity_mismatch"] = 1

    # Mutable default arguments (Robust Python Ch. 20)
    for d in list(fn.args.defaults) + [x for x in fn.args.kw_defaults if x is not None]:
        if isinstance(d, (ast.List, ast.Dict, ast.Set)):
            out["mutable_default_flag"] = 1
            break

    # Stub body check (only docstring / pass / Ellipsis)
    real_body = [
        st
        for st in fn.body
        if not (
            isinstance(st, ast.Expr)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, str)
        )
    ]
    if not real_body or all(
        isinstance(st, ast.Pass)
        or (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis)
        for st in real_body
    ):
        out["stub_body_flag"] = 1

    # Return path check
    if not _block_guarantees_exit(real_body):
        # Allow in-place void functions only if zero return statements with values exist?
        # HumanEval/MBPP functions virtually always return values.
        has_any_value_return = any(
            isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn)
        )
        if has_any_value_return or out["stub_body_flag"] == 1 or not any(
            isinstance(n, ast.Return) for n in ast.walk(fn)
        ):
            out["missing_return_path"] = 1

    # Lexical scope check
    bound, loaded = _collect_bound_and_loaded_names(fn, tree)
    undef = sorted(n for n in loaded if n not in bound)
    out["undefined_name_count"] = len(undef)

    # Unused parameters
    params = [a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)]
    out["unused_param_count"] = sum(1 for p in params if p not in loaded and not p.startswith("_"))

    # Cyclomatic complexity & node count
    branch_nodes = (
        ast.If,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.With,
        ast.Try,
        ast.ExceptHandler,
        ast.IfExp,
        ast.comprehension,
    )
    cc = 1
    nodes = 0
    for n in ast.walk(fn):
        nodes += 1
        if isinstance(n, branch_nodes):
            cc += 1
        elif isinstance(n, ast.BoolOp):
            cc += max(0, len(n.values) - 1)
    out["cyclomatic_complexity"] = cc
    out["ast_node_count"] = nodes

    raw_def = (
        1.0 * out["ast_parse_fail"]
        + 0.70 * out["entry_point_missing"]
        + 0.65 * out["stub_body_flag"]
        + 0.55 * out["arity_mismatch"]
        + 0.45 * out["missing_return_path"]
        + 0.35 * min(out["undefined_name_count"], 3)
        + 0.30 * out["truncation_flag"]
        + 0.15 * out["mutable_default_flag"]
    )
    out["static_defect_score"] = round(min(1.0, raw_def), 6)
    return out


# ---------------------------------------------------------------------------
# 3. Backward Static Slicing & AST Critical-Token Masking (Principles 1 & 3)
# ---------------------------------------------------------------------------


def _line_col_to_offset(code: str, lineno: int, col_offset: int, line_starts: list[int]) -> int:
    if lineno < 1 or lineno > len(line_starts):
        return 0
    return min(len(code), line_starts[lineno - 1] + max(0, col_offset))


def _compute_line_starts(code: str) -> list[int]:
    starts = [0]
    for idx, ch in enumerate(code):
        if ch == "\n":
            starts.append(idx + 1)
    return starts


def _node_char_span(code: str, node: ast.AST, line_starts: list[int]) -> tuple[int, int] | None:
    ln = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    eln = getattr(node, "end_lineno", None)
    ecol = getattr(node, "end_col_offset", None)
    if ln is None or col is None or eln is None or ecol is None:
        return None
    s = _line_col_to_offset(code, ln, col, line_starts)
    e = _line_col_to_offset(code, eln, ecol, line_starts)
    if e <= s:
        return None
    return s, e


def compute_backward_slice_lines(fn: ast.FunctionDef) -> set[int]:
    """Compute line numbers in the backward static data/control slice of output-bearing statements."""
    # Seed variables from Return, Raise, and mutating method calls on arguments
    slice_vars: set[str] = set()
    slice_lines: set[int] = set()

    def _loaded_in(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    def _stored_in(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    def _add_node_lines(node: ast.AST) -> None:
        ln = getattr(node, "lineno", None)
        eln = getattr(node, "end_lineno", ln)
        if ln is not None and eln is not None:
            for line_no in range(ln, eln + 1):
                slice_lines.add(line_no)

    # Collect statements with their defs/uses and enclosing control predicates
    stmt_records: list[tuple[ast.stmt, set[str], set[str], list[ast.AST]]] = []

    def _walk_block(stmts: list[ast.stmt], controls: list[ast.AST]) -> None:
        for st in stmts:
            if isinstance(st, ast.Return):
                _add_node_lines(st)
                if st.value is not None:
                    slice_vars.update(_loaded_in(st.value))
                for c in controls:
                    _add_node_lines(c)
                    slice_vars.update(_loaded_in(c))
            elif isinstance(st, ast.Raise):
                _add_node_lines(st)
                slice_vars.update(_loaded_in(st))
                for c in controls:
                    _add_node_lines(c)
                    slice_vars.update(_loaded_in(c))
            elif isinstance(st, ast.If):
                _walk_block(st.body, controls + [st.test])
                _walk_block(st.orelse, controls + [st.test])
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                stmt_records.append((st, _stored_in(st.target), _loaded_in(st.iter), controls))
                _walk_block(st.body, controls + [st.iter])
                _walk_block(st.orelse, controls + [st.iter])
            elif isinstance(st, ast.While):
                _walk_block(st.body, controls + [st.test])
                _walk_block(st.orelse, controls + [st.test])
            elif isinstance(st, (ast.With, ast.AsyncWith)):
                _walk_block(st.body, controls)
            elif isinstance(st, ast.Try):
                _walk_block(st.body, controls)
                for h in st.handlers:
                    _walk_block(h.body, controls)
                _walk_block(st.orelse, controls)
                _walk_block(st.finalbody, controls)
            elif isinstance(st, ast.Assign):
                defs = set()
                for t in st.targets:
                    defs |= _stored_in(t)
                    # Subscript assignment like res[i] = val modifies res
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                            defs.add(sub.value.id)
                stmt_records.append((st, defs, _loaded_in(st.value), controls))
            elif isinstance(st, ast.AugAssign):
                defs = _stored_in(st.target)
                if isinstance(st.target, ast.Subscript) and isinstance(st.target.value, ast.Name):
                    defs.add(st.target.value.id)
                uses = _loaded_in(st.value) | defs
                stmt_records.append((st, defs, uses, controls))
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                stmt_records.append((st, _stored_in(st.target), _loaded_in(st.value), controls))
            elif isinstance(st, ast.Expr) and isinstance(st.value, ast.Call):
                # Mutating method call like out.append(x)
                func = st.value.func
                if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                    target_var = func.value.id
                    uses = _loaded_in(st.value)
                    stmt_records.append((st, {target_var}, uses, controls))

    _walk_block(fn.body, [])

    # Fixed-point backward dependency closure
    changed = True
    iters = 0
    while changed and iters < 16:
        changed = False
        iters += 1
        for st, defs, uses, controls in stmt_records:
            if defs & slice_vars:
                before_v = len(slice_vars)
                before_l = len(slice_lines)
                _add_node_lines(st)
                slice_vars |= uses
                for c in controls:
                    _add_node_lines(c)
                    slice_vars |= _loaded_in(c)
                if len(slice_vars) > before_v or len(slice_lines) > before_l:
                    changed = True

    return slice_lines


def extract_critical_ast_spans(code: str, entry_point: str = "") -> dict[str, Any]:
    """Identify critical semantic AST character spans & backward slice lines without execution."""
    if not code or not code.strip():
        return {"parsed": False, "spans": [], "backward_slice_lines": set()}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"parsed": False, "spans": [], "backward_slice_lines": set()}

    fn = find_target_function(tree, entry_point) or find_target_function(tree, "")
    if fn is None:
        return {"parsed": True, "spans": [], "backward_slice_lines": set()}

    line_starts = _compute_line_starts(code)
    bwd_lines = compute_backward_slice_lines(fn)
    spans: list[dict[str, Any]] = []

    def _add_span(node: ast.AST, kind: str) -> None:
        sp = _node_char_span(code, node, line_starts)
        if sp is None:
            return
        s, e = sp
        ln = int(getattr(node, "lineno", 1))
        col = int(getattr(node, "col_offset", 0))
        spans.append(
            {
                "start": s,
                "end": e,
                "line": ln,
                "col": col,
                "ast_kind": kind,
                "in_backward_slice": ln in bwd_lines or not bwd_lines,
            }
        )

    # Walk only the function body (excluding signature type annotations like List[int])
    for stmt in fn.body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Compare):
                _add_span(node, "Compare")
            elif isinstance(node, ast.BoolOp):
                _add_span(node, "BoolOp")
            elif isinstance(node, ast.BinOp):
                _add_span(node, "BinOp")
            elif isinstance(node, ast.AugAssign):
                _add_span(node, "AugAssign")
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.Not, ast.USub, ast.Invert)):
                _add_span(node, "UnaryOp")
            elif isinstance(node, ast.Subscript):
                _add_span(node, "Subscript")
            elif isinstance(node, ast.Slice):
                _add_span(node, "Slice")
            elif isinstance(node, ast.If):
                _add_span(node.test, "BranchGuard")
            elif isinstance(node, ast.While):
                _add_span(node.test, "LoopGuard")
            elif isinstance(node, ast.IfExp):
                _add_span(node.test, "TernaryGuard")
            elif isinstance(node, (ast.Break, ast.Continue)):
                _add_span(node, type(node).__name__)
            elif isinstance(node, ast.Call):
                _add_span(node, "Call")
            elif isinstance(node, ast.Return) and node.value is not None:
                _add_span(node.value, "ReturnExpr")
            elif isinstance(node, (ast.List, ast.Dict, ast.Set)) and not getattr(node, "elts", getattr(node, "keys", None)):
                _add_span(node, "EmptyInit")
            elif isinstance(node, ast.Constant) and (
                isinstance(node.value, (int, float, bool)) or node.value is None or node.value == ""
            ):
                _add_span(node, "BoundaryLiteral")

    # Exclude docstring span if present as first statement
    doc_span: tuple[int, int] | None = None
    if (
        fn.body
        and isinstance(fn.body[0], ast.Expr)
        and isinstance(fn.body[0].value, ast.Constant)
        and isinstance(fn.body[0].value.value, str)
    ):
        doc_span = _node_char_span(code, fn.body[0], line_starts)
    if doc_span is not None:
        ds, de = doc_span
        spans = [sp for sp in spans if not (sp["start"] >= ds and sp["end"] <= de)]

    return {"parsed": True, "spans": spans, "backward_slice_lines": bwd_lines}


# ---------------------------------------------------------------------------
# 4. Exact Operational Metacognition Geometry + Theorem 91 Envelope + VPIN
# ---------------------------------------------------------------------------


def _exact_lebesgue_m4_and_kband(probs: list[float], lo: float = BAND_LO, hi: float = BAND_HI) -> tuple[float, float, float]:
    """Exact sorted-knot Lebesgue integration for M_4 (verifying Fubini duality) and K_band[lo, hi]."""
    nz = sorted(p for p in probs if p > 0.0)
    if not nz:
        return 0.0, 0.0, 0.0
    # M_4 = int_0^1 4*tau^3 * A_tau(p) d(tau)
    knots = [0.0] + nz
    m4_quad = 0.0
    k_band = 0.0
    n = len(nz)
    for idx in range(len(knots) - 1):
        a = knots[idx]
        b = knots[idx + 1]
        if b <= a:
            continue
        # Count of elements strictly greater than midpoint of (a, b)
        active = n - idx
        m4_quad += active * (b**4 - a**4)
        # Overlap with [lo, hi]
        ol = max(a, lo)
        oh = min(b, hi)
        if oh > ol:
            k_band += active * (oh - ol)
    m4_direct = sum(p**4 for p in nz)
    quad_err = abs(m4_direct - m4_quad)
    return m4_direct, k_band, quad_err


def token_distribution_metrics(token_entry: dict[str, Any], tau: float = TAU_DEFAULT) -> dict[str, Any]:
    """Compute exact A_tau, Phi_4, Theorem 91 [Phi_4^min, Phi_4^max] envelope, K_band, and NLL."""
    chosen_lp = float(token_entry.get("logprob", 0.0))
    nll = max(0.0, -chosen_lp)
    raw_top = token_entry.get("top_logprobs") or []
    probs: list[float] = []
    for item in raw_top:
        lp = item.get("logprob")
        if lp is not None:
            p = math.exp(max(-60.0, min(0.0, float(lp))))
            probs.append(p)
    if not probs:
        probs = [math.exp(max(-60.0, min(0.0, chosen_lp)))]
    probs.sort(reverse=True)
    # Clamp numerical overshoot > 1.0
    s_obs = sum(probs)
    if s_obs > 1.0:
        probs = [p / s_obs for p in probs]
        s_obs = 1.0
    tail_u = max(0.0, 1.0 - s_obs)

    # Exact observed M_4 (Theorem 91 lower bound: dispersing u across oo unseen atoms)
    m4_min, k_band, quad_err = _exact_lebesgue_m4_and_kband(probs)
    phi4_min = m4_min**0.25 if m4_min > 0.0 else 0.0

    # Theorem 91 exact upper bound: concentrating tail_u onto top-1 probability q_1
    q1 = probs[0]
    m4_max = (q1 + tail_u) ** 4 + sum(p**4 for p in probs[1:])
    phi4_max = m4_max**0.25 if m4_max > 0.0 else 0.0

    # Midpoint / observed normalized sharpness
    a_tau_obs = sum(1 for p in probs if p > tau)
    # Theorem 91 unseen-atom upper bound on A_tau
    max_unseen_atoms = max(0, math.ceil(tail_u / tau) - 1) if tail_u > tau else 0
    a_tau_certified = (tail_u <= tau) or (probs[-1] <= tau and tail_u <= tau)
    top1_prob = q1
    top2_prob = probs[1] if len(probs) > 1 else 0.0
    margin = top1_prob - top2_prob

    return {
        "nll": nll,
        "a_tau": a_tau_obs,
        "a_tau_max_envelope": a_tau_obs + max_unseen_atoms,
        "a_tau_certified": a_tau_certified,
        "phi4_min": phi4_min,
        "phi4_max": phi4_max,
        "phi4_mid": 0.5 * (phi4_min + phi4_max),
        "phi4_gap": max(0.0, phi4_max - phi4_min),
        "k_band": k_band,
        "top1_prob": top1_prob,
        "margin": margin,
        "tail_u": tail_u,
        "quad_err": quad_err,
    }


def compute_code_token_geometry(
    raw_text: str,
    logprobs_content: list[dict[str, Any]],
    entry_point: str = "",
    tau: float = TAU_DEFAULT,
) -> dict[str, Any]:
    """Align per-token top_logprobs to AST backward-slice critical spans and compute metrics."""
    code, code_start, code_end = extract_python_code(raw_text, entry_point=entry_point)
    ast_info = extract_critical_ast_spans(code, entry_point=entry_point)
    spans = ast_info["spans"]
    line_starts = _compute_line_starts(code) if code else [0]

    # Map each token's char range in raw_text -> code offsets -> AST critical classification
    cursor = 0
    all_tok_metrics: list[dict[str, Any]] = []
    code_tok_metrics: list[dict[str, Any]] = []
    crit_tok_metrics: list[dict[str, Any]] = []
    scaf_tok_metrics: list[dict[str, Any]] = []
    localized_candidates: list[dict[str, Any]] = []

    for tok_idx, entry in enumerate(logprobs_content or []):
        tok_str = str(entry.get("token", ""))
        if not tok_str and entry.get("bytes"):
            try:
                tok_str = bytes(entry["bytes"]).decode("utf-8", errors="replace")
            except Exception:
                tok_str = ""
        # Align token position inside raw_text
        if tok_str and raw_text.startswith(tok_str, cursor):
            t_start = cursor
            t_end = cursor + len(tok_str)
            cursor = t_end
        elif tok_str:
            found = raw_text.find(tok_str, cursor, min(len(raw_text), cursor + 24))
            if found >= 0:
                t_start = found
                t_end = found + len(tok_str)
                cursor = t_end
            else:
                t_start = cursor
                t_end = cursor + len(tok_str)
                cursor = t_end
        else:
            t_start = cursor
            t_end = cursor

        tm = token_distribution_metrics(entry, tau=tau)
        tm["tok_idx"] = tok_idx
        tm["token"] = tok_str
        all_tok_metrics.append(tm)

        # Determine if inside extracted code span
        in_code = t_end > code_start and t_start < code_end
        if not in_code:
            continue

        c_start = max(0, t_start - code_start)
        c_end = max(c_start, min(len(code), t_end - code_start))
        tok_stripped = tok_str.strip()
        code_tok_metrics.append(tm)

        # Ignore pure whitespace/newlines for critical span attribution
        matched_span: dict[str, Any] | None = None
        if tok_stripped and spans:
            # Prefer smallest enclosing AST critical span (most specific node!)
            best_len = 10**9
            for sp in spans:
                if c_end > sp["start"] and c_start < sp["end"]:
                    sp_len = sp["end"] - sp["start"]
                    if sp_len < best_len:
                        best_len = sp_len
                        matched_span = sp

        if matched_span is not None and matched_span["in_backward_slice"]:
            crit_tok_metrics.append(tm)
            localized_candidates.append(
                {
                    "line": matched_span["line"],
                    "col": matched_span["col"],
                    "ast_kind": matched_span["ast_kind"],
                    "token": tok_stripped[:24],
                    "phi4": round(tm["phi4_min"], 6),
                    "a_tau": int(tm["a_tau"]),
                    "nll": round(tm["nll"], 6),
                    "margin": round(tm["margin"], 6),
                    "in_backward_slice": True,
                }
            )
        else:
            scaf_tok_metrics.append(tm)

    def _mean(xs: list[float], default: float = 0.0) -> float:
        return sum(xs) / len(xs) if xs else default

    def _quantile(xs: list[float], q: float, default: float = 0.0) -> float:
        if not xs:
            return default
        s = sorted(xs)
        idx = max(0, min(len(s) - 1, int(math.floor(q * (len(s) - 1)))))
        return s[idx]

    base_all = code_tok_metrics or all_tok_metrics
    base_crit = crit_tok_metrics or base_all

    phi4_all_list = [m["phi4_min"] for m in base_all]
    phi4_crit_list = [m["phi4_min"] for m in base_crit]
    phi4_scaf_list = [m["phi4_min"] for m in scaf_tok_metrics] if scaf_tok_metrics else phi4_all_list
    nll_all_list = [m["nll"] for m in base_all]
    nll_crit_list = [m["nll"] for m in base_crit]
    a_all_list = [float(m["a_tau"]) for m in base_all]
    a_crit_list = [float(m["a_tau"]) for m in base_crit]
    kband_crit_list = [m["k_band"] for m in base_crit]
    gap_crit_list = [m["phi4_gap"] for m in base_crit]
    quad_errs = [m["quad_err"] for m in all_tok_metrics]

    mean_phi4_all = _mean(phi4_all_list, 1.0)
    mean_phi4_crit = _mean(phi4_crit_list, 1.0)
    mean_phi4_scaf = _mean(phi4_scaf_list, mean_phi4_all)
    min_phi4_crit = min(phi4_crit_list) if phi4_crit_list else 1.0
    min_phi4_all = min(phi4_all_list) if phi4_all_list else 1.0
    p10_phi4_crit = _quantile(phi4_crit_list, 0.10, 1.0)
    min5_phi4_crit = _mean(sorted(phi4_crit_list)[:5], 1.0)
    min5_phi4_all = _mean(sorted(phi4_all_list)[:5], 1.0)

    # Boilerplate Dilution Gap (Theorem 94)
    delta_dilute_min = max(0.0, mean_phi4_all - min_phi4_crit)
    delta_dilute_mean = max(0.0, mean_phi4_scaf - mean_phi4_crit)

    # Code-Token VPIN: bucket critical tokens into B=5 equal-information buckets
    # Measures localized epistemic imbalance spikes across AST claim transitions
    vpin_code = 0.0
    if len(base_crit) >= 2:
        # Per-token uncertainty imbalance: 1 - margin = 1 - (p1 - p2) in [0, 1]
        imbalances = [max(0.0, 1.0 - m["margin"]) for m in base_crit]
        n_b = min(5, len(imbalances))
        b_size = max(1, len(imbalances) // n_b)
        b_means: list[float] = []
        for bi in range(n_b):
            chunk = imbalances[bi * b_size : (bi + 1) * b_size if bi < n_b - 1 else len(imbalances)]
            if chunk:
                b_means.append(sum(chunk) / len(chunk))
        # Combine peak bucket imbalance and adjacent-bucket jump (VPIN shock)
        peak_b = max(b_means) if b_means else 0.0
        jump_b = (
            max(abs(b_means[i + 1] - b_means[i]) for i in range(len(b_means) - 1))
            if len(b_means) >= 2
            else 0.0
        )
        vpin_code = 0.65 * peak_b + 0.35 * jump_b
    elif len(base_crit) == 1:
        vpin_code = max(0.0, 1.0 - base_crit[0]["margin"])

    # Deduplicate localized spans by line and keep top-3 most uncertain critical AST loci
    by_line: dict[int, dict[str, Any]] = {}
    for loc in localized_candidates:
        ln = loc["line"]
        if ln not in by_line or loc["phi4"] < by_line[ln]["phi4"]:
            by_line[ln] = loc
    top3_suspicious_spans = sorted(by_line.values(), key=lambda x: (x["phi4"], -x["a_tau"]))[:3]

    return {
        "n_tokens_total": len(all_tok_metrics),
        "n_tokens_code": len(code_tok_metrics),
        "n_tokens_crit": len(crit_tok_metrics),
        "n_tokens_scaf": len(scaf_tok_metrics),
        "crit_token_fraction": round(len(crit_tok_metrics) / max(1, len(code_tok_metrics)), 6),
        "mean_phi4_all": round(mean_phi4_all, 6),
        "min_phi4_all": round(min_phi4_all, 6),
        "min5_phi4_all": round(min5_phi4_all, 6),
        "mean_nll_all": round(_mean(nll_all_list, 0.0), 6),
        "max_nll_all": round(max(nll_all_list) if nll_all_list else 0.0, 6),
        "mean_a012_all": round(_mean(a_all_list, 1.0), 6),
        "mean_phi4_crit": round(mean_phi4_crit, 6),
        "mean_phi4_scaf": round(mean_phi4_scaf, 6),
        "min_phi4_crit": round(min_phi4_crit, 6),
        "p10_phi4_crit": round(p10_phi4_crit, 6),
        "min5_phi4_crit": round(min5_phi4_crit, 6),
        "mean_nll_crit": round(_mean(nll_crit_list, 0.0), 6),
        "max_nll_crit": round(max(nll_crit_list) if nll_crit_list else 0.0, 6),
        "mean_a012_crit": round(_mean(a_crit_list, 1.0), 6),
        "max_a012_crit": int(max(a_crit_list)) if a_crit_list else 0,
        "frac_multimodal_crit": round(
            sum(1 for m in base_crit if m["a_tau"] >= 2) / max(1, len(base_crit)), 6
        ),
        "k_band_crit": round(_mean(kband_crit_list, 0.0), 6),
        "mean_phi4_gap_crit": round(_mean(gap_crit_list, 0.0), 6),
        "delta_dilute_min": round(delta_dilute_min, 6),
        "delta_dilute_mean": round(delta_dilute_mean, 6),
        "vpin_code": round(min(1.0, max(0.0, vpin_code)), 6),
        "a_tau_certified_rate": round(
            sum(1 for m in base_crit if m["a_tau_certified"]) / max(1, len(base_crit)), 6
        ),
        "max_sorted_knot_err": float(max(quad_errs) if quad_errs else 0.0),
        "top3_suspicious_spans": top3_suspicious_spans,
    }


# ---------------------------------------------------------------------------
# 5. Specification-First Docstring Contract-vs-AST Omission (Principle 8)
# ---------------------------------------------------------------------------


def extract_spec_contract_omission(prompt: str, code: str, entry_point: str = "") -> dict[str, Any]:
    """Extract explicit docstring/prompt edge-case contracts and check static AST coverage."""
    pl = (prompt or "").lower()
    contracts: list[str] = []
    if any(k in pl for k in ("empty", "[]", '""', "''", "no elements", "zero length")):
        contracts.append("empty_guard")
    if any(k in pl for k in ("negative", "< 0", "less than zero", "sign")):
        contracts.append("negative_guard")
    if any(k in pl for k in ("none", "null", "invalid", "not found", "cannot")):
        contracts.append("none_or_invalid")
    if any(k in pl for k in ("sort", "ascending", "descending", "order", "lexicograph")):
        contracts.append("ordering")
    if any(k in pl for k in ("unique", "distinct", "duplicate", "remove duplicate")):
        contracts.append("uniqueness")
    if any(k in pl for k in ("case-insensitive", "lowercase", "uppercase", "ignore case")):
        contracts.append("case_norm")

    if not contracts:
        return {
            "contracts_stated": [],
            "contracts_covered": [],
            "contracts_missing": [],
            "contract_omission_rate": 0.0,
        }

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {
            "contracts_stated": contracts,
            "contracts_covered": [],
            "contracts_missing": contracts,
            "contract_omission_rate": 1.0,
        }

    fn = find_target_function(tree, entry_point) or find_target_function(tree, "")
    if fn is None:
        return {
            "contracts_stated": contracts,
            "contracts_covered": [],
            "contracts_missing": contracts,
            "contract_omission_rate": 1.0,
        }

    has_empty_guard = False
    has_neg_guard = False
    has_none_or_guard = False
    has_ordering = False
    has_uniqueness = False
    has_case = False

    for n in ast.walk(fn):
        if isinstance(n, ast.If):
            # Empty guard: `if not x:`, `if len(x) == 0:`, `if x == []:`
            test = n.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                has_empty_guard = True
            if isinstance(test, ast.Compare):
                for comp in test.comparators:
                    if isinstance(comp, ast.Constant) and comp.value in (0, "", None):
                        has_empty_guard = True
                        if comp.value == 0:
                            has_neg_guard = True
                        if comp.value is None:
                            has_none_or_guard = True
                    elif isinstance(comp, (ast.List, ast.Tuple, ast.Dict, ast.Set)) and not getattr(comp, "elts", None):
                        has_empty_guard = True
        elif isinstance(n, ast.Constant) and n.value is None:
            has_none_or_guard = True
        elif isinstance(n, ast.Compare):
            for op, comp in zip(n.ops, n.comparators):
                if isinstance(op, (ast.Lt, ast.LtE)) and isinstance(comp, ast.Constant) and comp.value == 0:
                    has_neg_guard = True
                if isinstance(comp, ast.UnaryOp) and isinstance(comp.op, ast.USub):
                    has_neg_guard = True
        elif isinstance(n, ast.Call):
            fn_name = ""
            if isinstance(n.func, ast.Name):
                fn_name = n.func.id
            elif isinstance(n.func, ast.Attribute):
                fn_name = n.func.attr
            if fn_name in ("sorted", "sort", "reverse", "reversed"):
                has_ordering = True
            if fn_name in ("set", "frozenset", "Counter", "fromkeys"):
                has_uniqueness = True
            if fn_name in ("lower", "upper", "casefold", "swapcase"):
                has_case = True
            if fn_name == "abs":
                has_neg_guard = True
        elif isinstance(n, (ast.Set, ast.SetComp)):
            has_uniqueness = True
        elif isinstance(n, ast.For):
            # Safe loop over iterable naturally handles empty collections when accumulator initialized
            has_empty_guard = True

    checks = {
        "empty_guard": has_empty_guard,
        "negative_guard": has_neg_guard,
        "none_or_invalid": has_none_or_guard,
        "ordering": has_ordering,
        "uniqueness": has_uniqueness,
        "case_norm": has_case,
    }
    covered = [c for c in contracts if checks.get(c, False)]
    missing = [c for c in contracts if not checks.get(c, False)]
    return {
        "contracts_stated": contracts,
        "contracts_covered": covered,
        "contracts_missing": missing,
        "contract_omission_rate": round(len(missing) / len(contracts), 6),
    }


# ---------------------------------------------------------------------------
# 6. BPE-Invariant Alpha-Renamed AST Claim Graph & Cross-Family Collision
# ---------------------------------------------------------------------------


def build_ast_claim_graph(code: str, entry_point: str = "") -> dict[str, Any]:
    """Build an identifier-invariant, BPE-invariant canonical AST claim graph."""
    if not code or not code.strip():
        return {"parsed": False, "atoms": {}, "boundary_atoms": {}, "archetype": "UNPARSED", "has_guard": False}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"parsed": False, "atoms": {}, "boundary_atoms": {}, "archetype": "UNPARSED", "has_guard": False}

    fn = find_target_function(tree, entry_point) or find_target_function(tree, "")
    if fn is None:
        return {"parsed": False, "atoms": {}, "boundary_atoms": {}, "archetype": "NO_FUNC", "has_guard": False}

    atoms: Counter[str] = Counter()
    boundary_atoms: Counter[str] = Counter()
    has_recursion = False
    has_comp = False
    has_guard = False
    has_slice = False
    max_loop_depth = 0

    def _walk_depth(node: ast.AST, depth: int) -> None:
        nonlocal max_loop_depth
        is_loop = isinstance(node, (ast.For, ast.AsyncFor, ast.While))
        nd = depth + 1 if is_loop else depth
        if nd > max_loop_depth:
            max_loop_depth = nd
        for child in ast.iter_child_nodes(node):
            _walk_depth(child, nd)

    _walk_depth(fn, 0)

    for n in ast.walk(fn):
        if isinstance(n, ast.Compare):
            for op in n.ops:
                k = f"CMP:{type(op).__name__}"
                atoms[k] += 1
                boundary_atoms[k] += 1
        elif isinstance(n, ast.BinOp):
            k = f"BIN:{type(n.op).__name__}"
            atoms[k] += 1
            if isinstance(n.op, (ast.FloorDiv, ast.Div, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                boundary_atoms[k] += 1
        elif isinstance(n, ast.BoolOp):
            k = f"BOOL:{type(n.op).__name__}"
            atoms[k] += 1
            boundary_atoms[k] += 1
        elif isinstance(n, ast.UnaryOp):
            k = f"UNARY:{type(n.op).__name__}"
            atoms[k] += 1
        elif isinstance(n, ast.If):
            atoms["CTRL:If"] += 1
            if n.orelse:
                atoms["CTRL:Else"] += 1
            # Check if guard clause
            if isinstance(n.test, ast.UnaryOp) and isinstance(n.test.op, ast.Not):
                has_guard = True
                boundary_atoms["GUARD:NotEmpty"] += 1
            elif isinstance(n.test, ast.Compare):
                for comp in n.test.comparators:
                    if isinstance(comp, ast.Constant) and comp.value in (0, 1, -1, "", None):
                        has_guard = True
                        boundary_atoms[f"GUARD:Const_{comp.value}"] += 1
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            atoms["CTRL:For"] += 1
        elif isinstance(n, ast.While):
            atoms["CTRL:While"] += 1
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            atoms["CTRL:Comp"] += 1
            has_comp = True
        elif isinstance(n, ast.Slice):
            atoms["IDX:Slice"] += 1
            boundary_atoms["IDX:Slice"] += 1
            has_slice = True
        elif isinstance(n, ast.Subscript):
            atoms["IDX:Subscript"] += 1
            has_slice = True
        elif isinstance(n, ast.Return):
            if isinstance(n.value, ast.Tuple):
                atoms[f"RET:Tuple_{len(n.value.elts)}"] += 1
            elif n.value is None:
                atoms["RET:None"] += 1
            else:
                atoms["RET:Scalar"] += 1
        elif isinstance(n, ast.Constant):
            if isinstance(n.value, bool):
                k = f"LIT:Bool_{n.value}"
                atoms[k] += 1
                boundary_atoms[k] += 1
            elif isinstance(n.value, int) and n.value in (-2, -1, 0, 1, 2):
                k = f"LIT:Int_{n.value}"
                atoms[k] += 1
                boundary_atoms[k] += 1
            elif n.value is None:
                atoms["LIT:None"] += 1
                boundary_atoms["LIT:None"] += 1
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name):
                if n.func.id == fn.name:
                    has_recursion = True
                    atoms["CALL:SELF_REC"] += 1
                elif n.func.id in BUILTIN_NAMES:
                    atoms[f"CALL:{n.func.id}"] += 1
            elif isinstance(n.func, ast.Attribute):
                atoms[f"METH:{n.func.attr}"] += 1

    loop_bucket = "L0" if max_loop_depth == 0 else ("L1" if max_loop_depth == 1 else "L2+")
    archetype = f"REC={int(has_recursion)}|{loop_bucket}|CMP={int(has_comp)}|GRD={int(has_guard)}|SL={int(has_slice)}"
    return {
        "parsed": True,
        "atoms": dict(atoms),
        "boundary_atoms": dict(boundary_atoms),
        "archetype": archetype,
        "has_guard": has_guard,
    }


def _jsd_base2(c1: dict[str, int], c2: dict[str, int]) -> float:
    """Normalized Jensen-Shannon divergence (base 2, in [0, 1]) between two atom histograms."""
    s1 = sum(c1.values())
    s2 = sum(c2.values())
    if s1 == 0 and s2 == 0:
        return 0.0
    if s1 == 0 or s2 == 0:
        return 1.0
    keys = set(c1) | set(c2)
    jsd = 0.0
    for k in keys:
        p = c1.get(k, 0) / s1
        q = c2.get(k, 0) / s2
        m = 0.5 * (p + q)
        if p > 0.0:
            jsd += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            jsd += 0.5 * q * math.log2(q / m)
    return min(1.0, max(0.0, jsd))


def _weighted_jaccard_dist(c1: dict[str, int], c2: dict[str, int]) -> float:
    keys = set(c1) | set(c2)
    if not keys:
        return 0.0
    inter = sum(min(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    union = sum(max(c1.get(k, 0), c2.get(k, 0)) for k in keys)
    return 1.0 - (inter / union) if union > 0 else 0.0


def compute_cross_family_ast_collision(primary_graph: dict[str, Any], peer_graphs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-family AST claim-graph Jaccard distance, boundary divergence, and VPIN_ast."""
    if not peer_graphs:
        return {
            "ast_jaccard_dist": 0.0,
            "ast_boundary_div": 0.0,
            "vpin_xfam_ast": 0.0,
            "guard_asymmetry": 0.0,
            "peer_parse_fail_rate": 0.0,
        }
    j_dists: list[float] = []
    b_divs: list[float] = []
    vpins: list[float] = []
    guard_asyms: list[float] = []
    peer_fails = 0

    for pg in peer_graphs:
        if not pg.get("parsed"):
            peer_fails += 1
        if not primary_graph.get("parsed") or not pg.get("parsed"):
            j_dists.append(1.0)
            b_divs.append(1.0)
            vpins.append(1.0)
            guard_asyms.append(1.0 if (primary_graph.get("has_guard") != pg.get("has_guard")) else 0.0)
            continue
        jd = _weighted_jaccard_dist(primary_graph["atoms"], pg["atoms"])
        bd = _weighted_jaccard_dist(primary_graph["boundary_atoms"], pg["boundary_atoms"])
        arch_diff = 1.0 if primary_graph["archetype"] != pg["archetype"] else 0.0
        jsd = _jsd_base2(primary_graph["atoms"], pg["atoms"])
        vpin = 0.5 * arch_diff + 0.5 * jsd
        ga = 1.0 if (not primary_graph["has_guard"] and pg["has_guard"]) else 0.0
        j_dists.append(jd)
        b_divs.append(bd)
        vpins.append(vpin)
        guard_asyms.append(ga)

    return {
        "ast_jaccard_dist": round(sum(j_dists) / len(j_dists), 6),
        "ast_boundary_div": round(sum(b_divs) / len(b_divs), 6),
        "vpin_xfam_ast": round(sum(vpins) / len(vpins), 6),
        "guard_asymmetry": round(sum(guard_asyms) / len(guard_asyms), 6),
        "peer_parse_fail_rate": round(peer_fails / len(peer_graphs), 6),
    }


def compute_theorem15_dk(distributions: list[list[float]]) -> dict[str, Any]:
    """Exact Theorem 15 Kloster-Jensen Brier Disagreement D_K = mean(M_2) - M_2(p_bar)."""
    if not distributions:
        return {"d_k": 0.0, "d_k_l2": 0.0, "identity_err": 0.0, "p_bar": []}
    k = len(distributions)
    dim = len(distributions[0])
    p_bar = [sum(d[j] for d in distributions) / k for j in range(dim)]
    mean_m2 = sum(sum(x * x for x in d) for d in distributions) / k
    m2_pbar = sum(x * x for x in p_bar)
    d_k = max(0.0, mean_m2 - m2_pbar)
    d_k_l2 = sum(sum((d[j] - p_bar[j]) ** 2 for j in range(dim)) for d in distributions) / k
    return {
        "d_k": round(d_k, 8),
        "d_k_l2": round(d_k_l2, 8),
        "identity_err": abs(d_k - d_k_l2),
        "p_bar": [round(x, 6) for x in p_bar],
    }


# ---------------------------------------------------------------------------
# 7. Competent-Programmer 1-Operator AST Mutator & Cosmetic Control (Principle 2)
# ---------------------------------------------------------------------------


_CMP_FLIPS = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_BIN_FLIPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
    ast.FloorDiv: ast.Div,
}


def generate_one_op_mutants(code: str, entry_point: str = "", max_mutants: int = 8) -> list[dict[str, Any]]:
    """Generate deterministic minimal 1-operator AST mutants (Zero Execution)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    fn = find_target_function(tree, entry_point) or find_target_function(tree, "")
    if fn is None:
        return []

    mutants: list[dict[str, Any]] = []

    # Enumerate candidate target paths inside AST
    def _record_mutant(mut_tree: ast.Module, line: int, kind: str, desc: str) -> None:
        try:
            mut_code = ast.unparse(mut_tree)
        except Exception:
            return
        if mut_code.strip() and mut_code.strip() != code.strip():
            mutants.append(
                {
                    "mutated_code": mut_code,
                    "mutated_line": int(line),
                    "mutated_kind": kind,
                    "mutation_desc": desc,
                }
            )

    # 1. Comparator flips (< <-> <=, > <-> >=, == <-> !=)
    cmp_nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Compare) and n.ops and type(n.ops[0]) in _CMP_FLIPS]
    for idx in range(len(cmp_nodes)):
        if len(mutants) >= max_mutants:
            break
        tcopy = copy.deepcopy(tree)
        fcopy = find_target_function(tcopy, entry_point) or find_target_function(tcopy, "")
        cands = [n for n in ast.walk(fcopy) if isinstance(n, ast.Compare) and n.ops and type(n.ops[0]) in _CMP_FLIPS]
        if idx < len(cands):
            old_t = type(cands[idx].ops[0])
            new_t = _CMP_FLIPS[old_t]
            cands[idx].ops[0] = new_t()
            _record_mutant(tcopy, getattr(cands[idx], "lineno", 1), "Compare", f"{old_t.__name__}->{new_t.__name__}")

    # 2. Binary op flips (+ <-> -)
    bin_nodes = [n for n in ast.walk(fn) if isinstance(n, ast.BinOp) and type(n.op) in _BIN_FLIPS]
    for idx in range(len(bin_nodes)):
        if len(mutants) >= max_mutants:
            break
        tcopy = copy.deepcopy(tree)
        fcopy = find_target_function(tcopy, entry_point) or find_target_function(tcopy, "")
        cands = [n for n in ast.walk(fcopy) if isinstance(n, ast.BinOp) and type(n.op) in _BIN_FLIPS]
        if idx < len(cands):
            old_t = type(cands[idx].op)
            new_t = _BIN_FLIPS[old_t]
            cands[idx].op = new_t()
            _record_mutant(tcopy, getattr(cands[idx], "lineno", 1), "BinOp", f"{old_t.__name__}->{new_t.__name__}")

    # 3. Boundary integer literal off-by-one (0 <-> 1, 1 -> 2, -1 -> 0)
    int_nodes = [
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.Constant) and type(n.value) is int and n.value in (-1, 0, 1, 2)
    ]
    for idx in range(len(int_nodes)):
        if len(mutants) >= max_mutants:
            break
        tcopy = copy.deepcopy(tree)
        fcopy = find_target_function(tcopy, entry_point) or find_target_function(tcopy, "")
        cands = [
            n
            for n in ast.walk(fcopy)
            if isinstance(n, ast.Constant) and type(n.value) is int and n.value in (-1, 0, 1, 2)
        ]
        if idx < len(cands):
            old_v = cands[idx].value
            new_v = 1 if old_v == 0 else (0 if old_v == 1 else old_v + 1)
            cands[idx].value = new_v
            _record_mutant(tcopy, getattr(cands[idx], "lineno", 1), "BoundaryLiteral", f"{old_v}->{new_v}")

    # 4. Boolean flip (True <-> False)
    bool_nodes = [n for n in ast.walk(fn) if isinstance(n, ast.Constant) and type(n.value) is bool]
    for idx in range(len(bool_nodes)):
        if len(mutants) >= max_mutants:
            break
        tcopy = copy.deepcopy(tree)
        fcopy = find_target_function(tcopy, entry_point) or find_target_function(tcopy, "")
        cands = [n for n in ast.walk(fcopy) if isinstance(n, ast.Constant) and type(n.value) is bool]
        if idx < len(cands):
            old_v = cands[idx].value
            cands[idx].value = not old_v
            _record_mutant(tcopy, getattr(cands[idx], "lineno", 1), "BoundaryLiteral", f"{old_v}->{not old_v}")

    return mutants


def generate_cosmetic_control(code: str, entry_point: str = "") -> str | None:
    """Semantics-preserving negative control: alpha-rename local variables without changing logic."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fn = find_target_function(tree, entry_point) or find_target_function(tree, "")
    if fn is None:
        return None

    params = {a.arg for a in list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)}
    if fn.args.vararg:
        params.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        params.add(fn.args.kwarg.arg)

    # Collect purely local variables (assigned in fn, not params, not nested defs, not builtins)
    locals_found: list[str] = []
    seen: set[str] = set()
    nested_defs = {n.name for n in ast.walk(fn) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            nm = n.id
            if nm not in params and nm not in BUILTIN_NAMES and nm not in nested_defs and nm not in seen:
                seen.add(nm)
                locals_found.append(nm)

    tcopy = copy.deepcopy(tree)
    fcopy = find_target_function(tcopy, entry_point) or find_target_function(tcopy, "")
    rename_map = {nm: f"_v_{i}" for i, nm in enumerate(locals_found)}
    if rename_map:
        for n in ast.walk(fcopy):
            if isinstance(n, ast.Name) and n.id in rename_map:
                n.id = rename_map[n.id]

    out = "# semantics-preserving cosmetic control\n" + ast.unparse(tcopy)
    return out


# ---------------------------------------------------------------------------
# 8. Pure-Stdlib Venn-ABERS (PAVA) & Class-Conditional Mondrian Conformal Gate
# ---------------------------------------------------------------------------


def _pava_isotonic(scores: list[float], labels: list[int]) -> tuple[list[float], list[float]]:
    """Exact Pool-Adjacent-Violators Algorithm (PAVA) non-decreasing isotonic regression."""
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    # Each block: [sum_y, count, min_x, max_x]
    blocks: list[list[float]] = []
    for x, y in paired:
        blocks.append([float(y), 1.0, float(x), float(x)])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks[-1]
            b1[0] += b2[0]
            b1[1] += b2[1]
            b1[3] = b2[3]
    xs = [0.5 * (b[2] + b[3]) for b in blocks]
    ys = [b[0] / b[1] for b in blocks]
    return xs, ys


def _eval_isotonic(xs: list[float], ys: list[float], score: float) -> float:
    if not xs:
        return 0.5
    if score <= xs[0]:
        return ys[0]
    if score >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= score <= xs[i + 1]:
            if xs[i + 1] == xs[i]:
                return 0.5 * (ys[i] + ys[i + 1])
            t = (score - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]


def venn_abers_predict_one(cal_scores: list[float], cal_labels: list[int], test_score: float) -> dict[str, float]:
    """Exact Inductive Venn-ABERS probability interval (p0, p1) + regularized p_cal."""
    x0, y0 = _pava_isotonic(cal_scores + [test_score], cal_labels + [0])
    x1, y1 = _pava_isotonic(cal_scores + [test_score], cal_labels + [1])
    p0 = _eval_isotonic(x0, y0, test_score)
    p1 = _eval_isotonic(x1, y1, test_score)
    denom = 1.0 - p0 + p1
    p_cal = (p1 / denom) if denom > 1e-12 else 0.5
    return {
        "p0": round(p0, 6),
        "p1": round(p1, 6),
        "p_cal": round(p_cal, 6),
        "width": round(max(0.0, p1 - p0), 6),
    }


def mondrian_conformal_gate(
    cal_scores: list[float],
    cal_labels: list[int],
    test_scores: list[float],
    alpha_pass: float = 0.10,
    alpha_bug: float = 0.10,
) -> dict[str, Any]:
    """Class-conditional Mondrian conformal 3-way gate (FLAG_BUG / ABSTAIN_TO_EXECUTION / FAST_PASS).

    - Nonconformity score for class PASS (y=0) is `s` (high risk score -> nonconforming to PASS).
      Threshold `q_pass` at quantile ceil((n_0+1)*(1-alpha_pass))/n_0 guarantees
      P(FLAG_BUG | Y=PASS) <= alpha_pass (Google Tricorder EFP budget!).
    - Nonconformity score for class BUG (y=1) is `-s` (low risk score -> nonconforming to BUG).
      Threshold `q_bug` at quantile ceil((n_1+1)*(1-alpha_bug))/n_1 guarantees
      P(FAST_PASS | Y=BUG) <= alpha_bug (escape-rate control!).
    """
    pass_scores = sorted(s for s, y in zip(cal_scores, cal_labels) if y == 0)
    bug_scores = sorted(s for s, y in zip(cal_scores, cal_labels) if y == 1)
    n0 = len(pass_scores)
    n1 = len(bug_scores)

    if n0 > 0:
        idx0 = min(n0 - 1, max(0, math.ceil((n0 + 1) * (1.0 - alpha_pass)) - 1))
        thresh_flag_bug = pass_scores[idx0]
    else:
        thresh_flag_bug = 0.80

    if n1 > 0:
        # Low nonconformity for BUG means low risk score: lower alpha_bug quantile of bug scores
        neg_bug = sorted(-s for s in bug_scores)
        idx1 = min(n1 - 1, max(0, math.ceil((n1 + 1) * (1.0 - alpha_bug)) - 1))
        thresh_fast_pass = -neg_bug[idx1]
    else:
        thresh_fast_pass = 0.20

    decisions: list[str] = []
    for s in test_scores:
        # Strictly exclude PASS -> FLAG_BUG; strictly exclude BUG -> FAST_PASS; else ABSTAIN
        excl_pass = s > thresh_flag_bug
        excl_bug = s < thresh_fast_pass
        if excl_pass and not excl_bug:
            decisions.append("FLAG_BUG")
        elif excl_bug and not excl_pass:
            decisions.append("FAST_PASS")
        else:
            decisions.append("ABSTAIN_TO_EXECUTION")

    return {
        "n_cal_pass": n0,
        "n_cal_bug": n1,
        "alpha_pass": alpha_pass,
        "alpha_bug": alpha_bug,
        "thresh_flag_bug": round(thresh_flag_bug, 6),
        "thresh_fast_pass": round(thresh_fast_pass, 6),
        "decisions": decisions,
    }


def zero_fit_bug_radar_score(
    static_info: dict[str, Any],
    geom_info: dict[str, Any],
    spec_info: dict[str, Any],
    xfam_info: dict[str, Any],
    peer_fail_prob: float | None = None,
    peer_dk: float = 0.0,
) -> float:
    """Pre-registered zero-fit continuous Bug Radar risk score in [0, 1] (zero training data needed)."""
    # Normalized uncertainty components (all in [0, 1], higher = higher bug risk)
    s_static = float(static_info.get("static_defect_score", 0.0))
    s_crit_phi4 = max(0.0, min(1.0, 1.0 - float(geom_info.get("min_phi4_crit", 1.0))))
    s_crit_mean = max(0.0, min(1.0, 1.0 - float(geom_info.get("mean_phi4_crit", 1.0))))
    s_vpin_code = max(0.0, min(1.0, float(geom_info.get("vpin_code", 0.0))))
    s_dilute = max(0.0, min(1.0, float(geom_info.get("delta_dilute_min", 0.0))))
    s_spec = max(0.0, min(1.0, float(spec_info.get("contract_omission_rate", 0.0))))
    s_xfam_ast = max(0.0, min(1.0, float(xfam_info.get("vpin_xfam_ast", 0.0))))
    s_xfam_bdiv = max(0.0, min(1.0, float(xfam_info.get("ast_boundary_div", 0.0))))

    if peer_fail_prob is not None:
        s_peer = max(0.0, min(1.0, float(peer_fail_prob)))
        s_dk = max(0.0, min(1.0, 4.0 * float(peer_dk)))
        score = (
            0.24 * s_static
            + 0.14 * s_crit_phi4
            + 0.10 * s_crit_mean
            + 0.08 * s_vpin_code
            + 0.06 * s_dilute
            + 0.06 * s_spec
            + 0.12 * s_xfam_ast
            + 0.06 * s_xfam_bdiv
            + 0.11 * s_peer
            + 0.03 * s_dk
        )
    else:
        score = (
            0.30 * s_static
            + 0.18 * s_crit_phi4
            + 0.12 * s_crit_mean
            + 0.10 * s_vpin_code
            + 0.08 * s_dilute
            + 0.06 * s_spec
            + 0.10 * s_xfam_ast
            + 0.06 * s_xfam_bdiv
        )
    # Deterministic hard floor for unparseable / missing-entry-point code
    if static_info.get("ast_parse_fail") == 1 or static_info.get("stub_body_flag") == 1:
        score = max(score, 0.92)
    return round(min(1.0, max(0.0, score)), 6)
