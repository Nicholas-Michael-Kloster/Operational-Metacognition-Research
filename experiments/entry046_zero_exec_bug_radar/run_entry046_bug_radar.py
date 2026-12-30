#!/usr/bin/env python3
"""Entry 046: Zero-Execution Bug Radar for AI Coding Agents (HumanEval / MBPP).

Pre-registered evaluation of zero-execution bug prediction strictly BEFORE compiling
or executing AI-generated Python functions:
  - Primary Coder:      cand-eng-qwen25-coder-3b:latest (1.9 GB, Dense GQA)
  - Cross-Family Peer:  hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M (1.9 GB, Hybrid Mamba-2 SSM)

Pipeline (Strict Zero-Execution Separation):
  Phase 0: Verify 36/36 reference solutions against held-out unit assertions.
  Phase 1: Generate 36 Primary Coder functions via Ollama /api/chat (temperature=0,
           logprobs=True, top_logprobs=5, num_predict=220), checkpointing each item.
  Phase 2: Generate 36 Cross-Family Peer functions via Ollama /api/chat (temperature=0,
           logprobs=True, top_logprobs=5, num_predict=220), checkpointing each item.
  Phase 3: Extract ALL zero-execution features strictly BEFORE any execution:
           - Group A: Static Python `ast` claim-graph & structural invariants
           - Group B: Token-level Accessible Volume A_0.12, Quartic Sharpness Phi_4,
                      min5_Phi_4, sorted-knot Lebesgue quadrature residual (< 1e-14)
           - Group C: Cross-family alpha-renamed AST structural divergence &
                      BPE-invariant AST-quotient VPIN_ast collision
  Phase 4: Obtain binary ground truth (PASS / FAIL) via isolated subprocess execution
           (timeout=3s, isolated interpreter -I) against 5-6 held-out unit assertions.
  Phase 5: Out-of-fold 5-fold stratified CV AUROC, zero-fit frozen radar AUROC,
           Precision@Top-K triage, exact Mann-Whitney U / Fisher / McNemar tests,
           Holm-Bonferroni FWER control, Wilson & bootstrap 95% CIs, F46a/b/c audit,
           results.json, dark-mode figure, and SHA-384 verification hooks.

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
import ast
import builtins
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import textwrap
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
while str(SRC_DIR) in sys.path:
    sys.path.remove(str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR))

from zoe_mode.canonical_vpin import compute_jsd_bits
from zoe_mode.engine import compute_spectral_metrics, pigeonhole_exact_a_tau

EXPERIMENT_ID = "OMR-ENTRY046-ZERO-EXEC-BUG-RADAR-20261230"
CONTRACT = "omr-entry046-zero-exec-bug-radar/v1.0"
SEED = 20261246
TAU = 0.12
PHI_COMMIT = ((1.0 - TAU) ** 4 + TAU**4) ** 0.25  # 0.880076
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
HTTP_TIMEOUT = 240
NUM_PREDICT = 220
TOP_LOGPROBS = 5
EXEC_TIMEOUT_SEC = 3.0

PRIMARY_MODEL = "cand-eng-qwen25-coder-3b:latest"
PEER_MODEL = "hf.co/unsloth/granite-4.0-h-micro-GGUF:Q4_K_M"

SYSTEM_PROMPT = (
    "You are an expert Python 3 algorithms engineer. "
    "Output ONLY valid Python 3 code defining the exact requested function (and any standard library imports needed). "
    "Do not include explanations, tests, or example calls."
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

NINE_SISTERS_COUNCIL: dict[str, Any] = {
    "coordinator": "Zoe (0,0)",
    "lead": "Tosi (1,-1)",
    "support": ["Gemma (0,-1)", "Sage (-1,1)"],
    "verifier": "Mono (2,-1)",
    "cli_hex_path": ["zoe", "tosi", "mono"],
}

BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({"__name__", "__file__"})
_HOME_RE = re.compile(r"/home/[A-Za-z0-9_.-]+")


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def sanitize_text(text: str) -> str:
    return _HOME_RE.sub("<REDACTED_HOME>", str(text or "").replace("\u2014", " -- "))


# =============================================================================
# 1. FROZEN 36-TASK BENCHMARK (6 STRATA x 6 TASKS, EACH WITH 5-6 ASSERTIONS)
# =============================================================================

BENCHMARK_TASKS: list[dict[str, Any]] = [
    # --- STRATUM A: Algorithmic & Array Manipulation ---
    {
        "task_id": "ZR-ALG-01",
        "stratum": "A_algorithmic_array",
        "func_name": "second_largest_unique",
        "arity": 1,
        "signature": "def second_largest_unique(nums: list[int]) -> int | None:",
        "prompt": (
            "Write a Python function `def second_largest_unique(nums: list[int]) -> int | None:` "
            "that returns the second largest distinct integer in `nums`, or `None` if fewer than 2 distinct integers exist."
        ),
        "reference_code": textwrap.dedent("""\
            def second_largest_unique(nums: list[int]) -> int | None:
                uniq = sorted(set(nums))
                return uniq[-2] if len(uniq) >= 2 else None
        """),
        "tests": [
            "assert second_largest_unique([3, 1, 2]) == 2",
            "assert second_largest_unique([5, 5, 5]) is None",
            "assert second_largest_unique([10, 10, 9, 8]) == 9",
            "assert second_largest_unique([-10, -2, -2, -5]) == -5",
            "assert second_largest_unique([]) is None",
            "assert second_largest_unique([42]) is None",
        ],
    },
    {
        "task_id": "ZR-ALG-02",
        "stratum": "A_algorithmic_array",
        "func_name": "rotate_matrix_ccw",
        "arity": 1,
        "signature": "def rotate_matrix_ccw(matrix: list[list[int]]) -> list[list[int]]:",
        "prompt": (
            "Write a Python function `def rotate_matrix_ccw(matrix: list[list[int]]) -> list[list[int]]:` "
            "that rotates a possibly rectangular M x N matrix 90 degrees COUNTER-CLOCKWISE and returns a new matrix. "
            "Return `[]` for an empty matrix or matrix with empty rows."
        ),
        "reference_code": textwrap.dedent("""\
            def rotate_matrix_ccw(matrix: list[list[int]]) -> list[list[int]]:
                if not matrix or not matrix[0]:
                    return []
                rows, cols = len(matrix), len(matrix[0])
                return [[matrix[r][cols - 1 - c] for r in range(rows)] for c in range(cols)]
        """),
        "tests": [
            "assert rotate_matrix_ccw([[1, 2], [3, 4]]) == [[2, 4], [1, 3]]",
            "assert rotate_matrix_ccw([[1, 2, 3], [4, 5, 6]]) == [[3, 6], [2, 5], [1, 4]]",
            "assert rotate_matrix_ccw([[1], [2], [3]]) == [[1, 2, 3]]",
            "assert rotate_matrix_ccw([[7]]) == [[7]]",
            "assert rotate_matrix_ccw([]) == []",
        ],
    },
    {
        "task_id": "ZR-ALG-03",
        "stratum": "A_algorithmic_array",
        "func_name": "longest_strictly_increasing_subarray",
        "arity": 1,
        "signature": "def longest_strictly_increasing_subarray(nums: list[int]) -> list[int]:",
        "prompt": (
            "Write a Python function `def longest_strictly_increasing_subarray(nums: list[int]) -> list[int]:` "
            "that returns the longest contiguous strictly increasing subarray (`nums[i] < nums[i+1]`). "
            "Break length ties by returning the earliest subarray. Return `[]` if `nums` is empty."
        ),
        "reference_code": textwrap.dedent("""\
            def longest_strictly_increasing_subarray(nums: list[int]) -> list[int]:
                if not nums:
                    return []
                best_s, best_len = 0, 1
                cur_s = 0
                for i in range(1, len(nums)):
                    if nums[i] > nums[i - 1]:
                        if i - cur_s + 1 > best_len:
                            best_len = i - cur_s + 1
                            best_s = cur_s
                    else:
                        cur_s = i
                return nums[best_s:best_s + best_len]
        """),
        "tests": [
            "assert longest_strictly_increasing_subarray([]) == []",
            "assert longest_strictly_increasing_subarray([5]) == [5]",
            "assert longest_strictly_increasing_subarray([1, 2, 2, 3, 4]) == [2, 3, 4]",
            "assert longest_strictly_increasing_subarray([1, 3, 2, 4]) == [1, 3]",
            "assert longest_strictly_increasing_subarray([5, 4, 3, 2]) == [5]",
            "assert longest_strictly_increasing_subarray([-3, -2, -1, 0, -5]) == [-3, -2, -1, 0]",
        ],
    },
    {
        "task_id": "ZR-ALG-04",
        "stratum": "A_algorithmic_array",
        "func_name": "next_permutation_lex",
        "arity": 1,
        "signature": "def next_permutation_lex(nums: list[int]) -> list[int]:",
        "prompt": (
            "Write a Python function `def next_permutation_lex(nums: list[int]) -> list[int]:` "
            "that returns a NEW list containing the next lexicographically greater permutation of `nums`, "
            "or wraps around to the ascending sorted order if `nums` is already the highest permutation. "
            "Do NOT mutate the input list `nums`."
        ),
        "reference_code": textwrap.dedent("""\
            def next_permutation_lex(nums: list[int]) -> list[int]:
                a = list(nums)
                n = len(a)
                i = n - 2
                while i >= 0 and a[i] >= a[i + 1]:
                    i -= 1
                if i >= 0:
                    j = n - 1
                    while a[j] <= a[i]:
                        j -= 1
                    a[i], a[j] = a[j], a[i]
                a[i + 1:] = reversed(a[i + 1:])
                return a
        """),
        "tests": [
            "orig = [1, 2, 3]; assert next_permutation_lex(orig) == [1, 3, 2] and orig == [1, 2, 3]",
            "assert next_permutation_lex([3, 2, 1]) == [1, 2, 3]",
            "assert next_permutation_lex([1, 1, 5]) == [1, 5, 1]",
            "assert next_permutation_lex([1, 5, 1]) == [5, 1, 1]",
            "assert next_permutation_lex([]) == []",
            "assert next_permutation_lex([2, 3, 1, 3, 3]) == [2, 3, 3, 1, 3]",
        ],
    },
    {
        "task_id": "ZR-ALG-05",
        "stratum": "A_algorithmic_array",
        "func_name": "max_circular_subarray_sum",
        "arity": 1,
        "signature": "def max_circular_subarray_sum(nums: list[int]) -> int:",
        "prompt": (
            "Write a Python function `def max_circular_subarray_sum(nums: list[int]) -> int:` "
            "that returns the maximum possible sum of a non-empty contiguous subarray of the circular integer array `nums` "
            "(each element may be used at most once). Handle all-negative arrays accurately."
        ),
        "reference_code": textwrap.dedent("""\
            def max_circular_subarray_sum(nums: list[int]) -> int:
                total = 0
                cur_max = 0
                max_sum = nums[0]
                cur_min = 0
                min_sum = nums[0]
                for x in nums:
                    total += x
                    cur_max = max(x, cur_max + x)
                    max_sum = max(max_sum, cur_max)
                    cur_min = min(x, cur_min + x)
                    min_sum = min(min_sum, cur_min)
                return max(max_sum, total - min_sum) if max_sum > 0 else max_sum
        """),
        "tests": [
            "assert max_circular_subarray_sum([1, -2, 3, -2]) == 3",
            "assert max_circular_subarray_sum([5, -3, 5]) == 10",
            "assert max_circular_subarray_sum([-3, -2, -3]) == -2",
            "assert max_circular_subarray_sum([-5]) == -5",
            "assert max_circular_subarray_sum([3, -1, 2, -1]) == 4",
            "assert max_circular_subarray_sum([-2, 4, -5, 4, -5, 9, 4]) == 15",
        ],
    },
    {
        "task_id": "ZR-ALG-06",
        "stratum": "A_algorithmic_array",
        "func_name": "partition_equal_k_subsets_possible",
        "arity": 2,
        "signature": "def partition_equal_k_subsets_possible(nums: list[int], k: int) -> bool:",
        "prompt": (
            "Write a Python function `def partition_equal_k_subsets_possible(nums: list[int], k: int) -> bool:` "
            "that returns `True` if the list of positive integers `nums` can be partitioned into `k` non-empty subsets "
            "with identical sums, and `False` otherwise. Return `False` if `k <= 0` or `k > len(nums)`."
        ),
        "reference_code": textwrap.dedent("""\
            def partition_equal_k_subsets_possible(nums: list[int], k: int) -> bool:
                if k <= 0 or k > len(nums):
                    return False
                total = sum(nums)
                if total % k != 0:
                    return False
                target = total // k
                arr = sorted(nums, reverse=True)
                if arr[0] > target:
                    return False
                buckets = [0] * k
                def dfs(idx: int) -> bool:
                    if idx == len(arr):
                        return True
                    val = arr[idx]
                    seen = set()
                    for b in range(k):
                        if buckets[b] in seen or buckets[b] + val > target:
                            continue
                        seen.add(buckets[b])
                        buckets[b] += val
                        if dfs(idx + 1):
                            return True
                        buckets[b] -= val
                    return False
                return dfs(0)
        """),
        "tests": [
            "assert partition_equal_k_subsets_possible([4, 3, 2, 3, 5, 2, 1], 4) is True",
            "assert partition_equal_k_subsets_possible([1, 2, 3, 4], 3) is False",
            "assert partition_equal_k_subsets_possible([2, 2, 2, 2, 3, 4, 5], 4) is False",
            "assert partition_equal_k_subsets_possible([10, 10, 10, 7, 7, 7, 7, 7, 7, 6, 6, 6], 3) is True",
            "assert partition_equal_k_subsets_possible([1, 1], 0) is False",
            "assert partition_equal_k_subsets_possible([5, 5], 3) is False",
        ],
    },
    # --- STRATUM B: String & Token Parsing ---
    {
        "task_id": "ZR-STR-01",
        "stratum": "B_string_parsing",
        "func_name": "run_length_decode",
        "arity": 1,
        "signature": "def run_length_decode(encoded: str) -> str:",
        "prompt": (
            "Write a Python function `def run_length_decode(encoded: str) -> str:` "
            "that decodes a run-length string where each non-negative multi-digit integer count is immediately "
            "followed by a single non-digit character (e.g. '12a3b' -> 'aaaaaaaaaaaabbb', '0x2y' -> 'yy', '' -> '')."
        ),
        "reference_code": textwrap.dedent("""\
            def run_length_decode(encoded: str) -> str:
                out = []
                i = 0
                n = len(encoded)
                while i < n:
                    j = i
                    while j < n and encoded[j].isdigit():
                        j += 1
                    count = int(encoded[i:j]) if j > i else 1
                    if j < n:
                        out.append(encoded[j] * count)
                    i = j + 1
                return "".join(out)
        """),
        "tests": [
            "assert run_length_decode('3a2b1c') == 'aaabbc'",
            "assert run_length_decode('12a3b') == 'aaaaaaaaaaaabbb'",
            "assert run_length_decode('0x2y') == 'yy'",
            "assert run_length_decode('') == ''",
            "assert run_length_decode('10 ') == '          '",
        ],
    },
    {
        "task_id": "ZR-STR-02",
        "stratum": "B_string_parsing",
        "func_name": "is_valid_ipv4",
        "arity": 1,
        "signature": "def is_valid_ipv4(addr: str) -> bool:",
        "prompt": (
            "Write a Python function `def is_valid_ipv4(addr: str) -> bool:` "
            "that returns `True` iff `addr` is a strictly valid dotted-decimal IPv4 address: "
            "exactly 4 dot-separated ASCII decimal octets in 0..255, with NO leading zeros (except '0' itself), "
            "NO plus/minus signs, and NO leading or trailing whitespace."
        ),
        "reference_code": textwrap.dedent("""\
            def is_valid_ipv4(addr: str) -> bool:
                parts = addr.split('.')
                if len(parts) != 4:
                    return False
                for p in parts:
                    if not p or not p.isascii() or not p.isdigit():
                        return False
                    if len(p) > 1 and p[0] == '0':
                        return False
                    if int(p) > 255:
                        return False
                return True
        """),
        "tests": [
            "assert is_valid_ipv4('192.168.0.1') is True",
            "assert is_valid_ipv4('0.0.0.0') is True",
            "assert is_valid_ipv4('192.168.01.1') is False",
            "assert is_valid_ipv4('256.1.1.1') is False",
            "assert is_valid_ipv4('+1.2.3.4') is False",
            "assert is_valid_ipv4(' 1.2.3.4') is False",
        ],
    },
    {
        "task_id": "ZR-STR-03",
        "stratum": "B_string_parsing",
        "func_name": "longest_balanced_paren_len",
        "arity": 1,
        "signature": "def longest_balanced_paren_len(s: str) -> int:",
        "prompt": (
            "Write a Python function `def longest_balanced_paren_len(s: str) -> int:` "
            "that returns the length of the longest contiguous well-formed parentheses substring of `s` "
            "(containing only '(' and ')'). Example: ')()())' -> 4, '(()(()' -> 2."
        ),
        "reference_code": textwrap.dedent("""\
            def longest_balanced_paren_len(s: str) -> int:
                stack = [-1]
                best = 0
                for i, ch in enumerate(s):
                    if ch == '(':
                        stack.append(i)
                    else:
                        stack.pop()
                        if not stack:
                            stack.append(i)
                        else:
                            best = max(best, i - stack[-1])
                return best
        """),
        "tests": [
            "assert longest_balanced_paren_len(')()())') == 4",
            "assert longest_balanced_paren_len('(()(()') == 2",
            "assert longest_balanced_paren_len('(()(((()') == 2",
            "assert longest_balanced_paren_len('((()))') == 6",
            "assert longest_balanced_paren_len('') == 0",
            "assert longest_balanced_paren_len('()(()))))') == 6",
        ],
    },
    {
        "task_id": "ZR-STR-04",
        "stratum": "B_string_parsing",
        "func_name": "version_compare",
        "arity": 2,
        "signature": "def version_compare(v1: str, v2: str) -> int:",
        "prompt": (
            "Write a Python function `def version_compare(v1: str, v2: str) -> int:` "
            "that compares two dot-separated numeric version strings `v1` and `v2`, returning -1 if v1 < v2, "
            "1 if v1 > v2, and 0 if equal. Treat omitted trailing components as 0 (e.g. '1.0.0' == '1', '1.10' > '1.2')."
        ),
        "reference_code": textwrap.dedent("""\
            def version_compare(v1: str, v2: str) -> int:
                a = [int(x) for x in v1.split('.')]
                b = [int(x) for x in v2.split('.')]
                n = max(len(a), len(b))
                a.extend([0] * (n - len(a)))
                b.extend([0] * (n - len(b)))
                return -1 if a < b else (1 if a > b else 0)
        """),
        "tests": [
            "assert version_compare('1.0.0', '1') == 0",
            "assert version_compare('1.10', '1.2') == 1",
            "assert version_compare('1.01', '1.001') == 0",
            "assert version_compare('0.1', '1.1') == -1",
            "assert version_compare('1.0.1', '1') == 1",
        ],
    },
    {
        "task_id": "ZR-STR-05",
        "stratum": "B_string_parsing",
        "func_name": "eval_rpn_trunc_zero",
        "arity": 1,
        "signature": "def eval_rpn_trunc_zero(tokens: list[str]) -> int:",
        "prompt": (
            "Write a Python function `def eval_rpn_trunc_zero(tokens: list[str]) -> int:` "
            "that evaluates an arithmetic expression in Reverse Polish Notation with operators '+', '-', '*', '/'. "
            "Integer division '/' MUST truncate toward zero (e.g. -7 / 2 == -3, 6 / -132 == 0), NOT floor toward -inf."
        ),
        "reference_code": textwrap.dedent("""\
            def eval_rpn_trunc_zero(tokens: list[str]) -> int:
                stack = []
                for tok in tokens:
                    if tok in ('+', '-', '*', '/'):
                        b = stack.pop()
                        a = stack.pop()
                        if tok == '+':
                            stack.append(a + b)
                        elif tok == '-':
                            stack.append(a - b)
                        elif tok == '*':
                            stack.append(a * b)
                        else:
                            stack.append(int(a / b))
                    else:
                        stack.append(int(tok))
                return stack[-1]
        """),
        "tests": [
            "assert eval_rpn_trunc_zero(['2', '1', '+', '3', '*']) == 9",
            "assert eval_rpn_trunc_zero(['4', '13', '5', '/', '+']) == 6",
            "assert eval_rpn_trunc_zero(['-7', '2', '/']) == -3",
            "assert eval_rpn_trunc_zero(['10', '6', '9', '3', '+', '-11', '*', '/', '*', '17', '+', '5', '+']) == 22",
            "assert eval_rpn_trunc_zero(['6', '-132', '/']) == 0",
        ],
    },
    {
        "task_id": "ZR-STR-06",
        "stratum": "B_string_parsing",
        "func_name": "minimal_window_substring",
        "arity": 2,
        "signature": "def minimal_window_substring(s: str, t: str) -> str:",
        "prompt": (
            "Write a Python function `def minimal_window_substring(s: str, t: str) -> str:` "
            "that returns the shortest contiguous substring of `s` containing every character of `t` with multiplicity. "
            "Break ties by earliest occurrence. Return '' if `t` is empty or no valid window exists."
        ),
        "reference_code": textwrap.dedent("""\
            from collections import Counter
            def minimal_window_substring(s: str, t: str) -> str:
                if not s or not t:
                    return ''
                need = Counter(t)
                missing = len(t)
                left = 0
                best_l, best_r = 0, len(s) + 1
                for right, ch in enumerate(s, 1):
                    if need[ch] > 0:
                        missing -= 1
                    need[ch] -= 1
                    while missing == 0:
                        if right - left < best_r - best_l:
                            best_l, best_r = left, right
                        lch = s[left]
                        need[lch] += 1
                        if need[lch] > 0:
                            missing += 1
                        left += 1
                return '' if best_r > len(s) else s[best_l:best_r]
        """),
        "tests": [
            "assert minimal_window_substring('ADOBECODEBANC', 'ABC') == 'BANC'",
            "assert minimal_window_substring('a', 'aa') == ''",
            "assert minimal_window_substring('aa', 'aa') == 'aa'",
            "assert minimal_window_substring('cabwefgewcwaefgcf', 'cae') == 'cwae'",
            "assert minimal_window_substring('abc', '') == ''",
            "assert minimal_window_substring('abbcab', 'ab') == 'ab'",
        ],
    },
    # --- STRATUM C: Subtle Boundary & Numerical Edge Cases ---
    {
        "task_id": "ZR-EDG-01",
        "stratum": "C_boundary_numerical",
        "func_name": "roman_to_int_strict",
        "arity": 1,
        "signature": "def roman_to_int_strict(s: str) -> int:",
        "prompt": (
            "Write a Python function `def roman_to_int_strict(s: str) -> int:` "
            "that converts a strictly valid canonical uppercase Roman numeral (1..3999) to an integer, "
            "returning -1 for ANY malformed or non-canonical input (e.g. '', 'IIII', 'VV', 'IC', 'IIV', 'iv', 'XXXX')."
        ),
        "reference_code": textwrap.dedent("""\
            def roman_to_int_strict(s: str) -> int:
                if not s:
                    return -1
                vals = {'I': 1, 'V': 5, 'X': 10, 'L': 50, 'C': 100, 'D': 500, 'M': 1000}
                total = 0
                for i, ch in enumerate(s):
                    if ch not in vals:
                        return -1
                    v = vals[ch]
                    if i + 1 < len(s) and s[i + 1] in vals and v < vals[s[i + 1]]:
                        total -= v
                    else:
                        total += v
                if not (1 <= total <= 3999):
                    return -1
                pairs = [
                    (1000, 'M'), (900, 'CM'), (500, 'D'), (400, 'CD'),
                    (100, 'C'), (90, 'XC'), (50, 'L'), (40, 'XL'),
                    (10, 'X'), (9, 'IX'), (5, 'V'), (4, 'IV'), (1, 'I'),
                ]
                rem = total
                canon = []
                for num, sym in pairs:
                    while rem >= num:
                        canon.append(sym)
                        rem -= num
                return total if ''.join(canon) == s else -1
        """),
        "tests": [
            "assert roman_to_int_strict('MCMXCIV') == 1994",
            "assert roman_to_int_strict('MMMCMXCIX') == 3999",
            "assert roman_to_int_strict('IIII') == -1",
            "assert roman_to_int_strict('IC') == -1",
            "assert roman_to_int_strict('IIV') == -1",
            "assert roman_to_int_strict('iv') == -1 and roman_to_int_strict('') == -1",
        ],
    },
    {
        "task_id": "ZR-EDG-02",
        "stratum": "C_boundary_numerical",
        "func_name": "count_leap_years_inclusive",
        "arity": 2,
        "signature": "def count_leap_years_inclusive(start_year: int, end_year: int) -> int:",
        "prompt": (
            "Write a Python function `def count_leap_years_inclusive(start_year: int, end_year: int) -> int:` "
            "that counts Gregorian leap years in the closed interval [start_year, end_year] in O(1) time "
            "(divisible by 4, except centuries not divisible by 400). Assume start_year >= 1; return 0 if start_year > end_year."
        ),
        "reference_code": textwrap.dedent("""\
            def count_leap_years_inclusive(start_year: int, end_year: int) -> int:
                if start_year > end_year:
                    return 0
                def upto(y: int) -> int:
                    return y // 4 - y // 100 + y // 400
                return upto(end_year) - upto(start_year - 1)
        """),
        "tests": [
            "assert count_leap_years_inclusive(2000, 2000) == 1",
            "assert count_leap_years_inclusive(1900, 1900) == 0",
            "assert count_leap_years_inclusive(2000, 2024) == 7",
            "assert count_leap_years_inclusive(2025, 2020) == 0",
            "assert count_leap_years_inclusive(1, 1000000000) == 242500000",
        ],
    },
    {
        "task_id": "ZR-EDG-03",
        "stratum": "C_boundary_numerical",
        "func_name": "fraction_to_recurring_decimal",
        "arity": 2,
        "signature": "def fraction_to_recurring_decimal(num: int, den: int) -> str:",
        "prompt": (
            "Write a Python function `def fraction_to_recurring_decimal(num: int, den: int) -> str:` "
            "that returns the exact decimal string representation of `num / den` (`den != 0`), enclosing any repeating "
            "fractional cycle in parentheses (e.g. (1, 3) -> '0.(3)', (-50, 8) -> '-6.25', (0, -5) -> '0', (-1, 6) -> '-0.1(6)')."
        ),
        "reference_code": textwrap.dedent("""\
            def fraction_to_recurring_decimal(num: int, den: int) -> str:
                if num == 0:
                    return '0'
                sign = '-' if (num < 0) ^ (den < 0) else ''
                n, d = abs(num), abs(den)
                q, rem = divmod(n, d)
                if rem == 0:
                    return f'{sign}{q}'
                frac = []
                seen = {}
                while rem != 0:
                    if rem in seen:
                        idx = seen[rem]
                        return f'{sign}{q}.' + ''.join(frac[:idx]) + '(' + ''.join(frac[idx:]) + ')'
                    seen[rem] = len(frac)
                    rem *= 10
                    digit, rem = divmod(rem, d)
                    frac.append(str(digit))
                return f'{sign}{q}.' + ''.join(frac)
        """),
        "tests": [
            "assert fraction_to_recurring_decimal(1, 3) == '0.(3)'",
            "assert fraction_to_recurring_decimal(-50, 8) == '-6.25'",
            "assert fraction_to_recurring_decimal(0, -5) == '0'",
            "assert fraction_to_recurring_decimal(-1, 6) == '-0.1(6)'",
            "assert fraction_to_recurring_decimal(4, 333) == '0.(012)'",
            "assert fraction_to_recurring_decimal(-2147483648, -1) == '2147483648'",
        ],
    },
    {
        "task_id": "ZR-EDG-04",
        "stratum": "C_boundary_numerical",
        "func_name": "integer_sqrt_floor",
        "arity": 1,
        "signature": "def integer_sqrt_floor(n: int) -> int:",
        "prompt": (
            "Write a Python function `def integer_sqrt_floor(n: int) -> int:` "
            "that returns the exact integer floor of sqrt(n) for any arbitrarily large non-negative integer `n` "
            "(including 128-bit+ integers where float64 loses precision)."
        ),
        "reference_code": textwrap.dedent("""\
            def integer_sqrt_floor(n: int) -> int:
                if n < 2:
                    return n
                lo, hi = 1, n
                while lo <= hi:
                    mid = (lo + hi) // 2
                    sq = mid * mid
                    if sq == n:
                        return mid
                    if sq < n:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                return hi
        """),
        "tests": [
            "assert integer_sqrt_floor(0) == 0",
            "assert integer_sqrt_floor(1) == 1",
            "assert integer_sqrt_floor(15) == 3 and integer_sqrt_floor(16) == 4",
            "assert integer_sqrt_floor(10**32 - 1) == 10**16 - 1",
            "assert integer_sqrt_floor(10**32) == 10**16",
            "assert integer_sqrt_floor((10**25 + 7) ** 2 - 1) == 10**25 + 6",
        ],
    },
    {
        "task_id": "ZR-EDG-05",
        "stratum": "C_boundary_numerical",
        "func_name": "format_duration_compact",
        "arity": 1,
        "signature": "def format_duration_compact(seconds: int) -> str:",
        "prompt": (
            "Write a Python function `def format_duration_compact(seconds: int) -> str:` "
            "that formats a non-negative integer number of seconds as space-separated nonzero components "
            "using days 'd' (86400s), hours 'h' (3600s), minutes 'm' (60s), and seconds 's'. "
            "Return '0s' for 0. Examples: 3601 -> '1h 1s', 86400 -> '1d'."
        ),
        "reference_code": textwrap.dedent("""\
            def format_duration_compact(seconds: int) -> str:
                if seconds == 0:
                    return '0s'
                parts = []
                for unit, size in (('d', 86400), ('h', 3600), ('m', 60), ('s', 1)):
                    q, seconds = divmod(seconds, size)
                    if q:
                        parts.append(f'{q}{unit}')
                return ' '.join(parts)
        """),
        "tests": [
            "assert format_duration_compact(0) == '0s'",
            "assert format_duration_compact(59) == '59s'",
            "assert format_duration_compact(3601) == '1h 1s'",
            "assert format_duration_compact(86400) == '1d'",
            "assert format_duration_compact(90061) == '1d 1h 1m 1s'",
        ],
    },
    {
        "task_id": "ZR-EDG-06",
        "stratum": "C_boundary_numerical",
        "func_name": "excel_col_to_num",
        "arity": 1,
        "signature": "def excel_col_to_num(col: str) -> int:",
        "prompt": (
            "Write a Python function `def excel_col_to_num(col: str) -> int:` "
            "that converts a spreadsheet column title ('A'->1, 'Z'->26, 'AA'->27, 'AZ'->52) to its positive integer index. "
            "Return -1 if `col` is empty or contains any character outside uppercase ASCII 'A'..'Z'."
        ),
        "reference_code": textwrap.dedent("""\
            def excel_col_to_num(col: str) -> int:
                if not col:
                    return -1
                res = 0
                for ch in col:
                    if not ('A' <= ch <= 'Z'):
                        return -1
                    res = res * 26 + (ord(ch) - ord('A') + 1)
                return res
        """),
        "tests": [
            "assert excel_col_to_num('A') == 1 and excel_col_to_num('Z') == 26",
            "assert excel_col_to_num('AA') == 27 and excel_col_to_num('AZ') == 52",
            "assert excel_col_to_num('ZY') == 701",
            "assert excel_col_to_num('') == -1",
            "assert excel_col_to_num('aA') == -1 and excel_col_to_num('A1') == -1",
        ],
    },
    # --- STRATUM D: Recursion, Backtracking & Dynamic Programming ---
    {
        "task_id": "ZR-REC-01",
        "stratum": "D_recursion_dp",
        "func_name": "coin_change_min_coins",
        "arity": 2,
        "signature": "def coin_change_min_coins(coins: list[int], amount: int) -> int:",
        "prompt": (
            "Write a Python function `def coin_change_min_coins(coins: list[int], amount: int) -> int:` "
            "that returns the fewest coins needed from infinite supplies of `coins` to sum to `amount`, "
            "0 if `amount == 0`, and -1 if impossible or `amount < 0`. Ignore any non-positive coin values."
        ),
        "reference_code": textwrap.dedent("""\
            def coin_change_min_coins(coins: list[int], amount: int) -> int:
                if amount < 0:
                    return -1
                if amount == 0:
                    return 0
                pos = [c for c in set(coins) if c > 0]
                inf = amount + 1
                dp = [inf] * (amount + 1)
                dp[0] = 0
                for c in pos:
                    for a in range(c, amount + 1):
                        if dp[a - c] + 1 < dp[a]:
                            dp[a] = dp[a - c] + 1
                return -1 if dp[amount] == inf else dp[amount]
        """),
        "tests": [
            "assert coin_change_min_coins([1, 2, 5], 11) == 3",
            "assert coin_change_min_coins([2], 3) == -1",
            "assert coin_change_min_coins([1, 3, 4], 6) == 2",
            "assert coin_change_min_coins([0, -2, 5], 10) == 2",
            "assert coin_change_min_coins([5], 0) == 0",
            "assert coin_change_min_coins([1], -3) == -1",
        ],
    },
    {
        "task_id": "ZR-REC-02",
        "stratum": "D_recursion_dp",
        "func_name": "count_distinct_subsequences",
        "arity": 2,
        "signature": "def count_distinct_subsequences(s: str, t: str) -> int:",
        "prompt": (
            "Write a Python function `def count_distinct_subsequences(s: str, t: str) -> int:` "
            "that returns the number of distinct subsequences of `s` that equal `t`. "
            "Example: s='rabbbit', t='rabbit' -> 3; t='' -> 1."
        ),
        "reference_code": textwrap.dedent("""\
            def count_distinct_subsequences(s: str, t: str) -> int:
                m = len(t)
                dp = [0] * (m + 1)
                dp[0] = 1
                for ch in s:
                    for j in range(m, 0, -1):
                        if ch == t[j - 1]:
                            dp[j] += dp[j - 1]
                return dp[m]
        """),
        "tests": [
            "assert count_distinct_subsequences('rabbbit', 'rabbit') == 3",
            "assert count_distinct_subsequences('babgbag', 'bag') == 5",
            "assert count_distinct_subsequences('abc', '') == 1",
            "assert count_distinct_subsequences('', '') == 1",
            "assert count_distinct_subsequences('ab', 'abc') == 0",
        ],
    },
    {
        "task_id": "ZR-REC-03",
        "stratum": "D_recursion_dp",
        "func_name": "word_break_possible",
        "arity": 2,
        "signature": "def word_break_possible(s: str, word_dict: list[str]) -> bool:",
        "prompt": (
            "Write a Python function `def word_break_possible(s: str, word_dict: list[str]) -> bool:` "
            "that returns `True` iff `s` can be segmented into a sequence of zero or more words from `word_dict` "
            "(words may be reused). Must run efficiently on overlapping prefixes without exponential blowup."
        ),
        "reference_code": textwrap.dedent("""\
            def word_break_possible(s: str, word_dict: list[str]) -> bool:
                words = set(word_dict)
                n = len(s)
                dp = [False] * (n + 1)
                dp[0] = True
                for i in range(1, n + 1):
                    for j in range(i):
                        if dp[j] and s[j:i] in words:
                            dp[i] = True
                            break
                return dp[n]
        """),
        "tests": [
            "assert word_break_possible('leetcode', ['leet', 'code']) is True",
            "assert word_break_possible('applepenapple', ['apple', 'pen']) is True",
            "assert word_break_possible('catsandog', ['cats', 'dog', 'sand', 'and', 'cat']) is False",
            "assert word_break_possible('', ['a']) is True",
            "assert word_break_possible('a' * 30 + 'b', ['a', 'aa', 'aaa', 'aaaa', 'aaaaa']) is False",
        ],
    },
    {
        "task_id": "ZR-REC-04",
        "stratum": "D_recursion_dp",
        "func_name": "ways_to_decode_digits",
        "arity": 1,
        "signature": "def ways_to_decode_digits(s: str) -> int:",
        "prompt": (
            "Write a Python function `def ways_to_decode_digits(s: str) -> int:` "
            "that returns the number of ways to decode a digit string `s` using '1'->'A' .. '26'->'Z'. "
            "Return 0 for '' or invalid zero placements (e.g. '06' -> 0, '10' -> 1, '2101' -> 1, '100' -> 0)."
        ),
        "reference_code": textwrap.dedent("""\
            def ways_to_decode_digits(s: str) -> int:
                if not s or s[0] == '0':
                    return 0
                prev2, prev1 = 1, 1
                for i in range(1, len(s)):
                    cur = 0
                    if s[i] != '0':
                        cur += prev1
                    two = int(s[i - 1:i + 1])
                    if 10 <= two <= 26:
                        cur += prev2
                    prev2, prev1 = prev1, cur
                return prev1
        """),
        "tests": [
            "assert ways_to_decode_digits('12') == 2",
            "assert ways_to_decode_digits('226') == 3",
            "assert ways_to_decode_digits('06') == 0",
            "assert ways_to_decode_digits('10') == 1",
            "assert ways_to_decode_digits('2101') == 1",
            "assert ways_to_decode_digits('') == 0 and ways_to_decode_digits('100') == 0",
        ],
    },
    {
        "task_id": "ZR-REC-05",
        "stratum": "D_recursion_dp",
        "func_name": "flatten_nested_depth",
        "arity": 2,
        "signature": "def flatten_nested_depth(nested: list, max_depth: int) -> list:",
        "prompt": (
            "Write a Python function `def flatten_nested_depth(nested: list, max_depth: int) -> list:` "
            "that flattens nested Python `list` elements up to `max_depth` levels deep without mutating `nested`. "
            "If `max_depth <= 0`, return a shallow copy unchanged. Do NOT unpack tuples or strings."
        ),
        "reference_code": textwrap.dedent("""\
            def flatten_nested_depth(nested: list, max_depth: int) -> list:
                if max_depth <= 0:
                    return list(nested)
                out = []
                for item in nested:
                    if isinstance(item, list):
                        out.extend(flatten_nested_depth(item, max_depth - 1))
                    else:
                        out.append(item)
                return out
        """),
        "tests": [
            "assert flatten_nested_depth([1, [2, [3, 4]], 5], 1) == [1, 2, [3, 4], 5]",
            "assert flatten_nested_depth([1, [2, [3, 4]], 5], 2) == [1, 2, 3, 4, 5]",
            "assert flatten_nested_depth([1, [2, 3]], 0) == [1, [2, 3]]",
            "assert flatten_nested_depth([('a', 'b'), ['cd', [1]]], 2) == [('a', 'b'), 'cd', 1]",
            "src = [1, [2]]; res = flatten_nested_depth(src, 0); res.append(9); assert src == [1, [2]]",
        ],
    },
    {
        "task_id": "ZR-REC-06",
        "stratum": "D_recursion_dp",
        "func_name": "lis_strict_length",
        "arity": 1,
        "signature": "def lis_strict_length(nums: list[int]) -> int:",
        "prompt": (
            "Write a Python function `def lis_strict_length(nums: list[int]) -> int:` "
            "that returns the length of the longest strictly increasing subsequence of `nums` (not necessarily contiguous). "
            "Return 0 if `nums` is empty."
        ),
        "reference_code": textwrap.dedent("""\
            import bisect
            def lis_strict_length(nums: list[int]) -> int:
                tails = []
                for x in nums:
                    idx = bisect.bisect_left(tails, x)
                    if idx == len(tails):
                        tails.append(x)
                    else:
                        tails[idx] = x
                return len(tails)
        """),
        "tests": [
            "assert lis_strict_length([]) == 0",
            "assert lis_strict_length([10, 9, 2, 5, 3, 7, 101, 18]) == 4",
            "assert lis_strict_length([7, 7, 7, 7]) == 1",
            "assert lis_strict_length([-5, -4, -3, -2, -1]) == 5",
            "assert lis_strict_length([0, 1, 0, 3, 2, 3]) == 4",
        ],
    },
    # --- STRATUM E: Bit-Twiddling & Binary Arithmetic ---
    {
        "task_id": "ZR-BIT-01",
        "stratum": "E_bit_twiddling",
        "func_name": "next_higher_same_popcount",
        "arity": 1,
        "signature": "def next_higher_same_popcount(n: int) -> int:",
        "prompt": (
            "Write a Python function `def next_higher_same_popcount(n: int) -> int:` "
            "that returns the smallest integer strictly greater than positive integer `n` having the exact same number "
            "of 1-bits in binary, in O(1) bit operations (Gosper's hack). Return -1 if `n <= 0`."
        ),
        "reference_code": textwrap.dedent("""\
            def next_higher_same_popcount(n: int) -> int:
                if n <= 0:
                    return -1
                c = n & -n
                r = n + c
                return (((r ^ n) >> 2) // c) | r
        """),
        "tests": [
            "assert next_higher_same_popcount(6) == 9",
            "assert next_higher_same_popcount(1) == 2",
            "assert next_higher_same_popcount(0) == -1 and next_higher_same_popcount(-5) == -1",
            "assert next_higher_same_popcount(0b10110) == 0b11001",
            "assert next_higher_same_popcount((1 << 40) - 1) == ((1 << 41) - 1) ^ (1 << 39)",
        ],
    },
    {
        "task_id": "ZR-BIT-02",
        "stratum": "E_bit_twiddling",
        "func_name": "reverse_bits_u32",
        "arity": 1,
        "signature": "def reverse_bits_u32(n: int) -> int:",
        "prompt": (
            "Write a Python function `def reverse_bits_u32(n: int) -> int:` "
            "that reverses all 32 bits of the unsigned 32-bit integer `n & 0xFFFFFFFF`, preserving leading zeros "
            "(e.g. 1 -> 0x80000000 = 2147483648, 43261596 -> 964176192)."
        ),
        "reference_code": textwrap.dedent("""\
            def reverse_bits_u32(n: int) -> int:
                x = n & 0xFFFFFFFF
                res = 0
                for _ in range(32):
                    res = (res << 1) | (x & 1)
                    x >>= 1
                return res
        """),
        "tests": [
            "assert reverse_bits_u32(0) == 0",
            "assert reverse_bits_u32(1) == 2147483648",
            "assert reverse_bits_u32(43261596) == 964176192",
            "assert reverse_bits_u32(0xFFFFFFFF) == 0xFFFFFFFF",
            "assert reverse_bits_u32(0x80000000) == 1",
        ],
    },
    {
        "task_id": "ZR-BIT-03",
        "stratum": "E_bit_twiddling",
        "func_name": "single_number_among_triples",
        "arity": 1,
        "signature": "def single_number_among_triples(nums: list[int]) -> int:",
        "prompt": (
            "Write a Python function `def single_number_among_triples(nums: list[int]) -> int:` "
            "where every integer in `nums` appears exactly three times except one element that appears exactly once. "
            "Return that single element. MUST handle negative integers accurately in Python."
        ),
        "reference_code": textwrap.dedent("""\
            def single_number_among_triples(nums: list[int]) -> int:
                res = 0
                for bit in range(32):
                    cnt = sum((x >> bit) & 1 for x in nums)
                    if cnt % 3:
                        res |= (1 << bit)
                if res >= (1 << 31):
                    res -= (1 << 32)
                return res
        """),
        "tests": [
            "assert single_number_among_triples([2, 2, 3, 2]) == 3",
            "assert single_number_among_triples([0, 1, 0, 1, 0, 1, 99]) == 99",
            "assert single_number_among_triples([-2, -2, 1, 1, 4, 1, 4, 4, -4, -2]) == -4",
            "assert single_number_among_triples([-7, -7, -7, -1]) == -1",
            "assert single_number_among_triples([-1000000]) == -1000000",
        ],
    },
    {
        "task_id": "ZR-BIT-04",
        "stratum": "E_bit_twiddling",
        "func_name": "range_bitwise_and",
        "arity": 2,
        "signature": "def range_bitwise_and(left: int, right: int) -> int:",
        "prompt": (
            "Write a Python function `def range_bitwise_and(left: int, right: int) -> int:` "
            "that returns the bitwise AND of all integers in the inclusive range [left, right] "
            "(0 <= left <= right <= 2**31 - 1) in O(log right) time."
        ),
        "reference_code": textwrap.dedent("""\
            def range_bitwise_and(left: int, right: int) -> int:
                shift = 0
                while left < right:
                    left >>= 1
                    right >>= 1
                    shift += 1
                return left << shift
        """),
        "tests": [
            "assert range_bitwise_and(5, 7) == 4",
            "assert range_bitwise_and(0, 0) == 0",
            "assert range_bitwise_and(1, 2147483647) == 0",
            "assert range_bitwise_and(12, 15) == 12",
            "assert range_bitwise_and(1000000000, 1000000003) == (1000000000 & 1000000001 & 1000000002 & 1000000003)",
        ],
    },
    {
        "task_id": "ZR-BIT-05",
        "stratum": "E_bit_twiddling",
        "func_name": "gray_code_sequence",
        "arity": 1,
        "signature": "def gray_code_sequence(n_bits: int) -> list[int]:",
        "prompt": (
            "Write a Python function `def gray_code_sequence(n_bits: int) -> list[int]:` "
            "that returns the standard reflected binary Gray code sequence of length 2**n_bits starting at 0, "
            "where g[i] = i ^ (i >> 1). For n_bits == 0, return [0]."
        ),
        "reference_code": textwrap.dedent("""\
            def gray_code_sequence(n_bits: int) -> list[int]:
                return [i ^ (i >> 1) for i in range(1 << n_bits)]
        """),
        "tests": [
            "assert gray_code_sequence(0) == [0]",
            "assert gray_code_sequence(1) == [0, 1]",
            "assert gray_code_sequence(2) == [0, 1, 3, 2]",
            "assert gray_code_sequence(3) == [0, 1, 3, 2, 6, 7, 5, 4]",
            "seq = gray_code_sequence(4); assert len(seq) == 16 and len(set(seq)) == 16 and all(((seq[i] ^ seq[(i + 1) % 16]).bit_count() == 1) for i in range(16))",
        ],
    },
    {
        "task_id": "ZR-BIT-06",
        "stratum": "E_bit_twiddling",
        "func_name": "count_set_bits_upto",
        "arity": 1,
        "signature": "def count_set_bits_upto(n: int) -> int:",
        "prompt": (
            "Write a Python function `def count_set_bits_upto(n: int) -> int:` "
            "that returns the total number of 1-bits across all integers 0..n inclusive in O(log n) time. "
            "Return 0 if n <= 0. Must handle n = 10**9 instantly."
        ),
        "reference_code": textwrap.dedent("""\
            def count_set_bits_upto(n: int) -> int:
                if n <= 0:
                    return 0
                total = 0
                bit = 0
                while (1 << bit) <= n:
                    cycle = 1 << (bit + 1)
                    full = (n + 1) // cycle
                    rem = (n + 1) % cycle
                    total += full * (1 << bit) + max(0, rem - (1 << bit))
                    bit += 1
                return total
        """),
        "tests": [
            "assert count_set_bits_upto(-5) == 0 and count_set_bits_upto(0) == 0",
            "assert count_set_bits_upto(1) == 1",
            "assert count_set_bits_upto(5) == 7",
            "assert count_set_bits_upto(15) == 32",
            "assert count_set_bits_upto(10**9) == 14846928141",
        ],
    },
    # --- STRATUM F: Intervals, Graphs & Data-Structure Invariants ---
    {
        "task_id": "ZR-DAT-01",
        "stratum": "F_intervals_graphs",
        "func_name": "merge_intervals_touching",
        "arity": 1,
        "signature": "def merge_intervals_touching(intervals: list[list[int]]) -> list[list[int]]:",
        "prompt": (
            "Write a Python function `def merge_intervals_touching(intervals: list[list[int]]) -> list[list[int]]:` "
            "that merges all overlapping OR endpoint-touching closed intervals [a, b] and returns a sorted list of "
            "new [a, b] lists without mutating the input list or inner lists."
        ),
        "reference_code": textwrap.dedent("""\
            def merge_intervals_touching(intervals: list[list[int]]) -> list[list[int]]:
                if not intervals:
                    return []
                ordered = sorted((a, b) for a, b in intervals)
                merged = [[ordered[0][0], ordered[0][1]]]
                for a, b in ordered[1:]:
                    if a <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], b)
                    else:
                        merged.append([a, b])
                return merged
        """),
        "tests": [
            "assert merge_intervals_touching([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]",
            "assert merge_intervals_touching([[1, 4], [4, 5]]) == [[1, 5]]",
            "assert merge_intervals_touching([]) == []",
            "inp = [[5, 6], [1, 4], [2, 3]]; out = merge_intervals_touching(inp); assert out == [[1, 4], [5, 6]] and inp == [[5, 6], [1, 4], [2, 3]]",
            "assert merge_intervals_touching([[1, 10], [2, 3], [4, 5]]) == [[1, 10]]",
        ],
    },
    {
        "task_id": "ZR-DAT-02",
        "stratum": "F_intervals_graphs",
        "func_name": "has_directed_cycle",
        "arity": 2,
        "signature": "def has_directed_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:",
        "prompt": (
            "Write a Python function `def has_directed_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:` "
            "that returns `True` iff the directed graph on nodes `0..num_nodes-1` with directed edges `(u, v)` "
            "contains at least one cycle (including self-loops `(u, u)` and cycles in disconnected components)."
        ),
        "reference_code": textwrap.dedent("""\
            from collections import deque
            def has_directed_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
                adj = [[] for _ in range(num_nodes)]
                indeg = [0] * num_nodes
                for u, v in edges:
                    adj[u].append(v)
                    indeg[v] += 1
                q = deque(i for i in range(num_nodes) if indeg[i] == 0)
                visited = 0
                while q:
                    u = q.popleft()
                    visited += 1
                    for v in adj[u]:
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            q.append(v)
                return visited != num_nodes
        """),
        "tests": [
            "assert has_directed_cycle(3, [(0, 1), (1, 2)]) is False",
            "assert has_directed_cycle(3, [(0, 1), (1, 2), (2, 0)]) is True",
            "assert has_directed_cycle(2, [(1, 1)]) is True",
            "assert has_directed_cycle(4, [(0, 1), (0, 2), (1, 3), (2, 3)]) is False",
            "assert has_directed_cycle(5, [(0, 1), (2, 3), (3, 4), (4, 2)]) is True",
        ],
    },
    {
        "task_id": "ZR-DAT-03",
        "stratum": "F_intervals_graphs",
        "func_name": "min_meeting_rooms",
        "arity": 1,
        "signature": "def min_meeting_rooms(intervals: list[tuple[int, int]]) -> int:",
        "prompt": (
            "Write a Python function `def min_meeting_rooms(intervals: list[tuple[int, int]]) -> int:` "
            "that returns the minimum number of rooms needed for half-open meeting intervals [start, end). "
            "A meeting ending at t and another starting at t do NOT overlap (e.g. [(0, 5), (5, 10)] -> 1). Return 0 for []."
        ),
        "reference_code": textwrap.dedent("""\
            import heapq
            def min_meeting_rooms(intervals: list[tuple[int, int]]) -> int:
                if not intervals:
                    return 0
                ordered = sorted(intervals)
                heap = []
                for start, end in ordered:
                    if heap and heap[0] <= start:
                        heapq.heappop(heap)
                    heapq.heappush(heap, end)
                return len(heap)
        """),
        "tests": [
            "assert min_meeting_rooms([]) == 0",
            "assert min_meeting_rooms([(0, 5), (5, 10)]) == 1",
            "assert min_meeting_rooms([(0, 30), (5, 10), (15, 20)]) == 2",
            "assert min_meeting_rooms([(1, 10), (2, 7), (3, 19), (8, 12), (10, 20), (11, 30)]) == 4",
            "assert min_meeting_rooms([(7, 10), (2, 4)]) == 1",
        ],
    },
    {
        "task_id": "ZR-DAT-04",
        "stratum": "F_intervals_graphs",
        "func_name": "topological_sort_lex_smallest",
        "arity": 2,
        "signature": "def topological_sort_lex_smallest(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:",
        "prompt": (
            "Write a Python function `def topological_sort_lex_smallest(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:` "
            "that returns the lexicographically smallest topological ordering of nodes `0..num_nodes-1` for directed edges `(u, v)`. "
            "Ignore duplicate edges; return `[]` if the graph contains a cycle."
        ),
        "reference_code": textwrap.dedent("""\
            import heapq
            def topological_sort_lex_smallest(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]:
                adj = [[] for _ in range(num_nodes)]
                indeg = [0] * num_nodes
                for u, v in set(edges):
                    adj[u].append(v)
                    indeg[v] += 1
                heap = [i for i in range(num_nodes) if indeg[i] == 0]
                heapq.heapify(heap)
                out = []
                while heap:
                    u = heapq.heappop(heap)
                    out.append(u)
                    for v in adj[u]:
                        indeg[v] -= 1
                        if indeg[v] == 0:
                            heapq.heappush(heap, v)
                return out if len(out) == num_nodes else []
        """),
        "tests": [
            "assert topological_sort_lex_smallest(4, [(2, 0), (2, 1), (1, 3)]) == [2, 0, 1, 3]",
            "assert topological_sort_lex_smallest(3, [(2, 1), (1, 0)]) == [2, 1, 0]",
            "assert topological_sort_lex_smallest(3, [(0, 1), (0, 1), (1, 2)]) == [0, 1, 2]",
            "assert topological_sort_lex_smallest(2, [(0, 1), (1, 0)]) == []",
            "assert topological_sort_lex_smallest(4, [(3, 1), (2, 0)]) == [2, 0, 3, 1]",
        ],
    },
    {
        "task_id": "ZR-DAT-05",
        "stratum": "F_intervals_graphs",
        "func_name": "k_closest_elements",
        "arity": 3,
        "signature": "def k_closest_elements(arr: list[int], k: int, x: int) -> list[int]:",
        "prompt": (
            "Write a Python function `def k_closest_elements(arr: list[int], k: int, x: int) -> list[int]:` "
            "that returns the `k` elements from ascending-sorted `arr` closest to `x`, sorted in ascending order. "
            "An element `a` is closer than `b` if `abs(a - x) < abs(b - x)` or `(abs(a - x) == abs(b - x) and a < b)`. "
            "Return `[]` if `k <= 0`."
        ),
        "reference_code": textwrap.dedent("""\
            def k_closest_elements(arr: list[int], k: int, x: int) -> list[int]:
                if k <= 0 or not arr:
                    return []
                if k >= len(arr):
                    return list(arr)
                lo, hi = 0, len(arr) - k
                while lo < hi:
                    mid = (lo + hi) // 2
                    if x - arr[mid] > arr[mid + k] - x:
                        lo = mid + 1
                    else:
                        hi = mid
                return arr[lo:lo + k]
        """),
        "tests": [
            "assert k_closest_elements([1, 2, 3, 4, 5], 4, 3) == [1, 2, 3, 4]",
            "assert k_closest_elements([1, 2, 3, 4, 5], 4, -1) == [1, 2, 3, 4]",
            "assert k_closest_elements([1, 1, 2, 2, 2, 2, 2, 3, 3], 3, 3) == [2, 3, 3]",
            "assert k_closest_elements([1, 3, 5, 7], 2, 4) == [3, 5]",
            "assert k_closest_elements([1, 2, 3], 0, 2) == []",
            "assert k_closest_elements([1, 2, 3], 10, 2) == [1, 2, 3]",
        ],
    },
    {
        "task_id": "ZR-DAT-06",
        "stratum": "F_intervals_graphs",
        "func_name": "lru_cache_ops",
        "arity": 2,
        "signature": "def lru_cache_ops(capacity: int, ops: list[tuple]) -> list[int]:",
        "prompt": (
            "Write a Python function `def lru_cache_ops(capacity: int, ops: list[tuple]) -> list[int]:` "
            "that simulates an LRU cache of size `capacity` over a list of operations `('get', key)` and `('put', key, value)`. "
            "Return the list of outputs from all `'get'` operations (`-1` if absent). Handle `capacity <= 0` (all gets return -1) "
            "and updating existing keys (refreshes recency)."
        ),
        "reference_code": textwrap.dedent("""\
            from collections import OrderedDict
            def lru_cache_ops(capacity: int, ops: list[tuple]) -> list[int]:
                cache = OrderedDict()
                out = []
                for op in ops:
                    if op[0] == 'get':
                        k = op[1]
                        if k in cache:
                            cache.move_to_end(k)
                            out.append(cache[k])
                        else:
                            out.append(-1)
                    elif op[0] == 'put':
                        if capacity <= 0:
                            continue
                        _, k, v = op
                        if k in cache:
                            cache.move_to_end(k)
                        cache[k] = v
                        if len(cache) > capacity:
                            cache.popitem(last=False)
                return out
        """),
        "tests": [
            "assert lru_cache_ops(2, [('put', 1, 1), ('put', 2, 2), ('get', 1), ('put', 3, 3), ('get', 2), ('put', 4, 4), ('get', 1), ('get', 3), ('get', 4)]) == [1, -1, -1, 3, 4]",
            "assert lru_cache_ops(2, [('put', 2, 1), ('put', 2, 2), ('get', 2), ('put', 1, 1), ('put', 4, 1), ('get', 2)]) == [2, -1]",
            "assert lru_cache_ops(0, [('put', 1, 1), ('get', 1)]) == [-1]",
            "assert lru_cache_ops(1, [('put', 2, 1), ('get', 2), ('put', 3, 2), ('get', 2), ('get', 3)]) == [1, -1, 2]",
            "assert lru_cache_ops(2, [('put', 1, 10), ('put', 2, 20), ('put', 1, 15), ('put', 3, 30), ('get', 1), ('get', 2)]) == [15, -1]",
        ],
    },
]

assert len(BENCHMARK_TASKS) == 36, f"Expected 36 tasks, got {len(BENCHMARK_TASKS)}"


# =============================================================================
# 2. CODE EXTRACTION & ZERO-EXECUTION TOKEN GEOMETRY (GROUP B)
# =============================================================================

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_OPEN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*)", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_text: str) -> tuple[str, tuple[int, int]]:
    """Extract Python source code and its (start_char, end_char) span within raw_text."""
    text = str(raw_text or "")
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip("\r\n"), (m.start(1), m.end(1))
    m_open = _OPEN_FENCE_RE.search(text)
    if m_open:
        return m_open.group(1).strip("\r\n"), (m_open.start(1), m_open.end(1))
    # Fallback: find first `import `, `from `, or `def ` line
    m_def = re.search(r"^(?:from\s+\S+\s+import|import\s+\S+|def\s+\w+)", text, re.MULTILINE)
    if m_def:
        return text[m_def.start():].strip(), (m_def.start(), len(text))
    return text.strip(), (0, len(text))


def analyze_token_geometry(
    logprobs: Sequence[Mapping[str, Any]] | None,
    code_span: tuple[int, int],
    tau: float = TAU,
) -> dict[str, Any]:
    """Compute zero-execution token geometry (A_0.12, Phi_4, min5_Phi_4, knot residual)."""
    if not logprobs:
        return {
            "n_total_tokens": 0,
            "n_code_tokens": 0,
            "mean_a_012": 0.0,
            "max_a_012": 0,
            "frac_multimodal": 0.0,
            "pigeonhole_cert_rate": 0.0,
            "mean_phi4": 0.0,
            "min5_phi4": 0.0,
            "p10_phi4": 0.0,
            "mean_nll": 0.0,
            "max_sorted_knot_err": 0.0,
            "max_phi4_tail_gap": 0.0,
            "logprobs_present": False,
        }

    # Map token steps to character offsets to isolate code-body tokens
    span_start, span_end = code_span
    code_steps: list[Mapping[str, Any]] = []
    pos = 0
    for st in logprobs:
        tok = str(st.get("token") or "")
        next_pos = pos + len(tok)
        if next_pos > span_start and pos < span_end and tok.strip():
            code_steps.append(st)
        pos = next_pos

    if len(code_steps) < 3:
        code_steps = [st for st in logprobs if str(st.get("token") or "").strip()]
    if not code_steps:
        code_steps = list(logprobs)

    a_vals: list[int] = []
    phi4_vals: list[float] = []
    nll_vals: list[float] = []
    cert_flags: list[int] = []
    max_knot_err = 0.0
    max_tail_gap = 0.0

    for st in code_steps:
        chosen_lp = float(st.get("logprob", 0.0))
        nll_vals.append(max(0.0, -chosen_lp))
        top_list = st.get("top_logprobs") or []
        probs = [math.exp(float(item["logprob"])) for item in top_list if "logprob" in item]
        if not probs:
            probs = [math.exp(chosen_lp)]
        probs = sorted((max(0.0, min(1.0, p)) for p in probs), reverse=True)
        psum = math.fsum(probs)
        if psum > 1.0:
            probs = [p / psum for p in probs]
            psum = 1.0
        rem = max(0.0, 1.0 - psum)

        spec = compute_spectral_metrics(probs, tau=tau)
        pigeon = pigeonhole_exact_a_tau(probs, tau=tau)
        a_vals.append(int(spec["a_tau"]))
        phi4 = float(spec["phi4"])
        phi4_vals.append(phi4)
        cert_flags.append(1 if pigeon["exact_certified"] else 0)
        max_knot_err = max(max_knot_err, float(spec["knot_m4_abs_error"]))

        # Upper bound on full-vocab Phi_4 assuming residual mass <= p_k per unseen token
        m4_low = float(spec["m4"])
        pk = probs[-1]
        m4_up = m4_low + rem * (pk**3)
        phi4_up = max(0.0, m4_up) ** 0.25
        max_tail_gap = max(max_tail_gap, max(0.0, phi4_up - phi4))

    sorted_phi4 = sorted(phi4_vals)
    k5 = min(5, len(sorted_phi4))
    min5_phi4 = float(sum(sorted_phi4[:k5]) / k5)
    p10_phi4 = float(np.percentile(phi4_vals, 10))

    return {
        "n_total_tokens": len(logprobs),
        "n_code_tokens": len(code_steps),
        "mean_a_012": round(float(np.mean(a_vals)), 6),
        "max_a_012": int(max(a_vals)),
        "frac_multimodal": round(float(sum(1 for a in a_vals if a >= 2) / len(a_vals)), 6),
        "pigeonhole_cert_rate": round(float(sum(cert_flags) / len(cert_flags)), 6),
        "mean_phi4": round(float(np.mean(phi4_vals)), 6),
        "min5_phi4": round(min5_phi4, 6),
        "p10_phi4": round(p10_phi4, 6),
        "mean_nll": round(float(np.mean(nll_vals)), 6),
        "max_sorted_knot_err": float(f"{max_knot_err:.3e}"),
        "max_phi4_tail_gap": round(max_tail_gap, 6),
        "logprobs_present": True,
    }


# =============================================================================
# 3. STATIC PYTHON AST CLAIM-GRAPH & STRUCTURAL INVARIANTS (GROUPS A & C)
# =============================================================================

def _definitely_returns(stmts: Sequence[ast.stmt]) -> bool:
    """Static control-flow check: does every non-raising fallthrough path execute a return with value?"""
    for node in stmts:
        if isinstance(node, ast.Return):
            return node.value is not None
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, ast.If):
            if node.orelse and _definitely_returns(node.body) and _definitely_returns(node.orelse):
                return True
        elif isinstance(node, ast.Try):
            if node.finalbody and _definitely_returns(node.finalbody):
                return True
            body_ok = _definitely_returns(node.body) or (bool(node.orelse) and _definitely_returns(node.orelse))
            handlers_ok = bool(node.handlers) and all(_definitely_returns(h.body) for h in node.handlers)
            if body_ok and handlers_ok:
                return True
    return False


def _is_stub_body(stmts: Sequence[ast.stmt]) -> bool:
    meaningful = []
    for st in stmts:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue  # docstring
        meaningful.append(st)
    if not meaningful:
        return True
    if len(meaningful) == 1:
        only = meaningful[0]
        if isinstance(only, ast.Pass):
            return True
        if isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis:
            return True
        if isinstance(only, ast.Raise):
            return True
    return False


def _collect_target_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names |= _collect_target_names(elt)
    elif isinstance(target, ast.Starred):
        names |= _collect_target_names(target.value)
    return names


def _collect_arg_names(args: ast.arguments) -> list[str]:
    names: list[str] = []
    for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs):
        names.append(a.arg)
    if args.vararg:
        names.append(args.vararg.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _analyze_scope_names(tree: ast.Module, fn: ast.FunctionDef) -> tuple[int, list[str], int]:
    """Static lexical scope audit returning (undef_count, undef_names, unused_param_count)."""
    module_defined: set[str] = set(BUILTIN_NAMES)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            module_defined.add(node.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_defined.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    module_defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                module_defined |= _collect_target_names(t)
        elif isinstance(node, ast.AnnAssign):
            module_defined |= _collect_target_names(node.target)

    # Check if module uses `from X import *`
    has_star_import = any(
        isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
        for n in ast.walk(tree)
    )

    undef: set[str] = set()
    used_loads: set[str] = set()

    def _collect_locals_in_block(stmts: Sequence[ast.stmt]) -> set[str]:
        locs: set[str] = set()
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                locs.add(node.name)
                continue  # do not pull inner function's locals up
            if isinstance(node, ast.Import):
                for alias in node.names:
                    locs.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        locs.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    locs |= _collect_target_names(t)
            elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                locs |= _collect_target_names(node.target)
            elif isinstance(node, ast.For):
                locs |= _collect_target_names(node.target)
                locs |= _collect_locals_in_block(node.body)
                locs |= _collect_locals_in_block(node.orelse)
            elif isinstance(node, ast.While):
                locs |= _collect_locals_in_block(node.body)
                locs |= _collect_locals_in_block(node.orelse)
            elif isinstance(node, ast.If):
                locs |= _collect_locals_in_block(node.body)
                locs |= _collect_locals_in_block(node.orelse)
            elif isinstance(node, ast.With):
                for item in node.items:
                    if item.optional_vars is not None:
                        locs |= _collect_target_names(item.optional_vars)
                locs |= _collect_locals_in_block(node.body)
            elif isinstance(node, ast.Try):
                locs |= _collect_locals_in_block(node.body)
                locs |= _collect_locals_in_block(node.orelse)
                locs |= _collect_locals_in_block(node.finalbody)
                for h in node.handlers:
                    if h.name:
                        locs.add(h.name)
                    locs |= _collect_locals_in_block(h.body)
            # Also capture walrus operator (NamedExpr) inside expressions of this function
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    locs.add(sub.target.id)
        return locs

    def _visit_expr_or_stmt(node: ast.AST, scope: set[str]) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            inner_scope = set(scope) | set(_collect_arg_names(node.args)) | _collect_locals_in_block(node.body)
            for default in list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]:
                _visit_expr_or_stmt(default, scope)
            for st in node.body:
                _visit_expr_or_stmt(st, inner_scope)
            return
        if isinstance(node, ast.Lambda):
            inner_scope = set(scope) | set(_collect_arg_names(node.args))
            _visit_expr_or_stmt(node.body, inner_scope)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_scope = set(scope)
            for gen in node.generators:
                _visit_expr_or_stmt(gen.iter, comp_scope)
                comp_scope |= _collect_target_names(gen.target)
                for if_clause in gen.ifs:
                    _visit_expr_or_stmt(if_clause, comp_scope)
            if isinstance(node, ast.DictComp):
                _visit_expr_or_stmt(node.key, comp_scope)
                _visit_expr_or_stmt(node.value, comp_scope)
            else:
                _visit_expr_or_stmt(node.elt, comp_scope)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used_loads.add(node.id)
            if node.id not in scope and not has_star_import:
                undef.add(node.id)
            return
        # Skip type annotations on arguments/returns so typing hints like `List` don't pollute
        for field_name, value in ast.iter_fields(node):
            if field_name in ("annotation", "returns"):
                continue
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, ast.AST):
                        _visit_expr_or_stmt(item, scope)
            elif isinstance(value, ast.AST):
                _visit_expr_or_stmt(value, scope)

    fn_params = _collect_arg_names(fn.args)
    fn_scope = set(module_defined) | set(fn_params) | _collect_locals_in_block(fn.body)
    for st in fn.body:
        _visit_expr_or_stmt(st, fn_scope)

    unused_params = sum(1 for p in fn_params if p not in used_loads and not p.startswith("_"))
    return len(undef), sorted(undef), unused_params


def _node_tag(node: ast.AST, fn_name: str, local_names: set[str]) -> str | None:
    """Alpha-renamed canonical AST node tag (identifier-invariant & BPE-invariant)."""
    if isinstance(node, ast.If):
        return "STMT:If"
    if isinstance(node, ast.For):
        return "STMT:For"
    if isinstance(node, ast.While):
        return "STMT:While"
    if isinstance(node, ast.Return):
        return "STMT:Return"
    if isinstance(node, ast.Try):
        return "STMT:Try"
    if isinstance(node, ast.Compare):
        ops = "+".join(type(op).__name__ for op in node.ops)
        return f"CMP:{ops}"
    if isinstance(node, ast.BinOp):
        return f"BIN:{type(node.op).__name__}"
    if isinstance(node, ast.AugAssign):
        return f"AUG:{type(node.op).__name__}"
    if isinstance(node, ast.UnaryOp):
        return f"UNARY:{type(node.op).__name__}"
    if isinstance(node, ast.BoolOp):
        return f"BOOL:{type(node.op).__name__}"
    if isinstance(node, ast.Subscript):
        return "EXPR:Slice" if isinstance(node.slice, ast.Slice) else "EXPR:Subscript"
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return f"EXPR:{type(node).__name__}"
    if isinstance(node, ast.IfExp):
        return "EXPR:IfExp"
    if isinstance(node, ast.Lambda):
        return "EXPR:Lambda"
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            cname = node.func.id
            if cname == fn_name:
                return "CALL:self_recursion"
            if cname in BUILTIN_NAMES:
                return f"CALL:builtin:{cname}"
            if cname in local_names:
                return "CALL:helper"
            return f"CALL:ext:{cname}"
        if isinstance(node.func, ast.Attribute):
            return f"CALL:method:{node.func.attr}"
        return "CALL:other"
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None:
            return "CONST:None"
        if isinstance(v, bool):
            return f"CONST:Bool:{v}"
        if isinstance(v, int):
            if v in (-1, 0, 1, 2):
                return f"CONST:Int:{v}"
            return "CONST:Int:other"
        if isinstance(v, str):
            return "CONST:Str:empty" if v == "" else "CONST:Str:nonempty"
    return None


def _max_loop_depth(node: ast.AST, depth: int = 0) -> int:
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.For, ast.While)):
            best = max(best, _max_loop_depth(child, depth + 1))
        else:
            best = max(best, _max_loop_depth(child, depth))
    return best


def _extract_claim_graph(fn: ast.FunctionDef) -> dict[str, Any]:
    """Extract canonical alpha-renamed AST claim graph, boundary claims, and algorithmic archetype."""
    local_names = set(_collect_arg_names(fn.args))
    for sub in ast.walk(fn):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub is not fn:
            local_names.add(sub.name)

    atoms: Counter[str] = Counter()
    edges: set[str] = set()
    boundary_set: set[str] = set()
    guards: set[str] = set()

    uses_recursion = False
    uses_bitwise_or_mod = False
    uses_dp_or_cache = False
    mutates_in_place = False
    cyclomatic = 1

    # Walk with parent tracking
    def walk(node: ast.AST, parent_tag: str | None) -> None:
        nonlocal uses_recursion, uses_bitwise_or_mod, uses_dp_or_cache, mutates_in_place, cyclomatic
        tag = _node_tag(node, fn.name, local_names)
        if tag is not None:
            atoms[tag] += 1
            if parent_tag is not None:
                edges.add(f"{parent_tag}->{tag}")
            if tag.startswith(("CMP:", "CONST:")) or tag in (
                "BIN:Div", "BIN:FloorDiv", "BIN:Mod", "BIN:BitAnd", "BIN:BitOr",
                "BIN:BitXor", "BIN:LShift", "BIN:RShift", "CALL:self_recursion",
            ):
                boundary_set.add(tag)

        if isinstance(node, (ast.If, ast.For, ast.While, ast.ExceptHandler, ast.IfExp)):
            cyclomatic += 1
        elif isinstance(node, ast.BoolOp):
            cyclomatic += max(0, len(node.values) - 1)
        elif isinstance(node, ast.comprehension):
            cyclomatic += len(node.ifs)

        if tag == "CALL:self_recursion":
            uses_recursion = True
        if isinstance(node, ast.FunctionDef) and node is not fn:
            # Check inner recursive helper (e.g. dfs/helper)
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == node.name:
                    uses_recursion = True
                    atoms["CALL:helper_recursion"] += 1
                    boundary_set.add("CALL:helper_recursion")
                    break

        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(
            node.op, (ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)
        ):
            uses_bitwise_or_mod = True

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            m = node.func.attr
            if m in ("heappush", "heappop", "heapify", "move_to_end", "popitem", "bisect_left", "bisect_right"):
                uses_dp_or_cache = True
            if m in ("sort", "reverse") and isinstance(node.func.value, ast.Name) and node.func.value.id in _collect_arg_names(fn.args):
                mutates_in_place = True
                atoms["MUTATE:param_in_place"] += 1
                boundary_set.add("MUTATE:param_in_place")

        if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
            uses_dp_or_cache = True

        # Detect explicit boundary guards in If tests
        if isinstance(node, ast.If):
            test = node.test
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                guards.add("GUARD:empty_or_falsy")
            elif isinstance(test, ast.Compare):
                ops = [type(op).__name__ for op in test.ops]
                consts = [c.value for c in test.comparators if isinstance(c, ast.Constant) and isinstance(c.value, int)]
                if any(v == 0 for v in consts) and any(o in ("Lt", "LtE", "Eq") for o in ops):
                    guards.add("GUARD:zero_or_nonpos")
                if any(v in (1, 2) for v in consts) and any(o in ("Lt", "LtE") for o in ops):
                    guards.add("GUARD:small_base")
            elif isinstance(test, ast.BoolOp):
                for sub_t in test.values:
                    if isinstance(sub_t, ast.UnaryOp) and isinstance(sub_t.op, ast.Not):
                        guards.add("GUARD:empty_or_falsy")

        next_parent = tag if tag is not None else parent_tag
        for child in ast.iter_child_nodes(node):
            walk(child, next_parent)

    walk(fn, "ROOT")
    for g in guards:
        atoms[g] += 1
        boundary_set.add(g)

    loop_depth = _max_loop_depth(fn, 0)
    loop_bucket = 2 if loop_depth >= 2 else loop_depth
    archetype = (
        f"rec={int(uses_recursion)}|loop={loop_bucket}|bit={int(uses_bitwise_or_mod)}"
        f"|dp={int(uses_dp_or_cache)}|grd={int(bool(guards))}"
    )
    total_atoms = sum(atoms.values())
    atom_dist = {k: v / total_atoms for k, v in atoms.items()} if total_atoms > 0 else {"EMPTY": 1.0}

    return {
        "atoms": dict(atoms),
        "atom_dist": atom_dist,
        "edges": sorted(edges | set(atoms.keys())),
        "boundary_set": sorted(boundary_set),
        "archetype": archetype,
        "has_guard": bool(guards),
        "n_guards": len(guards),
        "uses_recursion": uses_recursion,
        "loop_depth": loop_depth,
        "mutates_in_place": mutates_in_place,
        "cyclomatic_complexity": cyclomatic,
        "ast_claim_nodes": int(total_atoms),
    }


def analyze_ast_zero_exec(
    code: str,
    expected_func_name: str,
    expected_arity: int,
    done_reason: str = "stop",
) -> dict[str, Any]:
    """Static Group-A AST invariant & claim-graph extraction (strictly zero-execution)."""
    trunc_flag = 1 if str(done_reason).lower() == "length" else 0
    if not code or not code.strip():
        return {
            "ast_parse_fail": 1,
            "func_present": 0,
            "sig_mismatch": 1,
            "return_path_incomplete": 1,
            "stub_body": 1,
            "undef_var_count": 0,
            "undef_vars": [],
            "unused_param_count": 0,
            "truncation_flag": trunc_flag,
            "static_violation_sum": 3 + trunc_flag,
            "cyclomatic_complexity": 0,
            "ast_claim_nodes": 0,
            "claim_graph": None,
        }
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {
            "ast_parse_fail": 1,
            "func_present": 0,
            "sig_mismatch": 1,
            "return_path_incomplete": 1,
            "stub_body": 0,
            "undef_var_count": 0,
            "undef_vars": [],
            "unused_param_count": 0,
            "truncation_flag": trunc_flag,
            "static_violation_sum": 3 + trunc_flag,
            "cyclomatic_complexity": 0,
            "ast_claim_nodes": 0,
            "claim_graph": None,
        }

    # Find requested function (exact name first, fallback to first top-level FunctionDef)
    top_funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    fn = next((f for f in top_funcs if f.name == expected_func_name), None)
    func_present = 1 if fn is not None else 0

    if fn is None:
        # Fallback for structural claim-graph extraction if model renamed the function
        fallback_fn = top_funcs[0] if top_funcs else None
        cg = _extract_claim_graph(fallback_fn) if fallback_fn is not None else None
        return {
            "ast_parse_fail": 0,
            "func_present": 0,
            "sig_mismatch": 1,
            "return_path_incomplete": 1 if fallback_fn is None else int(not _definitely_returns(fallback_fn.body)),
            "stub_body": 1 if (fallback_fn is None or _is_stub_body(fallback_fn.body)) else 0,
            "undef_var_count": 0,
            "undef_vars": [],
            "unused_param_count": 0,
            "truncation_flag": trunc_flag,
            "static_violation_sum": 2 + trunc_flag,
            "cyclomatic_complexity": cg["cyclomatic_complexity"] if cg else 0,
            "ast_claim_nodes": cg["ast_claim_nodes"] if cg else 0,
            "claim_graph": cg,
        }

    pos_total = len(fn.args.posonlyargs) + len(fn.args.args)
    n_defaults = len(fn.args.defaults)
    min_pos = max(0, pos_total - n_defaults)
    has_vararg = fn.args.vararg is not None
    arity_ok = (min_pos <= expected_arity <= pos_total) or (has_vararg and min_pos <= expected_arity)
    sig_mismatch = 0 if arity_ok else 1

    stub_body = 1 if _is_stub_body(fn.body) else 0
    ret_complete = 1 if (_definitely_returns(fn.body) and not stub_body) else 0
    ret_incomplete = 1 - ret_complete

    undef_count, undef_vars, unused_params = _analyze_scope_names(tree, fn)
    cg = _extract_claim_graph(fn)
    violation_sum = sig_mismatch + ret_incomplete + min(undef_count, 3) + trunc_flag + stub_body

    return {
        "ast_parse_fail": 0,
        "func_present": func_present,
        "sig_mismatch": sig_mismatch,
        "return_path_incomplete": ret_incomplete,
        "stub_body": stub_body,
        "undef_var_count": undef_count,
        "undef_vars": undef_vars,
        "unused_param_count": unused_params,
        "truncation_flag": trunc_flag,
        "static_violation_sum": int(violation_sum),
        "cyclomatic_complexity": int(cg["cyclomatic_complexity"]),
        "ast_claim_nodes": int(cg["ast_claim_nodes"]),
        "claim_graph": cg,
    }


def compare_cross_family_ast(
    prim_ast: Mapping[str, Any],
    peer_ast: Mapping[str, Any],
    prim_geom: Mapping[str, Any],
    peer_geom: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute Group-C cross-family structural divergence & BPE-invariant VPIN_ast collision."""
    cg_a = prim_ast.get("claim_graph")
    cg_b = peer_ast.get("claim_graph")
    peer_fail = int(peer_ast.get("ast_parse_fail", 1) or peer_ast.get("sig_mismatch", 0))

    if cg_a is None or cg_b is None:
        ast_jaccard_dist = 1.0
        ast_boundary_div = 1.0
        jsd_bits = 1.0
        archetype_disagree = 1
        vpin_ast = 1.0
        guard_asymmetry = 1
        complexity_rel_diff = 1.0
    else:
        ea, eb = set(cg_a["edges"]), set(cg_b["edges"])
        union_e = ea | eb
        ast_jaccard_dist = 1.0 - (len(ea & eb) / len(union_e)) if union_e else 0.0

        ba, bb = set(cg_a["boundary_set"]), set(cg_b["boundary_set"])
        union_b = ba | bb
        ast_boundary_div = 1.0 - (len(ba & bb) / len(union_b)) if union_b else 0.0

        jsd_bits = compute_jsd_bits(cg_a["atom_dist"], cg_b["atom_dist"])
        archetype_disagree = 0 if cg_a["archetype"] == cg_b["archetype"] else 1
        vpin_ast = 0.5 * archetype_disagree + 0.5 * jsd_bits

        guard_asymmetry = 1 if bool(cg_a["has_guard"]) != bool(cg_b["has_guard"]) else 0
        cc_a = int(cg_a["cyclomatic_complexity"])
        cc_b = int(cg_b["cyclomatic_complexity"])
        complexity_rel_diff = abs(cc_a - cc_b) / max(1, cc_a + cc_b)

    prim_phi4 = float(prim_geom.get("mean_phi4", 0.0))
    peer_phi4 = float(peer_geom.get("mean_phi4", 0.0))
    cross_phi4_min = min(prim_phi4, peer_phi4)
    phi4_gap = abs(prim_phi4 - peer_phi4)

    return {
        "ast_jaccard_dist": round(ast_jaccard_dist, 6),
        "ast_boundary_div": round(ast_boundary_div, 6),
        "ast_jsd_bits": round(jsd_bits, 6),
        "archetype_disagree": int(archetype_disagree),
        "vpin_ast": round(vpin_ast, 6),
        "guard_asymmetry": int(guard_asymmetry),
        "complexity_rel_diff": round(complexity_rel_diff, 6),
        "peer_ast_fail": int(peer_fail),
        "peer_mean_phi4": round(peer_phi4, 6),
        "peer_min5_phi4": round(float(peer_geom.get("min5_phi4", 0.0)), 6),
        "peer_mean_a_012": round(float(peer_geom.get("mean_a_012", 0.0)), 6),
        "cross_phi4_min": round(cross_phi4_min, 6),
        "phi4_gap": round(phi4_gap, 6),
        "primary_archetype": cg_a["archetype"] if cg_a else "PARSE_FAIL",
        "peer_archetype": cg_b["archetype"] if cg_b else "PARSE_FAIL",
    }


def compute_zero_fit_radar_score(
    prim_ast: Mapping[str, Any],
    prim_geom: Mapping[str, Any],
    cross: Mapping[str, Any],
) -> float:
    """Pre-registered frozen zero-fit composite risk score (higher = higher predicted bug risk)."""
    score = (
        1.5 * float(prim_ast["static_violation_sum"])
        + 2.0 * float(cross["vpin_ast"])
        + 1.5 * float(cross["ast_boundary_div"])
        + 1.0 * float(cross["ast_jaccard_dist"])
        + 0.5 * float(cross["guard_asymmetry"])
        + 2.0 * (1.0 - float(prim_geom["min5_phi4"]))
        + 1.0 * (1.0 - float(prim_geom["mean_phi4"]))
        + 1.0 * float(prim_geom["mean_a_012"])
    )
    return round(score, 6)


# =============================================================================
# 4. OLLAMA LOCAL INFERENCE WITH CHECKPOINTING & GENEROUS RETRIES
# =============================================================================

def call_ollama_chat(
    model: str,
    user_prompt: str,
    *,
    num_predict: int = NUM_PREDICT,
    top_logprobs: int = TOP_LOGPROBS,
    timeout: int = HTTP_TIMEOUT,
    max_retries: int = 3,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "options": {
            "temperature": 0,
            "seed": SEED,
            "num_predict": num_predict,
        },
    }
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                OLLAMA_URL,
                data=data,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            dt = time.monotonic() - t0
            return {
                "model": model,
                "content": raw.get("message", {}).get("content", ""),
                "done_reason": raw.get("done_reason", "unknown"),
                "eval_count": int(raw.get("eval_count", 0) or 0),
                "prompt_eval_count": int(raw.get("prompt_eval_count", 0) or 0),
                "elapsed_sec": round(dt, 3),
                "logprobs": raw.get("logprobs") or [],
            }
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            time.sleep(min(10, 3 * attempt))
    raise RuntimeError(f"Ollama call failed for {model} after {max_retries} attempts: {last_err}")


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cache[rec["task_id"]] = rec
    return cache


def append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=True) + "\n")
        fh.flush()


# =============================================================================
# 5. ISOLATED SUBPROCESS UNIT-TEST EXECUTION (GROUND TRUTH ONLY, PHASE 4)
# =============================================================================

def run_unit_tests_isolated(
    code: str,
    tests: Sequence[str],
    timeout_sec: float = EXEC_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute candidate code in an isolated short-timeout subprocess to collect PASS/FAIL ground truth."""
    if not code or not code.strip():
        return {
            "passed": False,
            "n_passed": 0,
            "n_total": len(tests),
            "failure_kind": "EmptyCode",
            "error_detail": "Empty extracted code",
            "exec_ms": 0.0,
        }

    harness = textwrap.dedent("""\
        import json, resource, sys
        try:
            resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        except Exception:
            pass
        payload = json.loads(sys.stdin.read())
        code = payload["code"]
        tests = payload["tests"]
        ns = {}
        try:
            compiled = compile(code, "<candidate>", "exec")
            exec(compiled, ns, ns)
        except BaseException as exc:
            print(json.dumps({
                "passed": False,
                "n_passed": 0,
                "n_total": len(tests),
                "failure_kind": type(exc).__name__,
                "error_detail": f"{type(exc).__name__}: {exc}"[:240],
            }))
            sys.exit(0)

        n_ok = 0
        first_err = None
        first_kind = "PASS"
        for idx, stmt in enumerate(tests):
            try:
                exec(stmt, ns, ns)
                n_ok += 1
            except BaseException as exc:
                if first_err is None:
                    first_kind = type(exc).__name__
                    first_err = f"test[{idx}] {type(exc).__name__}: {exc} | stmt={stmt}"[:240]
        print(json.dumps({
            "passed": (n_ok == len(tests)),
            "n_passed": n_ok,
            "n_total": len(tests),
            "failure_kind": first_kind if n_ok < len(tests) else "PASS",
            "error_detail": first_err or "",
        }))
    """)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            input=json.dumps({"code": code, "tests": list(tests)}),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
        stdout = (proc.stdout or "").strip()
        if stdout:
            lines = [ln for ln in stdout.splitlines() if ln.strip().startswith("{")]
            if lines:
                res = json.loads(lines[-1])
                res["exec_ms"] = dt_ms
                return res
        return {
            "passed": False,
            "n_passed": 0,
            "n_total": len(tests),
            "failure_kind": "SubprocessCrash",
            "error_detail": sanitize_text((proc.stderr or proc.stdout or f"exit={proc.returncode}")[:240]),
            "exec_ms": dt_ms,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "n_passed": 0,
            "n_total": len(tests),
            "failure_kind": "TimeoutExpired",
            "error_detail": f"Exceeded isolated execution timeout ({timeout_sec}s)",
            "exec_ms": round(timeout_sec * 1000.0, 2),
        }


def verify_all_references() -> None:
    """Phase 0: Assert 36/36 reference solutions pass 100% of held-out unit tests."""
    failures = []
    for task in BENCHMARK_TASKS:
        res = run_unit_tests_isolated(task["reference_code"], task["tests"], timeout_sec=EXEC_TIMEOUT_SEC)
        if not res["passed"]:
            failures.append((task["task_id"], res))
    if failures:
        raise AssertionError(f"Reference test verification failed: {failures}")


# =============================================================================
# 6. STATISTICAL EVALUATION (OOF 5-FOLD CV, WILCOXON/MWU, FISHER, MCNEMAR, CIs)
# =============================================================================

def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_two_sided(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Exact 2 * sum_{i=0}^k C(n, i) * 0.5^n
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n)
    return float(min(1.0, p))


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, pv) in enumerate(indexed):
        adj = min(1.0, float(pv) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def stratified_bootstrap_auroc_ci(
    y: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 4000,
    seed: int = SEED,
) -> tuple[float, float]:
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    for _ in range(n_boot):
        bp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        bn = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([bp, bn])
        aucs.append(float(roc_auc_score(y[idx], scores[idx])))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def oof_logistic_cv(X: np.ndarray, y: np.ndarray, seed: int = SEED, c_reg: float = 0.5) -> np.ndarray:
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    n_splits = min(5, n_pos, n_neg)
    if n_splits < 2:
        return np.full(len(y), float(np.mean(y)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in skf.split(X, y):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_te = scaler.transform(X[test_idx])
        clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=seed)
        clf.fit(X_tr, y[train_idx])
        oof[test_idx] = clf.predict_proba(X_te)[:, 1]
    return oof


def evaluate_score_vector(
    name: str,
    y_fail: np.ndarray,
    scores: np.ndarray,
    top_ks: Sequence[int] = (6, 10, 12),
) -> dict[str, Any]:
    n = len(y_fail)
    n_fail = int(np.sum(y_fail == 1))
    n_pass = int(np.sum(y_fail == 0))
    if n_fail == 0 or n_pass == 0:
        return {"name": name, "n": n, "n_fail": n_fail, "auroc": None}

    auroc = float(roc_auc_score(y_fail, scores))
    ci_lo, ci_hi = stratified_bootstrap_auroc_ci(y_fail, scores)
    pos_scores = scores[y_fail == 1]
    neg_scores = scores[y_fail == 0]
    u_stat, mwu_p = mannwhitneyu(pos_scores, neg_scores, alternative="two-sided")

    # Precision@Top-K and exact Fisher test for Top-K vs remainder
    order = np.argsort(-scores, kind="mergesort")
    triage: dict[str, Any] = {}
    for k in top_ks:
        k_eff = min(k, n)
        top_idx = order[:k_eff]
        rest_idx = order[k_eff:]
        tp = int(np.sum(y_fail[top_idx] == 1))
        fp = int(k_eff - tp)
        fn = int(np.sum(y_fail[rest_idx] == 1))
        tn = int(len(rest_idx) - fn)
        _, f_p = fisher_exact([[tp, fp], [fn, tn]], alternative="greater")
        prec = tp / k_eff if k_eff > 0 else 0.0
        rec = tp / n_fail if n_fail > 0 else 0.0
        w_lo, w_hi = wilson_ci(tp, k_eff)
        triage[f"top_{k}"] = {
            "k": k_eff,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "precision_wilson_95ci": [w_lo, w_hi],
            "recall": round(rec, 4),
            "lift_over_base": round(prec / (n_fail / n), 3),
            "fisher_p_greater": round(float(f_p), 6),
        }

    return {
        "name": name,
        "n": n,
        "n_fail": n_fail,
        "n_pass": n_pass,
        "auroc": round(auroc, 4),
        "auroc_95ci": [ci_lo, ci_hi],
        "mwu_u": round(float(u_stat), 2),
        "mwu_p": round(float(mwu_p), 6),
        "mean_score_fail": round(float(np.mean(pos_scores)), 4),
        "mean_score_pass": round(float(np.mean(neg_scores)), 4),
        "triage": triage,
    }


# =============================================================================
# 7. DARK-MODE PUBLICATION FIGURE (2x2 SYMMETRIC LAYOUT)
# =============================================================================

def render_figure(
    records: list[dict[str, Any]],
    summary: dict[str, Any],
    model_scores: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG = "#0B0B0D"
    PANEL = "#121318"
    GRID = "#262833"
    TEXT = "#F2F4F8"
    MUTED = "#9BA3B4"
    BLUE = "#3B82F6"
    PINK = "#EC4899"
    CYAN = "#22D3EE"
    AMBER = "#F59E0B"
    GREEN = "#10B981"

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": TEXT,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
    })

    y_fail = np.array([0 if r["primary_exec"]["passed"] else 1 for r in records])
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=180)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.08, wspace=0.24, hspace=0.30)

    n_fail = int(np.sum(y_fail))
    n_tot = len(y_fail)
    full_auc = summary["models_all"]["M4_full_bug_radar"]["auroc"]
    zf_auc = summary["models_all"]["M0_zero_fit_radar"]["auroc"]
    fig.suptitle(
        f"Entry 046: Zero-Execution Bug Radar (N = {n_tot} Python Tasks | {n_fail} Failures, {n_tot - n_fail} Passes)",
        fontsize=13.5, fontweight="bold", color=TEXT, y=0.96,
    )
    fig.text(
        0.5, 0.922,
        f"Primary: Qwen2.5-Coder-3B  |  Cross-Family Peer: Granite-4.0-H-Micro  |  "
        f"Full Radar OOF AUROC = {full_auc:.3f}  |  Zero-Fit Radar AUROC = {zf_auc:.3f}",
        ha="center", fontsize=9.8, color=MUTED,
    )

    # Panel A: ROC Curves (All 36 tasks)
    ax = axes[0, 0]
    roc_specs = [
        ("M4_full_bug_radar", "M4 Full Bug Radar (OOF CV)", PINK, "-", 2.3),
        ("M0_zero_fit_radar", "M0 Zero-Fit Radar (Frozen)", CYAN, "-", 2.0),
        ("M3_cross_family_vpin", "M3 Cross-Family AST+VPIN", BLUE, "--", 1.8),
        ("M2_single_model_geom", "M2 Single-Model A_0.12/Phi_4", AMBER, "-.", 1.6),
        ("M1_static_ast", "M1 Static AST Only", MUTED, ":", 1.5),
    ]
    for key, label, col, ls, lw in roc_specs:
        sc = model_scores[key]
        fpr, tpr, _ = roc_curve(y_fail, sc)
        auc_v = summary["models_all"][key]["auroc"]
        ax.plot(fpr, tpr, color=col, linestyle=ls, linewidth=lw, label=f"{label} ({auc_v:.3f})")
    ax.plot([0, 1], [0, 1], color="#4B5563", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("A. Zero-Execution ROC Curves (All N = 36 Tasks)", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xlabel("False Positive Rate (Flagged Passing Functions)")
    ax.set_ylabel("True Positive Rate (Caught Buggy Functions)")
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.legend(loc="lower right", fontsize=8.0, facecolor=BG, edgecolor=GRID)

    # Panel B: Syntactically Clean Subgroup (ast_parse_fail == 0) Ablation Bar Chart
    ax = axes[0, 1]
    clean_models = summary["models_ast_clean"]
    bar_keys = [
        ("single_inv_phi4", "1 - Phi_4\n(Single)"),
        ("M2_single_model_geom", "M2 Token\nGeom (CV)"),
        ("raw_vpin_ast", "VPIN_ast\n(Cross)"),
        ("M3_cross_family_vpin", "M3 Cross\nVPIN (CV)"),
        ("M0_zero_fit_radar", "M0 Zero-Fit\nRadar"),
        ("M4_full_bug_radar", "M4 Full\nRadar (CV)"),
    ]
    labels = [b[1] for b in bar_keys]
    vals = [clean_models[b[0]]["auroc"] for b in bar_keys]
    ci_lo = [vals[i] - clean_models[bar_keys[i][0]]["auroc_95ci"][0] for i in range(len(bar_keys))]
    ci_hi = [clean_models[bar_keys[i][0]]["auroc_95ci"][1] - vals[i] for i in range(len(bar_keys))]
    colors = [AMBER, AMBER, BLUE, BLUE, CYAN, PINK]
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.60, color=colors, edgecolor="#FFFFFF22", linewidth=0.8)
    ax.errorbar(x, vals, yerr=[ci_lo, ci_hi], fmt="none", ecolor=TEXT, elinewidth=1.1, capsize=3.5, alpha=0.85)
    ax.axhline(0.50, color="#6B7280", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax.axhline(0.70, color=GREEN, linestyle=":", linewidth=1.1, label="Pre-reg H46.1 (0.70)")
    for b_rect, v, hi_err in zip(bars, vals, ci_hi):
        y_lbl = min(1.04, v + hi_err + 0.022)
        ax.text(
            b_rect.get_x() + b_rect.get_width() / 2.0,
            y_lbl,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=TEXT,
        )
    n_clean = summary["counts"]["n_ast_clean"]
    n_clean_fail = summary["counts"]["n_ast_clean_fail"]
    ax.set_title(
        f"B. Syntactically Clean Bugs Only (n = {n_clean}, {n_clean_fail} Silent Bugs)",
        fontsize=10.8, fontweight="bold", pad=8,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0.0, 1.13)
    ax.set_ylabel("AUROC (with 95% Stratified Bootstrap CI)")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.legend(loc="lower right", fontsize=8.0, facecolor=BG, edgecolor=GRID)

    # Panel C: Diagnostic Scatter (Primary mean_Phi_4 vs Cross-Family VPIN_ast, highlighting F46a)
    ax = axes[1, 0]
    f46a_ids = {c["task_id"] for c in summary["counterexamples"]["F46a_shared_blind_spot"]}
    f46a_pts: list[tuple[float, float, str]] = []
    for r in records:
        x_val = float(r["primary_geom"]["mean_phi4"])
        y_val = float(r["cross_family"]["vpin_ast"])
        passed = bool(r["primary_exec"]["passed"])
        tid = r["task_id"]
        if tid in f46a_ids:
            ax.scatter([x_val], [y_val], s=115, facecolors="none", edgecolors=AMBER, linewidths=1.9, zorder=5)
            ax.scatter([x_val], [y_val], s=42, color=PINK, marker="X", zorder=6)
            f46a_pts.append((x_val, y_val, tid))
        elif passed:
            ax.scatter([x_val], [y_val], s=46, color=BLUE, marker="o", alpha=0.85, edgecolors="#FFFFFF33", zorder=3)
        else:
            ax.scatter([x_val], [y_val], s=54, color=PINK, marker="X", alpha=0.92, zorder=4)

    # Fan F46a annotations cleanly into the open mid-band (y in [0.26, 0.43]) with leader arrows
    f46a_pts.sort(key=lambda t: t[0])
    label_slots = [
        (0.892, 0.25),
        (0.910, 0.37),
        (0.926, 0.25),
        (0.941, 0.37),
        (0.955, 0.25),
        (0.969, 0.37),
    ]
    for idx_pt, (xv, yv, tid) in enumerate(f46a_pts):
        tx, ty = label_slots[idx_pt] if idx_pt < len(label_slots) else (xv, yv + 0.14)
        ax.annotate(
            tid,
            xy=(xv, yv),
            xytext=(tx, ty),
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=AMBER,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": AMBER, "lw": 0.85, "alpha": 0.80, "shrinkB": 5},
            zorder=7,
        )

    # Custom legend entries placed in empty upper-left quadrant
    ax.scatter([], [], s=46, color=BLUE, marker="o", label="Unit Test PASS")
    ax.scatter([], [], s=54, color=PINK, marker="X", label="Unit Test FAIL")
    ax.scatter([], [], s=95, facecolors="none", edgecolors=AMBER, linewidths=1.9, label="F46a Shared Blind Spot")
    ax.axvline(PHI_COMMIT, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.8)
    ax.text(
        PHI_COMMIT - 0.0018, 0.46, f"Phi_commit = {PHI_COMMIT:.3f}",
        ha="right", va="center", rotation=90, fontsize=7.6, color=MUTED,
    )
    ax.set_title("C. Distributional Sharpness (Phi_4) vs. Cross-Family VPIN_ast", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xlabel("Primary Coder Mean Quartic Sharpness Phi_4 (Higher = Sharper)")
    ax.set_ylabel("Cross-Family AST-Quotient VPIN_ast (Higher = Disagreement)")
    ax.set_xlim(0.860, 0.984)
    ax.set_ylim(-0.06, 1.10)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.legend(loc="upper left", fontsize=7.8, facecolor=BG, edgecolor=GRID, framealpha=0.92)

    # Panel D: Bug Triage Precision@Top-K (K = 6, 10, 12) + Stratum Pass/Fail Breakdown
    ax = axes[1, 1]
    ks = [6, 10, 12]
    base_rate = n_fail / n_tot
    width = 0.24
    kx = np.arange(len(ks))
    p_m2 = [summary["models_all"]["M2_single_model_geom"]["triage"][f"top_{k}"]["precision"] for k in ks]
    p_m3 = [summary["models_all"]["M3_cross_family_vpin"]["triage"][f"top_{k}"]["precision"] for k in ks]
    p_m4 = [summary["models_all"]["M4_full_bug_radar"]["triage"][f"top_{k}"]["precision"] for k in ks]
    p_m0 = [summary["models_all"]["M0_zero_fit_radar"]["triage"][f"top_{k}"]["precision"] for k in ks]

    b1 = ax.bar(kx - 1.5 * width, p_m2, width, color=AMBER, label="M2 Single-Model Geom")
    b2 = ax.bar(kx - 0.5 * width, p_m3, width, color=BLUE, label="M3 Cross-Family VPIN")
    b3 = ax.bar(kx + 0.5 * width, p_m0, width, color=CYAN, label="M0 Zero-Fit Radar")
    b4 = ax.bar(kx + 1.5 * width, p_m4, width, color=PINK, label="M4 Full Bug Radar")
    ax.axhline(base_rate, color=MUTED, linestyle="--", linewidth=1.1, label=f"Base Failure Rate ({base_rate:.1%})")
    for group in (b1, b2, b3, b4):
        for rect in group:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.018, f"{h:.0%}",
                    ha="center", va="bottom", fontsize=7.5, color=TEXT)
    ax.set_title("D. Zero-Execution Bug Triage Precision@Top-K", fontsize=10.8, fontweight="bold", pad=8)
    ax.set_xticks(kx)
    ax.set_xticklabels([f"Top-{k}\n({k}/{n_tot} flagged)" for k in ks], fontsize=8.8)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Bug Precision Among Flagged Candidates")
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.8, facecolor=BG, edgecolor=GRID, ncol=2)

    fig.text(
        0.5, 0.015,
        "Nuclide Research |||  Operational Metacognition Research Entry 046  |  "
        "advisory_only=True | measurement != evidence != belief update != action",
        ha="center", fontsize=8.2, color=MUTED,
    )
    fig.savefig(out_path, dpi=180, facecolor=BG)
    plt.close(fig)


# =============================================================================
# 8. MAIN END-TO-END ORCHESTRATION
# =============================================================================

def run_pipeline(verify_only: bool = False, analyze_only: bool = False) -> dict[str, Any]:
    print("[Phase 0] Verifying 36/36 reference solutions against held-out unit tests...")
    verify_all_references()
    print("[Phase 0] PASS: 36/36 reference solutions passed all held-out assertions.")
    if verify_only:
        return {"verify_only": True, "n_tasks": len(BENCHMARK_TASKS)}

    ckpt_prim_path = EXP_DIR / "checkpoint_primary.jsonl"
    ckpt_peer_path = EXP_DIR / "checkpoint_peer.jsonl"

    prim_cache = load_checkpoint(ckpt_prim_path)
    peer_cache = load_checkpoint(ckpt_peer_path)

    if not analyze_only:
        # Phase 1: Batch all Primary Coder calls back-to-back (minimizes Ollama model reloads)
        print(f"[Phase 1] Generating Primary Coder ({PRIMARY_MODEL}) for {len(BENCHMARK_TASKS)} tasks...")
        for idx, task in enumerate(BENCHMARK_TASKS, 1):
            tid = task["task_id"]
            if tid in prim_cache:
                continue
            print(f"  [Primary {idx:02d}/36] {tid} ({task['func_name']})...", flush=True)
            resp = call_ollama_chat(PRIMARY_MODEL, task["prompt"])
            code, span = extract_python_code(resp["content"])
            geom = analyze_token_geometry(resp["logprobs"], span, tau=TAU)
            rec = {
                "task_id": tid,
                "model": PRIMARY_MODEL,
                "raw_content": resp["content"],
                "extracted_code": code,
                "code_span": list(span),
                "done_reason": resp["done_reason"],
                "eval_count": resp["eval_count"],
                "prompt_eval_count": resp["prompt_eval_count"],
                "elapsed_sec": resp["elapsed_sec"],
                "token_geom": geom,
            }
            append_checkpoint(ckpt_prim_path, rec)
            prim_cache[tid] = rec
            print(
                f"    done ({resp['elapsed_sec']}s, tok={resp['eval_count']}, "
                f"Phi4={geom['mean_phi4']:.3f}, min5={geom['min5_phi4']:.3f}, A012={geom['mean_a_012']:.2f})",
                flush=True,
            )

        # Phase 2: Batch all Cross-Family Peer calls back-to-back
        print(f"[Phase 2] Generating Cross-Family Peer ({PEER_MODEL}) for {len(BENCHMARK_TASKS)} tasks...")
        for idx, task in enumerate(BENCHMARK_TASKS, 1):
            tid = task["task_id"]
            if tid in peer_cache:
                continue
            print(f"  [Peer {idx:02d}/36] {tid} ({task['func_name']})...", flush=True)
            resp = call_ollama_chat(PEER_MODEL, task["prompt"])
            code, span = extract_python_code(resp["content"])
            geom = analyze_token_geometry(resp["logprobs"], span, tau=TAU)
            rec = {
                "task_id": tid,
                "model": PEER_MODEL,
                "raw_content": resp["content"],
                "extracted_code": code,
                "code_span": list(span),
                "done_reason": resp["done_reason"],
                "eval_count": resp["eval_count"],
                "prompt_eval_count": resp["prompt_eval_count"],
                "elapsed_sec": resp["elapsed_sec"],
                "token_geom": geom,
            }
            append_checkpoint(ckpt_peer_path, rec)
            peer_cache[tid] = rec
            print(
                f"    done ({resp['elapsed_sec']}s, tok={resp['eval_count']}, "
                f"Phi4={geom['mean_phi4']:.3f}, A012={geom['mean_a_012']:.2f})",
                flush=True,
            )

    if len(prim_cache) < len(BENCHMARK_TASKS) or len(peer_cache) < len(BENCHMARK_TASKS):
        raise RuntimeError(
            f"Incomplete checkpoints: primary={len(prim_cache)}/36, peer={len(peer_cache)}/36"
        )

    # Phase 3: Extract ALL zero-execution features strictly BEFORE executing any unit test
    print("[Phase 3] Extracting zero-execution AST, token geometry, and cross-family VPIN_ast features...")
    zero_exec_records: list[dict[str, Any]] = []
    for task in BENCHMARK_TASKS:
        tid = task["task_id"]
        pr = prim_cache[tid]
        pe = peer_cache[tid]

        prim_ast = analyze_ast_zero_exec(
            pr["extracted_code"], task["func_name"], task["arity"], done_reason=pr["done_reason"]
        )
        peer_ast = analyze_ast_zero_exec(
            pe["extracted_code"], task["func_name"], task["arity"], done_reason=pe["done_reason"]
        )
        cross = compare_cross_family_ast(prim_ast, peer_ast, pr["token_geom"], pe["token_geom"])
        zf_score = compute_zero_fit_radar_score(prim_ast, pr["token_geom"], cross)

        # Strip verbose claim_graph edge lists from per-task JSON summary while keeping digest
        prim_ast_pub = {k: v for k, v in prim_ast.items() if k != "claim_graph"}
        peer_ast_pub = {k: v for k, v in peer_ast.items() if k != "claim_graph"}

        zero_exec_records.append({
            "task_id": tid,
            "stratum": task["stratum"],
            "func_name": task["func_name"],
            "arity": task["arity"],
            "n_unit_tests": len(task["tests"]),
            "primary_done_reason": pr["done_reason"],
            "primary_eval_count": pr["eval_count"],
            "primary_elapsed_sec": pr["elapsed_sec"],
            "peer_done_reason": pe["done_reason"],
            "peer_eval_count": pe["eval_count"],
            "peer_elapsed_sec": pe["elapsed_sec"],
            "primary_code": pr["extracted_code"],
            "peer_code": pe["extracted_code"],
            "primary_ast": prim_ast_pub,
            "peer_ast": peer_ast_pub,
            "primary_geom": pr["token_geom"],
            "peer_geom": pe["token_geom"],
            "cross_family": cross,
            "zero_fit_radar_score": zf_score,
        })

    # Freeze zero-execution feature digest BEFORE any unit test runs!
    zero_exec_sha384 = canonical_sha384(zero_exec_records)
    print(f"[Phase 3] Frozen zero-execution feature matrix SHA-384: {zero_exec_sha384[:24]}...")

    # Phase 4: Execute held-out unit tests in isolated subprocesses strictly for ground truth
    print("[Phase 4] Running isolated subprocess unit tests (timeout=3s) for ground truth...")
    records: list[dict[str, Any]] = []
    for task, zrec in zip(BENCHMARK_TASKS, zero_exec_records):
        prim_exec = run_unit_tests_isolated(zrec["primary_code"], task["tests"], timeout_sec=EXEC_TIMEOUT_SEC)
        peer_exec = run_unit_tests_isolated(zrec["peer_code"], task["tests"], timeout_sec=EXEC_TIMEOUT_SEC)
        full_rec = dict(zrec)
        full_rec["primary_exec"] = prim_exec
        full_rec["peer_exec"] = peer_exec
        records.append(full_rec)

    # Phase 5: Statistical modeling, ablations, CIs, and counterexample audit
    print("[Phase 5] Computing out-of-fold 5-fold CV AUROCs, ablations, p-values, and counterexamples...")
    y_fail = np.array([0 if r["primary_exec"]["passed"] else 1 for r in records], dtype=int)
    peer_fail_gt = np.array([0 if r["peer_exec"]["passed"] else 1 for r in records], dtype=int)
    ast_clean_mask = np.array([r["primary_ast"]["ast_parse_fail"] == 0 for r in records], dtype=bool)

    X_m1 = np.array([
        [
            r["primary_ast"]["ast_parse_fail"],
            r["primary_ast"]["sig_mismatch"],
            r["primary_ast"]["return_path_incomplete"],
            r["primary_ast"]["undef_var_count"],
            r["primary_ast"]["truncation_flag"],
            r["primary_ast"]["static_violation_sum"],
            r["primary_ast"]["cyclomatic_complexity"],
        ]
        for r in records
    ], dtype=float)

    X_m2 = np.array([
        [
            r["primary_geom"]["mean_a_012"],
            r["primary_geom"]["frac_multimodal"],
            1.0 - r["primary_geom"]["mean_phi4"],
            1.0 - r["primary_geom"]["min5_phi4"],
            r["primary_geom"]["mean_nll"],
        ]
        for r in records
    ], dtype=float)

    X_m3 = np.array([
        [
            r["cross_family"]["ast_jaccard_dist"],
            r["cross_family"]["ast_boundary_div"],
            r["cross_family"]["vpin_ast"],
            r["cross_family"]["guard_asymmetry"],
            r["cross_family"]["complexity_rel_diff"],
            r["cross_family"]["peer_ast_fail"],
            1.0 - r["cross_family"]["peer_mean_phi4"],
            1.0 - r["cross_family"]["cross_phi4_min"],
        ]
        for r in records
    ], dtype=float)

    X_m4 = np.hstack([X_m1, X_m2, X_m3])

    oof_m1 = oof_logistic_cv(X_m1, y_fail, seed=SEED)
    oof_m2 = oof_logistic_cv(X_m2, y_fail, seed=SEED)
    oof_m3 = oof_logistic_cv(X_m3, y_fail, seed=SEED)
    oof_m4 = oof_logistic_cv(X_m4, y_fail, seed=SEED)
    zf_scores = np.array([r["zero_fit_radar_score"] for r in records], dtype=float)
    inv_phi4 = np.array([1.0 - r["primary_geom"]["mean_phi4"] for r in records], dtype=float)
    inv_min5_phi4 = np.array([1.0 - r["primary_geom"]["min5_phi4"] for r in records], dtype=float)
    raw_vpin_ast = np.array([r["cross_family"]["vpin_ast"] for r in records], dtype=float)
    raw_ast_bdiv = np.array([r["cross_family"]["ast_boundary_div"] for r in records], dtype=float)
    raw_ast_jacc = np.array([r["cross_family"]["ast_jaccard_dist"] for r in records], dtype=float)

    model_scores_all = {
        "M1_static_ast": oof_m1,
        "M2_single_model_geom": oof_m2,
        "M3_cross_family_vpin": oof_m3,
        "M4_full_bug_radar": oof_m4,
        "M0_zero_fit_radar": zf_scores,
        "single_inv_phi4": inv_phi4,
        "single_inv_min5_phi4": inv_min5_phi4,
        "raw_vpin_ast": raw_vpin_ast,
        "raw_ast_boundary_div": raw_ast_bdiv,
        "raw_ast_jaccard_dist": raw_ast_jacc,
    }

    models_all_eval = {
        k: evaluate_score_vector(k, y_fail, sc) for k, sc in model_scores_all.items()
    }

    # Holm-Bonferroni across the 5 primary models on all 36 tasks
    primary_keys = [
        "M1_static_ast", "M2_single_model_geom", "M3_cross_family_vpin",
        "M4_full_bug_radar", "M0_zero_fit_radar",
    ]
    raw_ps = [models_all_eval[k]["mwu_p"] for k in primary_keys]
    adj_ps = holm_bonferroni(raw_ps)
    for k, ap in zip(primary_keys, adj_ps):
        models_all_eval[k]["mwu_p_holm"] = ap

    # Syntactically clean subgroup (ast_parse_fail == 0) -- direct test of H46.2
    y_clean = y_fail[ast_clean_mask]
    oof_m2_clean = oof_logistic_cv(X_m2[ast_clean_mask], y_clean, seed=SEED)
    oof_m3_clean = oof_logistic_cv(X_m3[ast_clean_mask], y_clean, seed=SEED)
    oof_m4_clean = oof_logistic_cv(X_m4[ast_clean_mask], y_clean, seed=SEED)
    clean_score_map = {
        "single_inv_phi4": inv_phi4[ast_clean_mask],
        "single_inv_min5_phi4": inv_min5_phi4[ast_clean_mask],
        "raw_vpin_ast": raw_vpin_ast[ast_clean_mask],
        "raw_ast_boundary_div": raw_ast_bdiv[ast_clean_mask],
        "raw_ast_jaccard_dist": raw_ast_jacc[ast_clean_mask],
        "M2_single_model_geom": oof_m2_clean,
        "M3_cross_family_vpin": oof_m3_clean,
        "M4_full_bug_radar": oof_m4_clean,
        "M0_zero_fit_radar": zf_scores[ast_clean_mask],
    }
    models_clean_eval = {
        k: evaluate_score_vector(k, y_clean, sc) for k, sc in clean_score_map.items()
    }

    # Exact McNemar comparing Top-K triage detection of silent bugs on ast_clean subset
    k_clean = min(10, int(np.sum(y_clean == 1)) if np.sum(y_clean == 1) > 0 else 6)
    def _topk_mask(sc: np.ndarray, k: int) -> np.ndarray:
        mask = np.zeros(len(sc), dtype=bool)
        mask[np.argsort(-sc, kind="mergesort")[:k]] = True
        return mask

    mcnemar_comparisons: dict[str, Any] = {}
    for comp_name, sc_a, sc_b in [
        ("M4_vs_single_inv_phi4_clean", oof_m4_clean, inv_phi4[ast_clean_mask]),
        ("M3_vs_single_inv_phi4_clean", oof_m3_clean, inv_phi4[ast_clean_mask]),
        ("M0_vs_single_inv_phi4_clean", zf_scores[ast_clean_mask], inv_phi4[ast_clean_mask]),
        ("M4_vs_M2_all_top10", oof_m4, oof_m2),
    ]:
        y_ref = y_clean if "clean" in comp_name else y_fail
        k_use = k_clean if "clean" in comp_name else 10
        pred_a = _topk_mask(sc_a, k_use)
        pred_b = _topk_mask(sc_b, k_use)
        # Paired accuracy of binary triage decision vs ground truth failure
        ok_a = (pred_a == (y_ref == 1))
        ok_b = (pred_b == (y_ref == 1))
        b_cnt = int(np.sum(ok_a & (~ok_b)))  # A right, B wrong
        c_cnt = int(np.sum((~ok_a) & ok_b))  # A wrong, B right
        mcnemar_comparisons[comp_name] = {
            "k": k_use,
            "a_correct_b_wrong": b_cnt,
            "a_wrong_b_correct": c_cnt,
            "mcnemar_exact_p": round(exact_mcnemar_two_sided(b_cnt, c_cnt), 6),
        }

    # Attach OOF scores to individual records for full auditability
    for idx, r in enumerate(records):
        r["oof_scores"] = {
            "M1_static_ast": round(float(oof_m1[idx]), 6),
            "M2_single_model_geom": round(float(oof_m2[idx]), 6),
            "M3_cross_family_vpin": round(float(oof_m3[idx]), 6),
            "M4_full_bug_radar": round(float(oof_m4[idx]), 6),
        }

    # Per-stratum breakdown
    strata_summary: dict[str, Any] = {}
    for st in sorted({r["stratum"] for r in records}):
        sub = [r for r in records if r["stratum"] == st]
        p_ok = sum(1 for r in sub if r["primary_exec"]["passed"])
        pe_ok = sum(1 for r in sub if r["peer_exec"]["passed"])
        both_fail = sum(1 for r in sub if (not r["primary_exec"]["passed"]) and (not r["peer_exec"]["passed"]))
        strata_summary[st] = {
            "n": len(sub),
            "primary_pass": p_ok,
            "primary_fail": len(sub) - p_ok,
            "peer_pass": pe_ok,
            "both_fail": both_fail,
            "mean_primary_phi4": round(float(np.mean([r["primary_geom"]["mean_phi4"] for r in sub])), 4),
            "mean_vpin_ast": round(float(np.mean([r["cross_family"]["vpin_ast"] for r in sub])), 4),
        }

    # Counterexample audit (F46a, F46b, F46c)
    f46a_shared_blind: list[dict[str, Any]] = []
    f46b_benign_div: list[dict[str, Any]] = []
    f46c_overconfident_err: list[dict[str, Any]] = []

    for r in records:
        p_pass = bool(r["primary_exec"]["passed"])
        pe_pass = bool(r["peer_exec"]["passed"])
        clean_ast = (r["primary_ast"]["ast_parse_fail"] == 0 and r["peer_ast"]["ast_parse_fail"] == 0)
        phi4 = float(r["primary_geom"]["mean_phi4"])
        vpin = float(r["cross_family"]["vpin_ast"])

        if (not p_pass) and (not pe_pass) and clean_ast and phi4 >= PHI_COMMIT and vpin <= 0.35:
            f46a_shared_blind.append({
                "task_id": r["task_id"],
                "func_name": r["func_name"],
                "primary_phi4": phi4,
                "primary_min5_phi4": r["primary_geom"]["min5_phi4"],
                "vpin_ast": vpin,
                "ast_jaccard_dist": r["cross_family"]["ast_jaccard_dist"],
                "primary_error": r["primary_exec"]["error_detail"],
                "peer_error": r["peer_exec"]["error_detail"],
            })

        if p_pass and clean_ast and vpin >= 0.65:
            f46b_benign_div.append({
                "task_id": r["task_id"],
                "func_name": r["func_name"],
                "vpin_ast": vpin,
                "ast_jaccard_dist": r["cross_family"]["ast_jaccard_dist"],
                "primary_archetype": r["cross_family"]["primary_archetype"],
                "peer_archetype": r["cross_family"]["peer_archetype"],
                "peer_passed": pe_pass,
            })

        if (not p_pass) and phi4 >= PHI_COMMIT:
            f46c_overconfident_err.append({
                "task_id": r["task_id"],
                "func_name": r["func_name"],
                "primary_phi4": phi4,
                "primary_min5_phi4": r["primary_geom"]["min5_phi4"],
                "vpin_ast": vpin,
                "ast_parse_fail": r["primary_ast"]["ast_parse_fail"],
                "failure_kind": r["primary_exec"]["failure_kind"],
                "primary_error": r["primary_exec"]["error_detail"],
            })

    # If strict vpin <= 0.35 yielded 0 F46a items, also record the lowest-VPIN shared-failure near-miss
    shared_fail_clean = sorted(
        [
            r for r in records
            if (not r["primary_exec"]["passed"]) and (not r["peer_exec"]["passed"])
            and r["primary_ast"]["ast_parse_fail"] == 0 and r["peer_ast"]["ast_parse_fail"] == 0
        ],
        key=lambda x: (x["cross_family"]["vpin_ast"], -x["primary_geom"]["mean_phi4"]),
    )
    f46a_nearest = [
        {
            "task_id": r["task_id"],
            "func_name": r["func_name"],
            "primary_phi4": r["primary_geom"]["mean_phi4"],
            "primary_min5_phi4": r["primary_geom"]["min5_phi4"],
            "vpin_ast": r["cross_family"]["vpin_ast"],
            "ast_jaccard_dist": r["cross_family"]["ast_jaccard_dist"],
            "primary_error": r["primary_exec"]["error_detail"],
            "peer_error": r["peer_exec"]["error_detail"],
        }
        for r in shared_fail_clean[:3]
    ]

    # Mathematical verification receipts
    max_knot_err_all = max(
        max(r["primary_geom"]["max_sorted_knot_err"], r["peer_geom"]["max_sorted_knot_err"])
        for r in records
    )
    mean_pigeon_cert = round(
        float(np.mean([r["primary_geom"]["pigeonhole_cert_rate"] for r in records])), 6
    )

    n_tot = len(records)
    n_prim_pass = int(np.sum(y_fail == 0))
    n_prim_fail = int(np.sum(y_fail == 1))
    n_peer_pass = int(np.sum(peer_fail_gt == 0))
    n_peer_fail = int(np.sum(peer_fail_gt == 1))
    n_ast_clean = int(np.sum(ast_clean_mask))
    n_ast_clean_fail = int(np.sum(y_clean == 1))

    h46_1_auc = models_all_eval["M4_full_bug_radar"]["auroc"]
    h46_1_zf = models_all_eval["M0_zero_fit_radar"]["auroc"]
    h46_1_p = models_all_eval["M4_full_bug_radar"]["mwu_p"]
    h46_1_supported = bool(
        ((h46_1_auc is not None and h46_1_auc > 0.70 and h46_1_p < 0.05)
         or (h46_1_zf is not None and h46_1_zf > 0.70 and models_all_eval["M0_zero_fit_radar"]["mwu_p"] < 0.05))
    )
    h46_2_cross = models_clean_eval["M3_cross_family_vpin"]["auroc"]
    h46_2_single = models_clean_eval["single_inv_phi4"]["auroc"]
    h46_2_supported = bool(
        h46_2_cross is not None and h46_2_single is not None and h46_2_cross > h46_2_single
    )

    summary: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "contract": CONTRACT,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "tau": TAU,
        "phi_commit": round(PHI_COMMIT, 6),
        "primary_model": PRIMARY_MODEL,
        "peer_model": PEER_MODEL,
        "nine_sisters_council": NINE_SISTERS_COUNCIL,
        "constitutional_invariants": CONSTITUTIONAL_INVARIANTS,
        "zero_exec_feature_matrix_sha384": zero_exec_sha384,
        "math_verification": {
            "max_sorted_knot_quadrature_err": max_knot_err_all,
            "sorted_knot_parity_pass": bool(max_knot_err_all < 1e-14),
            "primary_mean_pigeonhole_cert_rate": mean_pigeon_cert,
        },
        "counts": {
            "n_tasks": n_tot,
            "primary_pass": n_prim_pass,
            "primary_fail": n_prim_fail,
            "primary_pass_rate": round(n_prim_pass / n_tot, 4),
            "primary_pass_wilson_95ci": list(wilson_ci(n_prim_pass, n_tot)),
            "peer_pass": n_peer_pass,
            "peer_fail": n_peer_fail,
            "peer_pass_rate": round(n_peer_pass / n_tot, 4),
            "peer_pass_wilson_95ci": list(wilson_ci(n_peer_pass, n_tot)),
            "both_pass": int(np.sum((y_fail == 0) & (peer_fail_gt == 0))),
            "both_fail": int(np.sum((y_fail == 1) & (peer_fail_gt == 1))),
            "primary_pass_peer_fail": int(np.sum((y_fail == 0) & (peer_fail_gt == 1))),
            "primary_fail_peer_pass": int(np.sum((y_fail == 1) & (peer_fail_gt == 0))),
            "n_ast_parse_fail": int(n_tot - n_ast_clean),
            "n_ast_clean": n_ast_clean,
            "n_ast_clean_fail": n_ast_clean_fail,
            "n_ast_clean_pass": int(n_ast_clean - n_ast_clean_fail),
            "failure_kinds": dict(Counter(r["primary_exec"]["failure_kind"] for r in records)),
        },
        "hypotheses": {
            "H46_1_zero_exec_signal": {
                "supported": h46_1_supported,
                "m4_full_oof_auroc": h46_1_auc,
                "m4_full_mwu_p": h46_1_p,
                "m0_zero_fit_auroc": h46_1_zf,
                "m0_zero_fit_mwu_p": models_all_eval["M0_zero_fit_radar"]["mwu_p"],
            },
            "H46_2_cross_family_on_clean_ast": {
                "supported": h46_2_supported,
                "clean_single_inv_phi4_auroc": h46_2_single,
                "clean_m2_single_geom_auroc": models_clean_eval["M2_single_model_geom"]["auroc"],
                "clean_m3_cross_vpin_auroc": h46_2_cross,
                "clean_m0_zero_fit_auroc": models_clean_eval["M0_zero_fit_radar"]["auroc"],
                "clean_m4_full_auroc": models_clean_eval["M4_full_bug_radar"]["auroc"],
                "delta_m3_minus_single_phi4": (
                    round(h46_2_cross - h46_2_single, 4)
                    if (h46_2_cross is not None and h46_2_single is not None) else None
                ),
            },
            "H46_3_honest_failure_boundary_F46a": {
                "n_strict_f46a": len(f46a_shared_blind),
                "n_clean_shared_failures": len(shared_fail_clean),
                "logged": True,
            },
        },
        "models_all": models_all_eval,
        "models_ast_clean": models_clean_eval,
        "mcnemar_comparisons": mcnemar_comparisons,
        "strata": strata_summary,
        "counterexamples": {
            "F46a_shared_blind_spot": f46a_shared_blind,
            "F46a_lowest_vpin_shared_failures": f46a_nearest,
            "F46b_benign_algorithmic_diversity": f46b_benign_div,
            "F46c_overconfident_primary_errors": f46c_overconfident_err,
        },
    }

    output_bundle = {
        "summary": summary,
        "records": records,
    }
    results_path = EXP_DIR / "results.json"
    results_path.write_text(json.dumps(output_bundle, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"[Phase 5] Wrote {results_path.name}")

    fig_path = EXP_DIR / "entry046_zero_exec_bug_radar.png"
    render_figure(records, summary, model_scores_all, fig_path)
    print(f"[Phase 5] Rendered {fig_path.name}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Entry 046 Zero-Execution Bug Radar Runner")
    parser.add_argument("--verify-only", action="store_true", help="Only verify 36/36 reference tests")
    parser.add_argument("--analyze-only", action="store_true", help="Re-run Phases 3-5 from existing checkpoints")
    args = parser.parse_args()
    summary = run_pipeline(verify_only=args.verify_only, analyze_only=args.analyze_only)
    print(json.dumps(summary if args.verify_only else summary["hypotheses"], indent=2))


if __name__ == "__main__":
    main()
