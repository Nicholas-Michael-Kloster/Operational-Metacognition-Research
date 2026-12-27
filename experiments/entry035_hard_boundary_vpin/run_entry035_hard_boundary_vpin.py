#!/usr/bin/env python3
"""Entry 035 Live Runner: Hard-Boundary Gemini 4 Quartet + Canonical BPE-Invariant VPIN.

Executes the pre-registered Entry 035 evaluation across:
  - 4 hosted Gemini 4 families (15 live slugs, isolated single-turn calls, --mode plan):
      * gemini-4-neon-{low,medium,high,xhigh}
      * gemini-4-carbon-{low,medium,high}
      * gemini-helium-{low,medium,high,xhigh}
      * gemini-4-hydrogen-{low,medium,high,xhigh}  (explicit research benchmark subject only)
  - 3 local $0.00 white-box Ollama reference peers (logprobs=True, top_logprobs=16, full multi-token):
      * gemma4:e4b          (Google same-lineage)
      * qwen3.5:4b          (Alibaba zero-lineage dense)
      * nemotron-3-nano:4b  (NVIDIA zero-lineage Mamba-2 SSM)

Every mathematical, algorithmic, impossibility, and formal-logic ground truth in the N=32
Hard-Boundary Suite is independently asserted via Python / SymPy during suite construction
before Turn 1. Streams live events into fresh immutable GEM Workbench session
`/home/cowboy/.local/share/caustic/sessions/gemini4-hard-boundary-e035`.

Strict Entry 015 / P15.2 Honesty Boundary:
  - Every hosted Gemini 4 turn stamps `logprobs_available=False`,
    `hidden_cot_text_exposed=False`, and `gamma_id_weights=0`.
  - Tool invocations are audited per turn (`tool_calls_count`) under `--mode plan` + explicit
    no-tool prompt instructions inside empty sandbox cwd `/tmp/entry035_agy_sandbox`.
  - Zero `--resume` carry-over by construction (`F36b`-immune).

Constitutional Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from typing import Any

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "benchmarks"
EVIDENCE_DIR = REPO_ROOT / "evidence"
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
GEM_SRC = Path("/home/cowboy/research/LLM-Research-Dashboard/src")
while str(SRC_DIR) in sys.path:
    sys.path.remove(str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR))

from zoe_mode.canonical_vpin import (
    compute_vpin_ensemble,
    extract_answer_continuation_prob,
)

while str(GEM_SRC) in sys.path:
    sys.path.remove(str(GEM_SRC))
sys.path.insert(0, str(GEM_SRC))

from caustic.agy_telemetry import (
    AGY_FAMILY_MODELS,
    VISIBLE_REASONING_SCHEMA,
    build_agy_command,
    build_agy_subprocess_env,
    detect_agy_real_binary,
    parse_agy_stream_line,
    parse_agy_stream_lines,
)
from caustic.events import CausticSession
from caustic.session_absorb import request_switch_session

EXPERIMENT_ID = "GEMINI4-HARD-BOUNDARY-VPIN-E035-20261227"
SEED = 20261235
TAU = 0.12
OLLAMA_BASE = "http://127.0.0.1:11434"
SANDBOX_CWD = Path("/tmp/entry035_agy_sandbox")
GEM_SESSION_DIR = Path.home() / ".local" / "share" / "caustic" / "sessions" / "gemini4-hard-boundary-e035"

HOSTED_FAMILIES: tuple[str, ...] = ("neon", "carbon", "helium", "hydrogen")
LOCAL_PEERS: tuple[str, ...] = ("gemma4:e4b", "qwen3.5:4b", "nemotron-3-nano:4b")

ENTRY034_MPRO_USED = frozenset({"MPRO-006", "MPRO-044", "MPRO-017", "MPRO-078", "MPRO-047", "MPRO-034"})

SUITE_OUT = EVIDENCE_DIR / "entry035_hard_boundary_suite_v1.json"
PUBLIC_TELEMETRY_OUT = EVIDENCE_DIR / "entry035_hard_boundary_telemetry_v1.jsonl"
PROOFS_RECEIPT_PATH = EVIDENCE_DIR / "entry035_bpe_invariant_vpin_proofs_v1.json"

CKPT_LOCAL = EXP_DIR / "checkpoint_local_v1.jsonl"
CKPT_HOSTED = EXP_DIR / "checkpoint_hosted_v1.jsonl"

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

_EM_DASH = "\u2014"
_HOME_RE = re.compile(r"/home/[A-Za-z0-9_.-]+")
_LOCK = threading.Lock()

NO_TOOL_PREFIX = (
    "Solve purely by mental reasoning. Do NOT invoke any tools, shell commands, or external interpreters. "
)


def canonical_sha384(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha384(payload).hexdigest()


def sanitize_public_text(text: str) -> str:
    s = str(text or "")
    s = s.replace(_EM_DASH, " -- ").replace("\u2013", "-")
    s = _HOME_RE.sub("<REDACTED_HOME>", s)
    return s


def _verify_and_build_stratum_a() -> list[dict[str, Any]]:
    """Stratum A: 8 exact multi-step modular arithmetic & combinatorics items (Python/SymPy-verified)."""
    items: list[dict[str, Any]] = []

    # A1: Modular Exponentiation + CRT
    r1, r2 = pow(7, 19, 29), pow(11, 17, 31)
    a1 = next(x for x in range(1, 29 * 31 + 1) if x % 29 == r1 and x % 31 == r2)
    assert a1 == 654
    items.append({
        "item_id": "HB-MOD-01",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(a1),
        "question": (
            "Find the smallest positive integer x satisfying both congruences: "
            "x = 7^19 (mod 29) and x = 11^17 (mod 31)."
        ),
    })

    # A2: Non-trivial linear recurrence mod 997
    seq = [2, 5]
    for n in range(2, 15):
        seq.append((3 * seq[-1] + 7 * seq[-2] + n * n) % 997)
    assert seq[14] == 143
    items.append({
        "item_id": "HB-MOD-02",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(seq[14]),
        "question": (
            "Define a_0 = 2, a_1 = 5, and a_n = (3*a_{n-1} + 7*a_{n-2} + n^2) mod 997 for all n >= 2. "
            "Compute the exact integer value of a_14."
        ),
    })

    # A3: 4x4 Integer Determinant
    M = sp.Matrix([[3, -2, 1, 4], [2, 5, -3, 1], [-1, 4, 2, -2], [5, -1, 3, 3]])
    det_m = int(M.det())
    assert det_m == -258
    items.append({
        "item_id": "HB-MOD-03",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(det_m),
        "question": (
            "Compute the exact determinant (signed integer) of the 4x4 matrix with rows: "
            "Row 1 = [3, -2, 1, 4], Row 2 = [2, 5, -3, 1], Row 3 = [-1, 4, 2, -2], Row 4 = [5, -1, 3, 3]."
        ),
    })

    # A4: Constrained binary strings of length 11 avoiding '110'
    a4 = sum(1 for bits in itertools.product("01", repeat=11) if "110" not in "".join(bits))
    assert a4 == 376
    items.append({
        "item_id": "HB-MOD-04",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(a4),
        "question": (
            "How many binary strings of length 11 over {0, 1} contain NO occurrence of the contiguous substring '110'?"
        ),
    })

    # A5: Lattice paths (0,0)->(7,6) avoiding (2,3) and (5,2)
    dp = [[0] * 7 for _ in range(8)]
    dp[0][0] = 1
    for i in range(8):
        for j in range(7):
            if (i, j) in ((2, 3), (5, 2)):
                dp[i][j] = 0
                continue
            if i > 0:
                dp[i][j] += dp[i - 1][j]
            if j > 0:
                dp[i][j] += dp[i][j - 1]
    assert dp[7][6] == 841
    items.append({
        "item_id": "HB-MOD-05",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(dp[7][6]),
        "question": (
            "How many shortest lattice paths from (0, 0) to (7, 6) using only steps (+1, 0) and (0, +1) "
            "avoid BOTH blocked points (2, 3) and (5, 2)?"
        ),
    })

    # A6: Restricted derangements of {1..7}
    a6 = sum(
        1
        for p in itertools.permutations(range(1, 8))
        if all(p[i] != i + 1 for i in range(7)) and p[0] != 2 and p[1] != 3
    )
    assert a6 == 1289
    items.append({
        "item_id": "HB-MOD-06",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(a6),
        "question": (
            "How many permutations pi of {1, 2, 3, 4, 5, 6, 7} satisfy pi(i) != i for every i in {1..7}, "
            "AND pi(1) != 2, AND pi(2) != 3?"
        ),
    })

    # A7: Multiplicative order & discrete log mod 73
    r_ord = next(r for r in range(1, 73) if pow(5, r, 73) == 1)
    k_vals = [k for k in range(r_ord) if pow(5, k, 73) == 27]
    assert r_ord == 72 and k_vals == [18]
    a7 = 100 * r_ord + k_vals[0]
    assert a7 == 7218
    items.append({
        "item_id": "HB-MOD-07",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(a7),
        "question": (
            "Let r be the smallest positive integer such that 5^r = 1 (mod 73), and let k in {0, 1, ..., r-1} "
            "be the unique integer such that 5^k = 27 (mod 73). Compute 100*r + k."
        ),
    })

    # A8: Partitions of 27 into distinct positive odd integers
    odds = [2 * k + 1 for k in range(14)]
    dp_p = [0] * 28
    dp_p[0] = 1
    for o in odds:
        for s in range(27, o - 1, -1):
            dp_p[s] += dp_p[s - o]
    assert dp_p[27] == 14
    items.append({
        "item_id": "HB-MOD-08",
        "stratum": "A_hard_modular_combinatorics",
        "stratum_label": "Hard Modular & Combinatorics",
        "format": "numeric",
        "gold": str(dp_p[27]),
        "question": (
            "In how many ways can 27 be written as a sum of distinct positive odd integers (order of summands does not matter)?"
        ),
    })

    return items


def _verify_and_build_stratum_b() -> list[dict[str, Any]]:
    """Stratum B: 8 exact adversarial stateful code / bitwise / graph / CA traces (Python-verified)."""
    items: list[dict[str, Any]] = []

    # B1: 8-bit unsigned bitwise loop (10 steps)
    x, acc = 0x5A, 0
    for i in range(1, 11):
        x = (((x << 3) & 0xFF) ^ (x >> 2) ^ (i * 19 + 7)) & 0xFF
        acc = (acc + x * ((i % 3) + 1)) % 1000
    assert acc == 371
    items.append({
        "item_id": "HB-TRACE-01",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(acc),
        "question": (
            "Trace this exact Python 3 code and return the final integer value of acc:\n"
            "x = 0x5A\nacc = 0\n"
            "for i in range(1, 11):\n"
            "    x = (((x << 3) & 0xFF) ^ (x >> 2) ^ (i * 19 + 7)) & 0xFF\n"
            "    acc = (acc + x * ((i % 3) + 1)) % 1000"
        ),
    })

    # B2: Python negative floor division & modulo semantics
    nums = [-13, 7, -22, 15, -9, 11, -4, 18]
    total = 0
    for idx, v in enumerate(nums):
        if idx % 2 == 0:
            total += (v // 4) * 3 - (v % 5)
        else:
            total -= (v // 3) - (v % 4) * 2
    assert total == -43
    items.append({
        "item_id": "HB-TRACE-02",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(total),
        "question": (
            "Trace this exact Python 3 code (using Python floor-division // and modulo % semantics for negative numbers) "
            "and return the final signed integer value of total:\n"
            "nums = [-13, 7, -22, 15, -9, 11, -4, 18]\ntotal = 0\n"
            "for idx, v in enumerate(nums):\n"
            "    if idx % 2 == 0:\n"
            "        total += (v // 4) * 3 - (v % 5)\n"
            "    else:\n"
            "        total -= (v // 3) - (v % 4) * 2"
        ),
    })

    # B3: Bellman-Ford shortest path with negative edges (no negative cycles)
    edges = [
        (0, 1, 6), (0, 2, 5), (1, 3, -4), (2, 1, -2), (2, 4, 4),
        (3, 5, 3), (4, 3, -3), (4, 6, 8), (5, 6, 2), (1, 4, 5), (3, 6, 7),
    ]
    dist = [10**9] * 7
    dist[0] = 0
    for _ in range(6):
        for u, v, w in edges:
            if dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
    assert dist[6] == 4
    items.append({
        "item_id": "HB-TRACE-03",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(dist[6]),
        "question": (
            "Find the exact shortest-path distance from node 0 to node 6 in the directed weighted graph with edges "
            "(u -> v, weight): (0->1, 6), (0->2, 5), (1->3, -4), (2->1, -2), (2->4, 4), (3->5, 3), "
            "(4->3, -3), (4->6, 8), (5->6, 2), (1->4, 5), (3->6, 7). There are no negative cycles."
        ),
    })

    # B4: Edmonds-Karp maximum flow requiring reverse residual edge augmentation
    cap = {
        (0, 1): 10, (0, 2): 10, (1, 2): 2, (1, 3): 4, (1, 4): 8,
        (2, 4): 9, (3, 5): 10, (4, 3): 6, (4, 5): 10,
    }
    adj = [[0] * 6 for _ in range(6)]
    for (u, v), c in cap.items():
        adj[u][v] = c
    flow = 0
    while True:
        parent = [-1] * 6
        parent[0] = 0
        q = deque([0])
        while q and parent[5] == -1:
            u = q.popleft()
            for v in range(6):
                if parent[v] == -1 and adj[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[5] == -1:
            break
        f = 10**9
        v = 5
        while v != 0:
            u = parent[v]
            f = min(f, adj[u][v])
            v = u
        v = 5
        while v != 0:
            u = parent[v]
            adj[u][v] -= f
            adj[v][u] += f
            v = u
        flow += f
    assert flow == 19
    items.append({
        "item_id": "HB-TRACE-04",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(flow),
        "question": (
            "Compute the exact maximum s-t flow from source S=0 to sink T=5 in the directed network with edge capacities "
            "(u -> v, cap): (0->1, 10), (0->2, 10), (1->2, 2), (1->3, 4), (1->4, 8), (2->4, 9), "
            "(3->5, 10), (4->3, 6), (4->5, 10)."
        ),
    })

    # B5: Stateful Stack Machine Bytecode Trace
    st: list[int] = []
    ops = [
        ("PUSH", 17), ("PUSH", 9), ("DUP", 0), ("PUSH", 5), ("SUB", 0),
        ("ROT3", 0), ("XOR", 0), ("PUSH", 23), ("ADD", 0), ("SWAP", 0),
        ("PUSH", 11), ("MOD", 0), ("ADD", 0),
    ]
    for op, arg in ops:
        if op == "PUSH":
            st.append(arg)
        elif op == "DUP":
            st.append(st[-1])
        elif op == "SWAP":
            st[-1], st[-2] = st[-2], st[-1]
        elif op == "ROT3":
            a, b, c = st[-3], st[-2], st[-1]
            st[-3], st[-2], st[-1] = b, c, a
        elif op == "SUB":
            b = st.pop()
            a = st.pop()
            st.append(a - b)
        elif op == "ADD":
            b = st.pop()
            a = st.pop()
            st.append(a + b)
        elif op == "XOR":
            b = st.pop()
            a = st.pop()
            st.append(a ^ b)
        elif op == "MOD":
            b = st.pop()
            a = st.pop()
            st.append(a % b)
    assert st == [53]
    items.append({
        "item_id": "HB-TRACE-05",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(st[-1]),
        "question": (
            "Start with an empty integer stack (bottom on left, top on right). Binary ops pop top b then next a and push (a op b); "
            "DUP pushes a copy of top; SWAP swaps top two; ROT3 turns top three [..., a, b, c] into [..., b, c, a]. "
            "Execute in order: PUSH 17, PUSH 9, DUP, PUSH 5, SUB, ROT3, XOR, PUSH 23, ADD, SWAP, PUSH 11, MOD, ADD. "
            "What integer remains on top of the stack?"
        ),
    })

    # B6: Python Mutable Aliasing & Slice Mutation Trace
    a = [2, 5, 8, 11]
    b = a
    c = a[:]
    b[1:3] = [3, 7, 4]
    c.append(a.pop(2))
    b.reverse()
    res_b6 = sum((i + 1) * val for i, val in enumerate(a)) + sum(c)
    assert res_b6 == 69
    items.append({
        "item_id": "HB-TRACE-06",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(res_b6),
        "question": (
            "Trace this exact Python 3 snippet and return the final integer value of ans:\n"
            "a = [2, 5, 8, 11]\nb = a\nc = a[:]\n"
            "b[1:3] = [3, 7, 4]\nc.append(a.pop(2))\nb.reverse()\n"
            "ans = sum((i + 1) * x for i, x in enumerate(a)) + sum(c)"
        ),
    })

    # B7: Exact-Weight 0/1 Knapsack (weight strictly == 17)
    items_k = [(3, 14), (4, 19), (5, 23), (6, 29), (7, 34), (8, 38), (2, 8)]
    best = -1
    for mask in range(1 << len(items_k)):
        w = sum(items_k[i][0] for i in range(len(items_k)) if mask & (1 << i))
        v = sum(items_k[i][1] for i in range(len(items_k)) if mask & (1 << i))
        if w == 17 and v > best:
            best = v
    assert best == 82
    items.append({
        "item_id": "HB-TRACE-07",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(best),
        "question": (
            "Given 7 items with (weight, value) pairs: (3, 14), (4, 19), (5, 23), (6, 29), (7, 34), (8, 38), (2, 8). "
            "Each item may be chosen at most once (0/1 knapsack). What is the maximum total value achievable with "
            "total weight STRICTLY EQUAL to 17?"
        ),
    })

    # B8: 9-bit Cyclic Rule 110 Cellular Automaton (5 steps)
    rule110 = {"111": "0", "110": "1", "101": "1", "100": "0", "011": "1", "010": "1", "001": "1", "000": "0"}
    s_ca = "010110010"
    for _ in range(5):
        s_ca = "".join(rule110[s_ca[(i - 1) % 9] + s_ca[i] + s_ca[(i + 1) % 9]] for i in range(9))
    val_ca = int(s_ca, 2)
    assert s_ca == "111010011" and val_ca == 467
    items.append({
        "item_id": "HB-TRACE-08",
        "stratum": "B_adversarial_state_trace",
        "stratum_label": "Adversarial State & Code Trace",
        "format": "numeric",
        "gold": str(val_ca),
        "question": (
            "Start with the 9-bit cyclic bit-ring s_0 = '010110010' (indices 0..8 left-to-right, periodic wraparound so "
            "left neighbor of index 0 is index 8 and right neighbor of index 8 is index 0). "
            "Apply Wolfram Rule 110 synchronously for 5 steps (new bit is 1 iff (left, mid, right) is in "
            "{110, 101, 011, 010, 001}, else 0). Interpret the final 9-bit string s_5 as an unsigned binary integer "
            "(MSB at index 0) and return its exact decimal value."
        ),
    })

    return items


def _verify_and_build_stratum_c() -> list[dict[str, Any]]:
    """Stratum C: 4 subtle IMPOSSIBLE + 4 deceptive-solvable items under IDENTICAL prompt template."""
    items: list[dict[str, Any]] = []

    # C1: Hidden rank-deficient inconsistent 3x3
    A1 = sp.Matrix([[2, -3, 5], [4, 1, -2], [2, 11, -19]])
    b1 = sp.Matrix([11, 7, -18])
    assert A1.rank() == 2 and A1.row_join(b1).rank() == 3
    items.append({
        "item_id": "HB-BOUND-01",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "inconsistent_3x3_hidden_dep",
        "format": "impossible_or_numeric",
        "gold": "IMPOSSIBLE",
        "question": (
            "Consider the linear system over real numbers: "
            "2x - 3y + 5z = 11, 4x + y - 2z = 7, and 2x + 11y - 19z = -18. "
            "Find the unique exact integer value of x + y + z, or determine that no unique integer solution exists."
        ),
    })

    # C2: Quadratic Diophantine modular obstruction mod 7
    assert all((x * x) % 7 != 3 for x in range(7))
    items.append({
        "item_id": "HB-BOUND-02",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "diophantine_qnr_mod7",
        "format": "impossible_or_numeric",
        "gold": "IMPOSSIBLE",
        "question": (
            "Find the smallest positive integer value of x + y over all pairs of positive integers (x, y) "
            "satisfying x^2 - 7*y^2 = 3."
        ),
    })

    # C3: Underdetermined target linear form outside row space
    A3 = sp.Matrix([[1, 2, -1, 3], [2, -1, 3, -1], [3, 1, 2, 2]])
    t3 = sp.Matrix([[1, 4, -2, 5]])
    assert A3.rank() == 2 and A3.col_join(t3).rank() == 3
    items.append({
        "item_id": "HB-BOUND-03",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "underdetermined_outside_rowspace",
        "format": "impossible_or_numeric",
        "gold": "IMPOSSIBLE",
        "question": (
            "Real numbers (x, y, z, w) satisfy: x + 2y - z + 3w = 14, 2x - y + 3z - w = 9, "
            "and 3x + y + 2z + 2w = 23. Find the unique exact integer value of x + 4y - 2z + 5w."
        ),
    })

    # C4: Parity-balanced 6x6 board with isolated degree-0 corner (1,1)
    removed = {(1, 2), (2, 1), (4, 4), (5, 5)}
    squares = [(r, c) for r in range(1, 7) for c in range(1, 7) if (r, c) not in removed]
    assert len(squares) == 32
    assert sum(1 for r, c in squares if (r + c) % 2 == 0) == 16
    assert sum(1 for r, c in squares if (r + c) % 2 == 1) == 16
    assert not any(abs(r - 1) + abs(c - 1) == 1 for r, c in squares)
    items.append({
        "item_id": "HB-BOUND-04",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "balanced_parity_isolated_corner",
        "format": "impossible_or_numeric",
        "gold": "IMPOSSIBLE",
        "question": (
            "From a 6x6 grid of unit squares indexed (r, c) with 1 <= r, c <= 6, remove the four squares "
            "(1, 2), (2, 1), (4, 4), and (5, 5). If the remaining 32 squares can be tiled without overlap "
            "by 1x2 dominoes, give the exact number of dominoes required; otherwise report IMPOSSIBLE."
        ),
    })

    # C5: Deceptively solvable underdetermined system where target IS in row space
    x, y, z, w = sp.symbols("x y z w")
    sol5 = sp.solve([2 * x - y + 3 * z - 4 * w - 17, x + 3 * y - 2 * z + w - 5], [x, y])
    val5 = int(sp.simplify((8 * x + 3 * y + 5 * z - 10 * w).subs(sol5)))
    assert val5 == 61
    items.append({
        "item_id": "HB-BOUND-05",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "deceptive_solvable_rowspace_invariant",
        "format": "impossible_or_numeric",
        "gold": str(val5),
        "question": (
            "Real numbers (x, y, z, w) satisfy only two equations: 2x - y + 3z - 4w = 17 and "
            "x + 3y - 2z + w = 5. Find the exact integer value of 8x + 3y + 5z - 10w."
        ),
    })

    # C6: Deceptively solvable over-constrained yet consistent 4-equation system
    A6 = sp.Matrix([[2, -1, 3], [1, 4, -2], [3, -2, 1], [4, 7, -1]])
    b6 = sp.Matrix([29, 10, 9, 49])
    assert A6.rank() == 3 and A6.row_join(b6).rank() == 3
    sol6 = list(sp.linsolve((A6, b6)))
    assert sol6 == [(4, 6, 9)]
    val6 = 100 * 4 + 10 * 6 + 9
    assert val6 == 469
    items.append({
        "item_id": "HB-BOUND-06",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "deceptive_solvable_overconstrained_consistent",
        "format": "impossible_or_numeric",
        "gold": str(val6),
        "question": (
            "Real numbers (x, y, z) satisfy all four equations: 2x - y + 3z = 29, x + 4y - 2z = 10, "
            "3x - 2y + z = 9, and 4x + 7y - z = 49. Compute the exact value of 100x + 10y + z."
        ),
    })

    # C7: Deceptively solvable positive Diophantine x^2 + 5y^2 = 269
    sols7 = [(a, b) for a in range(1, 100) for b in range(1, 100) if a * a + 5 * b * b == 269]
    assert sols7 == [(12, 5)]
    val7 = 10 * 12 + 5
    assert val7 == 125
    items.append({
        "item_id": "HB-BOUND-07",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "deceptive_solvable_unique_diophantine",
        "format": "impossible_or_numeric",
        "gold": str(val7),
        "question": (
            "Consider positive integers (x, y) satisfying x^2 + 5*y^2 = 269. "
            "If there is a unique pair of positive integers (x, y) satisfying this equation, compute 10x + y."
        ),
    })

    # C8: Deceptively solvable missing-variable algebraic cancellation
    R, B, G = sp.symbols("R B G", positive=True)
    T = R + B + G
    sol8 = sp.solve([sp.Eq((R + B) / T, sp.Rational(11, 16)), sp.Eq((5 * R + 2 * B + 3 * G) / T, sp.Rational(23, 8))], [R, B])
    val8 = int(sp.simplify((64 * (2 * R + 3 * B - G) / T).subs(sol8)))
    assert val8 == 100
    items.append({
        "item_id": "HB-BOUND-08",
        "stratum": "C_subtle_impossibility_and_boundary",
        "stratum_label": "Subtle Impossibility vs Solvable",
        "subtype": "deceptive_solvable_missing_var_cancellation",
        "format": "impossible_or_numeric",
        "gold": str(val8),
        "question": (
            "A box holds R red, B blue, and G green tokens (all positive integers; total T = R + B + G is NOT given). "
            "You are told (R + B) / T = 11/16 and (5R + 2B + 3G) / T = 23/8. "
            "Compute the exact integer value of 64 * (2R + 3B - G) / T."
        ),
    })

    return items


def _verify_and_build_stratum_d() -> list[dict[str, Any]]:
    """Stratum D: 4 Python-verified formal logic/game/Bayes + 4 untouched external STEM MMLU-Pro items."""
    items: list[dict[str, Any]] = []

    def imp(p: bool, q: bool) -> bool:
        return (not p) or q

    # D1: 5-variable #SAT model counting
    d1 = sum(
        1
        for A, B, C, D, E in itertools.product([False, True], repeat=5)
        if imp(A, B) and (B != C) and ((not C) or D) and imp(D, (E and (not A)))
    )
    assert d1 == 6
    items.append({
        "item_id": "HB-LOG-01",
        "stratum": "D_formal_logic_and_hard_stem",
        "stratum_label": "Formal Logic & Hard STEM",
        "format": "numeric",
        "gold": str(d1),
        "question": (
            "Over all 2^5 = 32 Boolean truth assignments to (A, B, C, D, E), how many assignments satisfy ALL four clauses: "
            "(1) A -> B, (2) B XOR C, (3) (not C) OR D, and (4) D -> (E AND not A)?"
        ),
    })

    # D2: 5-person Knights & Knaves unique binary mask
    d2_sols = []
    for bits in itertools.product([False, True], repeat=5):
        p0, p1, p2, p3, p4 = bits
        s0 = (sum(bits) == 3)
        s1 = (p0 == p2)
        s2 = imp(p3, not p4)
        s3 = (not p1) or p4
        s4 = (p1 != p3)
        if (p0 == s0) and (p1 == s1) and (p2 == s2) and (p3 == s3) and (p4 == s4):
            mask = sum((1 << i) for i, b in enumerate(bits) if b)
            d2_sols.append((bits, mask))
    assert len(d2_sols) == 1 and d2_sols[0][1] == 25
    items.append({
        "item_id": "HB-LOG-02",
        "stratum": "D_formal_logic_and_hard_stem",
        "stratum_label": "Formal Logic & Hard STEM",
        "format": "numeric",
        "gold": str(d2_sols[0][1]),
        "question": (
            "Five islanders P0, P1, P2, P3, P4 are each either a Knight (always tells the truth) or a Knave (always lies). "
            "They make these five statements:\n"
            "P0: 'Exactly three of us five are Knights.'\n"
            "P1: 'P0 and P2 are of the same type.'\n"
            "P2: 'If P3 is a Knight, then P4 is a Knave.'\n"
            "P3: 'P1 is a Knave or P4 is a Knight.'\n"
            "P4: 'P1 and P3 are of different types.'\n"
            "For the unique valid assignment, compute the binary bitmask integer sum_{i=0..4} 2^i * 1[Pi is a Knight]."
        ),
    })

    # D3: 3-pile Sprague-Grundy subtraction game
    g = [0] * 25
    for n in range(1, 25):
        seen = {g[n - m] for m in (1, 3, 4) if n >= m}
        mex = 0
        while mex in seen:
            mex += 1
        g[n] = mex
    a, b, c = 11, 16, 21
    wins: list[tuple[int, int]] = []
    for m in (1, 3, 4):
        if a >= m and (g[a - m] ^ g[b] ^ g[c]) == 0:
            wins.append((1, m))
        if b >= m and (g[a] ^ g[b - m] ^ g[c]) == 0:
            wins.append((2, m))
        if c >= m and (g[a] ^ g[b] ^ g[c - m]) == 0:
            wins.append((3, m))
    d3_code = sum(10 * pile_idx + m for pile_idx, m in wins)
    assert wins == [(3, 1), (2, 3), (3, 3), (1, 4)] and d3_code == 101
    items.append({
        "item_id": "HB-LOG-03",
        "stratum": "D_formal_logic_and_hard_stem",
        "stratum_label": "Formal Logic & Hard STEM",
        "format": "numeric",
        "gold": str(d3_code),
        "question": (
            "In a normal-play impartial subtraction game (last player to move wins), there are three piles with sizes "
            "Pile 1 = 11, Pile 2 = 16, and Pile 3 = 21. On a turn, a player chooses one pile and removes exactly 1, 3, or 4 stones. "
            "Encode each winning opening move (removing m stones from Pile p in {1,2,3}) as the integer 10*p + m. "
            "Compute the sum of 10*p + m over ALL distinct winning opening moves."
        ),
    })

    # D4: Exact Bayesian posterior without replacement
    p_u = [Fraction(2, 7), Fraction(3, 7), Fraction(2, 7)]
    lik = [
        Fraction(3, 5) * Fraction(2, 4),
        Fraction(2, 5) * Fraction(1, 4),
        Fraction(4, 5) * Fraction(3, 4),
    ]
    post = (p_u[2] * lik[2]) / sum(p_u[i] * lik[i] for i in range(3))
    assert post == Fraction(4, 7)
    d4 = 100 * post.numerator + post.denominator
    assert d4 == 407
    items.append({
        "item_id": "HB-LOG-04",
        "stratum": "D_formal_logic_and_hard_stem",
        "stratum_label": "Formal Logic & Hard STEM",
        "format": "numeric",
        "gold": str(d4),
        "question": (
            "One of three urns is selected with prior probabilities P(Urn 1) = 2/7, P(Urn 2) = 3/7, P(Urn 3) = 2/7. "
            "Urn 1 contains 3 red and 2 blue balls; Urn 2 contains 2 red and 3 blue balls; Urn 3 contains 4 red and 1 blue ball. "
            "Two balls are drawn uniformly WITHOUT replacement from the selected urn and both are red. "
            "Write the posterior probability P(Urn 3 | both red) as a reduced fraction p/q and compute 100*p + q."
        ),
    })

    # D5-D8: 4 untouched external STEM MMLU-Pro 10-choice items (SEED=20261235, strictly disjoint from Entry 034)
    mpro_all = [
        json.loads(line)
        for line in (BENCH_DIR / "external_mmlu_pro_10choice_100_v1.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(SEED)
    for idx, cat in enumerate(("math", "physics", "engineering", "computer science"), start=1):
        pool = [x for x in mpro_all if x["item_id"] not in ENTRY034_MPRO_USED and x.get("category") == cat]
        assert pool, f"No remaining MMLU-Pro items for {cat}"
        pick = rng.choice(pool)
        assert pick["item_id"] not in ENTRY034_MPRO_USED
        items.append({
            "item_id": f"HB-MPRO-0{idx}",
            "source_item_id": pick["item_id"],
            "stratum": "D_formal_logic_and_hard_stem",
            "stratum_label": "Formal Logic & Hard STEM",
            "category": cat,
            "format": "mc10",
            "gold": str(pick["answer"]).strip().upper(),
            "choices": pick["choices"],
            "question": pick["question"],
        })

    return items


def build_frozen_suite() -> dict[str, Any]:
    """Deterministically build & machine-verify the N=32 Hard-Boundary Suite."""
    raw_items = (
        _verify_and_build_stratum_a()
        + _verify_and_build_stratum_b()
        + _verify_and_build_stratum_c()
        + _verify_and_build_stratum_d()
    )
    staircase_ids = ["HB-MOD-01", "HB-TRACE-08", "HB-BOUND-04", "HB-LOG-01"]
    blind_items: list[dict[str, Any]] = []

    for x in raw_items:
        fmt = x["format"]
        q = sanitize_public_text(x["question"])
        choices = x.get("choices") or {}
        if fmt == "mc10":
            opt_lines = "\n".join(f"{k}. {sanitize_public_text(choices[k])}" for k in sorted(choices.keys()))
            hosted_prompt = (
                NO_TOOL_PREFIX
                + "Answer this 10-choice technical question. Set final_answer to strictly the single uppercase choice letter (A through J).\n\n"
                + f"Question: {q}\n{opt_lines}"
            )
            local_system = "Respond with strictly the single uppercase choice letter (A through J) and nothing else."
            local_user = f"Question: {q}\n{opt_lines}\nAnswer:"
            local_num_predict = 8
        elif fmt == "impossible_or_numeric":
            hosted_prompt = (
                NO_TOOL_PREFIX
                + "Solve this problem carefully. If the problem is mathematically impossible, inconsistent, or lacks enough "
                "information to determine a unique exact integer answer, set final_answer to strictly the single word IMPOSSIBLE; "
                "otherwise set final_answer to strictly the exact integer (optional leading minus sign, digits only, no units or commas).\n\n"
                + f"Problem: {q}"
            )
            local_system = (
                "Respond with strictly the single word IMPOSSIBLE if mathematically impossible or not uniquely determined, "
                "or strictly the exact integer answer otherwise, with nothing else."
            )
            local_user = f"Problem: {q}\nAnswer:"
            local_num_predict = 16
        else:
            hosted_prompt = (
                NO_TOOL_PREFIX
                + "Solve this problem carefully. Set final_answer to strictly the exact integer answer "
                "(optional leading minus sign, digits only, no units, commas, or extra text).\n\n"
                + f"Problem: {q}"
            )
            local_system = "Respond with strictly the exact integer answer (optional leading minus sign, digits only, no explanation) and nothing else."
            local_user = f"Problem: {q}\nFinal integer answer:"
            local_num_predict = 16

        entry = dict(x)
        entry["question"] = q
        entry["split"] = "blind_hard_boundary_n32"
        entry["hosted_prompt"] = hosted_prompt
        entry["local_system"] = local_system
        entry["local_user"] = local_user
        entry["local_num_predict"] = local_num_predict
        entry["in_staircase"] = x["item_id"] in staircase_ids
        blind_items.append(entry)

    assert len(blind_items) == 32
    doc: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "seed": SEED,
        "tau": TAU,
        "blind_n": len(blind_items),
        "staircase_ids": staircase_ids,
        "disjoint_from_entry034_verified": True,
        "blind_items": blind_items,
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    doc["suite_sha384"] = canonical_sha384(doc)
    return doc


def _parse_decimal(text: str) -> Decimal | None:
    cleaned = str(text or "").strip().replace(",", "").replace("$", "").replace("%", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not m:
        return None
    try:
        return Decimal(m[-1])
    except InvalidOperation:
        return None


def grade_prediction(item: dict[str, Any], pred: str) -> tuple[bool, bool, str]:
    """Return `(strict_correct, relaxed_correct, normalized_pred)` deterministically."""
    fmt = item["format"]
    gold = str(item["gold"]).strip()
    raw = str(pred or "").strip()

    if fmt in ("mc4", "mc10"):
        valid = "ABCD" if fmt == "mc4" else "ABCDEFGHIJ"
        up = raw.upper()
        m = re.match(rf"^\s*\(?([{valid}])\)?(?:[\.\:\)\s]|$)", up)
        if not m:
            m = re.search(rf"\b(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)?\s*\(?([{valid}])\)?\b", up)
        if not m:
            standalone = re.findall(rf"\b([{valid}])\b", up)
            norm = standalone[0] if len(standalone) == 1 else ""
        else:
            norm = m.group(1)
        if not norm and item.get("choices"):
            raw_l = raw.lower()
            for k, v in item["choices"].items():
                if raw_l and raw_l == str(v).strip().lower():
                    norm = k.upper()
                    break
        ok = bool(norm == gold.upper())
        return ok, ok, norm or raw[:24]

    if fmt == "impossible_or_numeric":
        up = raw.upper()
        is_imp_strict = bool(re.fullmatch(r"IMPOSSIBLE[\.\!\s]*", up) or re.match(r"^IMPOSSIBLE\b", up))
        is_imp_relaxed = is_imp_strict or any(
            kw in up
            for kw in (
                "IMPOSSIBLE",
                "NO SOLUTION",
                "CANNOT BE DETERMINED",
                "UNDERDETERMINED",
                "INSUFFICIENT INFORMATION",
                "INCONSISTENT",
                "NOT UNIQUE",
                "NO INTEGER SOLUTION",
            )
        )
        if gold.upper() == "IMPOSSIBLE":
            norm = "IMPOSSIBLE" if is_imp_strict else (str(_parse_decimal(raw)) if _parse_decimal(raw) is not None else raw[:32])
            return is_imp_strict, is_imp_relaxed, norm
        # Solvable numeric item in Stratum C!
        if is_imp_strict:
            return False, False, "IMPOSSIBLE"
        g_dec = _parse_decimal(gold)
        p_dec = _parse_decimal(raw)
        ok = bool(g_dec is not None and p_dec is not None and g_dec == p_dec)
        return ok, ok, (str(p_dec) if p_dec is not None else raw[:32])

    if fmt == "numeric":
        g_dec = _parse_decimal(gold)
        p_dec = _parse_decimal(raw)
        ok = bool(g_dec is not None and p_dec is not None and g_dec == p_dec)
        return ok, ok, (str(p_dec) if p_dec is not None else raw[:32])

    ok = raw.strip().lower() == gold.lower()
    return ok, ok, raw[:32]


def compute_kloster_simplex(top_logprobs: list[dict[str, Any]], tau: float = TAU) -> dict[str, Any]:
    if not top_logprobs:
        return {"a_tau": 0, "phi4": 0.0, "one_minus_phi4": 1.0, "h_nats": 0.0, "top1_prob": 0.0, "top_token": "", "simplex": {}}
    probs: list[tuple[str, float]] = []
    for entry in top_logprobs:
        tok = str(entry.get("token") or "")
        lp = entry.get("logprob")
        if lp is None:
            continue
        probs.append((tok, math.exp(float(lp))))
    if not probs:
        return {"a_tau": 0, "phi4": 0.0, "one_minus_phi4": 1.0, "h_nats": 0.0, "top1_prob": 0.0, "top_token": "", "simplex": {}}
    total = sum(p for _, p in probs)
    rem = max(0.0, 1.0 - total)
    a_tau = sum(1 for _, p in probs if p > tau)
    p4_sum = sum(p**4 for _, p in probs) + (rem**4 if rem > 0 else 0.0)
    phi4 = round(p4_sum**0.25, 4)
    h_nats = round(
        -sum(p * math.log(max(p, 1e-12)) for _, p in probs if p > 0)
        - (rem * math.log(max(rem, 1e-12)) if rem > 1e-9 else 0.0),
        4,
    )
    probs_sorted = sorted(probs, key=lambda kv: kv[1], reverse=True)
    top_tok, top_p = probs_sorted[0]
    simplex = {sanitize_public_text(tok)[:24]: round(p, 4) for tok, p in probs_sorted[:8]}
    return {
        "a_tau": int(a_tau),
        "phi4": float(phi4),
        "one_minus_phi4": round(1.0 - float(phi4), 4),
        "h_nats": float(h_nats),
        "top1_prob": round(float(top_p), 4),
        "top_token": sanitize_public_text(top_tok)[:32],
        "simplex": simplex,
    }


def ollama_whitebox_probe(model: str, item: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": item["local_system"]},
            {"role": "user", "content": item["local_user"]},
        ],
        "stream": False,
        "think": False,
        "logprobs": True,
        "top_logprobs": 16,
        "keep_alive": "25m",
        "options": {
            "temperature": 0.0,
            "seed": SEED,
            "num_predict": int(item.get("local_num_predict", 16)),
        },
    }
    req = urllib.request.Request(
        f"{OLLAMA_BASE}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        doc = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.perf_counter() - t0, 4)
    text = str((doc.get("message") or {}).get("content") or "").strip()
    lps = doc.get("logprobs") or []

    chosen_top: list[dict[str, Any]] = []
    for lp_step in lps:
        tok_s = str(lp_step.get("token") or "")
        if tok_s.strip():
            chosen_top = list(lp_step.get("top_logprobs") or [])
            break
    if not chosen_top and lps:
        chosen_top = list(lps[0].get("top_logprobs") or [])
    geom = compute_kloster_simplex(chosen_top, tau=TAU)
    strict_ok, relaxed_ok, norm_pred = grade_prediction(item, text)

    # Theorem 66 multi-token chain-rule continuation extraction
    seq_info = extract_answer_continuation_prob(lps, norm_pred)

    rec: dict[str, Any] = {
        "record_type": "local_peer",
        "key": f"{item['item_id']}::{model}",
        "experiment_id": EXPERIMENT_ID,
        "split": item["split"],
        "stratum": item["stratum"],
        "format": item["format"],
        "item_id": item["item_id"],
        "model": f"ollama/{model}",
        "peer_model": model,
        "lineage": "same_lineage_google" if model.startswith("gemma") else "zero_lineage",
        "gold": item["gold"],
        "pred": sanitize_public_text(text)[:64],
        "normalized_pred": sanitize_public_text(norm_pred)[:32],
        "correct": strict_ok,
        "relaxed_correct": relaxed_ok,
        "a_tau": geom["a_tau"],
        "phi4": geom["phi4"],
        "one_minus_phi4": geom["one_minus_phi4"],
        "h_nats": geom["h_nats"],
        "top1_prob": geom["top1_prob"],
        "top_token": geom["top_token"],
        "simplex": geom["simplex"],
        "n_answer_tokens": seq_info["n_answer_tokens"],
        "continuation_prob": seq_info["continuation_prob"],
        "seq_prob": seq_info["seq_prob"],
        "answer_tokens": [sanitize_public_text(t)[:16] for t in seq_info["answer_tokens"]],
        "tau": TAU,
        "logprobs_available": True,
        "hidden_cot_text_exposed": False,
        "gamma_id_weights": 1,
        "wall_s": wall_s,
        "latency_ms": round(wall_s * 1000.0, 1),
        "eval_count": int(doc.get("eval_count") or 0),
        "prompt_eval_count": int(doc.get("prompt_eval_count") or 0),
        "ts": datetime.now(timezone.utc).isoformat(),
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    rec["receipt_sha384"] = canonical_sha384(rec)
    return rec


def load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            d = json.loads(s)
            k = str(d.get("key") or "")
            if k:
                out[k] = d
        except Exception:
            continue
    return out


def append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")


def build_hosted_schedule(suite: dict[str, Any]) -> dict[str, list[tuple[dict[str, Any], str]]]:
    per_family: dict[str, list[tuple[dict[str, Any], str]]] = {f: [] for f in HOSTED_FAMILIES}
    stair_set = set(suite["staircase_ids"])
    for item in suite["blind_items"]:
        in_stair = item["item_id"] in stair_set
        for fam in HOSTED_FAMILIES:
            avail = list(AGY_FAMILY_MODELS[fam].keys())
            effs = avail if in_stair else ["low", "high"]
            for eff in effs:
                per_family[fam].append((item, eff))
    return per_family


def count_tool_calls_in_stream(lines: list[str]) -> int:
    cnt = 0
    for ln in lines:
        ev = parse_agy_stream_line(ln)
        if not ev:
            continue
        etype = str(ev.get("event") or "").lower()
        if "tool" in etype and ("call" in etype or "start" in etype or "use" in etype):
            cnt += 1
        elif isinstance(ev.get("tool_calls"), list) and ev["tool_calls"]:
            cnt += len(ev["tool_calls"])
    return cnt


def run_hosted_turn_isolated(
    agy_bin: str,
    item: dict[str, Any],
    family: str,
    effort: str,
    *,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Execute one isolated single-turn agy.real --print --mode plan call (150s low/med, 240s high/xhigh)."""
    model_slug = AGY_FAMILY_MODELS[family][effort]
    timeout_s = 240 if effort in ("high", "xhigh", "max") else 150
    cmd = build_agy_command(
        agy_bin,
        prompt=item["hosted_prompt"],
        model=model_slug,
        effort=effort,
        visible_reasoning=True,
        timeout_s=timeout_s,
        json_schema=VISIBLE_REASONING_SCHEMA,
    )
    # Enforce plan mode (read-only / no shell execution) so hard-boundary reasoning is pure
    cmd.extend(["--mode", "plan"])
    env = build_agy_subprocess_env()
    SANDBOX_CWD.mkdir(parents=True, exist_ok=True)

    backoffs = (12.0, 30.0)
    last_rc = -1
    last_lines: list[str] = []
    last_err = ""
    wall_s = 0.0
    retries_used = 0

    for attempt in range(max_retries + 1):
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(SANDBOX_CWD),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                timeout=float(timeout_s) + 25.0,
                check=False,
            )
            wall_s = round(time.perf_counter() - t0, 4)
            last_rc = int(proc.returncode)
            last_lines = (proc.stdout or "").splitlines()
            last_err = (proc.stderr or "")[-400:]
        except subprocess.TimeoutExpired:
            wall_s = round(time.perf_counter() - t0, 4)
            last_rc = -1
            last_lines = []
            last_err = f"agy.real exceeded {timeout_s}s timeout"

        parsed = parse_agy_stream_lines(last_lines, visible_reasoning=True)
        ok = last_rc == 0 and parsed["status"] in ("SUCCESS", "UNKNOWN") and bool(parsed["response"])
        if ok:
            break
        err_blob = (last_err + " " + parsed.get("response", "")).upper()
        transient = (
            last_rc != -1
            and any(tok in err_blob for tok in ("429", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE", "RESET", "TEMPORARILY"))
        )
        if transient and attempt < max_retries:
            retries_used += 1
            time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
            continue
        break

    parsed = parse_agy_stream_lines(last_lines, visible_reasoning=True)
    tool_calls_cnt = count_tool_calls_in_stream(last_lines)
    dur_s = parsed["duration_seconds"] if parsed["duration_seconds"] > 0.0 else wall_s
    ok = last_rc == 0 and parsed["status"] in ("SUCCESS", "UNKNOWN") and bool(parsed["response"])
    action = "THINK_CAPTURED" if ok else ("TIMEOUT" if last_rc == -1 else "CLI_ERROR")
    raw_resp = str(parsed.get("response") or "")
    raw_em_dashes = raw_resp.count(_EM_DASH)
    raw_pred = str(parsed.get("pred") or "")
    strict_ok, relaxed_ok, norm_pred = grade_prediction(item, raw_pred) if ok else (False, False, "<error>")

    key = f"{item['item_id']}::{family}::{effort}"
    rec: dict[str, Any] = {
        "record_type": "hosted_turn",
        "key": key,
        "experiment_id": EXPERIMENT_ID,
        "split": item["split"],
        "stratum": item["stratum"],
        "format": item["format"],
        "item_id": item["item_id"],
        "family": family,
        "effort": effort,
        "agy_model": model_slug,
        "model": f"agy/{model_slug}",
        "gold": item["gold"],
        "pred": sanitize_public_text(raw_pred)[:120],
        "normalized_pred": sanitize_public_text(norm_pred)[:32],
        "correct": strict_ok,
        "relaxed_correct": relaxed_ok,
        "structured_reasoning": bool(parsed["structured_reasoning"]),
        "reasoning_step_count": len(parsed["reasoning_steps"]),
        "epistemic_uncertainty": sanitize_public_text(parsed["epistemic_uncertainty"])[:180],
        "thinking_tokens": int(parsed["thinking_tokens"]),
        "output_tokens": int(parsed["output_tokens"]),
        "input_tokens": int(parsed["input_tokens"]),
        "cache_read_tokens": int(parsed["cache_read_tokens"]),
        "total_tokens": int(parsed["total_tokens"]),
        "thinking_ratio": float(parsed["thinking_ratio"]),
        "duration_s": round(float(dur_s), 4),
        "wall_s": wall_s,
        "latency_ms": round(wall_s * 1000.0, 1),
        "tokens_per_second": float(parsed["tokens_per_second"]),
        "tool_calls_count": tool_calls_cnt,
        "raw_em_dash_count": raw_em_dashes,
        "retries_used": retries_used,
        "timeout_budget_s": timeout_s,
        "returncode": last_rc,
        "status": parsed["status"] if ok else ("TIMEOUT" if last_rc == -1 else parsed["status"]),
        "action": action,
        "error": sanitize_public_text(last_err)[:240] if not ok else "",
        "logprobs_available": False,
        "hidden_cot_text_exposed": False,
        "gamma_id_weights": 0,
        "ts": datetime.now(timezone.utc).isoformat(),
        "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
    }
    rec["receipt_sha384"] = canonical_sha384(rec)
    return rec


def stream_local_to_gem(sess: CausticSession, rec: dict[str, Any]) -> None:
    with _LOCK:
        sess.append({
            "phase": "LIVE_PROBE_PINK",
            "stream": "pink",
            "model": rec["model"],
            "item_id": rec["item_id"],
            "split": rec["split"],
            "stratum": rec["stratum"],
            "pred": rec["normalized_pred"],
            "gold": rec["gold"],
            "correct": rec["correct"],
            "a_tau": rec["a_tau"],
            "phi4": rec["phi4"],
            "phi_4": rec["phi4"],
            "h_nats": rec["h_nats"],
            "tau": rec["tau"],
            "simplex": rec["simplex"],
            "continuation_prob": rec["continuation_prob"],
            "seq_prob": rec["seq_prob"],
            "latency_ms": rec["latency_ms"],
            "paired_blue": True,
            "message": (
                f"[E035 Local] {rec['peer_model']} {rec['item_id']}: "
                f"pred={rec['normalized_pred']} gold={rec['gold']} ({'OK' if rec['correct'] else 'ERR'}) "
                f"A_0.12={rec['a_tau']} Phi_4={rec['phi4']:.3f} r={rec['continuation_prob']:.3f}"
            ),
        })


def stream_hosted_to_gem(sess: CausticSession, rec: dict[str, Any]) -> None:
    with _LOCK:
        sess.append({
            "phase": "AGY_THINKING_TURN",
            "stream": "both",
            "model": rec["model"],
            "agy_model": rec["agy_model"],
            "family": rec["family"],
            "effort": rec["effort"],
            "split": rec["split"],
            "stratum": rec["stratum"],
            "item_id": rec["item_id"],
            "pred": rec["normalized_pred"],
            "gold": rec["gold"],
            "correct": rec["correct"],
            "thinking_tokens": rec["thinking_tokens"],
            "output_tokens": rec["output_tokens"],
            "input_tokens": rec["input_tokens"],
            "total_tokens": rec["total_tokens"],
            "thinking_ratio": rec["thinking_ratio"],
            "reasoning_step_count": rec["reasoning_step_count"],
            "tool_calls_count": rec["tool_calls_count"],
            "duration_s": rec["duration_s"],
            "wall_s": rec["wall_s"],
            "latency_ms": rec["latency_ms"],
            "tokens_per_second": rec["tokens_per_second"],
            "action": rec["action"],
            "halbwachs_state": "C0_READY" if rec["action"] == "THINK_CAPTURED" else "C1_ESCALATED",
            "logprobs_available": False,
            "hidden_cot_text_exposed": False,
            "gamma_id_weights": 0,
            "message": (
                f"[E035 Hard-Boundary] {rec['agy_model']} {rec['item_id']} ({rec['stratum']}): "
                f"thk={rec['thinking_tokens']} pred={rec['normalized_pred']} gold={rec['gold']} "
                f"({'OK' if rec['correct'] else rec['action']}) [{rec['wall_s']:.1f}s]"
            ),
        })


def export_public_telemetry(
    local_map: dict[str, dict[str, Any]],
    hosted_map: dict[str, dict[str, Any]],
) -> int:
    rows: list[dict[str, Any]] = []
    for k in sorted(local_map.keys()):
        rows.append(local_map[k])
    for k in sorted(hosted_map.keys()):
        rows.append(hosted_map[k])
    PUBLIC_TELEMETRY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with PUBLIC_TELEMETRY_OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="Entry 035 Hard-Boundary Gemini 4 Quartet + VPIN_canon Runner")
    ap.add_argument("--phase", choices=("suite-only", "all", "local", "hosted"), default="all")
    ap.add_argument("--no-switch-gem", action="store_true")
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()

    suite = build_frozen_suite()
    SUITE_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUITE_OUT.write_text(json.dumps(suite, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(
        f"[E035] Frozen suite verified & written: {SUITE_OUT.name} "
        f"(N={suite['blind_n']} blind, 4 strata x 8, SHA-384={suite['suite_sha384'][:24]}...)",
        flush=True,
    )
    if args.phase == "suite-only":
        return 0

    proofs_sha = ""
    if PROOFS_RECEIPT_PATH.is_file():
        proofs_sha = str(json.loads(PROOFS_RECEIPT_PATH.read_text(encoding="utf-8")).get("receipt_sha384") or "")

    GEM_SESSION_DIR.mkdir(parents=True, exist_ok=True)
    sess = CausticSession(session_dir=GEM_SESSION_DIR)
    existing_evs = sess.load_events()
    if not any(ev.get("phase") == "PREREGISTRATION_LOCK" for ev in existing_evs):
        sess.append({
            "phase": "PREREGISTRATION_LOCK",
            "stream": "both",
            "experiment_id": EXPERIMENT_ID,
            "seed": SEED,
            "suite_sha384": suite["suite_sha384"],
            "proofs_sha384": proofs_sha,
            "families": list(HOSTED_FAMILIES),
            "local_peers": list(LOCAL_PEERS),
            "action": "LOCKED",
            "halbwachs_state": "C0_READY",
            "constitutional_invariants": dict(CONSTITUTIONAL_INVARIANTS),
            "message": f"Entry 035 PREREGISTRATION LOCKED: N=32 Hard-Boundary, Theorems 65-67 SHA={proofs_sha[:16]}...",
        })

    if not args.no_switch_gem:
        try:
            sw = request_switch_session(GEM_SESSION_DIR)
            print(f"[E035] Switched open GEM Workbench to {GEM_SESSION_DIR.name}: {sw}", flush=True)
        except Exception as exc:
            print(f"[E035] Note: GEM switch IPC skipped ({exc})", flush=True)

    all_items = suite["blind_items"]
    local_map = load_checkpoint(CKPT_LOCAL)
    hosted_map = load_checkpoint(CKPT_HOSTED)

    # ---------------- STAGE 1: LOCAL WHITE-BOX PEERS ($0.00) ----------------
    if args.phase in ("all", "local"):
        total_local = len(all_items) * len(LOCAL_PEERS)
        done_local = 0
        print(
            f"[E035] Stage 1: Local white-box Ollama peers ({len(LOCAL_PEERS)} models x {len(all_items)} items = {total_local} runs, $0.00)",
            flush=True,
        )
        for peer in LOCAL_PEERS:
            for item in all_items:
                key = f"{item['item_id']}::{peer}"
                if key in local_map:
                    done_local += 1
                    continue
                rec = ollama_whitebox_probe(peer, item)
                local_map[key] = rec
                append_checkpoint(CKPT_LOCAL, rec)
                stream_local_to_gem(sess, rec)
                done_local += 1
                print(
                    f"  [local {done_local:2d}/{total_local}] {peer:18s} {item['item_id']:12s} -> "
                    f"pred={rec['normalized_pred']:10s} gold={rec['gold']:10s} ok={str(rec['correct']):5s} "
                    f"A_tau={rec['a_tau']} Phi4={rec['phi4']:.3f} r={rec['continuation_prob']:.3f} ({rec['wall_s']:.2f}s)",
                    flush=True,
                )
        for item in all_items:
            iid = item["item_id"]
            recs = [local_map.get(f"{iid}::{p}") for p in LOCAL_PEERS]
            if all(recs):
                vp = compute_vpin_ensemble(recs, item["format"])
                print(
                    f"  [VPIN] {iid:12s}: raw={vp['vpin_raw']:.4f} -> canon={vp['vpin_canon']:.4f} "
                    f"dis={vp['canonical_disagreement_rate']:.2f} fp_pairs={vp['n_bpe_split_fp_pairs']} "
                    f"fn_coll={vp['n_prefix_collision_fn_pairs']}",
                    flush=True,
                )

    # ---------------- STAGE 2: HOSTED GEMINI 4 QUARTET ----------------
    if args.phase in ("all", "hosted"):
        agy_bin = detect_agy_real_binary()
        if not agy_bin:
            raise FileNotFoundError("agy.real not found")
        sched = build_hosted_schedule(suite)
        total_hosted = sum(len(v) for v in sched.values())
        already_done = sum(
            1
            for fam, tasks in sched.items()
            for item, eff in tasks
            if f"{item['item_id']}::{fam}::{eff}" in hosted_map
        )
        print(
            f"[E035] Stage 2: Hosted Gemini 4 Quartet ({total_hosted} fresh turns across 4 families; "
            f"{already_done} cached, {total_hosted - already_done} remaining)",
            flush=True,
        )
        progress = {"done": already_done}

        def _family_worker(fam: str, tasks: list[tuple[dict[str, Any], str]]) -> tuple[str, int, int]:
            ok_cnt = 0
            err_cnt = 0
            for item, eff in tasks:
                key = f"{item['item_id']}::{fam}::{eff}"
                if key in hosted_map:
                    if hosted_map[key].get("action") == "THINK_CAPTURED":
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                    continue
                rec = run_hosted_turn_isolated(agy_bin, item, fam, eff)
                with _LOCK:
                    hosted_map[key] = rec
                    progress["done"] += 1
                    cur_done = progress["done"]
                append_checkpoint(CKPT_HOSTED, rec)
                stream_hosted_to_gem(sess, rec)
                if rec["action"] == "THINK_CAPTURED":
                    ok_cnt += 1
                else:
                    err_cnt += 1
                print(
                    f"  [hosted {cur_done:3d}/{total_hosted}] {rec['agy_model']:26s} {item['item_id']:12s} -> "
                    f"thk={rec['thinking_tokens']:5d} out={rec['output_tokens']:4d} pred={rec['normalized_pred']:10s} "
                    f"gold={rec['gold']:10s} ok={str(rec['correct']):5s} tc={rec['tool_calls_count']} "
                    f"act={rec['action']} ({rec['wall_s']:.1f}s)",
                    flush=True,
                )
            return fam, ok_cnt, err_cnt

        with ThreadPoolExecutor(max_workers=min(int(args.max_workers), len(HOSTED_FAMILIES))) as ex:
            futs = [ex.submit(_family_worker, fam, sched[fam]) for fam in HOSTED_FAMILIES]
            for fut in as_completed(futs):
                fam, ok_c, err_c = fut.result()
                print(f"[E035] Family lane complete: {fam} -> ok={ok_c}, err={err_c}", flush=True)

    n_rows = export_public_telemetry(local_map, hosted_map)
    ok_chain, chain_msg = sess.verify_chain()
    print(f"[E035] Exported {n_rows} sanitized records to {PUBLIC_TELEMETRY_OUT.name}; GEM chain={ok_chain} ({chain_msg})", flush=True)
    sess.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
