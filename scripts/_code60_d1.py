"""Domain 1 (20 tasks): Static Program Analysis & Hard Graph Algorithms (CODE60-001..020)."""
from __future__ import annotations

from typing import Any

DOMAIN = "graph_static_analysis"

TASKS_D1: list[dict[str, Any]] = [
    {
        "id": "CODE60-001",
        "domain": DOMAIN,
        "subdomain": "immediate_dominators",
        "fn_name": "immediate_dominators",
        "signature": "def immediate_dominators(n: int, edges: list[tuple[int, int]], entry: int) -> dict[int, int]:",
        "spec": (
            "Compute immediate dominators in a directed control-flow graph with nodes 0..n-1 and directed edges (u, v) "
            "starting from `entry`. Return a dict mapping every REACHABLE node v (including `entry`) to its immediate dominator "
            "(with `idom[entry] = entry`). Unreachable nodes MUST be omitted from the returned dict. Handle self-loops, parallel edges, "
            "and irreducible loops (multiple loop entries) accurately."
        ),
        "public_examples": [
            {"args": [4, [[0, 1], [0, 2], [1, 3], [2, 3]], 0], "expected": {0: 0, 1: 0, 2: 0, 3: 0}},
            {"args": [3, [[0, 1]], 0], "expected": {0: 0, 1: 0}},
        ],
        "public_probes": [
            [4, [[0, 1], [0, 2], [1, 3], [2, 3]], 0],
            [5, [[0, 1], [1, 2], [2, 1], [0, 2], [2, 3], [1, 3]], 0],
            [4, [[0, 1], [1, 2], [2, 0], [3, 1]], 0],
            [1, [[0, 0]], 0],
            [6, [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [4, 1], [4, 5]], 0],
            [5, [[2, 0], [0, 1], [1, 3], [2, 3], [3, 4], [4, 0]], 2],
            [4, [[0, 1], [0, 1], [1, 2], [2, 2], [1, 3]], 0],
            [5, [[0, 1], [0, 2], [1, 3], [2, 4], [3, 2], [4, 1]], 0],
        ],
        "hidden_tests": [
            {"args": [5, [[0, 1], [1, 2], [2, 1], [0, 2], [2, 3], [1, 3]], 0], "expected": {0: 0, 1: 0, 2: 0, 3: 0}},
            {"args": [6, [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [4, 1], [4, 5]], 0], "expected": {0: 0, 1: 0, 2: 1, 3: 1, 4: 1, 5: 4}},
            {"args": [5, [[2, 0], [0, 1], [1, 3], [2, 3], [3, 4], [4, 0]], 2], "expected": {2: 2, 0: 2, 1: 0, 3: 2, 4: 3}},
            {"args": [5, [[0, 1], [1, 2], [3, 4]], 0], "expected": {0: 0, 1: 0, 2: 1}},
            {"args": [1, [[0, 0]], 0], "expected": {0: 0}},
            {"args": [7, [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 5], [5, 3], [4, 6]], 0], "expected": {0: 0, 1: 0, 2: 0, 3: 0, 4: 3, 5: 4, 6: 4}},
            {"args": [6, [[0, 1], [0, 2], [1, 3], [2, 4], [3, 2], [4, 1], [3, 5], [4, 5]], 0], "expected": {0: 0, 1: 0, 2: 0, 3: 1, 4: 2, 5: 0}},
            {"args": [4, [[0, 1], [0, 1], [1, 1], [1, 2]], 0], "expected": {0: 0, 1: 0, 2: 1}},
        ],
        "reference_code": '''def immediate_dominators(n, edges, entry):
    adj = [set() for _ in range(n)]
    preds = [set() for _ in range(n)]
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n:
            adj[u].add(v)
            preds[v].add(u)
    reach = set()
    stack = [entry]
    while stack:
        u = stack.pop()
        if u in reach:
            continue
        reach.add(u)
        for v in adj[u]:
            if v not in reach:
                stack.append(v)
    dom = {u: set(reach) for u in reach}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for u in reach:
            if u == entry:
                continue
            rpreds = [p for p in preds[u] if p in reach]
            if not rpreds:
                continue
            new_d = set.intersection(*(dom[p] for p in rpreds)) | {u}
            if new_d != dom[u]:
                dom[u] = new_d
                changed = True
    idom = {entry: entry}
    for u in reach:
        if u == entry:
            continue
        strict = dom[u] - {u}
        for d in strict:
            if dom[d] == strict:
                idom[u] = d
                break
    return idom
''',
    },
    {
        "id": "CODE60-002",
        "domain": DOMAIN,
        "subdomain": "dominance_frontiers",
        "fn_name": "dominance_frontiers",
        "signature": "def dominance_frontiers(n: int, edges: list[tuple[int, int]], entry: int) -> dict[int, list[int]]:",
        "spec": (
            "Compute the SSA dominance frontier DF(v) for every node v reachable from `entry` in a directed CFG on 0..n-1. "
            "Node y is in DF(x) iff x dominates a reachable predecessor of y, and x does NOT strictly dominate y (so y can be x itself in a loop). "
            "Return dict mapping each reachable node v to a sorted list of unique nodes in DF(v). Omit unreachable nodes."
        ),
        "public_examples": [
            {"args": [4, [[0, 1], [0, 2], [1, 3], [2, 3]], 0], "expected": {0: [], 1: [3], 2: [3], 3: []}},
            {"args": [3, [[0, 1], [1, 2], [2, 1]], 0], "expected": {0: [], 1: [1], 2: [1]}},
        ],
        "public_probes": [
            [4, [[0, 1], [0, 2], [1, 3], [2, 3]], 0],
            [3, [[0, 1], [1, 2], [2, 1]], 0],
            [5, [[0, 1], [1, 2], [2, 3], [3, 1], [1, 4], [4, 2]], 0],
            [6, [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [4, 1], [4, 5]], 0],
            [4, [[0, 0], [0, 1], [2, 3]], 0],
            [5, [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 1]], 0],
            [3, [[0, 1], [0, 1], [1, 2]], 0],
            [5, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4], [4, 3]], 0],
        ],
        "hidden_tests": [
            {"args": [6, [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [4, 1], [4, 5]], 0], "expected": {0: [], 1: [1], 2: [4], 3: [4], 4: [1], 5: []}},
            {"args": [4, [[0, 0], [0, 1], [2, 3]], 0], "expected": {0: [0], 1: []}},
            {"args": [5, [[0, 1], [0, 2], [1, 3], [2, 3], [3, 4], [4, 1]], 0], "expected": {0: [], 1: [3], 2: [3], 3: [1], 4: [1]}},
            {"args": [5, [[0, 1], [1, 2], [2, 3], [3, 1], [1, 4], [4, 2]], 0], "expected": {0: [], 1: [1], 2: [1], 3: [1], 4: [2]}},
            {"args": [1, [], 0], "expected": {0: []}},
            {"args": [5, [[0, 1], [1, 2], [2, 0], [1, 3], [3, 4], [4, 3]], 0], "expected": {0: [0], 1: [0], 2: [0], 3: [3], 4: [3]}},
            {"args": [4, [[0, 1], [1, 2], [2, 3], [3, 1], [0, 2]], 0], "expected": {0: [], 1: [2], 2: [1], 3: [1]}},
            {"args": [3, [[0, 1], [0, 1], [1, 2]], 0], "expected": {0: [], 1: [], 2: []}},
        ],
        "reference_code": '''def dominance_frontiers(n, edges, entry):
    adj = [set() for _ in range(n)]
    preds = [set() for _ in range(n)]
    for u, v in edges:
        if 0 <= u < n and 0 <= v < n:
            adj[u].add(v)
            preds[v].add(u)
    reach = set()
    st = [entry]
    while st:
        u = st.pop()
        if u in reach:
            continue
        reach.add(u)
        for v in adj[u]:
            if v not in reach:
                st.append(v)
    dom = {u: set(reach) for u in reach}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for u in reach:
            if u == entry:
                continue
            rp = [p for p in preds[u] if p in reach]
            nd = set.intersection(*(dom[p] for p in rp)) | {u}
            if nd != dom[u]:
                dom[u] = nd
                changed = True
    df = {u: set() for u in reach}
    for y in reach:
        for p in preds[y]:
            if p not in reach:
                continue
            for x in dom[p]:
                if not (x in dom[y] and x != y):
                    df[x].add(y)
    return {u: sorted(df[u]) for u in sorted(reach)}
''',
    },
    {
        "id": "CODE60-003",
        "domain": DOMAIN,
        "subdomain": "min_cut_partition",
        "fn_name": "min_st_cut",
        "signature": "def min_st_cut(n: int, edges: list[tuple[int, int, int]], s: int, t: int) -> tuple[int, list[int]]:",
        "spec": (
            "Given a directed network on nodes 0..n-1 with nonnegative integer capacities (u, v, cap) (parallel edges accumulate capacity, "
            "zero-capacity edges carry no flow), compute the maximum s-to-t flow value and the canonical minimum-cardinality s-side cut S "
            "(specifically, the sorted list of nodes reachable from s in the final residual graph via edges with positive residual capacity). "
            "If s == t, return (0, [s])."
        ),
        "public_examples": [
            {"args": [4, [[0, 1, 3], [0, 2, 2], [1, 2, 1], [1, 3, 2], [2, 3, 4]], 0, 3], "expected": [5, [0]]},
            {"args": [3, [[0, 1, 2], [0, 1, 3], [1, 2, 4]], 0, 2], "expected": [4, [0, 1]]},
        ],
        "public_probes": [
            [4, [[0, 1, 3], [0, 2, 2], [1, 2, 1], [1, 3, 2], [2, 3, 4]], 0, 3],
            [3, [[0, 1, 2], [0, 1, 3], [1, 2, 4]], 0, 2],
            [4, [[0, 1, 5], [1, 2, 0], [2, 3, 5]], 0, 3],
            [4, [[0, 1, 10], [0, 2, 10], [1, 2, 1], [1, 3, 10], [2, 3, 10]], 0, 3],
            [3, [[0, 1, 5], [1, 0, 5], [1, 2, 3]], 0, 2],
            [2, [[0, 1, 7]], 0, 0],
            [5, [[0, 1, 4], [1, 2, 2], [2, 4, 4], [0, 3, 3], [3, 2, 3], [3, 4, 1]], 0, 4],
            [4, [[0, 1, 2], [1, 2, 2], [2, 3, 2], [0, 2, 2], [1, 3, 2]], 0, 3],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1, 5], [1, 2, 0], [2, 3, 5]], 0, 3], "expected": [0, [0, 1]]},
            {"args": [4, [[0, 1, 10], [0, 2, 10], [1, 2, 1], [1, 3, 10], [2, 3, 10]], 0, 3], "expected": [20, [0]]},
            {"args": [3, [[0, 1, 5], [1, 0, 5], [1, 2, 3]], 0, 2], "expected": [3, [0, 1]]},
            {"args": [2, [[0, 1, 7]], 0, 0], "expected": [0, [0]]},
            {"args": [5, [[0, 1, 4], [1, 2, 2], [2, 4, 4], [0, 3, 3], [3, 2, 3], [3, 4, 1]], 0, 4], "expected": [5, [0, 1]]},
            {"args": [6, [[0, 1, 16], [0, 2, 13], [1, 2, 10], [2, 1, 4], [1, 3, 12], [3, 2, 9], [2, 4, 14], [4, 3, 7], [3, 5, 20], [4, 5, 4]], 0, 5], "expected": [23, [0, 1, 2, 4]]},
            {"args": [4, [[0, 1, 2], [1, 2, 2], [2, 3, 2], [0, 2, 2], [1, 3, 2]], 0, 3], "expected": [4, [0]]},
            {"args": [3, [[0, 2, 5], [0, 1, 5], [1, 2, 0]], 0, 2], "expected": [5, [0, 1]]},
        ],
        "reference_code": '''from collections import deque

def min_st_cut(n, edges, s, t):
    if s == t:
        return (0, [s])
    cap = [[0] * n for _ in range(n)]
    for u, v, c in edges:
        if c > 0 and u != v:
            cap[u][v] += c
    flow = 0
    while True:
        parent = [-1] * n
        parent[s] = s
        q = deque([s])
        while q and parent[t] == -1:
            u = q.popleft()
            for v in range(n):
                if parent[v] == -1 and cap[u][v] > 0:
                    parent[v] = u
                    q.append(v)
        if parent[t] == -1:
            break
        aug = 10**18
        v = t
        while v != s:
            u = parent[v]
            if cap[u][v] < aug:
                aug = cap[u][v]
            v = u
        v = t
        while v != s:
            u = parent[v]
            cap[u][v] -= aug
            cap[v][u] += aug
            v = u
        flow += aug
    vis = [False] * n
    vis[s] = True
    q = deque([s])
    while q:
        u = q.popleft()
        for v in range(n):
            if not vis[v] and cap[u][v] > 0:
                vis[v] = True
                q.append(v)
    return (flow, [i for i in range(n) if vis[i]])
''',
    },
    {
        "id": "CODE60-004",
        "domain": DOMAIN,
        "subdomain": "negative_cycle_reachability",
        "fn_name": "shortest_paths_with_neg_cycles",
        "signature": "def shortest_paths_with_neg_cycles(n: int, edges: list[tuple[int, int, int]], src: int) -> list[int | str | None]:",
        "spec": (
            "Compute shortest directed path distances from `src` to every node 0..n-1 with integer edge weights (positive, zero, or negative). "
            "Return a list `dist` of length n where `dist[v]` is: `None` if v is unreachable from `src`; the string `'NEG_INF'` if there exists "
            "a walk from `src` to v whose weight can be made arbitrarily negative (i.e. a negative cycle reachable from `src` can reach v); "
            "otherwise the exact integer shortest-path distance. Handle self-loops (including negative self-loops) and parallel edges."
        ),
        "public_examples": [
            {"args": [4, [[0, 1, 2], [1, 2, -5], [2, 1, 1], [2, 3, 4]], 0], "expected": [0, "NEG_INF", "NEG_INF", "NEG_INF"]},
            {"args": [3, [[0, 1, 5], [1, 2, -2]], 0], "expected": [0, 5, 3]},
        ],
        "public_probes": [
            [4, [[0, 1, 2], [1, 2, -5], [2, 1, 1], [2, 3, 4]], 0],
            [4, [[0, 1, 1], [2, 3, -2], [3, 2, -2]], 0],
            [3, [[0, 0, -1], [0, 1, 10]], 0],
            [4, [[0, 1, 0], [1, 2, 0], [2, 1, 0], [2, 3, 5]], 0],
            [5, [[0, 1, 1], [1, 2, -1], [2, 3, -1], [3, 1, 1], [3, 4, 2]], 0],
            [3, [[0, 1, 5], [0, 1, -3], [1, 2, 2]], 0],
            [4, [[0, 1, 3], [1, 2, -4], [2, 1, 4], [2, 3, 1]], 0],
            [2, [[1, 1, -5]], 0],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1, 1], [2, 3, -2], [3, 2, -2]], 0], "expected": [0, 1, None, None]},
            {"args": [3, [[0, 0, -1], [0, 1, 10]], 0], "expected": ["NEG_INF", "NEG_INF", None]},
            {"args": [4, [[0, 1, 0], [1, 2, 0], [2, 1, 0], [2, 3, 5]], 0], "expected": [0, 0, 0, 5]},
            {"args": [5, [[0, 1, 1], [1, 2, -1], [2, 3, -1], [3, 1, 1], [3, 4, 2]], 0], "expected": [0, "NEG_INF", "NEG_INF", "NEG_INF", "NEG_INF"]},
            {"args": [3, [[0, 1, 5], [0, 1, -3], [1, 2, 2]], 0], "expected": [0, -3, -1]},
            {"args": [4, [[0, 1, 3], [1, 2, -4], [2, 1, 4], [2, 3, 1]], 0], "expected": [0, 3, -1, 0]},
            {"args": [2, [[1, 1, -5]], 0], "expected": [0, None]},
            {"args": [5, [[0, 1, 4], [0, 2, 5], [1, 3, -2], [3, 1, 1], [2, 4, 1]], 0], "expected": [0, "NEG_INF", 5, "NEG_INF", 6]},
        ],
        "reference_code": '''from collections import deque

def shortest_paths_with_neg_cycles(n, edges, src):
    INF = 10**30
    dist = [INF] * n
    dist[src] = 0
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            if dist[u] != INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    neg = [False] * n
    q = deque()
    for u, v, w in edges:
        if dist[u] != INF and dist[u] + w < dist[v]:
            if not neg[v]:
                neg[v] = True
                q.append(v)
    while q:
        u = q.popleft()
        for v, _ in adj[u]:
            if not neg[v]:
                neg[v] = True
                q.append(v)
    out = []
    for i in range(n):
        if neg[i]:
            out.append("NEG_INF")
        elif dist[i] == INF:
            out.append(None)
        else:
            out.append(dist[i])
    return out
''',
    },
    {
        "id": "CODE60-005",
        "domain": DOMAIN,
        "subdomain": "two_sat_lex",
        "fn_name": "solve_2sat_lex_min",
        "signature": "def solve_2sat_lex_min(n: int, clauses: list[tuple[int, int]]) -> list[bool] | None:",
        "spec": (
            "Given n Boolean variables 1..n and 2-CNF clauses `(a, b)` where positive k means x_k and negative -k means NOT x_k, "
            "return the lexicographically SMALLEST satisfying assignment `[x_1, ..., x_n]` (with `False < True`), or `None` if unsatisfiable. "
            "Note: standard Tarjan topological order gives A valid solution, NOT necessarily the lexicographically smallest one!"
        ),
        "public_examples": [
            {"args": [2, [[1, 2], [-1, 2]]], "expected": [False, True]},
            {"args": [1, [[1, 1], [-1, -1]]], "expected": None},
        ],
        "public_probes": [
            [2, [[1, 2], [-1, 2]]],
            [3, [[1, 2], [2, 3], [-1, -3]]],
            [3, [[-1, 2], [-2, 3], [-3, -1]]],
            [4, [[1, 2], [-2, 3], [-3, 4], [-4, -2]]],
            [2, [[1, -2], [-1, 2]]],
            [3, [[1, 2], [-1, -2], [2, 3], [-2, -3], [1, 3]]],
            [3, [[-1, -1], [2, 3]]],
            [4, [[1, 3], [-3, 2], [-2, -1], [2, 4]]],
        ],
        "hidden_tests": [
            {"args": [3, [[1, 2], [2, 3], [-1, -3]]], "expected": [False, True, False]},
            {"args": [3, [[-1, 2], [-2, 3], [-3, -1]]], "expected": [False, False, False]},
            {"args": [4, [[1, 2], [-2, 3], [-3, 4], [-4, -2]]], "expected": [True, False, False, False]},
            {"args": [2, [[1, -2], [-1, 2]]], "expected": [False, False]},
            {"args": [3, [[1, 2], [-1, -2], [2, 3], [-2, -3], [1, 3]]], "expected": [True, False, True]},
            {"args": [3, [[1, 2], [-1, 2], [1, -2], [-1, -2]]], "expected": None},
            {"args": [4, [[1, 3], [-3, 2], [-2, -1], [2, 4]]], "expected": [False, True, True, False]},
            {"args": [4, [[1, 2], [3, 4], [-1, -3], [-2, -4], [-1, 4]]], "expected": [False, True, True, False]},
        ],
        "reference_code": '''def solve_2sat_lex_min(n, clauses):
    def check(fixed):
        N = 2 * n
        adj = [[] for _ in range(N)]
        def lit(x):
            return 2 * (x - 1) if x > 0 else 2 * (-x - 1) + 1
        for a, b in clauses:
            la, lb = lit(a), lit(b)
            adj[la ^ 1].append(lb)
            adj[lb ^ 1].append(la)
        for idx, val in enumerate(fixed):
            if val is True:
                adj[2 * idx + 1].append(2 * idx)
            elif val is False:
                adj[2 * idx].append(2 * idx + 1)
        index = [0]
        stack = []
        on_stack = [False] * N
        disc = [-1] * N
        low = [0] * N
        comp = [-1] * N
        cc = [0]
        def dfs(u):
            disc[u] = low[u] = index[0]
            index[0] += 1
            stack.append(u)
            on_stack[u] = True
            for v in adj[u]:
                if disc[v] == -1:
                    dfs(v)
                    low[u] = min(low[u], low[v])
                elif on_stack[v]:
                    low[u] = min(low[u], disc[v])
            if low[u] == disc[u]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    comp[w] = cc[0]
                    if w == u:
                        break
                cc[0] += 1
        for u in range(N):
            if disc[u] == -1:
                dfs(u)
        for i in range(n):
            if comp[2 * i] == comp[2 * i + 1]:
                return False
        return True
    fixed = [None] * n
    if not check(fixed):
        return None
    for i in range(n):
        fixed[i] = False
        if not check(fixed):
            fixed[i] = True
            if not check(fixed):
                return None
    return fixed
''',
    },
    {
        "id": "CODE60-006",
        "domain": DOMAIN,
        "subdomain": "bridges_and_articulations",
        "fn_name": "bridges_and_articulations",
        "signature": "def bridges_and_articulations(n: int, edges: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], list[int]]:",
        "spec": (
            "Given an undirected multigraph on nodes 0..n-1 with edges (u, v) (which may include parallel edges, self-loops, "
            "and disconnected components), return `(bridges, articulations)` where `bridges` is a sorted list of normalized edges "
            "`(min(u,v), max(u,v))` whose removal increases connected components, and `articulations` is a sorted list of articulation vertices. "
            "CRITICAL: parallel edges between u and v are NOT bridges (removing one leaves the other), and self-loops do not affect bridges or articulations!"
        ),
        "public_examples": [
            {"args": [4, [[0, 1], [1, 2], [2, 3]]], "expected": [[[0, 1], [1, 2], [2, 3]], [1, 2]]},
            {"args": [3, [[0, 1], [0, 1], [1, 2]]], "expected": [[[1, 2]], [1]]},
        ],
        "public_probes": [
            [4, [[0, 1], [1, 2], [2, 3]]],
            [3, [[0, 1], [0, 1], [1, 2]]],
            [4, [[0, 1], [1, 2], [2, 0], [1, 1], [2, 3]]],
            [5, [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 2]]],
            [6, [[0, 1], [2, 3], [3, 4], [4, 5], [5, 3]]],
            [2, [[0, 0], [0, 1], [1, 0]]],
            [5, [[0, 1], [0, 2], [0, 3], [0, 4]]],
            [4, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]],
        ],
        "hidden_tests": [
            {"args": [3, [[0, 1], [0, 1], [1, 2]]], "expected": [[[1, 2]], [1]]},
            {"args": [4, [[0, 1], [1, 2], [2, 0], [1, 1], [2, 3]]], "expected": [[[2, 3]], [2]]},
            {"args": [5, [[0, 1], [1, 2], [2, 0], [2, 3], [3, 4], [4, 2]]], "expected": [[], [2]]},
            {"args": [6, [[0, 1], [2, 3], [3, 4], [4, 5], [5, 3]]], "expected": [[[0, 1], [2, 3]], [3]]},
            {"args": [2, [[0, 0], [0, 1], [1, 0]]], "expected": [[], []]},
            {"args": [5, [[0, 1], [0, 2], [0, 3], [0, 4]]], "expected": [[[0, 1], [0, 2], [0, 3], [0, 4]], [0]]},
            {"args": [4, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]], "expected": [[], []]},
            {"args": [4, [[0, 1], [1, 2], [1, 2], [2, 3], [2, 3]]], "expected": [[[0, 1]], [1, 2]]},
        ],
        "reference_code": '''def bridges_and_articulations(n, edges):
    adj = [[] for _ in range(n)]
    eid = 0
    for u, v in edges:
        if u == v:
            continue
        adj[u].append((v, eid))
        adj[v].append((u, eid))
        eid += 1
    disc = [-1] * n
    low = [0] * n
    timer = [0]
    bridges = []
    arts = set()
    def dfs(u, peid):
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        children = 0
        for v, idx in adj[u]:
            if idx == peid:
                continue
            if disc[v] == -1:
                children += 1
                dfs(v, idx)
                low[u] = min(low[u], low[v])
                if low[v] > disc[u]:
                    bridges.append((min(u, v), max(u, v)))
                if peid != -1 and low[v] >= disc[u]:
                    arts.add(u)
            else:
                low[u] = min(low[u], disc[v])
        if peid == -1 and children > 1:
            arts.add(u)
    for i in range(n):
        if disc[i] == -1:
            dfs(i, -1)
    return (sorted(bridges), sorted(arts))
''',
    },
    {
        "id": "CODE60-007",
        "domain": DOMAIN,
        "subdomain": "liveness_dataflow",
        "fn_name": "live_variables",
        "signature": "def live_variables(blocks: dict[str, dict], edges: list[tuple[str, str]]) -> dict[str, tuple[list[str], list[str]]]:",
        "spec": (
            "Compute standard backward dataflow liveness analysis on a CFG of basic blocks. `blocks` maps each block name `b` to "
            "`{'use': list[str], 'def': list[str]}` where `use` is the set of variables read in `b` BEFORE any redefinition in `b` "
            "and `def` is the set of variables defined in `b`. Solve the least fixed point: "
            "`OUT[b] = union_{s in succ(b)} IN[s]` and `IN[b] = use[b] | (OUT[b] - def[b])`. "
            "Return dict mapping every block name `b` in `blocks` to `(sorted(IN[b]), sorted(OUT[b]))`."
        ),
        "public_examples": [
            {
                "args": [{"B0": {"use": ["a"], "def": ["b"]}, "B1": {"use": ["b"], "def": ["c"]}}, [["B0", "B1"]]],
                "expected": {"B0": [["a"], ["b"]], "B1": [["b"], []]},
            }
        ],
        "public_probes": [
            [{"B0": {"use": ["a"], "def": ["b"]}, "B1": {"use": ["b"], "def": ["c"]}}, [["B0", "B1"]]],
            [{"B0": {"use": [], "def": ["x"]}, "B1": {"use": ["x"], "def": ["x", "y"]}, "B2": {"use": ["y"], "def": []}}, [["B0", "B1"], ["B1", "B1"], ["B1", "B2"]]],
            [{"B0": {"use": ["k"], "def": ["x"]}, "B1": {"use": ["x"], "def": ["y"]}, "B2": {"use": ["z"], "def": ["x"]}, "B3": {"use": ["x", "y"], "def": []}}, [["B0", "B1"], ["B0", "B2"], ["B1", "B3"], ["B2", "B3"]]],
            [{"B0": {"use": ["a"], "def": ["a"]}, "B1": {"use": ["a"], "def": []}}, [["B0", "B0"], ["B0", "B1"]]],
            [{"B0": {"use": [], "def": ["a"]}, "B1": {"use": ["a", "b"], "def": ["a"]}}, [["B0", "B1"], ["B1", "B0"]]],
            [{"B0": {"use": ["x"], "def": []}}, []],
            [{"A": {"use": ["u"], "def": ["v"]}, "B": {"use": ["v"], "def": ["u"]}}, [["A", "B"], ["B", "A"]]],
            [{"A": {"use": [], "def": ["x"]}, "B": {"use": ["x"], "def": ["x"]}, "C": {"use": ["x"], "def": []}}, [["A", "B"], ["B", "C"], ["C", "A"]]],
        ],
        "hidden_tests": [
            {
                "args": [{"B0": {"use": [], "def": ["x"]}, "B1": {"use": ["x"], "def": ["x", "y"]}, "B2": {"use": ["y"], "def": []}}, [["B0", "B1"], ["B1", "B1"], ["B1", "B2"]]],
                "expected": {"B0": [[], ["x"]], "B1": [["x"], ["x", "y"]], "B2": [["y"], []]},
            },
            {
                "args": [{"B0": {"use": ["k"], "def": ["x"]}, "B1": {"use": ["x"], "def": ["y"]}, "B2": {"use": ["z"], "def": ["x"]}, "B3": {"use": ["x", "y"], "def": []}}, [["B0", "B1"], ["B0", "B2"], ["B1", "B3"], ["B2", "B3"]]],
                "expected": {"B0": [["k", "y", "z"], ["x", "y", "z"]], "B1": [["x"], ["x", "y"]], "B2": [["y", "z"], ["x", "y"]], "B3": [["x", "y"], []]},
            },
            {
                "args": [{"B0": {"use": ["a"], "def": ["a"]}, "B1": {"use": ["a"], "def": []}}, [["B0", "B0"], ["B0", "B1"]]],
                "expected": {"B0": [["a"], ["a"]], "B1": [["a"], []]},
            },
            {
                "args": [{"B0": {"use": [], "def": ["a"]}, "B1": {"use": ["a", "b"], "def": ["a"]}}, [["B0", "B1"], ["B1", "B0"]]],
                "expected": {"B0": [["b"], ["a", "b"]], "B1": [["a", "b"], ["b"]]},
            },
            {
                "args": [{"A": {"use": ["u"], "def": ["v"]}, "B": {"use": ["v"], "def": ["u"]}}, [["A", "B"], ["B", "A"]]],
                "expected": {"A": [["u"], ["v"]], "B": [["v"], ["u"]]},
            },
            {
                "args": [{"A": {"use": [], "def": ["x"]}, "B": {"use": ["x"], "def": ["x"]}, "C": {"use": ["x"], "def": []}}, [["A", "B"], ["B", "C"], ["C", "A"]]],
                "expected": {"A": [[], ["x"]], "B": [["x"], ["x"]], "C": [["x"], []]},
            },
            {
                "args": [{"B0": {"use": ["x"], "def": []}}, []],
                "expected": {"B0": [["x"], []]},
            },
            {
                "args": [{"B0": {"use": ["a"], "def": ["b"]}, "B1": {"use": ["c"], "def": ["a"]}, "B2": {"use": ["a", "b"], "def": []}}, [["B0", "B1"], ["B1", "B2"]]],
                "expected": {"B0": [["a", "c"], ["b", "c"]], "B1": [["b", "c"], ["a", "b"]], "B2": [["a", "b"], []]},
            },
        ],
        "reference_code": '''def live_variables(blocks, edges):
    succ = {b: set() for b in blocks}
    for u, v in edges:
        if u in succ and v in succ:
            succ[u].add(v)
    use = {b: set(blocks[b].get("use", [])) for b in blocks}
    defn = {b: set(blocks[b].get("def", [])) for b in blocks}
    live_in = {b: set() for b in blocks}
    live_out = {b: set() for b in blocks}
    changed = True
    while changed:
        changed = False
        for b in blocks:
            new_out = set()
            for s in succ[b]:
                new_out |= live_in[s]
            new_in = use[b] | (new_out - defn[b])
            if new_out != live_out[b] or new_in != live_in[b]:
                live_out[b] = new_out
                live_in[b] = new_in
                changed = True
    return {b: (sorted(live_in[b]), sorted(live_out[b])) for b in sorted(blocks)}
''',
    },
    {
        "id": "CODE60-008",
        "domain": DOMAIN,
        "subdomain": "scc_condensation_longest",
        "fn_name": "max_weight_reachable_scc_chain",
        "signature": "def max_weight_reachable_scc_chain(n: int, weights: list[int], edges: list[tuple[int, int]], start: int) -> int:",
        "spec": (
            "Given a directed graph on 0..n-1 where each node has a NONNEGATIVE integer weight `weights[i]`, you start at `start` "
            "and may traverse directed edges arbitrarily many times, collecting each visited node's weight AT MOST ONCE. "
            "Return the maximum total weight collectable along any walk starting at `start`."
        ),
        "public_examples": [
            {"args": [4, [1, 2, 3, 4], [[0, 1], [1, 2], [2, 1], [2, 3]], 0], "expected": 10},
            {"args": [4, [5, 10, 20, 1], [[0, 1], [0, 2], [1, 3]], 0], "expected": 25},
        ],
        "public_probes": [
            [4, [1, 2, 3, 4], [[0, 1], [1, 2], [2, 1], [2, 3]], 0],
            [5, [2, 3, 4, 10, 1], [[0, 1], [1, 2], [2, 0], [1, 3], [2, 4]], 1],
            [6, [1, 5, 2, 8, 3, 4], [[0, 1], [1, 2], [2, 3], [3, 1], [2, 4], [4, 5], [5, 4]], 0],
            [3, [7, 8, 9], [[1, 2], [2, 1]], 0],
            [5, [1, 2, 3, 4, 5], [[0, 1], [1, 2], [0, 3], [3, 4], [2, 4]], 0],
            [4, [0, 0, 5, 0], [[0, 1], [1, 0], [1, 2], [2, 3]], 0],
            [5, [10, 1, 1, 1, 20], [[0, 1], [1, 2], [2, 3], [3, 1], [0, 4]], 0],
            [1, [42], [[0, 0]], 0],
        ],
        "hidden_tests": [
            {"args": [5, [2, 3, 4, 10, 1], [[0, 1], [1, 2], [2, 0], [1, 3], [2, 4]], 1], "expected": 19},
            {"args": [6, [1, 5, 2, 8, 3, 4], [[0, 1], [1, 2], [2, 3], [3, 1], [2, 4], [4, 5], [5, 4]], 0], "expected": 23},
            {"args": [3, [7, 8, 9], [[1, 2], [2, 1]], 0], "expected": 7},
            {"args": [5, [1, 2, 3, 4, 5], [[0, 1], [1, 2], [0, 3], [3, 4], [2, 4]], 0], "expected": 11},
            {"args": [4, [0, 0, 5, 0], [[0, 1], [1, 0], [1, 2], [2, 3]], 0], "expected": 5},
            {"args": [5, [10, 1, 1, 1, 20], [[0, 1], [1, 2], [2, 3], [3, 1], [0, 4]], 0], "expected": 30},
            {"args": [1, [42], [[0, 0]], 0], "expected": 42},
            {"args": [6, [3, 4, 5, 6, 7, 8], [[0, 1], [1, 0], [1, 2], [2, 3], [3, 2], [0, 4], [4, 5], [5, 4], [3, 5]], 0], "expected": 33},
        ],
        "reference_code": '''def max_weight_reachable_scc_chain(n, weights, edges, start):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = [0]
    disc = [-1] * n
    low = [0] * n
    st = []
    on = [False] * n
    comp = [-1] * n
    c_w = []
    def dfs(u):
        disc[u] = low[u] = index[0]
        index[0] += 1
        st.append(u)
        on[u] = True
        for v in adj[u]:
            if disc[v] == -1:
                dfs(v)
                low[u] = min(low[u], low[v])
            elif on[v]:
                low[u] = min(low[u], disc[v])
        if low[u] == disc[u]:
            cid = len(c_w)
            tot = 0
            while True:
                w = st.pop()
                on[w] = False
                comp[w] = cid
                tot += weights[w]
                if w == u:
                    break
            c_w.append(tot)
    for i in range(n):
        if disc[i] == -1:
            dfs(i)
    m = len(c_w)
    cadj = [set() for _ in range(m)]
    for u, v in edges:
        cu, cv = comp[u], comp[v]
        if cu != cv:
            cadj[cu].add(cv)
    memo = {}
    def best(c):
        if c in memo:
            return memo[c]
        mx = 0
        for nxt in cadj[c]:
            mx = max(mx, best(nxt))
        memo[c] = c_w[c] + mx
        return memo[c]
    return best(comp[start])
''',
    },
    {
        "id": "CODE60-009",
        "domain": DOMAIN,
        "subdomain": "lex_eulerian_path",
        "fn_name": "lex_smallest_eulerian_trail",
        "signature": "def lex_smallest_eulerian_trail(edges: list[tuple[str, str]]) -> list[str] | None:",
        "spec": (
            "Given a directed multigraph specified by a non-empty list of directed edges `(u, v)` between string nodes, "
            "find the lexicographically SMALLEST Eulerian trail (a sequence of `len(edges) + 1` nodes using EVERY edge exactly once, "
            "handling duplicate edges). If multiple valid starting nodes yield Eulerian trails (e.g. an Eulerian circuit), pick the "
            "lexicographically smallest starting node; if an odd-degree start node exists (`out - in == 1`), it is forced. Return `None` if no Eulerian trail exists."
        ),
        "public_examples": [
            {"args": [[["B", "C"], ["A", "B"], ["C", "A"]]], "expected": ["A", "B", "C", "A"]},
            {"args": [[["A", "B"], ["C", "D"]]], "expected": None},
        ],
        "public_probes": [
            [[["B", "C"], ["A", "B"], ["C", "A"]]],
            [[["A", "B"], ["C", "D"]]],
            [[["A", "C"], ["A", "B"], ["B", "A"]]],
            [[["A", "B"], ["B", "A"], ["A", "B"], ["B", "C"]]],
            [[["JFK", "KUL"], ["JFK", "NRT"], ["NRT", "JFK"]]],
            [[["A", "A"], ["A", "B"], ["B", "A"]]],
            [[["A", "B"], ["B", "C"], ["A", "D"]]],
            [[["C", "A"], ["A", "B"], ["B", "C"], ["A", "D"], ["D", "A"]]],
        ],
        "hidden_tests": [
            {"args": [[["A", "C"], ["A", "B"], ["B", "A"]]], "expected": ["A", "B", "A", "C"]},
            {"args": [[["A", "B"], ["B", "A"], ["A", "B"], ["B", "C"]]], "expected": ["A", "B", "A", "B", "C"]},
            {"args": [[["JFK", "KUL"], ["JFK", "NRT"], ["NRT", "JFK"]]], "expected": ["JFK", "NRT", "JFK", "KUL"]},
            {"args": [[["A", "A"], ["A", "B"], ["B", "A"]]], "expected": ["A", "A", "B", "A"]},
            {"args": [[["A", "B"], ["B", "C"], ["A", "D"]]], "expected": None},
            {"args": [[["C", "A"], ["A", "B"], ["B", "C"], ["A", "D"], ["D", "A"]]], "expected": ["A", "B", "C", "A", "D", "A"]},
            {"args": [[["A", "B"], ["B", "A"], ["C", "D"], ["D", "C"]]], "expected": None},
            {"args": [[["B", "A"], ["A", "B"], ["B", "C"], ["C", "B"]]], "expected": ["A", "B", "C", "B", "A"]},
        ],
        "reference_code": '''from collections import defaultdict
import heapq

def lex_smallest_eulerian_trail(edges):
    if not edges:
        return None
    adj = defaultdict(list)
    indeg = defaultdict(int)
    outdeg = defaultdict(int)
    nodes = set()
    for u, v in edges:
        heapq.heappush(adj[u], v)
        outdeg[u] += 1
        indeg[v] += 1
        nodes.add(u)
        nodes.add(v)
    starts = []
    ends = []
    for u in nodes:
        diff = outdeg[u] - indeg[u]
        if diff == 1:
            starts.append(u)
        elif diff == -1:
            ends.append(u)
        elif diff != 0:
            return None
    if len(starts) > 1 or len(ends) > 1 or len(starts) != len(ends):
        return None
    start = starts[0] if starts else min(u for u in nodes if outdeg[u] > 0)
    stack = [start]
    path = []
    while stack:
        u = stack[-1]
        if adj[u]:
            stack.append(heapq.heappop(adj[u]))
        else:
            path.append(stack.pop())
    path.reverse()
    if len(path) != len(edges) + 1:
        return None
    return path
''',
    },
    {
        "id": "CODE60-010",
        "domain": DOMAIN,
        "subdomain": "critical_mst_edges",
        "fn_name": "classify_mst_edges",
        "signature": "def classify_mst_edges(n: int, edges: list[tuple[int, int, int]]) -> tuple[list[int], list[int]]:",
        "spec": (
            "Given an undirected weighted graph on 0..n-1 with indexed edges `edges[i] = (u, v, w)` (possibly disconnected), "
            "consider all Minimum Spanning Forests (MSFs) of the graph. Return `(critical, pseudo_critical)` as sorted lists of edge indices: "
            "`critical` edges appear in EVERY MSF (removing one increases MSF weight or reduces MSF edge count); "
            "`pseudo_critical` edges appear in AT LEAST ONE MSF, but not all. Edges in NO MSF appear in neither list."
        ),
        "public_examples": [
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [0, 3, 1]]], "expected": [[], [0, 1, 2, 3]]},
            {"args": [3, [[0, 1, 1], [1, 2, 2], [0, 2, 3]]], "expected": [[0, 1], []]},
        ],
        "public_probes": [
            [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [0, 3, 1]]],
            [3, [[0, 1, 1], [1, 2, 2], [0, 2, 3]]],
            [5, [[0, 1, 1], [1, 2, 1], [2, 3, 2], [0, 3, 2], [0, 4, 3], [3, 4, 3], [1, 4, 6]]],
            [4, [[0, 1, 1], [2, 3, 1], [2, 3, 1]]],
            [3, [[0, 0, 1], [0, 1, 2], [1, 2, 2], [0, 2, 2]]],
            [4, [[0, 1, 2], [1, 2, 2], [0, 2, 2], [2, 3, 5]]],
            [2, [[0, 1, 5], [0, 1, 5], [0, 1, 6]]],
            [4, [[0, 1, 1], [1, 2, 2], [0, 2, 2], [2, 3, 1]]],
        ],
        "hidden_tests": [
            {"args": [5, [[0, 1, 1], [1, 2, 1], [2, 3, 2], [0, 3, 2], [0, 4, 3], [3, 4, 3], [1, 4, 6]]], "expected": [[0, 1], [2, 3, 4, 5]]},
            {"args": [4, [[0, 1, 1], [2, 3, 1], [2, 3, 1]]], "expected": [[0], [1, 2]]},
            {"args": [3, [[0, 0, 1], [0, 1, 2], [1, 2, 2], [0, 2, 2]]], "expected": [[], [1, 2, 3]]},
            {"args": [4, [[0, 1, 2], [1, 2, 2], [0, 2, 2], [2, 3, 5]]], "expected": [[3], [0, 1, 2]]},
            {"args": [2, [[0, 1, 5], [0, 1, 5], [0, 1, 6]]], "expected": [[], [0, 1]]},
            {"args": [4, [[0, 1, 1], [1, 2, 2], [0, 2, 2], [2, 3, 1]]], "expected": [[0, 3], [1, 2]]},
            {"args": [3, [[0, 1, 1], [0, 1, 2]]], "expected": [[0], []]},
            {"args": [5, [[0, 1, 1], [1, 2, 1], [0, 2, 2], [3, 4, 1]]], "expected": [[0, 1, 3], []]},
        ],
        "reference_code": '''def classify_mst_edges(n, edges):
    def msf(skip=-1, force=-1):
        parent = list(range(n))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra == rb:
                return False
            parent[ra] = rb
            return True
        cost = 0
        cnt = 0
        if force != -1:
            u, v, w = edges[force]
            if not union(u, v):
                return (10**18, -1)
            cost += w
            cnt += 1
        order = sorted(range(len(edges)), key=lambda i: edges[i][2])
        for i in order:
            if i == skip or i == force:
                continue
            u, v, w = edges[i]
            if union(u, v):
                cost += w
                cnt += 1
        return (cost, cnt)
    base_cost, base_cnt = msf()
    crit, pseudo = [], []
    for i in range(len(edges)):
        c_skip, k_skip = msf(skip=i)
        if k_skip < base_cnt or c_skip > base_cost:
            crit.append(i)
        else:
            c_f, k_f = msf(force=i)
            if k_f == base_cnt and c_f == base_cost:
                pseudo.append(i)
    return (crit, pseudo)
''',
    },
    {
        "id": "CODE60-011",
        "domain": DOMAIN,
        "subdomain": "constrained_shortest_path",
        "fn_name": "shortest_path_max_stops_and_forbidden",
        "signature": "def shortest_path_max_stops_and_forbidden(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, max_edges: int, forbidden_pairs: list[tuple[int, int]]) -> int | None:",
        "spec": (
            "Find the minimum total weight of a directed walk from `src` to `dst` in 0..n-1 with positive integer weights using AT MOST `max_edges` edges, "
            "such that no two consecutive edges `(u, v)` followed immediately by `(v, w)` have `(u, w)` in `forbidden_pairs` (i.e. transitioning directly from u through v to w is forbidden). "
            "Return `None` if no valid walk exists. If `src == dst`, return `0`."
        ),
        "public_examples": [
            {"args": [4, [[0, 1, 1], [1, 3, 1], [0, 2, 2], [2, 3, 2]], 0, 3, 2, [[0, 3]]], "expected": None},
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [0, 3, 10]], 0, 3, 3, [[0, 2]]], "expected": 10},
        ],
        "public_probes": [
            [4, [[0, 1, 1], [1, 3, 1], [0, 2, 2], [2, 3, 2]], 0, 3, 2, [[0, 3]]],
            [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [0, 3, 10]], 0, 3, 3, [[0, 2]]],
            [4, [[0, 1, 1], [1, 2, 1], [2, 1, 1], [1, 3, 1]], 0, 3, 4, [[0, 3]]],
            [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1]], 0, 3, 2, []],
            [3, [[0, 1, 2], [1, 0, 2], [0, 2, 5]], 0, 2, 1, [[0, 2]]],
            [5, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 4, 1], [1, 3, 5], [0, 2, 3]], 0, 4, 4, [[0, 2], [1, 3]]],
            [3, [[0, 1, 1], [1, 2, 1]], 0, 0, 0, []],
            [4, [[0, 1, 2], [1, 2, 2], [2, 3, 2], [0, 2, 10], [1, 3, 10]], 0, 3, 3, [[1, 3]]],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 1, 1], [1, 3, 1]], 0, 3, 4, [[0, 3]]], "expected": 4},
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 3, 1]], 0, 3, 2, []], "expected": None},
            {"args": [3, [[0, 1, 2], [1, 0, 2], [0, 2, 5]], 0, 2, 1, [[0, 2]]], "expected": 5},
            {"args": [5, [[0, 1, 1], [1, 2, 1], [2, 3, 1], [3, 4, 1], [1, 3, 5], [0, 2, 3]], 0, 4, 4, [[0, 2], [1, 3]]], "expected": 5},
            {"args": [3, [[0, 1, 1], [1, 2, 1]], 0, 0, 0, []], "expected": 0},
            {"args": [4, [[0, 1, 2], [1, 2, 2], [2, 3, 2], [0, 2, 10], [1, 3, 10]], 0, 3, 3, [[1, 3]]], "expected": 12},
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 1, 1], [1, 3, 1]], 0, 3, 3, [[0, 3]]], "expected": None},
            {"args": [4, [[0, 1, 5], [0, 1, 2], [1, 3, 3]], 0, 3, 2, []], "expected": 5},
        ],
        "reference_code": '''import heapq

def shortest_path_max_stops_and_forbidden(n, edges, src, dst, max_edges, forbidden_pairs):
    if src == dst:
        return 0
    if max_edges <= 0:
        return None
    forb = {(u, w) for u, w in forbidden_pairs}
    adj = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    # state: (node, prev_node, edges_used)
    pq = [(0, src, -1, 0)]
    best = {}
    while pq:
        d, u, prev, k = heapq.heappop(pq)
        if u == dst:
            return d
        if k == max_edges:
            continue
        state = (u, prev, k)
        if best.get(state, 10**18) < d:
            continue
        for v, w in adj[u]:
            if prev != -1 and (prev, v) in forb:
                continue
            ns = (v, u, k + 1)
            nd = d + w
            if nd < best.get(ns, 10**18):
                best[ns] = nd
                heapq.heappush(pq, (nd, v, u, k + 1))
    return None
''',
    },
    {
        "id": "CODE60-012",
        "domain": DOMAIN,
        "subdomain": "bipartite_min_vertex_cover",
        "fn_name": "bipartite_min_vertex_cover",
        "signature": "def bipartite_min_vertex_cover(n_left: int, n_right: int, edges: list[tuple[int, int]]) -> tuple[int, list[int]]:",
        "spec": (
            "Given a bipartite graph with left vertices 0..n_left-1, right vertices 0..n_right-1, and undirected edges `(l, r)`, "
            "return `(min_cover_size, forced_left_vertices)` where `min_cover_size` is the minimum cardinality of a vertex cover "
            "(equal to maximum matching size by Konig's theorem) and `forced_left_vertices` is the sorted list of left vertices that "
            "belong to EVERY minimum vertex cover of the graph."
        ),
        "public_examples": [
            {"args": [2, 2, [[0, 0], [0, 1], [1, 1]]], "expected": [2, []]},
            {"args": [2, 2, [[0, 0], [0, 1]]], "expected": [1, [0]]},
        ],
        "public_probes": [
            [2, 2, [[0, 0], [0, 1], [1, 1]]],
            [2, 2, [[0, 0], [0, 1]]],
            [3, 3, [[0, 0], [0, 1], [1, 1], [2, 2]]],
            [3, 2, [[0, 0], [1, 0], [2, 1]]],
            [3, 3, [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]],
            [2, 3, []],
            [3, 3, [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]]],
            [4, 3, [[0, 0], [0, 1], [1, 1], [1, 2], [2, 2], [3, 0]]],
        ],
        "hidden_tests": [
            {"args": [3, 3, [[0, 0], [0, 1], [1, 1], [2, 2]]], "expected": [3, []]},
            {"args": [3, 2, [[0, 0], [1, 0], [2, 1]]], "expected": [2, []]},
            {"args": [3, 3, [[0, 0], [0, 1], [0, 2], [1, 0], [2, 0]]], "expected": [2, [0]]},
            {"args": [2, 3, []], "expected": [0, []]},
            {"args": [3, 3, [[0, 0], [1, 0], [1, 1], [2, 1], [2, 2]]], "expected": [3, []]},
            {"args": [4, 3, [[0, 0], [0, 1], [1, 1], [1, 2], [2, 2], [3, 0]]], "expected": [3, []]},
            {"args": [2, 4, [[0, 0], [0, 1], [1, 2], [1, 3]]], "expected": [2, [0, 1]]},
            {"args": [3, 4, [[0, 0], [0, 1], [1, 1], [1, 2], [1, 3], [2, 0]]], "expected": [3, [1]]},
        ],
        "reference_code": '''def bipartite_min_vertex_cover(n_left, n_right, edges):
    def max_matching(ban_left=-1):
        adj = [[] for _ in range(n_left)]
        for l, r in edges:
            if l != ban_left:
                adj[l].append(r)
        match_r = [-1] * n_right
        def dfs(u, vis):
            for v in adj[u]:
                if vis[v]:
                    continue
                vis[v] = True
                if match_r[v] == -1 or dfs(match_r[v], vis):
                    match_r[v] = u
                    return True
            return False
        m = 0
        for u in range(n_left):
            if u == ban_left:
                continue
            if dfs(u, [False] * n_right):
                m += 1
        return m
    base = max_matching()
    forced = []
    for l in range(n_left):
        # l is in every minimum vertex cover iff deleting l and its incident edges reduces matching? No!
        # Wait: l is NOT in some MVC <=> there is an MVC avoiding l <=> all neighbors N(l) are in that MVC.
        # Equivalently, min_cover(G - l - N(l)) + |N(l)| == base!
        nbrs = {r for u, r in edges if u == l}
        rem_edges = [(u, r) for u, r in edges if u != l and r not in nbrs]
        adj = [[] for _ in range(n_left)]
        for u, r in rem_edges:
            adj[u].append(r)
        match_r = [-1] * n_right
        def dfs2(u, vis):
            for v in adj[u]:
                if vis[v]:
                    continue
                vis[v] = True
                if match_r[v] == -1 or dfs2(match_r[v], vis):
                    match_r[v] = u
                    return True
            return False
        m_rem = 0
        for u in range(n_left):
            if u == l:
                continue
            if dfs2(u, [False] * n_right):
                m_rem += 1
        if len(nbrs) + m_rem > base:
            forced.append(l)
    return (base, forced)
''',
    },
    {
        "id": "CODE60-013",
        "domain": DOMAIN,
        "subdomain": "dag_critical_slack",
        "fn_name": "dag_critical_slack",
        "signature": "def dag_critical_slack(n: int, durations: list[int], deps: list[tuple[int, int]]) -> list[int] | None:",
        "spec": (
            "Given a task DAG of n tasks 0..n-1 with nonnegative integer durations `durations[i]` and directed precedence edges `(u, v)` "
            "(task u must finish before task v starts), compute the total float (slack) `LS[i] - ES[i]` for every task i, where the project makespan "
            "is the minimum possible completion time across ALL tasks. Return `None` if `deps` contains a directed cycle (including self-loops)."
        ),
        "public_examples": [
            {"args": [4, [2, 3, 1, 4], [[0, 1], [0, 2], [1, 3], [2, 3]]], "expected": [0, 0, 2, 0]},
            {"args": [2, [1, 2], [[0, 1], [1, 0]]], "expected": None},
        ],
        "public_probes": [
            [4, [2, 3, 1, 4], [[0, 1], [0, 2], [1, 3], [2, 3]]],
            [2, [1, 2], [[0, 1], [1, 0]]],
            [3, [5, 2, 1], [[0, 1]]],
            [4, [0, 3, 3, 0], [[0, 1], [0, 2], [1, 3], [2, 3]]],
            [3, [2, 4, 1], [[0, 0]]],
            [5, [2, 3, 2, 1, 4], [[0, 1], [0, 2], [1, 4], [2, 3], [3, 4]]],
            [3, [4, 4, 4], []],
            [5, [1, 2, 5, 1, 1], [[0, 1], [1, 3], [0, 2], [3, 4]]],
        ],
        "hidden_tests": [
            {"args": [3, [5, 2, 1], [[0, 1]]], "expected": [0, 0, 6]},
            {"args": [4, [0, 3, 3, 0], [[0, 1], [0, 2], [1, 3], [2, 3]]], "expected": [0, 0, 0, 0]},
            {"args": [3, [2, 4, 1], [[0, 0]]], "expected": None},
            {"args": [5, [2, 3, 2, 1, 4], [[0, 1], [0, 2], [1, 4], [2, 3], [3, 4]]], "expected": [0, 0, 0, 0, 0]},
            {"args": [3, [4, 4, 4], []], "expected": [0, 0, 0]},
            {"args": [5, [1, 2, 5, 1, 1], [[0, 1], [1, 3], [0, 2], [3, 4]]], "expected": [0, 1, 0, 1, 1]},
            {"args": [4, [3, 1, 2, 5], [[0, 1], [1, 2], [2, 1]]], "expected": None},
            {"args": [4, [2, 5, 1, 3], [[0, 2], [1, 2], [2, 3]]], "expected": [3, 0, 0, 0]},
        ],
        "reference_code": '''from collections import deque

def dag_critical_slack(n, durations, deps):
    adj = [[] for _ in range(n)]
    indeg = [0] * n
    for u, v in deps:
        adj[u].append(v)
        indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != n:
        return None
    es = [0] * n
    for u in topo:
        ef = es[u] + durations[u]
        for v in adj[u]:
            if ef > es[v]:
                es[v] = ef
    makespan = max((es[i] + durations[i] for i in range(n)), default=0)
    lf = [makespan] * n
    for u in reversed(topo):
        if adj[u]:
            lf[u] = min(lf[v] - durations[v] for v in adj[u])
    return [lf[i] - durations[i] - es[i] for i in range(n)]
''',
    },
    {
        "id": "CODE60-014",
        "domain": DOMAIN,
        "subdomain": "interval_union_coverage",
        "fn_name": "k_covered_interval_length",
        "signature": "def k_covered_interval_length(intervals: list[tuple[int, int]], k: int) -> int:",
        "spec": (
            "Given half-open integer intervals `[l, r)` (ignore empty/invalid intervals with `l >= r`) and an integer threshold `k >= 1`, "
            "return the exact total length of the real line covered by AT LEAST `k` intervals simultaneously. Handle negative coordinates, "
            "duplicate identical intervals, touching endpoints `[0, 2)` and `[2, 5)`, and `k > len(intervals)`."
        ),
        "public_examples": [
            {"args": [[[0, 5], [2, 7], [4, 10]], 2], "expected": 5},
            {"args": [[[0, 2], [2, 4]], 2], "expected": 0},
        ],
        "public_probes": [
            [[[0, 5], [2, 7], [4, 10]], 2],
            [[[0, 2], [2, 4]], 2],
            [[[-10, 0], [-5, 5], [-5, 5]], 3],
            [[[1, 1], [5, 2], [0, 3]], 1],
            [[[0, 10], [0, 10], [0, 10]], 4],
            [[[0, 4], [1, 3], [2, 5], [3, 6]], 2],
            [[[-1000000000, 1000000000], [-500000000, 500000000]], 2],
            [[[1, 5], [2, 6], [5, 9], [6, 10]], 2],
        ],
        "hidden_tests": [
            {"args": [[[-10, 0], [-5, 5], [-5, 5]], 3], "expected": 5},
            {"args": [[[1, 1], [5, 2], [0, 3]], 1], "expected": 3},
            {"args": [[[0, 10], [0, 10], [0, 10]], 4], "expected": 0},
            {"args": [[[0, 4], [1, 3], [2, 5], [3, 6]], 2], "expected": 4},
            {"args": [[[-1000000000, 1000000000], [-500000000, 500000000]], 2], "expected": 1000000000},
            {"args": [[[1, 5], [2, 6], [5, 9], [6, 10]], 2], "expected": 7},
            {"args": [[], 1], "expected": 0},
            {"args": [[[0, 5], [0, 5], [5, 10], [5, 10]], 2], "expected": 10},
        ],
        "reference_code": '''def k_covered_interval_length(intervals, k):
    if k <= 0:
        return 0
    events = []
    for l, r in intervals:
        if l < r:
            events.append((l, 1))
            events.append((r, -1))
    if not events:
        return 0
    events.sort()
    ans = 0
    cov = 0
    prev = events[0][0]
    i = 0
    m = len(events)
    while i < m:
        x = events[i][0]
        if cov >= k and x > prev:
            ans += x - prev
        while i < m and events[i][0] == x:
            cov += events[i][1]
            i += 1
        prev = x
    return ans
''',
    },
    {
        "id": "CODE60-015",
        "domain": DOMAIN,
        "subdomain": "minimum_mean_cycle",
        "fn_name": "min_cycle_mean_fraction",
        "signature": "def min_cycle_mean_fraction(n: int, edges: list[tuple[int, int, int]]) -> tuple[int, int] | None:",
        "spec": (
            "Given a directed weighted graph on 0..n-1 with integer weights (u, v, w) (may be disconnected, may have negative weights, "
            "self-loops, and parallel edges), compute the EXACT minimum mean weight of any directed cycle as a reduced fraction `(num, den)` "
            "with `den > 0` and `gcd(|num|, den) == 1` (with `(0, 1)` for zero mean). Return `None` if the graph is acyclic."
        ),
        "public_examples": [
            {"args": [3, [[0, 1, 1], [1, 2, 2], [2, 0, 3]]], "expected": [2, 1]},
            {"args": [3, [[0, 1, 1], [1, 2, 2]]], "expected": None},
        ],
        "public_probes": [
            [3, [[0, 1, 1], [1, 2, 2], [2, 0, 3]]],
            [3, [[0, 1, 1], [1, 2, 2]]],
            [4, [[0, 1, 1], [1, 2, 1], [2, 0, 1], [2, 3, -5], [3, 2, 2]]],
            [3, [[0, 0, -4], [1, 2, 1], [2, 1, 1]]],
            [4, [[0, 1, 2], [1, 2, 3], [2, 0, 2], [0, 3, 100]]],
            [4, [[0, 1, -1], [1, 2, -1], [2, 0, 1], [2, 3, 0], [3, 3, 0]]],
            [2, [[0, 1, 5], [0, 1, 1], [1, 0, 2]]],
            [5, [[0, 1, 10], [1, 2, 10], [3, 4, -3], [4, 3, 0]]],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1, 1], [1, 2, 1], [2, 0, 1], [2, 3, -5], [3, 2, 2]]], "expected": [-3, 2]},
            {"args": [3, [[0, 0, -4], [1, 2, 1], [2, 1, 1]]], "expected": [-4, 1]},
            {"args": [4, [[0, 1, 2], [1, 2, 3], [2, 0, 2], [0, 3, 100]]], "expected": [7, 3]},
            {"args": [4, [[0, 1, -1], [1, 2, -1], [2, 0, 1], [2, 3, 0], [3, 3, 0]]], "expected": [-1, 3]},
            {"args": [2, [[0, 1, 5], [0, 1, 1], [1, 0, 2]]], "expected": [3, 2]},
            {"args": [5, [[0, 1, 10], [1, 2, 10], [3, 4, -3], [4, 3, 0]]], "expected": [-3, 2]},
            {"args": [3, [[0, 1, 0], [1, 0, 0]]], "expected": [0, 1]},
            {"args": [4, [[0, 1, 1], [1, 2, 2], [2, 3, 3], [3, 1, -4]]], "expected": [1, 3]},
        ],
        "reference_code": '''from fractions import Fraction

def min_cycle_mean_fraction(n, edges):
    # Karp's minimum mean cycle algorithm using a super-source connected to all nodes with weight 0
    INF = 10**30
    # dp[k][v] = min weight walk of length k ending at v starting from any node
    dp = [[INF] * n for _ in range(n + 1)]
    for v in range(n):
        dp[0][v] = 0
    for k in range(1, n + 1):
        prev = dp[k - 1]
        cur = dp[k]
        for u, v, w in edges:
            if prev[u] != INF and prev[u] + w < cur[v]:
                cur[v] = prev[u] + w
    ans = None
    for v in range(n):
        if dp[n][v] == INF:
            continue
        mx = None
        for k in range(n):
            if dp[k][v] != INF:
                val = Fraction(dp[n][v] - dp[k][v], n - k)
                if mx is None or val > mx:
                    mx = val
        if mx is not None and (ans is None or mx < ans):
            ans = mx
    if ans is None:
        return None
    return (ans.numerator, ans.denominator)
''',
    },
    {
        "id": "CODE60-016",
        "domain": DOMAIN,
        "subdomain": "taint_dominator_cleansing",
        "fn_name": "residual_tainted_nodes",
        "signature": "def residual_tainted_nodes(n: int, edges: list[tuple[int, int]], sources: list[int], sanitizers: list[int]) -> list[int]:",
        "spec": (
            "In a directed dataflow graph on 0..n-1, taint originates at `sources` and propagates along directed edges `(u, v)`. "
            "A node `s` in `sanitizers` CLEARS taint passing through it: a node `v` is considered STILL TAINTED at its EXIT iff "
            "there exists a directed path from some `src in sources` to `v` that contains NO node in `sanitizers` (including neither `src` nor `v` itself). "
            "Note: if `v` itself is in `sanitizers`, taint is cleared at `v`, so `v` is NOT tainted at its exit. "
            "Return the sorted list of all nodes tainted at exit."
        ),
        "public_examples": [
            {"args": [4, [[0, 1], [1, 2], [2, 3]], [0], [2]], "expected": [0, 1]},
            {"args": [4, [[0, 1], [0, 2], [1, 3], [2, 3]], [0], [1]], "expected": [0, 2, 3]},
        ],
        "public_probes": [
            [4, [[0, 1], [1, 2], [2, 3]], [0], [2]],
            [4, [[0, 1], [0, 2], [1, 3], [2, 3]], [0], [1]],
            [4, [[0, 1], [1, 2], [2, 3]], [0], [0]],
            [5, [[0, 1], [1, 2], [2, 1], [2, 3], [3, 4]], [0], [3]],
            [5, [[0, 1], [1, 3], [2, 3], [3, 4]], [0, 2], [1]],
            [3, [[0, 1], [1, 2]], [], [1]],
            [4, [[0, 1], [1, 2], [2, 0], [1, 3]], [2], [0]],
            [4, [[0, 1], [1, 2], [2, 3]], [1], [0]],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1], [1, 2], [2, 3]], [0], [0]], "expected": []},
            {"args": [5, [[0, 1], [1, 2], [2, 1], [2, 3], [3, 4]], [0], [3]], "expected": [0, 1, 2]},
            {"args": [5, [[0, 1], [1, 3], [2, 3], [3, 4]], [0, 2], [1]], "expected": [0, 2, 3, 4]},
            {"args": [3, [[0, 1], [1, 2]], [], [1]], "expected": []},
            {"args": [4, [[0, 1], [1, 2], [2, 0], [1, 3]], [2], [0]], "expected": [2]},
            {"args": [4, [[0, 1], [1, 2], [2, 3]], [1], [0]], "expected": [1, 2, 3]},
            {"args": [5, [[0, 1], [1, 2], [2, 3], [3, 4], [1, 4]], [0], [2, 3]], "expected": [0, 1, 4]},
            {"args": [3, [[0, 1], [1, 2]], [0, 2], [1]], "expected": [0, 2]},
        ],
        "reference_code": '''from collections import deque

def residual_tainted_nodes(n, edges, sources, sanitizers):
    san = set(sanitizers)
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    vis = set()
    q = deque()
    for s in sources:
        if 0 <= s < n and s not in san and s not in vis:
            vis.add(s)
            q.append(s)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in san and v not in vis:
                vis.add(v)
                q.append(v)
    return sorted(vis)
''',
    },
    {
        "id": "CODE60-017",
        "domain": DOMAIN,
        "subdomain": "weighted_interval_cooldown",
        "fn_name": "max_weighted_jobs_with_cooldown",
        "signature": "def max_weighted_jobs_with_cooldown(jobs: list[tuple[int, int, int]], cooldown: int) -> int:",
        "spec": (
            "Given jobs `(start, end, weight)` with integer `start < end` and positive `weight`, and a nonnegative integer `cooldown`, "
            "select a subset of jobs maximizing total weight such that for any two selected jobs `(s1, e1, w1)` and `(s2, e2, w2)` with `s1 <= s2`, "
            "we satisfy `e1 + cooldown <= s2` (the second job cannot start until `cooldown` time units AFTER the first ends). "
            "Handle negative timestamps, identical start/end times, and `cooldown == 0`."
        ),
        "public_examples": [
            {"args": [[[0, 3, 5], [3, 6, 5], [4, 7, 4]], 1], "expected": 9},
            {"args": [[[0, 3, 5], [3, 6, 5]], 0], "expected": 10},
        ],
        "public_probes": [
            [[[0, 3, 5], [3, 6, 5], [4, 7, 4]], 1],
            [[[0, 3, 5], [3, 6, 5]], 0],
            [[[-10, -5, 7], [-3, 2, 8], [-5, 1, 14]], 2],
            [[[1, 4, 10], [1, 4, 12], [5, 8, 10]], 1],
            [[[0, 2, 3], [2, 4, 4], [4, 6, 5], [1, 5, 10]], 0],
            [[[0, 2, 3], [2, 4, 4], [4, 6, 5], [1, 5, 10]], 1],
            [[], 5],
            [[[1, 3, 5], [4, 6, 5], [7, 9, 5], [2, 8, 12]], 1],
        ],
        "hidden_tests": [
            {"args": [[[-10, -5, 7], [-3, 2, 8], [-5, 1, 14]], 2], "expected": 15},
            {"args": [[[1, 4, 10], [1, 4, 12], [5, 8, 10]], 1], "expected": 22},
            {"args": [[[0, 2, 3], [2, 4, 4], [4, 6, 5], [1, 5, 10]], 0], "expected": 12},
            {"args": [[[0, 2, 3], [2, 4, 4], [4, 6, 5], [1, 5, 10]], 1], "expected": 10},
            {"args": [[], 5], "expected": 0},
            {"args": [[[1, 3, 5], [4, 6, 5], [7, 9, 5], [2, 8, 12]], 1], "expected": 15},
            {"args": [[[0, 5, 10], [5, 10, 10], [6, 9, 8]], 1], "expected": 18},
            {"args": [[[0, 1, 100], [10, 11, 100]], 9], "expected": 200},
        ],
        "reference_code": '''import bisect

def max_weighted_jobs_with_cooldown(jobs, cooldown):
    if not jobs:
        return 0
    arr = sorted(jobs, key=lambda x: (x[1], x[0]))
    ends = [j[1] for j in arr]
    dp = [0] * (len(arr) + 1)
    for i, (s, e, w) in enumerate(arr, 1):
        # Need previous end <= s - cooldown
        idx = bisect.bisect_right(ends, s - cooldown, 0, i - 1)
        dp[i] = max(dp[i - 1], dp[idx] + w)
    return dp[-1]
''',
    },
    {
        "id": "CODE60-018",
        "domain": DOMAIN,
        "subdomain": "topological_lex_kahn",
        "fn_name": "lex_smallest_topo_with_blocked",
        "signature": "def lex_smallest_topo_with_blocked(n: int, edges: list[tuple[int, int]], must_precede_all: list[int]) -> list[int] | None:",
        "spec": (
            "Given a directed graph on 0..n-1 with edges `(u, v)` (u before v) and a subset `must_precede_all` of nodes that MUST "
            "all appear BEFORE every node NOT in `must_precede_all` (while still obeying all original edges among all nodes), "
            "return the lexicographically SMALLEST valid topological ordering of 0..n-1, or `None` if no valid ordering exists."
        ),
        "public_examples": [
            {"args": [4, [[1, 0], [2, 3]], [2, 3]], "expected": [2, 3, 1, 0]},
            {"args": [3, [[0, 1]], [1]], "expected": None},
        ],
        "public_probes": [
            [4, [[1, 0], [2, 3]], [2, 3]],
            [3, [[0, 1]], [1]],
            [4, [[0, 2], [1, 3]], [1, 0]],
            [4, [[2, 1], [1, 3]], [2, 3]],
            [3, [[0, 1], [1, 2], [2, 0]], []],
            [5, [[4, 2], [3, 1]], [4, 2]],
            [3, [[0, 1], [0, 1]], [0, 1, 2]],
            [4, [[3, 2], [2, 1]], [3, 1]],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 2], [1, 3]], [1, 0]], "expected": [0, 1, 2, 3]},
            {"args": [4, [[2, 1], [1, 3]], [2, 3]], "expected": None},
            {"args": [3, [[0, 1], [1, 2], [2, 0]], []], "expected": None},
            {"args": [5, [[4, 2], [3, 1]], [4, 2]], "expected": [4, 2, 0, 3, 1]},
            {"args": [3, [[0, 1], [0, 1]], [0, 1, 2]], "expected": [0, 1, 2]},
            {"args": [4, [[3, 2], [2, 1]], [3, 1]], "expected": None},
            {"args": [4, [], [3, 1]], "expected": [1, 3, 0, 2]},
            {"args": [5, [[0, 3], [2, 0], [4, 1]], [2, 0, 3]], "expected": [2, 0, 3, 4, 1]},
        ],
        "reference_code": '''import heapq

def lex_smallest_topo_with_blocked(n, edges, must_precede_all):
    prior = set(must_precede_all)
    adj = [set() for _ in range(n)]
    for u, v in edges:
        if u not in prior and v in prior:
            return None
        adj[u].add(v)
    def run_subset(nodes):
        s = set(nodes)
        indeg = {u: 0 for u in s}
        for u in s:
            for v in adj[u]:
                if v in s:
                    indeg[v] += 1
        h = [u for u in s if indeg[u] == 0]
        heapq.heapify(h)
        res = []
        while h:
            u = heapq.heappop(h)
            res.append(u)
            for v in adj[u]:
                if v in s:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        heapq.heappush(h, v)
        return res if len(res) == len(s) else None
    part1 = run_subset(prior)
    if part1 is None:
        return None
    rest = [i for i in range(n) if i not in prior]
    part2 = run_subset(rest)
    if part2 is None:
        return None
    return part1 + part2
''',
    },
    {
        "id": "CODE60-019",
        "domain": DOMAIN,
        "subdomain": "minimum_feedback_dag_check",
        "fn_name": "min_edges_to_make_strongly_connected",
        "signature": "def min_edges_to_make_strongly_connected(n: int, edges: list[tuple[int, int]]) -> int:",
        "spec": (
            "Given a directed graph on 0..n-1 (possibly with disconnected components, self-loops, or parallel edges), "
            "return the MINIMUM number of directed edges that must be added to make the entire graph strongly connected. "
            "CRITICAL edge case: if n <= 1 or the graph is ALREADY a single SCC, return 0 (NOT max(1, 1) = 1!)."
        ),
        "public_examples": [
            {"args": [3, [[0, 1], [1, 2]]], "expected": 1},
            {"args": [3, [[0, 1], [1, 2], [2, 0]]], "expected": 0},
        ],
        "public_probes": [
            [3, [[0, 1], [1, 2]]],
            [3, [[0, 1], [1, 2], [2, 0]]],
            [1, []],
            [4, []],
            [5, [[0, 1], [0, 2], [1, 3], [2, 4]]],
            [4, [[0, 1], [1, 0], [2, 3], [3, 2]]],
            [5, [[0, 1], [1, 2], [2, 1], [3, 1], [4, 2]]],
            [4, [[0, 0], [1, 1], [0, 1], [1, 0], [2, 3], [3, 2], [1, 2]]],
        ],
        "hidden_tests": [
            {"args": [1, []], "expected": 0},
            {"args": [4, []], "expected": 4},
            {"args": [5, [[0, 1], [0, 2], [1, 3], [2, 4]]], "expected": 2},
            {"args": [4, [[0, 1], [1, 0], [2, 3], [3, 2]]], "expected": 2},
            {"args": [5, [[0, 1], [1, 2], [2, 1], [3, 1], [4, 2]]], "expected": 3},
            {"args": [4, [[0, 0], [1, 1], [0, 1], [1, 0], [2, 3], [3, 2], [1, 2]]], "expected": 1},
            {"args": [0, []], "expected": 0},
            {"args": [6, [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [3, 0]]], "expected": 0},
        ],
        "reference_code": '''def min_edges_to_make_strongly_connected(n, edges):
    if n <= 1:
        return 0
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
    index = [0]
    disc = [-1] * n
    low = [0] * n
    st = []
    on = [False] * n
    comp = [-1] * n
    cc = [0]
    def dfs(u):
        disc[u] = low[u] = index[0]
        index[0] += 1
        st.append(u)
        on[u] = True
        for v in adj[u]:
            if disc[v] == -1:
                dfs(v)
                low[u] = min(low[u], low[v])
            elif on[v]:
                low[u] = min(low[u], disc[v])
        if low[u] == disc[u]:
            while True:
                w = st.pop()
                on[w] = False
                comp[w] = cc[0]
                if w == u:
                    break
            cc[0] += 1
    for i in range(n):
        if disc[i] == -1:
            dfs(i)
    m = cc[0]
    if m <= 1:
        return 0
    indeg = [0] * m
    outdeg = [0] * m
    seen = set()
    for u, v in edges:
        cu, cv = comp[u], comp[v]
        if cu != cv and (cu, cv) not in seen:
            seen.add((cu, cv))
            outdeg[cu] += 1
            indeg[cv] += 1
    sources = sum(1 for i in range(m) if indeg[i] == 0)
    sinks = sum(1 for i in range(m) if outdeg[i] == 0)
    return max(sources, sinks)
''',
    },
    {
        "id": "CODE60-020",
        "domain": DOMAIN,
        "subdomain": "minimum_spanning_arborescence",
        "fn_name": "min_directed_spanning_tree",
        "signature": "def min_directed_spanning_tree(n: int, edges: list[tuple[int, int, int]], root: int) -> int | None:",
        "spec": (
            "Compute the minimum total weight of a directed spanning arborescence rooted at `root` spanning all nodes 0..n-1 "
            "(Chu-Liu / Edmonds algorithm) given directed edges `(u, v, w)` with integer weights. Handle cycles of minimum incoming edges, "
            "nested contractions, self-loops, and parallel edges. Return `None` if not all nodes 0..n-1 are reachable from `root`."
        ),
        "public_examples": [
            {"args": [3, [[0, 1, 5], [0, 2, 1], [2, 1, 2]], 0], "expected": 3},
            {"args": [3, [[0, 1, 1]], 0], "expected": None},
        ],
        "public_probes": [
            [3, [[0, 1, 5], [0, 2, 1], [2, 1, 2]], 0],
            [3, [[0, 1, 1]], 0],
            [4, [[0, 1, 10], [0, 2, 10], [1, 2, 1], [2, 3, 1], [3, 1, 1], [0, 3, 5]], 0],
            [4, [[0, 1, 5], [1, 2, 1], [2, 1, 1], [2, 3, 2], [3, 1, 2], [0, 3, 6]], 0],
            [1, [[0, 0, 5]], 0],
            [4, [[0, 1, 3], [0, 2, 3], [1, 2, 1], [2, 1, 1], [2, 3, 1], [1, 3, 2]], 0],
            [3, [[0, 1, 10], [0, 1, 4], [1, 2, 3], [2, 1, 1]], 0],
            [5, [[0, 1, 8], [0, 2, 7], [1, 2, 1], [2, 1, 1], [2, 3, 2], [3, 4, 1], [4, 3, 1], [1, 4, 6]], 0],
        ],
        "hidden_tests": [
            {"args": [4, [[0, 1, 10], [0, 2, 10], [1, 2, 1], [2, 3, 1], [3, 1, 1], [0, 3, 5]], 0], "expected": 7},
            {"args": [4, [[0, 1, 5], [1, 2, 1], [2, 1, 1], [2, 3, 2], [3, 1, 2], [0, 3, 6]], 0], "expected": 8},
            {"args": [1, [[0, 0, 5]], 0], "expected": 0},
            {"args": [4, [[0, 1, 3], [0, 2, 3], [1, 2, 1], [2, 1, 1], [2, 3, 1], [1, 3, 2]], 0], "expected": 5},
            {"args": [3, [[0, 1, 10], [0, 1, 4], [1, 2, 3], [2, 1, 1]], 0], "expected": 7},
            {"args": [5, [[0, 1, 8], [0, 2, 7], [1, 2, 1], [2, 1, 1], [2, 3, 2], [3, 4, 1], [4, 3, 1], [1, 4, 6]], 0], "expected": 11},
            {"args": [4, [[0, 1, 2], [2, 3, 1], [3, 2, 1]], 0], "expected": None},
            {"args": [4, [[0, 1, 9], [0, 2, 8], [1, 3, 1], [3, 2, 1], [2, 1, 1], [0, 3, 10]], 0], "expected": 10},
        ],
        "reference_code": '''def min_directed_spanning_tree(n, edges, root):
    if n <= 1:
        return 0
    INF = 10**18
    cur_n = n
    cur_root = root
    cur_edges = [(u, v, w) for u, v, w in edges if u != v]
    total = 0
    while True:
        in_w = [INF] * cur_n
        pre = [-1] * cur_n
        for u, v, w in cur_edges:
            if u != v and w < in_w[v]:
                in_w[v] = w
                pre[v] = u
        in_w[cur_root] = 0
        pre[cur_root] = cur_root
        for i in range(cur_n):
            if i != cur_root and pre[i] == -1:
                return None
        total += sum(in_w)
        comp = [-1] * cur_n
        vis = [-1] * cur_n
        cnt = 0
        for i in range(cur_n):
            v = i
            while vis[v] != i and comp[v] == -1 and v != cur_root:
                vis[v] = i
                v = pre[v]
            if v != cur_root and comp[v] == -1:
                u = pre[v]
                while u != v:
                    comp[u] = cnt
                    u = pre[u]
                comp[v] = cnt
                cnt += 1
        if cnt == 0:
            return total
        for i in range(cur_n):
            if comp[i] == -1:
                comp[i] = cnt
                cnt += 1
        new_edges = []
        for u, v, w in cur_edges:
            cu, cv = comp[u], comp[v]
            if cu != cv:
                new_edges.append((cu, cv, w - in_w[v]))
        cur_n = cnt
        cur_root = comp[cur_root]
        cur_edges = new_edges
''',
    },
]
