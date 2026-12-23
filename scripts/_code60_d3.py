"""Domain 3 (20 tasks): Stateful Parsers, Protocols, & Subtle Edge-Case Traps (CODE60-041..060)."""
from __future__ import annotations

from typing import Any

DOMAIN = "parsers_protocols_state"

TASKS_D3: list[dict[str, Any]] = [
    {
        "id": "CODE60-041",
        "domain": DOMAIN,
        "subdomain": "recursive_descent_pow_unary",
        "fn_name": "eval_exact_expr",
        "signature": "def eval_exact_expr(expr: str) -> tuple[int, int] | None:",
        "spec": (
            "Evaluate an arithmetic expression over integers with `+`, `-`, `*`, `/`, `^` (exponentiation), unary `+`/`-`, and parentheses `(...)` "
            "returning exact reduced rational `(num, den)` (`den > 0`), or `None` on ANY syntax error, division by zero, or non-integer exponent! "
            "CRITICAL precedence rules (standard math / Python `**`): `^` is RIGHT-associative (`2^3^2 == 512`), AND unary `-` binds LOOSER than `^` "
            "on the left (`-2^2 == -4`) while binding on the right (`2^-3 == 1/8`, `(-2)^2 == 4`). Reject empty parens, trailing ops, and `0^neg`."
        ),
        "public_examples": [
            {"args": ["2^3^2"], "expected": [512, 1]},
            {"args": ["-2^2 + 2^-3"], "expected": [-31, 8]},
        ],
        "public_probes": [
            ["2^3^2"],
            ["-2^2 + 2^-3"],
            ["(-2)^2 + --3"],
            ["1 / (2 - 2)"],
            ["4^(1/2)"],
            ["0^0"],
            ["0^-1"],
            ["(3 + 5) * 2 / 4 - 1^99"],
        ],
        "hidden_tests": [
            {"args": ["(-2)^2 + --3"], "expected": [7, 1]},
            {"args": ["1 / (2 - 2)"], "expected": None},
            {"args": ["4^(1/2)"], "expected": None},
            {"args": ["0^0"], "expected": [1, 1]},
            {"args": ["0^-1"], "expected": None},
            {"args": ["(3 + 5) * 2 / 4 - 1^99"], "expected": [3, 1]},
            {"args": ["-2^-2"], "expected": [-1, 4]},
            {"args": ["2 + * 3"], "expected": None},
        ],
        "reference_code": '''from fractions import Fraction

def eval_exact_expr(expr):
    tokens = []
    i = 0
    n = len(expr)
    while i < n:
        c = expr[i]
        if c.isspace():
            i += 1
        elif c.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(("NUM", int(expr[i:j])))
            i = j
        elif c in "+-*/^()":
            tokens.append((c, c))
            i += 1
        else:
            return None
    if not tokens:
        return None
    pos = [0]
    def peek():
        return tokens[pos[0]][0] if pos[0] < len(tokens) else None
    def eat(kind=None):
        tok = tokens[pos[0]]
        if kind is not None and tok[0] != kind:
            raise ValueError("syntax")
        pos[0] += 1
        return tok
    def parse_expr():
        val = parse_term()
        while peek() in ("+", "-"):
            op = eat()[0]
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val
    def parse_term():
        val = parse_unary()
        while peek() in ("*", "/"):
            op = eat()[0]
            rhs = parse_unary()
            if op == "*":
                val = val * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError()
                val = val / rhs
        return val
    def parse_unary():
        if peek() == "+":
            eat("+")
            return parse_unary()
        if peek() == "-":
            eat("-")
            return -parse_unary()
        return parse_pow()
    def parse_pow():
        base = parse_atom()
        if peek() == "^":
            eat("^")
            exp = parse_unary()
            if exp.denominator != 1:
                raise ValueError("non-int exp")
            e = exp.numerator
            if base == 0 and e < 0:
                raise ZeroDivisionError()
            return base ** e
        return base
    def parse_atom():
        if peek() == "NUM":
            return Fraction(eat("NUM")[1], 1)
        if peek() == "(":
            eat("(")
            val = parse_expr()
            if peek() != ")":
                raise ValueError("unclosed")
            eat(")")
            return val
        raise ValueError("unexpected")
    try:
        res = parse_expr()
        if pos[0] != len(tokens):
            return None
        return (res.numerator, res.denominator)
    except Exception:
        return None
''',
    },
    {
        "id": "CODE60-042",
        "domain": DOMAIN,
        "subdomain": "dns_wire_decompressor",
        "fn_name": "parse_dns_name",
        "signature": "def parse_dns_name(packet: list[int], offset: int) -> tuple[str, int] | None:",
        "spec": (
            "Parse an RFC 1035 DNS wire-format domain name starting at byte `offset` in `packet` (list of ints 0..255), "
            "returning `(dotted_name, next_offset)` where `next_offset` is the byte position immediately AFTER the name in the original stream "
            "(i.e. right after the FIRST compression pointer encountered, or right after the terminating 0x00 byte if no pointer). "
            "Enforce strict security checks (return `None` on ANY violation): out-of-bounds reads, pointer loops (e.g. pointing to itself or cycling), "
            "reserved label types `0x40`/`0x80` (`(b & 0xC0) in (0x40, 0x80)`), empty root returns `('', offset + 1)`, and total uncompressed wire length > 255 bytes."
        ),
        "public_examples": [
            {"args": [[3, 119, 119, 119, 3, 99, 111, 109, 0], 0], "expected": ["www.com", 9]},
            {"args": [[0xC0, 0x00], 0], "expected": None},
        ],
        "public_probes": [
            [[3, 119, 119, 119, 3, 99, 111, 109, 0], 0],
            [[0xC0, 0x00], 0],
            [[3, 97, 98, 99, 0, 1, 120, 0xC0, 0x00], 5],
            [[0], 0],
            [[0xC0, 0x02, 0xC0, 0x00], 0],
            [[0x40, 0], 0],
            [[3, 97, 98], 0],
            [[3, 111, 114, 103, 0, 2, 103, 111, 0xC0, 0x00, 1, 97, 0xC0, 0x05], 10],
        ],
        "hidden_tests": [
            {"args": [[3, 97, 98, 99, 0, 1, 120, 0xC0, 0x00], 5], "expected": ["x.abc", 9]},
            {"args": [[0], 0], "expected": ["", 1]},
            {"args": [[0xC0, 0x02, 0xC0, 0x00], 0], "expected": None},
            {"args": [[0x40, 0], 0], "expected": None},
            {"args": [[3, 97, 98], 0], "expected": None},
            {"args": [[3, 111, 114, 103, 0, 2, 103, 111, 0xC0, 0x00, 1, 97, 0xC0, 0x05], 10], "expected": ["a.go.org", 14]},
            {"args": [[0xC0, 0x05], 0], "expected": None},
            {"args": [[1, 97, 0xC0, 0x00], 0], "expected": None},
        ],
        "reference_code": '''def parse_dns_name(packet, offset):
    n = len(packet)
    if offset < 0 or offset >= n:
        return None
    labels = []
    pos = offset
    next_off = None
    visited = set()
    wire_len = 0
    while True:
        if pos < 0 or pos >= n or pos in visited:
            return None
        visited.add(pos)
        b = packet[pos]
        if not isinstance(b, int) or b < 0 or b > 255:
            return None
        top = b & 0xC0
        if b == 0:
            wire_len += 1
            if wire_len > 255:
                return None
            if next_off is None:
                next_off = pos + 1
            break
        elif top == 0xC0:
            if pos + 1 >= n:
                return None
            ptr = ((b & 0x3F) << 8) | packet[pos + 1]
            if next_off is None:
                next_off = pos + 2
            pos = ptr
        elif top == 0x00:
            ln = b
            if pos + 1 + ln > n:
                return None
            wire_len += 1 + ln
            if wire_len > 255:
                return None
            lbl = bytes(packet[pos + 1:pos + 1 + ln]).decode("ascii", errors="strict")
            labels.append(lbl)
            pos += 1 + ln
        else:
            return None
    return (".".join(labels), next_off)
''',
    },
    {
        "id": "CODE60-043",
        "domain": DOMAIN,
        "subdomain": "http_chunked_strict",
        "fn_name": "decode_http_chunked",
        "signature": "def decode_http_chunked(body: str) -> str | None:",
        "spec": (
            "Strictly decode an RFC 9112 HTTP/1.1 `Transfer-Encoding: chunked` body string (no trailers allowed). "
            "Each chunk has `<hex-size>[;<ext>]\\r\\n<exact-size-chars>\\r\\n`, terminated by a 0-size chunk `0[;<ext>]\\r\\n\\r\\n`. "
            "Anti-smuggling rules (return `None` on ANY violation): reject bare `\\n` without `\\r\\n`, reject signs (`+`/`-`) or spaces inside hex size, "
            "reject `0x` prefixes, reject mismatched chunk lengths, and reject ANY trailing bytes after the final `\\r\\n`."
        ),
        "public_examples": [
            {"args": ["4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n"], "expected": "Wikipedia"},
            {"args": ["4\nWiki\n0\n\n"], "expected": None},
        ],
        "public_probes": [
            ["4\r\nWiki\r\n5\r\npedia\r\n0\r\n\r\n"],
            ["4\nWiki\n0\n\n"],
            ["0x4\r\nWiki\r\n0\r\n\r\n"],
            ["+4\r\nWiki\r\n0\r\n\r\n"],
            ["5;ext=1\r\nhello\r\n0;last=yes\r\n\r\n"],
            ["0\r\n\r\nEXTRA"],
            ["a\r\n0123456789\r\n0\r\n\r\n"],
            ["3\r\nab\r\n\r\n0\r\n\r\n"],
        ],
        "hidden_tests": [
            {"args": ["0x4\r\nWiki\r\n0\r\n\r\n"], "expected": None},
            {"args": ["+4\r\nWiki\r\n0\r\n\r\n"], "expected": None},
            {"args": ["5;ext=1\r\nhello\r\n0;last=yes\r\n\r\n"], "expected": "hello"},
            {"args": ["0\r\n\r\nEXTRA"], "expected": None},
            {"args": ["a\r\n0123456789\r\n0\r\n\r\n"], "expected": "0123456789"},
            {"args": ["4\r\na\r\nb\r\n0\r\n\r\n"], "expected": "a\r\nb"},
            {"args": ["0\r\n\r\n"], "expected": ""},
            {"args": [" 4\r\nWiki\r\n0\r\n\r\n"], "expected": None},
        ],
        "reference_code": r'''def decode_http_chunked(body):
    out = []
    pos = 0
    n = len(body)
    hex_chars = set("0123456789abcdefABCDEF")
    while True:
        crlf = body.find("\r\n", pos)
        if crlf == -1:
            return None
        line = body[pos:crlf]
        if "\r" in line or "\n" in line:
            return None
        semi = line.find(";")
        size_str = line if semi == -1 else line[:semi]
        if not size_str or any(ch not in hex_chars for ch in size_str):
            return None
        size = int(size_str, 16)
        pos = crlf + 2
        if size == 0:
            if body[pos:] != "\r\n":
                return None
            return "".join(out)
        if pos + size + 2 > n:
            return None
        out.append(body[pos:pos + size])
        if body[pos + size:pos + size + 2] != "\r\n":
            return None
        pos += size + 2
''',
    },
    {
        "id": "CODE60-044",
        "domain": DOMAIN,
        "subdomain": "damerau_levenshtein_true",
        "fn_name": "unrestricted_damerau_levenshtein",
        "signature": "def unrestricted_damerau_levenshtein(a: str, b: str) -> int:",
        "spec": (
            "Compute the TRUE UNRESTRICTED Damerau-Levenshtein edit distance (insert, delete, substitute, adjacent transposition, each cost 1) "
            "between strings `a` and `b`. CRITICAL: Do NOT return the Optimal String Alignment (OSA) distance! "
            "For example, `a = 'ca'`, `b = 'abc'`: OSA gives 3, whereas true unrestricted Damerau-Levenshtein gives 2 (`ca -> ac -> abc`)."
        ),
        "public_examples": [
            {"args": ["ca", "abc"], "expected": 2},
            {"args": ["a_cat", "an_act"], "expected": 2},
        ],
        "public_probes": [
            ["ca", "abc"],
            ["abc", "ca"],
            ["a_cat", "an_act"],
            ["", "abc"],
            ["ba", "acb"],
            ["abcd", "badc"],
            ["ca", "abdc"],
            ["kitten", "sitting"],
        ],
        "hidden_tests": [
            {"args": ["abc", "ca"], "expected": 2},
            {"args": ["", "abc"], "expected": 3},
            {"args": ["ba", "acb"], "expected": 2},
            {"args": ["abcd", "badc"], "expected": 2},
            {"args": ["ca", "abdc"], "expected": 3},
            {"args": ["kitten", "sitting"], "expected": 3},
            {"args": ["xca", "xabc"], "expected": 2},
            {"args": ["ab", "bxa"], "expected": 2},
        ],
        "reference_code": '''def unrestricted_damerau_levenshtein(a, b):
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    maxdist = la + lb
    d = [[0] * (lb + 2) for _ in range(la + 2)]
    d[0][0] = maxdist
    for i in range(la + 1):
        d[i + 1][0] = maxdist
        d[i + 1][1] = i
    for j in range(lb + 1):
        d[0][j + 1] = maxdist
        d[1][j + 1] = j
    da = {}
    for i in range(1, la + 1):
        db = 0
        for j in range(1, lb + 1):
            i1 = da.get(b[j - 1], 0)
            j1 = db
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if cost == 0:
                db = j
            d[i + 1][j + 1] = min(
                d[i][j] + cost,
                d[i + 1][j] + 1,
                d[i][j + 1] + 1,
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),
            )
        da[a[i - 1]] = i
    return d[la + 1][lb + 1]
''',
    },
    {
        "id": "CODE60-045",
        "domain": DOMAIN,
        "subdomain": "lfu_cache_ops",
        "fn_name": "run_lfu_cache",
        "signature": "def run_lfu_cache(capacity: int, ops: list[tuple]) -> list[int]:",
        "spec": (
            "Simulate an LFU (Least Frequently Used) cache with LRU tie-breaking among equal-frequency keys. "
            "`ops` contains `('get', key)` (returns value or -1, incrementing frequency and recency if present) and "
            "`('put', key, val)` (if key exists, updates value AND increments frequency and recency; if absent and `capacity > 0`, "
            "evicts LFU-then-LRU key if full and inserts with frequency 1). Handle `capacity == 0` cleanly (all gets return -1). "
            "Return the list of results from all `'get'` operations in order."
        ),
        "public_examples": [
            {"args": [2, [["put", 1, 1], ["put", 2, 2], ["get", 1], ["put", 3, 3], ["get", 2], ["get", 3]]], "expected": [1, -1, 3]},
            {"args": [0, [["put", 1, 1], ["get", 1]]], "expected": [-1]},
        ],
        "public_probes": [
            [2, [["put", 1, 1], ["put", 2, 2], ["get", 1], ["put", 3, 3], ["get", 2], ["get", 3]]],
            [0, [["put", 1, 1], ["get", 1]]],
            [2, [["put", 1, 10], ["put", 2, 20], ["put", 1, 15], ["put", 3, 30], ["get", 1], ["get", 2], ["get", 3]]],
            [2, [["put", 1, 1], ["put", 2, 2], ["get", 1], ["get", 2], ["put", 3, 3], ["get", 1], ["get", 2]]],
            [1, [["put", 2, 1], ["get", 2], ["put", 3, 2], ["get", 2], ["get", 3]]],
            [3, [["put", 1, 1], ["put", 2, 2], ["put", 3, 3], ["get", 1], ["get", 2], ["get", 1], ["put", 4, 4], ["get", 3], ["put", 5, 5], ["get", 4], ["get", 2]]],
            [2, [["put", 1, 1], ["put", 1, 2], ["put", 1, 3], ["get", 1]]],
            [2, [["put", 1, 1], ["put", 2, 2], ["get", 2], ["get", 1], ["put", 3, 3], ["get", 2], ["get", 1]]],
        ],
        "hidden_tests": [
            {"args": [2, [["put", 1, 10], ["put", 2, 20], ["put", 1, 15], ["put", 3, 30], ["get", 1], ["get", 2], ["get", 3]]], "expected": [15, -1, 30]},
            {"args": [2, [["put", 1, 1], ["put", 2, 2], ["get", 1], ["get", 2], ["put", 3, 3], ["get", 1], ["get", 2]]], "expected": [1, 2, -1, 2]},
            {"args": [1, [["put", 2, 1], ["get", 2], ["put", 3, 2], ["get", 2], ["get", 3]]], "expected": [1, -1, 2]},
            {"args": [3, [["put", 1, 1], ["put", 2, 2], ["put", 3, 3], ["get", 1], ["get", 2], ["get", 1], ["put", 4, 4], ["get", 3], ["put", 5, 5], ["get", 4], ["get", 2]]], "expected": [1, 2, 1, -1, -1, 2]},
            {"args": [2, [["put", 1, 1], ["put", 1, 2], ["put", 1, 3], ["get", 1]]], "expected": [3]},
            {"args": [2, [["put", 1, 1], ["put", 2, 2], ["get", 2], ["get", 1], ["put", 3, 3], ["get", 2], ["get", 1]]], "expected": [2, 1, -1, 1]},
            {"args": [0, [["put", 0, 0], ["get", 0]]], "expected": [-1]},
            {"args": [2, [["put", 3, 1], ["put", 2, 1], ["put", 2, 2], ["put", 4, 4], ["get", 2], ["get", 3], ["get", 4]]], "expected": [2, -1, 4]},
        ],
        "reference_code": '''from collections import defaultdict, OrderedDict

def run_lfu_cache(capacity, ops):
    vals = {}
    freqs = {}
    buckets = defaultdict(OrderedDict)
    min_f = 0
    res = []
    def touch(k):
        nonlocal min_f
        f = freqs[k]
        del buckets[f][k]
        if not buckets[f]:
            del buckets[f]
            if min_f == f:
                min_f += 1
        freqs[k] = f + 1
        buckets[f + 1][k] = None
    for op in ops:
        if op[0] == "get":
            k = op[1]
            if k not in vals:
                res.append(-1)
            else:
                touch(k)
                res.append(vals[k])
        else:
            _, k, v = op
            if capacity <= 0:
                continue
            if k in vals:
                vals[k] = v
                touch(k)
            else:
                if len(vals) >= capacity:
                    evk, _ = buckets[min_f].popitem(last=False)
                    if not buckets[min_f]:
                        del buckets[min_f]
                    del vals[evk]
                    del freqs[evk]
                vals[k] = v
                freqs[k] = 1
                buckets[1][k] = None
                min_f = 1
    return res
''',
    },
    {
        "id": "CODE60-046",
        "domain": DOMAIN,
        "subdomain": "mattern_consistent_cut",
        "fn_name": "is_consistent_vector_cut",
        "signature": "def is_consistent_vector_cut(clocks: list[list[int]]) -> bool:",
        "spec": (
            "Given a list of P vector-clock snapshots `clocks[i]` (one length-P list of nonnegative ints from each process `i = 0..P-1` "
            "at its local cut point), return `True` iff the cut is a Mattern consistent global cut: for EVERY pair of processes `i, j in 0..P-1`, "
            "`clocks[i][j] <= clocks[j][j]` (no process `i` has observed an event on process `j` that occurs AFTER `j`'s cut point!). "
            "Reject malformed lengths with `False`. Empty list returns `True`."
        ),
        "public_examples": [
            {"args": [[[2, 1, 0], [1, 3, 1], [2, 2, 2]]], "expected": True},
            {"args": [[[2, 4, 0], [1, 3, 1], [2, 2, 2]]], "expected": False},
        ],
        "public_probes": [
            [[[2, 1, 0], [1, 3, 1], [2, 2, 2]]],
            [[[2, 4, 0], [1, 3, 1], [2, 2, 2]]],
            [[[0, 0], [0, 0]]],
            [[[1, 1], [1, 1]]],
            [[[3, 2, 1], [3, 2, 2], [2, 2, 1]]],
            [[]],
            [[[1, 0], [0, 1], [0, 0]]],
            [[[5, 5, 5], [5, 5, 5], [5, 5, 4]]],
        ],
        "hidden_tests": [
            {"args": [[[0, 0], [0, 0]]], "expected": True},
            {"args": [[[1, 1], [1, 1]]], "expected": True},
            {"args": [[[3, 2, 1], [3, 2, 2], [2, 2, 1]]], "expected": False},
            {"args": [[]], "expected": True},
            {"args": [[[1, 0], [0, 1], [0, 0]]], "expected": False},
            {"args": [[[5, 5, 5], [5, 5, 5], [5, 5, 4]]], "expected": False},
            {"args": [[[0, 1], [1, 0]]], "expected": False},
            {"args": [[[4, 0, 2], [4, 5, 2], [3, 5, 2]]], "expected": True},
        ],
        "reference_code": '''def is_consistent_vector_cut(clocks):
    p = len(clocks)
    for row in clocks:
        if len(row) != p:
            return False
    for i in range(p):
        for j in range(p):
            if clocks[i][j] > clocks[j][j]:
                return False
    return True
''',
    },
    {
        "id": "CODE60-047",
        "domain": DOMAIN,
        "subdomain": "strict_csv_rfc4180",
        "fn_name": "parse_strict_csv",
        "signature": "def parse_strict_csv(text: str) -> list[list[str]] | None:",
        "spec": (
            "Strictly parse an RFC 4180 CSV string (accepting both `\\r\\n` and `\\n` as row delimiters, with optional final newline). "
            "Quoted fields begin and end with `\"`, may contain commas and newlines, and represent literal `\"` as `\"\"`. "
            "Return `None` on ANY malformed syntax: unclosed quote, stray quote inside an unquoted field, or non-delimiter character immediately after a closing quote! "
            "Empty string returns `[]`."
        ),
        "public_examples": [
            {"args": ['a,"b,c","d""e"\n1,"line1\nline2",3'], "expected": [["a", "b,c", 'd"e'], ["1", "line1\nline2", "3"]]},
            {"args": ['a,"bad"x,c'], "expected": None},
        ],
        "public_probes": [
            ['a,"b,c","d""e"\n1,"line1\nline2",3'],
            ['a,"bad"x,c'],
            ['a,b"c,d'],
            ['"unclosed'],
            ['"",a,\n'],
            [''],
            ['a,b\r\n"c\r\nd",e\r\n'],
            ['"""",""'],
        ],
        "hidden_tests": [
            {"args": ['a,b"c,d'], "expected": None},
            {"args": ['"unclosed'], "expected": None},
            {"args": ['"",a,\n'], "expected": [["", "a", ""]]},
            {"args": [''], "expected": []},
            {"args": ['a,b\r\n"c\r\nd",e\r\n'], "expected": [["a", "b"], ["c\r\nd", "e"]]},
            {"args": ['"""",""'], "expected": [['"', ""]]},
            {"args": ['a,b,'], "expected": [["a", "b", ""]]},
            {"args": ['"a" ,b'], "expected": None},
        ],
        "reference_code": r'''def parse_strict_csv(text):
    if text == "":
        return []
    rows = []
    row = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            i += 1
            buf = []
            closed = False
            while i < n:
                if text[i] == '"':
                    if i + 1 < n and text[i + 1] == '"':
                        buf.append('"')
                        i += 2
                    else:
                        i += 1
                        closed = True
                        break
                else:
                    buf.append(text[i])
                    i += 1
            if not closed:
                return None
            row.append("".join(buf))
            if i == n:
                rows.append(row)
                row = []
                break
            if text[i] == ",":
                i += 1
                if i == n:
                    row.append("")
                    rows.append(row)
                    row = []
                    break
            elif text[i] == "\n":
                rows.append(row)
                row = []
                i += 1
            elif text[i:i + 2] == "\r\n":
                rows.append(row)
                row = []
                i += 2
            else:
                return None
        else:
            buf = []
            while i < n and text[i] not in (',', '\n', '\r'):
                if text[i] == '"':
                    return None
                buf.append(text[i])
                i += 1
            row.append("".join(buf))
            if i == n:
                rows.append(row)
                row = []
                break
            if text[i] == ",":
                i += 1
                if i == n:
                    row.append("")
                    rows.append(row)
                    row = []
                    break
            elif text[i] == "\n":
                rows.append(row)
                row = []
                i += 1
            elif text[i:i + 2] == "\r\n":
                rows.append(row)
                row = []
                i += 2
            else:
                return None
    if row:
        rows.append(row)
    return rows
''',
    },
    {
        "id": "CODE60-048",
        "domain": DOMAIN,
        "subdomain": "nfa_glob_regex_linear",
        "fn_name": "match_nfa_pattern",
        "signature": "def match_nfa_pattern(pattern: str, text: str) -> bool:",
        "spec": (
            "Full-string match of `text` against `pattern` supporting: literal chars, `.` (any single char), `\\x` (escaped literal x), "
            "`*` (0 or more of preceding atom), `+` (1 or more of preceding atom), `?` (0 or 1 of preceding atom). "
            "MUST run in polynomial time (NFA / DP, immune to catastrophic backtracking on inputs like `'a*a*a*a*a*a*a*a*a*a*b'` vs `'a'*30`)."
        ),
        "public_examples": [
            {"args": ["a+b?c*", "aaac"], "expected": True},
            {"args": ["a\\.b", "axb"], "expected": False},
        ],
        "public_probes": [
            ["a+b?c*", "aaac"],
            ["a\\.b", "axb"],
            ["a*a*a*a*a*a*a*a*a*a*b", "a" * 30],
            [".*\\+.*", "x+y"],
            ["a?b+c*", "bb"],
            ["a\\*b", "a*b"],
            ["a\\*b", "aaab"],
            ["", ""],
        ],
        "hidden_tests": [
            {"args": ["a*a*a*a*a*a*a*a*a*a*b", "a" * 30], "expected": False},
            {"args": [".*\\+.*", "x+y"], "expected": True},
            {"args": ["a?b+c*", "bb"], "expected": True},
            {"args": ["a\\*b", "a*b"], "expected": True},
            {"args": ["a\\*b", "aaab"], "expected": False},
            {"args": ["", ""], "expected": True},
            {"args": ["a*b*", ""], "expected": True},
            {"args": [".+\\..+", "foo.bar"], "expected": True},
        ],
        "reference_code": r'''def match_nfa_pattern(pattern, text):
    # Parse into list of (atom_char_or_None_for_dot, quant in {'1','*','+','?'})
    atoms = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern[i] == "\\" and i + 1 < n:
            ch = pattern[i + 1]
            i += 2
        elif pattern[i] == ".":
            ch = None
            i += 1
        else:
            ch = pattern[i]
            i += 1
        q = "1"
        if i < n and pattern[i] in ("*", "+", "?"):
            q = pattern[i]
            i += 1
        atoms.append((ch, q))
    m = len(atoms)
    def eps_close(states):
        st = set(states)
        stack = list(st)
        while stack:
            s = stack.pop()
            if s < m and atoms[s][1] in ("*", "?"):
                if s + 1 not in st:
                    st.add(s + 1)
                    stack.append(s + 1)
        return st
    cur = eps_close({0})
    for tc in text:
        nxt = set()
        for s in cur:
            if s >= m:
                continue
            ch, q = atoms[s]
            if ch is None or ch == tc:
                if q in ("*", "+"):
                    nxt.add(s)
                    nxt.add(s + 1)
                else:
                    nxt.add(s + 1)
        cur = eps_close(nxt)
        if not cur:
            return False
    return m in cur
''',
    },
    {
        "id": "CODE60-049",
        "domain": DOMAIN,
        "subdomain": "semver_precedence_sort",
        "fn_name": "sort_semver_versions",
        "signature": "def sort_semver_versions(versions: list[str]) -> list[str]:",
        "spec": (
            "Sort valid SemVer 2.0.0 version strings in strictly ascending precedence order per the SemVer 2.0.0 spec: "
            "`MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`. CRITICAL rules: "
            "(1) Build metadata (`+...`) is IGNORED for precedence (preserve input order on ties via stable sort). "
            "(2) A version WITHOUT prerelease has HIGHER precedence than one WITH prerelease (`1.0.0-alpha < 1.0.0`). "
            "(3) Prerelease identifiers separated by `.` are compared left-to-right: numeric-only identifiers compare numerically (`2 < 10`), "
            "alphanumeric identifiers compare ASCII lexically, numeric ALWAYS has LOWER precedence than non-numeric (`1.0.0-1 < 1.0.0-alpha`), "
            "and a shorter prerelease prefix has LOWER precedence (`1.0.0-alpha < 1.0.0-alpha.1`)."
        ),
        "public_examples": [
            {"args": [["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-1"]], "expected": ["1.0.0-1", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0"]},
            {"args": [["1.0.0-rc.10", "1.0.0-rc.2"]], "expected": ["1.0.0-rc.2", "1.0.0-rc.10"]},
        ],
        "public_probes": [
            [["1.0.0", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-1"]],
            [["1.0.0-rc.10", "1.0.0-rc.2"]],
            [["1.0.0+build.2", "1.0.0+build.1", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-beta.alpha"]],
            [["2.0.0", "1.10.0", "1.2.0", "1.2.0-0", "1.2.0-0a"]],
            [["0.1.0-a.1", "0.1.0-a", "0.1.0-a.b", "0.1.0-1.a"]],
            [["1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.0-alpha"]],
            [["1.0.0-a-1", "1.0.0-1", "1.0.0-2", "1.0.0-10"]],
            [["1.0.0-0.3.7", "1.0.0-x.7.z.92", "1.0.0-x-y-z.--"]],
        ],
        "hidden_tests": [
            {"args": [["1.0.0+build.2", "1.0.0+build.1", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-beta.alpha"]], "expected": ["1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-beta.alpha", "1.0.0+build.2", "1.0.0+build.1"]},
            {"args": [["2.0.0", "1.10.0", "1.2.0", "1.2.0-0", "1.2.0-0a"]], "expected": ["1.2.0-0", "1.2.0-0a", "1.2.0", "1.10.0", "2.0.0"]},
            {"args": [["0.1.0-a.1", "0.1.0-a", "0.1.0-a.b", "0.1.0-1.a"]], "expected": ["0.1.0-1.a", "0.1.0-a", "0.1.0-a.1", "0.1.0-a.b"]},
            {"args": [["1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.0-alpha"]], "expected": ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]},
            {"args": [["1.0.0-a-1", "1.0.0-1", "1.0.0-2", "1.0.0-10"]], "expected": ["1.0.0-1", "1.0.0-2", "1.0.0-10", "1.0.0-a-1"]},
            {"args": [["1.0.0-0.3.7", "1.0.0-x.7.z.92", "1.0.0-x-y-z.--"]], "expected": ["1.0.0-0.3.7", "1.0.0-x.7.z.92", "1.0.0-x-y-z.--"]},
            {"args": [["1.0.0-a+9", "1.0.0-a+1"]], "expected": ["1.0.0-a+9", "1.0.0-a+1"]},
            {"args": [["10.0.0", "2.0.0", "2.1.0", "2.1.1"]], "expected": ["2.0.0", "2.1.0", "2.1.1", "10.0.0"]},
        ],
        "reference_code": '''from functools import cmp_to_key

def sort_semver_versions(versions):
    def parse(v):
        core_pre = v.split("+", 1)[0]
        if "-" in core_pre:
            core, pre = core_pre.split("-", 1)
            pre_ids = pre.split(".")
        else:
            core, pre_ids = core_pre, []
        maj, mn, pat = (int(x) for x in core.split("."))
        return (maj, mn, pat, pre_ids)
    def cmp_ver(a, b):
        pa, pb = parse(a), parse(b)
        if pa[:3] != pb[:3]:
            return -1 if pa[:3] < pb[:3] else 1
        la, lb = pa[3], pb[3]
        if not la and not lb:
            return 0
        if not la:
            return 1
        if not lb:
            return -1
        for x, y in zip(la, lb):
            if x == y:
                continue
            xn, yn = x.isdigit(), y.isdigit()
            if xn and yn:
                return -1 if int(x) < int(y) else 1
            if xn != yn:
                return -1 if xn else 1
            return -1 if x < y else 1
        return -1 if len(la) < len(lb) else (1 if len(la) > len(lb) else 0)
    return sorted(versions, key=cmp_to_key(cmp_ver))
''',
    },
    {
        "id": "CODE60-050",
        "domain": DOMAIN,
        "subdomain": "strict_roman_canonical",
        "fn_name": "strict_roman_to_int",
        "signature": "def strict_roman_to_int(s: str) -> int | None:",
        "spec": (
            "Convert a STRICT canonical standard Roman numeral string `s` (representing an integer in `1..3999`) to an integer, "
            "returning `None` for ANY non-canonical, lowercase, empty, or invalid numeral! Reject `IIII`, `VV`, `VX`, `IC`, `IM`, `IIV`, `XXL`, `CMC`, `MMMM`, etc."
        ),
        "public_examples": [
            {"args": ["MCMXCIV"], "expected": 1994},
            {"args": ["IIV"], "expected": None},
        ],
        "public_probes": [
            ["MCMXCIV"],
            ["IIV"],
            ["IC"],
            ["VV"],
            ["MMMM"],
            ["MMMCMXCIX"],
            ["CMC"],
            ["XLIV"],
        ],
        "hidden_tests": [
            {"args": ["IC"], "expected": None},
            {"args": ["VV"], "expected": None},
            {"args": ["MMMM"], "expected": None},
            {"args": ["MMMCMXCIX"], "expected": 3999},
            {"args": ["CMC"], "expected": None},
            {"args": ["XLIV"], "expected": 44},
            {"args": ["xiv"], "expected": None},
            {"args": [""], "expected": None},
        ],
        "reference_code": '''def strict_roman_to_int(s):
    if not s:
        return None
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    if any(ch not in vals for ch in s):
        return None
    tot = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        if i + 1 < len(s) and v < vals[s[i + 1]]:
            tot -= v
        else:
            tot += v
    if not (1 <= tot <= 3999):
        return None
    table = [
        (1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
        (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
        (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I"),
    ]
    rem = tot
    out = []
    for k, sym in table:
        while rem >= k:
            out.append(sym)
            rem -= k
    return tot if "".join(out) == s else None
''',
    },
    {
        "id": "CODE60-051",
        "domain": DOMAIN,
        "subdomain": "gregorian_business_days",
        "fn_name": "add_business_days",
        "signature": "def add_business_days(y: int, m: int, d: int, delta: int, holidays: list[tuple[int, int, int]]) -> tuple[int, int, int]:",
        "spec": (
            "Starting from valid proleptic Gregorian date `(y, m, d)`, advance by `delta` business days (positive, negative, or zero), "
            "skipping Saturdays, Sundays, and any date in `holidays`. CRITICAL rules: "
            "if `delta == 0`, return `(y, m, d)` UNCHANGED even if it falls on a weekend/holiday; "
            "if `delta > 0`, step forward day-by-day counting only business days strictly AFTER `(y, m, d)` until `delta` business days are counted; "
            "if `delta < 0`, step backward day-by-day counting only business days strictly BEFORE `(y, m, d)` until `|delta|` business days are counted. "
            "Handle century non-leap years (`1900`, `2100`) vs. 400-year leap years (`2000`, `2400`) accurately."
        ),
        "public_examples": [
            {"args": [2024, 2, 28, 2, []], "expected": [2024, 3, 1]},
            {"args": [1900, 2, 28, 1, []], "expected": [1900, 3, 1]},
        ],
        "public_probes": [
            [2024, 2, 28, 2, []],
            [1900, 2, 28, 1, []],
            [2000, 2, 28, 2, []],
            [2026, 12, 25, 0, [[2026, 12, 25]]],
            [2026, 12, 24, 2, [[2026, 12, 25]]],
            [2026, 12, 28, -2, [[2026, 12, 25]]],
            [2100, 2, 26, 2, []],
            [2026, 12, 26, 1, []],
        ],
        "hidden_tests": [
            {"args": [2000, 2, 28, 2, []], "expected": [2000, 3, 1]},
            {"args": [2026, 12, 25, 0, [[2026, 12, 25]]], "expected": [2026, 12, 25]},
            {"args": [2026, 12, 24, 2, [[2026, 12, 25]]], "expected": [2026, 12, 29]},
            {"args": [2026, 12, 28, -2, [[2026, 12, 25]]], "expected": [2026, 12, 23]},
            {"args": [2100, 2, 26, 2, []], "expected": [2100, 3, 2]},
            {"args": [2026, 12, 26, 1, []], "expected": [2026, 12, 28]},
            {"args": [2026, 12, 27, -1, []], "expected": [2026, 12, 25]},
            {"args": [2024, 3, 4, -3, [[2024, 2, 29]]], "expected": [2024, 2, 27]},
        ],
        "reference_code": '''from datetime import date, timedelta

def add_business_days(y, m, d, delta, holidays):
    cur = date(y, m, d)
    if delta == 0:
        return (cur.year, cur.month, cur.day)
    hol = {date(hy, hm, hd) for hy, hm, hd in holidays}
    step = timedelta(days=1 if delta > 0 else -1)
    rem = abs(delta)
    while rem > 0:
        cur += step
        if cur.weekday() < 5 and cur not in hol:
            rem -= 1
    return (cur.year, cur.month, cur.day)
''',
    },
    {
        "id": "CODE60-052",
        "domain": DOMAIN,
        "subdomain": "mvcc_snapshot_isolation",
        "fn_name": "simulate_mvcc_si",
        "signature": "def simulate_mvcc_si(ops: list[tuple]) -> list[str]:",
        "spec": (
            "Simulate strict Snapshot Isolation (SI) with First-Committer-Wins rule on integer keys/values. "
            "`ops` is a list of operations: `('begin', tx)`, `('read', tx, key)`, `('write', tx, key, val)`, `('commit', tx)`, `('abort', tx)`. "
            "Each transaction `tx` gets a snapshot timestamp `start_ts` at `begin` (1, 2, 3, ... global commit counter at begin), "
            "reads its OWN uncommitted writes first, else the latest committed version with `commit_ts <= start_ts` (or `None` if absent). "
            "At `('commit', tx)`, if ANY key written by `tx` was committed by ANOTHER transaction with `commit_ts > start_ts`, `tx` MUST ABORT (`'ABORT'`); "
            "otherwise increment global `commit_ts` by 1, install all writes at that new `commit_ts`, and emit `'COMMIT'`. "
            "Return list of outputs for `'read'` (as `'NONE'` or `str(val)`) and `'commit'` (`'COMMIT'` or `'ABORT'`) in order."
        ),
        "public_examples": [
            {
                "args": [[["begin", 1], ["begin", 2], ["write", 1, "x", 10], ["write", 2, "x", 20], ["commit", 1], ["read", 2, "x"], ["commit", 2]]],
                "expected": ["COMMIT", "20", "ABORT"],
            }
        ],
        "public_probes": [
            [["begin", 1], ["begin", 2], ["write", 1, "x", 10], ["write", 2, "x", 20], ["commit", 1], ["read", 2, "x"], ["commit", 2]],
            [["begin", 1], ["write", 1, "x", 1], ["write", 1, "y", 2], ["commit", 1], ["begin", 2], ["begin", 3], ["read", 2, "x"], ["write", 2, "y", 9], ["read", 3, "y"], ["write", 3, "x", 8], ["commit", 2], ["commit", 3]],
            [["begin", 1], ["write", 1, "a", 5], ["abort", 1], ["begin", 2], ["read", 2, "a"], ["write", 2, "a", 6], ["commit", 2]],
            [["begin", 1], ["begin", 2], ["write", 1, "k", 1], ["commit", 1], ["read", 2, "k"], ["commit", 2]],
            [["begin", 1], ["write", 1, "k", 1], ["commit", 1], ["begin", 2], ["write", 2, "k", 2], ["read", 2, "k"], ["commit", 2], ["begin", 3], ["read", 3, "k"]],
            [["begin", 1], ["begin", 2], ["write", 1, "k", 7], ["abort", 1], ["write", 2, "k", 8], ["commit", 2]],
            [["begin", 1], ["read", 1, "z"], ["commit", 1]],
            [["begin", 1], ["write", 1, "x", 1], ["commit", 1], ["begin", 2], ["begin", 3], ["write", 2, "x", 2], ["commit", 2], ["read", 3, "x"], ["write", 3, "y", 3], ["commit", 3]],
        ],
        "hidden_tests": [
            {
                "args": [[["begin", 1], ["write", 1, "x", 1], ["write", 1, "y", 2], ["commit", 1], ["begin", 2], ["begin", 3], ["read", 2, "x"], ["write", 2, "y", 9], ["read", 3, "y"], ["write", 3, "x", 8], ["commit", 2], ["commit", 3]]],
                "expected": ["COMMIT", "1", "2", "COMMIT", "COMMIT"],
            },
            {
                "args": [[["begin", 1], ["write", 1, "a", 5], ["abort", 1], ["begin", 2], ["read", 2, "a"], ["write", 2, "a", 6], ["commit", 2]]],
                "expected": ["NONE", "COMMIT"],
            },
            {
                "args": [[["begin", 1], ["begin", 2], ["write", 1, "k", 1], ["commit", 1], ["read", 2, "k"], ["commit", 2]]],
                "expected": ["COMMIT", "NONE", "COMMIT"],
            },
            {
                "args": [[["begin", 1], ["write", 1, "k", 1], ["commit", 1], ["begin", 2], ["write", 2, "k", 2], ["read", 2, "k"], ["commit", 2], ["begin", 3], ["read", 3, "k"]]],
                "expected": ["COMMIT", "2", "COMMIT", "2"],
            },
            {
                "args": [[["begin", 1], ["begin", 2], ["write", 1, "k", 7], ["abort", 1], ["write", 2, "k", 8], ["commit", 2]]],
                "expected": ["COMMIT"],
            },
            {
                "args": [[["begin", 1], ["read", 1, "z"], ["commit", 1]]],
                "expected": ["NONE", "COMMIT"],
            },
            {
                "args": [[["begin", 1], ["write", 1, "x", 1], ["commit", 1], ["begin", 2], ["begin", 3], ["write", 2, "x", 2], ["commit", 2], ["read", 3, "x"], ["write", 3, "y", 3], ["commit", 3]]],
                "expected": ["COMMIT", "COMMIT", "1", "COMMIT"],
            },
            {
                "args": [[["begin", 1], ["begin", 2], ["begin", 3], ["write", 1, "x", 1], ["commit", 1], ["write", 2, "x", 2], ["commit", 2], ["write", 3, "x", 3], ["commit", 3]]],
                "expected": ["COMMIT", "ABORT", "ABORT"],
            },
        ],
        "reference_code": '''def simulate_mvcc_si(ops):
    commit_ts = 0
    versions = {}  # key -> list of (ts, val)
    txs = {}       # tx -> {"start": int, "writes": dict}
    out = []
    for op in ops:
        kind = op[0]
        if kind == "begin":
            txs[op[1]] = {"start": commit_ts, "writes": {}}
        elif kind == "write":
            _, tx, k, v = op
            txs[tx]["writes"][k] = v
        elif kind == "read":
            _, tx, k = op
            t = txs[tx]
            if k in t["writes"]:
                out.append(str(t["writes"][k]))
            else:
                val = None
                for ts, v in reversed(versions.get(k, [])):
                    if ts <= t["start"]:
                        val = v
                        break
                out.append("NONE" if val is None else str(val))
        elif kind == "abort":
            txs.pop(op[1], None)
        elif kind == "commit":
            tx = op[1]
            t = txs.pop(tx)
            conflict = False
            for k in t["writes"]:
                hist = versions.get(k, [])
                if hist and hist[-1][0] > t["start"]:
                    conflict = True
                    break
            if conflict:
                out.append("ABORT")
            else:
                commit_ts += 1
                for k, v in t["writes"].items():
                    versions.setdefault(k, []).append((commit_ts, v))
                out.append("COMMIT")
    return out
''',
    },
    {
        "id": "CODE60-053",
        "domain": DOMAIN,
        "subdomain": "strict_json_subset",
        "fn_name": "parse_strict_json_subset",
        "signature": "def parse_strict_json_subset(s: str) -> tuple[bool, object]:",
        "spec": (
            "Strictly validate and parse RFC 8259 JSON (supporting objects, arrays, strings with standard escapes including `\\uXXXX` excluding lone UTF-16 surrogates, "
            "integers/floats, `true`, `false`, `null`), WITHOUT accepting Python/JS extensions! "
            "Return `(True, parsed_value)` if valid, or `(False, None)` if ANY RFC 8259 violation exists: "
            "reject `NaN`, `Infinity`, `-Infinity`, leading zeros (`01`, `-01`), leading `+`, trailing commas, single quotes, unescaped control chars (`ord < 0x20`), or duplicate object keys!"
        ),
        "public_examples": [
            {"args": ['{"a": [1, true, null]}'], "expected": [True, {"a": [1, True, None]}]},
            {"args": ['{"a": 1, "a": 2}'], "expected": [False, None]},
        ],
        "public_probes": [
            ['{"a": [1, true, null]}'],
            ['{"a": 1, "a": 2}'],
            ['[01]'],
            ['[NaN]'],
            ['{"a": "x\ny"}'],
            ['[1, 2,]'],
            ['"\\uD800"'],
            ['{"x": -0.5e2}'],
        ],
        "hidden_tests": [
            {"args": ['[01]'], "expected": [False, None]},
            {"args": ['[NaN]'], "expected": [False, None]},
            {"args": ['{"a": "x\ny"}'], "expected": [False, None]},
            {"args": ['[1, 2,]'], "expected": [False, None]},
            {"args": ['"\\uD800"'], "expected": [False, None]},
            {"args": ['{"x": -0.5e2}'], "expected": [True, {"x": -50.0}]},
            {"args": ['[Infinity]'], "expected": [False, None]},
            {"args": ['"\\uD83D\\uDE00"'], "expected": [True, "\U0001f600"]},
        ],
        "reference_code": '''import json

def parse_strict_json_subset(s):
    def no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("dup key")
            d[k] = v
        return d
    def reject_const(c):
        raise ValueError("bad const")
    def has_surrogate(obj):
        if isinstance(obj, str):
            return any(0xD800 <= ord(ch) <= 0xDFFF for ch in obj)
        if isinstance(obj, list):
            return any(has_surrogate(x) for x in obj)
        if isinstance(obj, dict):
            return any(has_surrogate(k) or has_surrogate(v) for k, v in obj.items())
        return False
    try:
        val = json.loads(s, strict=True, object_pairs_hook=no_dups, parse_constant=reject_const)
    except Exception:
        return (False, None)
    if has_surrogate(val):
        return (False, None)
    return (True, val)
''',
    },
    {
        "id": "CODE60-054",
        "domain": DOMAIN,
        "subdomain": "sliding_window_exact_median",
        "fn_name": "sliding_window_medians_2x",
        "signature": "def sliding_window_medians_2x(nums: list[int], k: int) -> list[int]:",
        "spec": (
            "Given an integer array `nums` and window size `1 <= k <= len(nums)` (return `[]` if `k <= 0` or `k > len(nums)`), "
            "return the list of `2 * median` for every contiguous window of length `k` (so every result is an EXACT integer: "
            "for odd `k`, `2 * sorted_w[k//2]`; for even `k`, `sorted_w[k//2 - 1] + sorted_w[k//2]`). "
            "MUST run in O(n log k) time (avoid O(n k log k) re-sorting on large inputs) and handle duplicates and negative values."
        ),
        "public_examples": [
            {"args": [[1, 3, -1, -3, 5, 3, 6, 7], 3], "expected": [2, -2, -2, 6, 10, 12]},
            {"args": [[1, 2, 3, 4], 2], "expected": [3, 5, 7]},
        ],
        "public_probes": [
            [[1, 3, -1, -3, 5, 3, 6, 7], 3],
            [[1, 2, 3, 4], 2],
            [[5, 5, 5, 5], 2],
            [[-10, -20, -30, -40], 3],
            [[2, 1], 3],
            [[1, 4, 2, 3], 4],
            [[7], 1],
            [[10, 1, 10, 1, 10], 2],
        ],
        "hidden_tests": [
            {"args": [[5, 5, 5, 5], 2], "expected": [10, 10, 10]},
            {"args": [[-10, -20, -30, -40], 3], "expected": [-40, -60]},
            {"args": [[2, 1], 3], "expected": []},
            {"args": [[1, 4, 2, 3], 4], "expected": [5]},
            {"args": [[7], 1], "expected": [14]},
            {"args": [[10, 1, 10, 1, 10], 2], "expected": [11, 11, 11, 11]},
            {"args": [[1, 2, 3, 2, 1, 2, 3], 4], "expected": [4, 4, 4, 4]},
            {"args": [list(range(1000)), 101], "expected": [2 * (i + 50) for i in range(900)]},
        ],
        "reference_code": '''import bisect

def sliding_window_medians_2x(nums, k):
    if k <= 0 or k > len(nums):
        return []
    win = sorted(nums[:k])
    def med2():
        if k % 2 == 1:
            return 2 * win[k // 2]
        return win[k // 2 - 1] + win[k // 2]
    res = [med2()]
    for i in range(k, len(nums)):
        old = nums[i - k]
        idx = bisect.bisect_left(win, old)
        win.pop(idx)
        bisect.insort(win, nums[i])
        res.append(med2())
    return res
''',
    },
    {
        "id": "CODE60-055",
        "domain": DOMAIN,
        "subdomain": "priority_interval_preemption",
        "fn_name": "resolve_priority_intervals",
        "signature": "def resolve_priority_intervals(spans: list[tuple[int, int, int, str]]) -> list[tuple[int, int, str]]:",
        "spec": (
            "Given half-open colored/labeled spans `(start, end, priority, label)` (`start < end`, higher integer `priority` wins; "
            "if equal priority, LATER index in `spans` wins), compute the flattened non-overlapping timeline of visible segments "
            "`(s, e, label)` sorted by `s`, MERGING adjacent touching segments `[a, b)` and `[b, c)` that share the exact same `label`!"
        ),
        "public_examples": [
            {"args": [[[0, 10, 1, "A"], [3, 7, 2, "B"]]], "expected": [[0, 3, "A"], [3, 7, "B"], [7, 10, "A"]]},
            {"args": [[[0, 5, 1, "A"], [5, 10, 2, "A"]]], "expected": [[0, 10, "A"]]},
        ],
        "public_probes": [
            [[[0, 10, 1, "A"], [3, 7, 2, "B"]]],
            [[[0, 5, 1, "A"], [5, 10, 2, "A"]]],
            [[[0, 10, 2, "A"], [2, 8, 2, "B"], [4, 6, 1, "C"]]],
            [[[0, 6, 1, "A"], [2, 8, 1, "A"]]],
            [[[0, 4, 1, "A"], [6, 10, 1, "A"]]],
            [[[0, 10, 1, "A"], [2, 5, 5, "B"], [5, 8, 3, "B"]]],
            [[]],
            [[[-5, 5, 1, "X"], [-2, 2, 2, "X"]]],
        ],
        "hidden_tests": [
            {"args": [[[0, 10, 2, "A"], [2, 8, 2, "B"], [4, 6, 1, "C"]]], "expected": [[0, 2, "A"], [2, 8, "B"], [8, 10, "A"]]},
            {"args": [[[0, 6, 1, "A"], [2, 8, 1, "A"]]], "expected": [[0, 8, "A"]]},
            {"args": [[[0, 4, 1, "A"], [6, 10, 1, "A"]]], "expected": [[0, 4, "A"], [6, 10, "A"]]},
            {"args": [[[0, 10, 1, "A"], [2, 5, 5, "B"], [5, 8, 3, "B"]]], "expected": [[0, 2, "A"], [2, 8, "B"], [8, 10, "A"]]},
            {"args": [[]], "expected": []},
            {"args": [[[-5, 5, 1, "X"], [-2, 2, 2, "X"]]], "expected": [[-5, 5, "X"]]},
            {"args": [[[0, 5, 3, "A"], [0, 5, 3, "B"], [0, 5, 2, "C"]]], "expected": [[0, 5, "B"]]},
            {"args": [[[0, 10, 1, "A"], [3, 6, 2, "B"], [4, 8, 3, "C"]]], "expected": [[0, 3, "A"], [3, 4, "B"], [4, 8, "C"], [8, 10, "A"]]},
        ],
        "reference_code": '''def resolve_priority_intervals(spans):
    valid = [(s, e, p, idx, lbl) for idx, (s, e, p, lbl) in enumerate(spans) if s < e]
    if not valid:
        return []
    coords = sorted({c for s, e, _, _, _ in valid for c in (s, e)})
    out = []
    for i in range(len(coords) - 1):
        a, b = coords[i], coords[i + 1]
        best = None
        for s, e, p, idx, lbl in valid:
            if s <= a and b <= e:
                key = (p, idx)
                if best is None or key > best[0]:
                    best = (key, lbl)
        if best is not None:
            lbl = best[1]
            if out and out[-1][2] == lbl and out[-1][1] == a:
                out[-1] = (out[-1][0], b, lbl)
            else:
                out.append((a, b, lbl))
    return out
''',
    },
    {
        "id": "CODE60-056",
        "domain": DOMAIN,
        "subdomain": "token_bucket_exact",
        "fn_name": "simulate_token_bucket",
        "signature": "def simulate_token_bucket(capacity: int, rate_num: int, rate_den: int, events: list[tuple[int, int]]) -> list[bool]:",
        "spec": (
            "Simulate an EXACT-rational token bucket rate limiter (ZERO float drift!). Initially at timestamp `t = 0`, the bucket is FULL (`tokens = capacity`). "
            "Tokens refill continuously at exact rate `rate_num / rate_den` tokens per unit time, capped at `capacity`. "
            "Each event `(t, cost)` arrives in non-decreasing timestamp order `t >= 0` (`cost >= 0`): refill up to `t` (clamped at `capacity`), "
            "then if `tokens >= cost`, subtract `cost` and append `True`; otherwise leave `tokens` unchanged (do NOT drain!) and append `False`."
        ),
        "public_examples": [
            {"args": [5, 1, 3, [[0, 3], [0, 3], [3, 3]]], "expected": [True, False, True]},
            {"args": [2, 1, 2, [[0, 2], [2, 1], [4, 2]]], "expected": [True, True, False]},
        ],
        "public_probes": [
            [5, 1, 3, [[0, 3], [0, 3], [3, 3]]],
            [2, 1, 2, [[0, 2], [2, 1], [4, 2]]],
            [3, 1, 3, [[0, 3], [1, 1], [2, 1], [3, 1]]],
            [3, 2, 3, [[0, 3], [3, 2], [100, 4], [100, 3]]],
            [1, 1, 7, [[0, 1], [6, 1], [7, 1]]],
            [5, 1, 1, [[10, 5], [10, 1]]],
            [4, 0, 1, [[0, 2], [10, 2], [20, 1]]],
            [2, 1, 3, [[0, 2], [2, 0], [3, 1]]],
        ],
        "hidden_tests": [
            {"args": [3, 1, 3, [[0, 3], [1, 1], [2, 1], [3, 1]]], "expected": [True, False, False, True]},
            {"args": [3, 2, 3, [[0, 3], [3, 2], [100, 4], [100, 3]]], "expected": [True, True, False, True]},
            {"args": [1, 1, 7, [[0, 1], [6, 1], [7, 1]]], "expected": [True, False, True]},
            {"args": [5, 1, 1, [[10, 5], [10, 1]]], "expected": [True, False]},
            {"args": [4, 0, 1, [[0, 2], [10, 2], [20, 1]]], "expected": [True, True, False]},
            {"args": [2, 1, 3, [[0, 2], [2, 0], [3, 1]]], "expected": [True, True, True]},
            {"args": [1, 1, 3, [[0, 1], [1, 1], [2, 1], [3, 1], [6, 1]]], "expected": [True, False, False, True, True]},
            {"args": [10, 3, 7, [[0, 10], [7, 3], [14, 4], [17, 4]]], "expected": [True, True, False, True]},
        ],
        "reference_code": '''from fractions import Fraction

def simulate_token_bucket(capacity, rate_num, rate_den, events):
    cap = Fraction(capacity, 1)
    rate = Fraction(rate_num, rate_den)
    tokens = cap
    last_t = 0
    out = []
    for t, cost in events:
        if t > last_t:
            tokens = min(cap, tokens + (t - last_t) * rate)
            last_t = t
        c = Fraction(cost, 1)
        if tokens >= c:
            tokens -= c
            out.append(True)
        else:
            out.append(False)
    return out
''',
    },
    {
        "id": "CODE60-057",
        "domain": DOMAIN,
        "subdomain": "bpe_deterministic_merge",
        "fn_name": "apply_bpe_merges",
        "signature": "def apply_bpe_merges(word: str, merges: list[tuple[str, str]]) -> list[str]:",
        "spec": (
            "Apply ordered Byte-Pair Encoding (BPE) merge rules `merges = [(a_0, b_0), (a_1, b_1), ...]` to string `word` "
            "(starting as `[ch for ch in word]`, returning `[]` for empty `word`). "
            "At each step, among ALL adjacent token pairs currently present in the token list that appear in `merges`, "
            "pick the pair with the LOWEST rank (earliest index in `merges`), and merge ALL non-overlapping left-to-right occurrences of that pair "
            "(e.g. `['a', 'a', 'a']` with merge `('a', 'a')` -> `['aa', 'a']`). Repeat until no adjacent pair appears in `merges`."
        ),
        "public_examples": [
            {"args": ["banana", [["a", "n"], ["an", "a"], ["b", "an"]]], "expected": ["ban", "ana"]},
            {"args": ["aaaa", [["a", "a"], ["aa", "aa"]]], "expected": ["aaaa"]},
        ],
        "public_probes": [
            ["banana", [["a", "n"], ["an", "a"], ["b", "an"]]],
            ["aaaa", [["a", "a"], ["aa", "aa"]]],
            ["aaa", [["a", "a"]]],
            ["ababa", [["b", "a"], ["a", "b"]]],
            ["", [["a", "b"]]],
            ["abcab", [["b", "c"], ["a", "b"], ["ab", "c"]]],
            ["mississippi", [["s", "s"], ["i", "s"], ["is", "s"], ["p", "p"]]],
            ["xyxy", [["y", "x"], ["x", "y"], ["xy", "xy"]]],
        ],
        "hidden_tests": [
            {"args": ["aaa", [["a", "a"]]], "expected": ["aa", "a"]},
            {"args": ["ababa", [["b", "a"], ["a", "b"]]], "expected": ["a", "ba", "ba"]},
            {"args": ["", [["a", "b"]]], "expected": []},
            {"args": ["abcab", [["b", "c"], ["a", "b"], ["ab", "c"]]], "expected": ["a", "bc", "ab"]},
            {"args": ["mississippi", [["s", "s"], ["i", "s"], ["is", "s"], ["p", "p"]]], "expected": ["m", "i", "ss", "i", "ss", "i", "pp", "i"]},
            {"args": ["xyxy", [["y", "x"], ["x", "y"], ["xy", "xy"]]], "expected": ["x", "yx", "y"]},
            {"args": ["aaaaa", [["a", "a"], ["aa", "a"]]], "expected": ["aa", "aaa"]},
            {"args": ["abab", [["a", "b"], ["a", "b"]]], "expected": ["ab", "ab"]},
        ],
        "reference_code": '''def apply_bpe_merges(word, merges):
    if not word:
        return []
    ranks = {}
    for i, (a, b) in enumerate(merges):
        if (a, b) not in ranks:
            ranks[(a, b)] = i
    toks = list(word)
    while len(toks) >= 2:
        best_r = None
        best_pair = None
        for i in range(len(toks) - 1):
            pr = (toks[i], toks[i + 1])
            r = ranks.get(pr)
            if r is not None and (best_r is None or r < best_r):
                best_r = r
                best_pair = pr
        if best_pair is None:
            break
        a, b = best_pair
        nxt = []
        i = 0
        n = len(toks)
        while i < n:
            if i + 1 < n and toks[i] == a and toks[i + 1] == b:
                nxt.append(a + b)
                i += 2
            else:
                nxt.append(toks[i])
                i += 1
        toks = nxt
    return toks
''',
    },
    {
        "id": "CODE60-058",
        "domain": DOMAIN,
        "subdomain": "lock_order_deadlock_analyzer",
        "fn_name": "detect_lock_order_deadlock",
        "signature": "def detect_lock_order_deadlock(traces: list[list[tuple[str, str]]]) -> bool:",
        "spec": (
            "Given lock acquire/release traces from T independent threads, where each thread's trace is a list of `('acq', lock_name)` "
            "or `('rel', lock_name)` events (assume locks are RE-ENTRANT per thread: a thread acquiring a lock it ALREADY holds increments its re-entrancy count "
            "and does NOT create a self-edge `L -> L`!). Construct the lock-order graph: whenever a thread acquires a NEW lock `B` (re-entrancy count 0 -> 1) "
            "while currently holding lock `A` (`A != B`), add a directed edge `A -> B` labeled with `thread_id`. "
            "Return `True` iff there exists a POTENTIAL DEADLOCK cycle `L_0 -> L_1 -> ... -> L_{k-1} -> L_0` (`k >= 2`) using edges from AT LEAST TWO DISTINCT THREADS "
            "(note: a single thread acquiring A->B and later B->A alone cannot deadlock with itself, so require edges in the cycle to come from >= 2 distinct threads)."
        ),
        "public_examples": [
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]], "expected": True},
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"], ["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]], "expected": False},
        ],
        "public_probes": [
            [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]],
            [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"], ["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]],
            [[[["acq", "A"], ["acq", "A"], ["rel", "A"], ["rel", "A"]], [["acq", "A"], ["rel", "A"]]]],
            [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "C"], ["rel", "C"], ["rel", "B"]], [["acq", "C"], ["acq", "A"], ["rel", "A"], ["rel", "C"]]]],
            [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]]]],
            [[[["acq", "A"], ["acq", "A"], ["rel", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]],
            [[[["acq", "A"], ["rel", "A"], ["acq", "B"], ["rel", "B"]], [["acq", "B"], ["rel", "B"], ["acq", "A"], ["rel", "A"]]]],
            [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "C"], ["rel", "C"], ["rel", "B"]], [["acq", "C"], ["acq", "B"], ["rel", "B"], ["rel", "C"]]]],
        ],
        "hidden_tests": [
            {"args": [[[["acq", "A"], ["acq", "A"], ["rel", "A"], ["rel", "A"]], [["acq", "A"], ["rel", "A"]]]], "expected": False},
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "C"], ["rel", "C"], ["rel", "B"]], [["acq", "C"], ["acq", "A"], ["rel", "A"], ["rel", "C"]]]], "expected": True},
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]]]], "expected": False},
            {"args": [[[["acq", "A"], ["acq", "A"], ["rel", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "A"], ["rel", "A"], ["rel", "B"]]]], "expected": True},
            {"args": [[[["acq", "A"], ["rel", "A"], ["acq", "B"], ["rel", "B"]], [["acq", "B"], ["rel", "B"], ["acq", "A"], ["rel", "A"]]]], "expected": False},
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "B"], ["rel", "A"]], [["acq", "B"], ["acq", "C"], ["rel", "C"], ["rel", "B"]], [["acq", "C"], ["acq", "B"], ["rel", "B"], ["rel", "C"]]]], "expected": True},
            {"args": [[[["acq", "A"], ["acq", "B"], ["rel", "A"], ["acq", "C"], ["rel", "C"], ["rel", "B"]], [["acq", "C"], ["acq", "A"], ["rel", "A"], ["rel", "C"]]]], "expected": True},
            {"args": [[[["acq", "X"], ["acq", "Y"], ["rel", "Y"], ["rel", "X"]], [["acq", "Y"], ["acq", "Z"], ["rel", "Z"], ["rel", "Y"]]]], "expected": False},
        ],
        "reference_code": '''from collections import defaultdict

def detect_lock_order_deadlock(traces):
    adj = defaultdict(set)  # u -> set of (v, tid)
    nodes = set()
    for tid, tr in enumerate(traces):
        held = defaultdict(int)
        for op, lk in tr:
            if op == "acq":
                if held[lk] == 0:
                    for h, c in held.items():
                        if c > 0 and h != lk:
                            adj[h].add((lk, tid))
                            nodes.add(h)
                            nodes.add(lk)
                held[lk] += 1
            elif op == "rel":
                if held[lk] > 0:
                    held[lk] -= 1
    # Check if there exists a cycle using >= 2 distinct thread IDs
    for start in nodes:
        # BFS/DFS tracking (node, first_tid, has_second_tid)
        vis = set()
        stack = []
        for v, tid in adj[start]:
            st = (v, tid, False)
            if st not in vis:
                vis.add(st)
                stack.append(st)
        while stack:
            u, ftid, multi = stack.pop()
            if u == start and multi:
                return True
            for v, tid in adj[u]:
                nm = multi or (tid != ftid)
                if v == start and nm:
                    return True
                st = (v, ftid, nm)
                if st not in vis:
                    vis.add(st)
                    stack.append(st)
    return False
''',
    },
    {
        "id": "CODE60-059",
        "domain": DOMAIN,
        "subdomain": "bitmask_keys_doors_bfs",
        "fn_name": "shortest_grid_all_keys",
        "signature": "def shortest_grid_all_keys(grid: list[str]) -> int:",
        "spec": (
            "In a 2D grid of strings: `@` is start, `.` is open floor, `#` is wall, lowercase `a..f` are keys (up to 6 distinct keys), "
            "and uppercase `A..F` are locked doors requiring the matching lowercase key. Moving 4-directionally costs 1 step per cell. "
            "Return the minimum number of steps to collect ALL keys present in the grid, or `-1` if impossible. "
            "(Keys present may be a non-contiguous subset like `{a, c}`; do NOT assume keys are always `a..k` without gaps.)"
        ),
        "public_examples": [
            {"args": [["@.a..", "###.#", "b.A.B"]], "expected": 8},
            {"args": [["@Aa"]], "expected": -1},
        ],
        "public_probes": [
            [["@.a..", "###.#", "b.A.B"]],
            [["@Aa"]],
            [["@..c", "###.", "C..a"]],
            [["@..."]],
            [["@aA#b", "...#."]],
            [["@a.b", "##.#", "B.A."]],
            [["b.@.a", "###.#", "A.c.B"]],
            [["@.b", "a#B", "C#c"]],
        ],
        "hidden_tests": [
            {"args": [["@..c", "###.", "C..a"]], "expected": 5},
            {"args": [["@..."]], "expected": 0},
            {"args": [["@aA#b", "...#."]], "expected": -1},
            {"args": [["@a.b", "##.#", "B.A."]], "expected": 3},
            {"args": [["b.@.a", "###.#", "A.c.B"]], "expected": 10},
            {"args": [["@.b", "a#B", "C#c"]], "expected": 6},
            {"args": [["@a.B", "#.#.", "b..c"]], "expected": 7},
            {"args": [["@..aA", "..B#.", "....b"]], "expected": 6},
        ],
        "reference_code": '''from collections import deque

def shortest_grid_all_keys(grid):
    R, C = len(grid), len(grid[0])
    sr = sc = 0
    all_mask = 0
    for r in range(R):
        for c in range(C):
            ch = grid[r][c]
            if ch == "@":
                sr, sc = r, c
            elif "a" <= ch <= "f":
                all_mask |= 1 << (ord(ch) - ord("a"))
    if all_mask == 0:
        return 0
    q = deque([(sr, sc, 0, 0)])
    vis = {(sr, sc, 0)}
    while q:
        r, c, mask, d = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < R and 0 <= nc < C:
                ch = grid[nr][nc]
                if ch == "#":
                    continue
                if "A" <= ch <= "F" and not (mask & (1 << (ord(ch) - ord("A")))):
                    continue
                nm = mask
                if "a" <= ch <= "f":
                    nm |= 1 << (ord(ch) - ord("a"))
                    if nm == all_mask:
                        return d + 1
                st = (nr, nc, nm)
                if st not in vis:
                    vis.add(st)
                    q.append((nr, nc, nm, d + 1))
    return -1
''',
    },
    {
        "id": "CODE60-060",
        "domain": DOMAIN,
        "subdomain": "versioned_snapshot_kv",
        "fn_name": "run_versioned_kv",
        "signature": "def run_versioned_kv(ops: list[tuple]) -> list[int | None]:",
        "spec": (
            "Implement a versioned key-value store supporting 4 operations: "
            "`('set', key, val)` sets `key` to int `val` in the current mutable state; "
            "`('del', key)` deletes `key` in the current mutable state (no-op if absent); "
            "`('snap',)` freezes the current state as snapshot ID `0, 1, 2, ...` and appends that integer snap_id to the result list; "
            "`('get', key, snap_id)` returns the value of `key` at snapshot `snap_id` (or `None` if absent or deleted at that snapshot) and appends it to the result list. "
            "Handle setting -> snap -> deleting -> snap -> re-setting -> querying old snapshots accurately!"
        ),
        "public_examples": [
            {"args": [[["set", "a", 1], ["snap"], ["del", "a"], ["snap"], ["get", "a", 0], ["get", "a", 1]]], "expected": [0, 1, 1, None]},
            {"args": [[["snap"], ["get", "x", 0]]], "expected": [0, None]},
        ],
        "public_probes": [
            [["set", "a", 1], ["snap"], ["del", "a"], ["snap"], ["get", "a", 0], ["get", "a", 1]],
            [["snap"], ["get", "x", 0]],
            [["set", "a", 10], ["set", "a", 20], ["snap"], ["snap"], ["set", "a", 30], ["snap"], ["get", "a", 0], ["get", "a", 1], ["get", "a", 2]],
            [["set", "k", 0], ["snap"], ["del", "k"], ["snap"], ["set", "k", 5], ["snap"], ["get", "k", 0], ["get", "k", 1], ["get", "k", 2]],
            [["del", "nope"], ["snap"], ["get", "nope", 0]],
            [["set", "a", 1], ["set", "b", 2], ["snap"], ["del", "a"], ["set", "c", 3], ["snap"], ["get", "b", 1], ["get", "c", 0], ["get", "a", 0]],
            [["set", "x", -5], ["snap"], ["set", "x", 0], ["snap"], ["get", "x", 0], ["get", "x", 1]],
            [["set", "a", 1], ["del", "a"], ["snap"], ["get", "a", 0]],
        ],
        "hidden_tests": [
            {"args": [[["set", "a", 10], ["set", "a", 20], ["snap"], ["snap"], ["set", "a", 30], ["snap"], ["get", "a", 0], ["get", "a", 1], ["get", "a", 2]]], "expected": [0, 1, 2, 20, 20, 30]},
            {"args": [[["set", "k", 0], ["snap"], ["del", "k"], ["snap"], ["set", "k", 5], ["snap"], ["get", "k", 0], ["get", "k", 1], ["get", "k", 2]]], "expected": [0, 1, 2, 0, None, 5]},
            {"args": [[["del", "nope"], ["snap"], ["get", "nope", 0]]], "expected": [0, None]},
            {"args": [[["set", "a", 1], ["set", "b", 2], ["snap"], ["del", "a"], ["set", "c", 3], ["snap"], ["get", "b", 1], ["get", "c", 0], ["get", "a", 0]]], "expected": [0, 1, 2, None, 1]},
            {"args": [[["set", "x", -5], ["snap"], ["set", "x", 0], ["snap"], ["get", "x", 0], ["get", "x", 1]]], "expected": [0, 1, -5, 0]},
            {"args": [[["set", "a", 1], ["del", "a"], ["snap"], ["get", "a", 0]]], "expected": [0, None]},
            {"args": [[["set", "a", 1], ["snap"], ["set", "a", 2], ["del", "a"], ["set", "a", 3], ["snap"], ["get", "a", 0], ["get", "a", 1]]], "expected": [0, 1, 1, 3]},
            {"args": [[["set", "a", 7], ["snap"], ["snap"], ["snap"], ["get", "a", 2]]], "expected": [0, 1, 2, 7]},
        ],
        "reference_code": '''import bisect

def run_versioned_kv(ops):
    # Track history per key as list of (snap_id, val_or_sentinel)
    DEL = object()
    cur = {}
    hist = {}
    snap_id = 0
    out = []
    for op in ops:
        k = op[0]
        if k == "set":
            cur[op[1]] = op[2]
        elif k == "del":
            cur[op[1]] = DEL
        elif k == "snap":
            for key, val in cur.items():
                h = hist.setdefault(key, [])
                if not h or h[-1][1] is not val:
                    h.append((snap_id, val))
            cur.clear()
            out.append(snap_id)
            snap_id += 1
        elif k == "get":
            _, key, sid = op
            h = hist.get(key)
            if not h:
                out.append(None)
                continue
            sids = [x[0] for x in h]
            idx = bisect.bisect_right(sids, sid) - 1
            if idx < 0 or h[idx][1] is DEL:
                out.append(None)
            else:
                out.append(h[idx][1])
    return out
''',
    },
]
