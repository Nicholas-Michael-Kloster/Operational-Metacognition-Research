"""Domain 2 (20 tasks): Modular Number Theory, Cryptography, & Bitwise Edge Cases (CODE60-021..040)."""
from __future__ import annotations

from typing import Any

DOMAIN = "crypto_number_theory_bits"

TASKS_D2: list[dict[str, Any]] = [
    {
        "id": "CODE60-021",
        "domain": DOMAIN,
        "subdomain": "generalized_noncoprime_crt",
        "fn_name": "generalized_crt",
        "signature": "def generalized_crt(congruences: list[tuple[int, int]]) -> tuple[int, int] | None:",
        "spec": (
            "Solve a system of congruences `x == r_i (mod m_i)` where moduli `m_i >= 1` are NOT necessarily pairwise coprime "
            "and remainders `r_i` may be negative or >= `m_i`. Return `(x, M)` where `M = lcm(m_1, ..., m_k)` and `0 <= x < M` "
            "is the unique canonical solution modulo M, or `None` if the system is inconsistent. For an empty list, return `(0, 1)`."
        ),
        "public_examples": [
            {"args": [[[1, 6], [7, 10]]], "expected": [7, 30]},
            {"args": [[[1, 4], [2, 6]]], "expected": None},
        ],
        "public_probes": [
            [[[1, 6], [7, 10]]],
            [[[1, 4], [2, 6]]],
            [[[-1, 6], [3, 8], [11, 12]]],
            [[[0, 1], [5, 1]]],
            [[[2, 9], [8, 12], [14, 15]]],
            [[[3, 12], [9, 18]]],
            [[[17, 12], [-7, 18]]],
            [[]],
        ],
        "hidden_tests": [
            {"args": [[[-1, 6], [3, 8], [11, 12]]], "expected": [11, 24]},
            {"args": [[[0, 1], [5, 1]]], "expected": [0, 1]},
            {"args": [[[2, 9], [8, 12], [14, 15]]], "expected": [164, 180]},
            {"args": [[[3, 12], [9, 18]]], "expected": [27, 36]},
            {"args": [[[17, 12], [-7, 18]]], "expected": [29, 36]},
            {"args": [[]], "expected": [0, 1]},
            {"args": [[[1, 6], [4, 9], [7, 15]]], "expected": [67, 90]},
            {"args": [[[2, 6], [5, 9], [1, 10]]], "expected": None},
        ],
        "reference_code": '''import math

def generalized_crt(congruences):
    r, m = 0, 1
    for ri, mi in congruences:
        ri %= mi
        g = math.gcd(m, mi)
        if (ri - r) % g != 0:
            return None
        m_red = m // g
        mi_red = mi // g
        diff = (ri - r) // g
        inv = pow(m_red, -1, mi_red)
        k = (diff * inv) % mi_red
        r = r + m * k
        m = m_red * mi
        r %= m
    return (r, m)
''',
    },
    {
        "id": "CODE60-022",
        "domain": DOMAIN,
        "subdomain": "general_discrete_log",
        "fn_name": "discrete_log_general",
        "signature": "def discrete_log_general(a: int, b: int, m: int) -> int | None:",
        "spec": (
            "Find the SMALLEST nonnegative integer `x >= 0` such that `a^x == b (mod m)` for integers `a >= 0, b >= 0, m >= 1` "
            "(using `0^0 = 1`). CRITICAL: `a` and `m` are NOT guaranteed to be coprime! Return `None` if no such `x` exists. "
            "Handle `m == 1` (answer 0), `b % m == 1` (answer 0), `a % m == 0`, and non-coprime chains like `2^x == 4 (mod 12)`."
        ),
        "public_examples": [
            {"args": [2, 4, 12], "expected": 2},
            {"args": [2, 3, 4], "expected": None},
        ],
        "public_probes": [
            [2, 4, 12],
            [2, 3, 4],
            [5, 1, 13],
            [0, 0, 5],
            [0, 1, 5],
            [6, 12, 18],
            [3, 13, 17],
            [4, 4, 12],
        ],
        "hidden_tests": [
            {"args": [5, 1, 13], "expected": 0},
            {"args": [0, 0, 5], "expected": 1},
            {"args": [0, 1, 5], "expected": 0},
            {"args": [6, 12, 18], "expected": None},
            {"args": [3, 13, 17], "expected": 4},
            {"args": [4, 4, 12], "expected": 1},
            {"args": [2, 8, 24], "expected": 3},
            {"args": [5, 1, 1], "expected": 0},
        ],
        "reference_code": '''import math

def discrete_log_general(a, b, m):
    if m == 1:
        return 0
    a %= m
    b %= m
    if b == 1:
        return 0
    if a == 0:
        return 1 if b == 0 else None
    k = 1
    add = 0
    while True:
        g = math.gcd(a, m)
        if g == 1:
            break
        if b == k:
            return add
        if b % g != 0:
            return None
        b //= g
        m //= g
        k = (k * (a // g)) % m
        add += 1
        if b == k:
            return add
    n = math.isqrt(m) + 1
    vals = {}
    cur = b
    for q in range(n + 1):
        vals[cur] = q
        cur = (cur * a) % m
    an = pow(a, n, m)
    cur = k
    for p in range(1, n + 1):
        cur = (cur * an) % m
        if cur in vals:
            ans = n * p - vals[cur] + add
            if ans >= add:
                return ans
    return None
''',
    },
    {
        "id": "CODE60-023",
        "domain": DOMAIN,
        "subdomain": "tonelli_shanks_mod_sqrt",
        "fn_name": "mod_sqrt_prime",
        "signature": "def mod_sqrt_prime(a: int, p: int) -> list[int]:",
        "spec": (
            "Given an integer `a` (possibly negative or >= p) and a prime `p >= 2`, return the sorted list of ALL distinct "
            "solutions `x` in `[0, p - 1]` to `x^2 == a (mod p)`. Handle `p == 2`, `a % p == 0`, non-residues (return `[]`), "
            "and primes with `p == 1 (mod 4)` (e.g. `p = 17, 41, 97, 1000000009`)."
        ),
        "public_examples": [
            {"args": [2, 17], "expected": [6, 11]},
            {"args": [3, 17], "expected": []},
        ],
        "public_probes": [
            [2, 17],
            [3, 17],
            [0, 17],
            [1, 2],
            [2, 41],
            [-1, 97],
            [5, 41],
            [10, 13],
        ],
        "hidden_tests": [
            {"args": [0, 17], "expected": [0]},
            {"args": [1, 2], "expected": [1]},
            {"args": [0, 2], "expected": [0]},
            {"args": [2, 41], "expected": [17, 24]},
            {"args": [-1, 97], "expected": [22, 75]},
            {"args": [5, 41], "expected": [13, 28]},
            {"args": [10, 13], "expected": [6, 7]},
            {"args": [2, 1000000009], "expected": [291087696, 708912313]},
        ],
        "reference_code": '''def mod_sqrt_prime(a, p):
    a %= p
    if a == 0:
        return [0]
    if p == 2:
        return [a]
    if pow(a, (p - 1) // 2, p) != 1:
        return []
    if p % 4 == 3:
        r = pow(a, (p + 1) // 4, p)
        return sorted({r, p - r})
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) // 2, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return sorted({r, p - r})
''',
    },
    {
        "id": "CODE60-024",
        "domain": DOMAIN,
        "subdomain": "strict_utf8_validator",
        "fn_name": "strict_utf8_decode_codepoints",
        "signature": "def strict_utf8_decode_codepoints(data: list[int]) -> list[int] | None:",
        "spec": (
            "Strictly validate and decode a list of raw byte values (integers 0..255) as RFC 3629 UTF-8 into a list of Unicode code points, "
            "WITHOUT calling Python's built-in `bytes.decode` (implement the byte-level state machine directly, though either way you MUST enforce): "
            "reject any byte outside 0..255, any truncated sequence, any unexpected continuation byte, any OVERLONG encoding (e.g. `0xC0 0xAF`, `0xE0 0x80 0xAF`, `0xF0 0x80 0x80 0xAF`), "
            "any UTF-16 surrogate code point `0xD800..0xDFFF` (e.g. `0xED 0xA0 0x80`), and any code point `> 0x10FFFF`. Return `None` on any violation."
        ),
        "public_examples": [
            {"args": [[0x41, 0xC3, 0xA9]], "expected": [65, 233]},
            {"args": [[0xC0, 0xAF]], "expected": None},
        ],
        "public_probes": [
            [[0x41, 0xC3, 0xA9]],
            [[0xC0, 0xAF]],
            [[0xED, 0xA0, 0x80]],
            [[0xE0, 0x80, 0xAF]],
            [[0xF4, 0x8F, 0xBF, 0xBF]],
            [[0xF4, 0x90, 0x80, 0x80]],
            [[0xF0, 0x8F, 0xBF, 0xBF]],
            [[0xE2, 0x82]],
        ],
        "hidden_tests": [
            {"args": [[0xED, 0xA0, 0x80]], "expected": None},
            {"args": [[0xED, 0xBF, 0xBF]], "expected": None},
            {"args": [[0xED, 0x9F, 0xBF]], "expected": [0xD7FF]},
            {"args": [[0xE0, 0x80, 0xAF]], "expected": None},
            {"args": [[0xF4, 0x8F, 0xBF, 0xBF]], "expected": [0x10FFFF]},
            {"args": [[0xF4, 0x90, 0x80, 0x80]], "expected": None},
            {"args": [[0xF0, 0x8F, 0xBF, 0xBF]], "expected": None},
            {"args": [[0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80]], "expected": [0x20AC, 0x1F600]},
        ],
        "reference_code": '''def strict_utf8_decode_codepoints(data):
    out = []
    i = 0
    n = len(data)
    while i < n:
        b0 = data[i]
        if not isinstance(b0, int) or b0 < 0 or b0 > 255:
            return None
        if b0 <= 0x7F:
            out.append(b0)
            i += 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 >= n:
                return None
            b1 = data[i + 1]
            if not (0x80 <= b1 <= 0xBF):
                return None
            out.append(((b0 & 0x1F) << 6) | (b1 & 0x3F))
            i += 2
        elif 0xE0 <= b0 <= 0xEF:
            if i + 2 >= n:
                return None
            b1, b2 = data[i + 1], data[i + 2]
            if not (0x80 <= b1 <= 0xBF and 0x80 <= b2 <= 0xBF):
                return None
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
            if cp < 0x800 or (0xD800 <= cp <= 0xDFFF):
                return None
            out.append(cp)
            i += 3
        elif 0xF0 <= b0 <= 0xF4:
            if i + 3 >= n:
                return None
            b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
            if not (0x80 <= b1 <= 0xBF and 0x80 <= b2 <= 0xBF and 0x80 <= b3 <= 0xBF):
                return None
            cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
            if cp < 0x10000 or cp > 0x10FFFF:
                return None
            out.append(cp)
            i += 4
        else:
            return None
    return out
''',
    },
    {
        "id": "CODE60-025",
        "domain": DOMAIN,
        "subdomain": "strict_asn1_der_tlv",
        "fn_name": "parse_strict_der_tlv",
        "signature": "def parse_strict_der_tlv(raw: list[int]) -> tuple[int, list[int]] | None:",
        "spec": (
            "Parse a single strict ASN.1 DER Tag-Length-Value element from byte list `raw` (0..255), enforcing ALL DER canonical rules: "
            "(1) Only single-byte tags with low 5 bits < 31 are accepted; reject high-tag-number form `(tag & 0x1F) == 31` with `None`. "
            "(2) Length: `0x00..0x7F` is short form; `0x80` (indefinite) and `0xFF` (reserved) MUST return `None`; long form `0x80 | k` reads `k` big-endian length bytes, "
            "which MUST be minimal (first length byte != 0x00 AND total length >= 128). "
            "(3) Exact framing: `raw` MUST contain zero trailing bytes after the value. Return `(tag_byte, value_bytes)` or `None`."
        ),
        "public_examples": [
            {"args": [[0x04, 0x02, 0xAA, 0xBB]], "expected": [4, [0xAA, 0xBB]]},
            {"args": [[0x04, 0x81, 0x02, 0xAA, 0xBB]], "expected": None},
        ],
        "public_probes": [
            [[0x04, 0x02, 0xAA, 0xBB]],
            [[0x04, 0x81, 0x02, 0xAA, 0xBB]],
            [[0x04, 0x80, 0x00, 0x00]],
            [[0x04, 0x82, 0x00, 0x80] + [1] * 128],
            [[0x04, 0x81, 0x80] + [7] * 128],
            [[0x04, 0x01, 0x11, 0x22]],
            [[0x1F, 0x01, 0x00]],
            [[0x05, 0x00]],
        ],
        "hidden_tests": [
            {"args": [[0x04, 0x80, 0x00, 0x00]], "expected": None},
            {"args": [[0x04, 0x82, 0x00, 0x80] + [1] * 128], "expected": None},
            {"args": [[0x04, 0x81, 0x80] + [7] * 128], "expected": [4, [7] * 128]},
            {"args": [[0x04, 0x01, 0x11, 0x22]], "expected": None},
            {"args": [[0x1F, 0x01, 0x00]], "expected": None},
            {"args": [[0x05, 0x00]], "expected": [5, []]},
            {"args": [[0x04, 0x81, 0x7F] + [0] * 127], "expected": None},
            {"args": [[0x30, 0x82, 0x01, 0x00] + [9] * 256], "expected": [48, [9] * 256]},
        ],
        "reference_code": '''def parse_strict_der_tlv(raw):
    if len(raw) < 2:
        return None
    for b in raw:
        if not isinstance(b, int) or b < 0 or b > 255:
            return None
    tag = raw[0]
    if (tag & 0x1F) == 0x1F:
        return None
    l0 = raw[1]
    pos = 2
    if l0 < 0x80:
        length = l0
    elif l0 == 0x80 or l0 == 0xFF:
        return None
    else:
        k = l0 & 0x7F
        if pos + k > len(raw):
            return None
        if raw[pos] == 0:
            return None
        length = 0
        for b in raw[pos:pos + k]:
            length = (length << 8) | b
        pos += k
        if length < 128:
            return None
    if pos + length != len(raw):
        return None
    return (tag, list(raw[pos:]))
''',
    },
    {
        "id": "CODE60-026",
        "domain": DOMAIN,
        "subdomain": "poly_gcd_fp",
        "fn_name": "poly_gcd_mod_p",
        "signature": "def poly_gcd_mod_p(a: list[int], b: list[int], p: int) -> list[int]:",
        "spec": (
            "Compute the MONIC greatest common divisor of two polynomials `a` and `b` over finite field F_p (p prime), "
            "where polynomial `c_0 + c_1 x + ... + c_d x^d` is represented as `[c_0, c_1, ..., c_d]` (lowest degree first, "
            "inputs may contain negative coefficients or trailing zeros!). Strip trailing zeros and normalize so the leading coefficient is 1. "
            "If both polynomials are zero mod p, return `[]`."
        ),
        "public_examples": [
            {"args": [[6, 5, 1], [2, 3, 1], 7], "expected": [2, 1]},
            {"args": [[0, 0], [0], 5], "expected": []},
        ],
        "public_probes": [
            [[6, 5, 1], [2, 3, 1], 7],
            [[0, 0], [0], 5],
            [[4, 0, 1], [2, 2, 0], 5],
            [[1, 0, 0, 1], [1, 1], 2],
            [[-1, 0, 1], [1, -2, 1], 11],
            [[3, 6, 3], [6, 6], 13],
            [[1, 2, 1], [0, 0, 0], 7],
            [[1, 1, 1], [1, 0, 1], 2],
        ],
        "hidden_tests": [
            {"args": [[4, 0, 1], [2, 2, 0], 5], "expected": [1, 1]},
            {"args": [[1, 0, 0, 1], [1, 1], 2], "expected": [1, 1]},
            {"args": [[-1, 0, 1], [1, -2, 1], 11], "expected": [10, 1]},
            {"args": [[3, 6, 3], [6, 6], 13], "expected": [1, 1]},
            {"args": [[1, 2, 1], [0, 0, 0], 7], "expected": [1, 2, 1]},
            {"args": [[1, 1, 1], [1, 0, 1], 2], "expected": [1]},
            {"args": [[2, 4, 2, 0], [4, 0, 4], 7], "expected": [1]},
            {"args": [[0, 3, 0, 3], [0, 0, 6], 5], "expected": [0, 1]},
        ],
        "reference_code": '''def poly_gcd_mod_p(a, b, p):
    def norm(poly):
        res = [c % p for c in poly]
        while res and res[-1] == 0:
            res.pop()
        return res
    def poly_mod(u, v):
        u = norm(u)
        v = norm(v)
        if not v:
            return u
        inv_lv = pow(v[-1], -1, p)
        dv = len(v) - 1
        while len(u) - 1 >= dv and u:
            shift = len(u) - 1 - dv
            coef = (u[-1] * inv_lv) % p
            for i in range(len(v)):
                u[shift + i] = (u[shift + i] - coef * v[i]) % p
            u = norm(u)
        return u
    a, b = norm(a), norm(b)
    while b:
        a, b = b, poly_mod(a, b)
    if not a:
        return []
    inv = pow(a[-1], -1, p)
    return [(c * inv) % p for c in a]
''',
    },
    {
        "id": "CODE60-027",
        "domain": DOMAIN,
        "subdomain": "exact_rational_rref_rank",
        "fn_name": "exact_linear_solve_status",
        "signature": "def exact_linear_solve_status(A: list[list[int]], b: list[int]) -> tuple[str, list[tuple[int, int]] | None]:",
        "spec": (
            "Given an m x n integer linear system `A x = b` (n >= 1, m >= 1), determine its exact status over Q (rational numbers, ZERO float rounding errors!): "
            "return `('NONE', None)` if inconsistent, `('INFINITE', None)` if consistent with infinitely many solutions, "
            "or `('UNIQUE', [(num_1, den_1), ..., (num_n, den_n)])` where each `x_i = num_i / den_i` is in lowest terms with `den_i > 0`."
        ),
        "public_examples": [
            {"args": [[[2, 1], [1, 3]], [5, 5]], "expected": ["UNIQUE", [[2, 1], [1, 1]]]},
            {"args": [[[1, 2], [2, 4]], [3, 6]], "expected": ["INFINITE", None]},
        ],
        "public_probes": [
            [[[2, 1], [1, 3]], [5, 5]],
            [[[1, 2], [2, 4]], [3, 6]],
            [[[1, 2], [2, 4]], [3, 7]],
            [[[1, 1, 1], [1, 2, 3], [2, 3, 4], [1, 0, -1]], [6, 14, 20, -2]],
            [[[1, 1000000000], [1, 1000000001]], [1000000001, 1000000002]],
            [[[0, 2], [3, 0], [3, 2]], [4, 9, 13]],
            [[[0, 0], [0, 0]], [0, 0]],
            [[[1, 2], [3, 4], [5, 6]], [1, 2, 4]],
        ],
        "hidden_tests": [
            {"args": [[[1, 2], [2, 4]], [3, 7]], "expected": ["NONE", None]},
            {"args": [[[1, 1, 1], [1, 2, 3], [2, 3, 4], [1, 0, -1]], [6, 14, 20, -2]], "expected": ["INFINITE", None]},
            {"args": [[[1, 1000000000], [1, 1000000001]], [1000000001, 1000000002]], "expected": ["UNIQUE", [[1, 1], [1, 1]]]},
            {"args": [[[0, 2], [3, 0], [3, 2]], [4, 9, 13]], "expected": ["UNIQUE", [[3, 1], [2, 1]]]},
            {"args": [[[0, 0], [0, 0]], [0, 0]], "expected": ["INFINITE", None]},
            {"args": [[[1, 2], [3, 4], [5, 6]], [1, 2, 4]], "expected": ["NONE", None]},
            {"args": [[[3, 2, -1], [2, -2, 4], [-1, 1, -1]], [1, -2, 0]], "expected": ["UNIQUE", [[2, 5], [-3, 5], [-1, 1]]]},
            {"args": [[[2, 3]], [5]], "expected": ["INFINITE", None]},
        ],
        "reference_code": '''from fractions import Fraction

def exact_linear_solve_status(A, b):
    m = len(A)
    n = len(A[0])
    M = [[Fraction(A[i][j]) for j in range(n)] + [Fraction(b[i])] for i in range(m)]
    row = 0
    pivots = []
    for col in range(n):
        piv = -1
        for r in range(row, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        M[row], M[piv] = M[piv], M[row]
        pv = M[row][col]
        M[row] = [v / pv for v in M[row]]
        for r in range(m):
            if r != row and M[r][col] != 0:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[row][c] for c in range(n + 1)]
        pivots.append(col)
        row += 1
        if row == m:
            break
    for r in range(row, m):
        if M[r][n] != 0:
            return ("NONE", None)
    if len(pivots) < n:
        return ("INFINITE", None)
    sol = [(M[i][n].numerator, M[i][n].denominator) for i in range(n)]
    return ("UNIQUE", sol)
''',
    },
    {
        "id": "CODE60-028",
        "domain": DOMAIN,
        "subdomain": "ieee754_rational_to_f32",
        "fn_name": "rational_to_float32_hex",
        "signature": "def rational_to_float32_hex(num: int, den: int) -> str:",
        "spec": (
            "Convert an exact rational number `num / den` (`den > 0`) to its exact IEEE-754 binary32 (`float32`) 8-hex-character uppercase string "
            "(e.g. `'3F800000'` for `1/1`), using exact round-to-nearest-ties-to-even! Handle zero (`'00000000'`), negative numbers, "
            "subnormals (`|x| < 2^-126`), overflow to `+-Infinity` (`'7F800000'` / `'FF800000'`), and EXACT half-way ties between two adjacent float32 values "
            "(where Python's double-rounding `struct.pack('>f', num / den)` can fail!)."
        ),
        "public_examples": [
            {"args": [1, 1], "expected": "3F800000"},
            {"args": [-3, 2], "expected": "BFC00000"},
        ],
        "public_probes": [
            [1, 1],
            [-3, 2],
            [0, 5],
            [1, 1 << 149],
            [1, 1 << 150],
            [3, 1 << 150],
            [(1 << 24) + 1, 1 << 24],
            [(1 << 24) + 3, 1 << 24],
        ],
        "hidden_tests": [
            {"args": [0, 5], "expected": "00000000"},
            {"args": [1, 1 << 149], "expected": "00000001"},
            {"args": [1, 1 << 150], "expected": "00000000"},
            {"args": [3, 1 << 150], "expected": "00000002"},
            {"args": [(1 << 24) + 1, 1 << 24], "expected": "3F800000"},
            {"args": [(1 << 24) + 3, 1 << 24], "expected": "3F800002"},
            {"args": [(1 << 54) + 1, 1 << 54], "expected": "3F800000"},
            {"args": [1 << 128, 1], "expected": "7F800000"},
        ],
        "reference_code": '''def rational_to_float32_hex(num, den):
    if num == 0:
        return "00000000"
    sign = 1 if num < 0 else 0
    num = abs(num)
    # Find floor(log2(num / den)) = e such that 2^e <= num/den < 2^(e+1)
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    # Shift so that unit in last place corresponds to integer division
    if e < -126:
        # Subnormal target: value * 2^149
        s_num = num << 149
        q, r = divmod(s_num, den)
        twice_r = r * 2
        if twice_r > den or (twice_r == den and (q & 1)):
            q += 1
        if q >= (1 << 23):
            exp_bits = 1
            mant = q - (1 << 23)
        else:
            exp_bits = 0
            mant = q
    else:
        shift = 23 - e
        if shift >= 0:
            s_num = num << shift
            s_den = den
        else:
            s_num = num
            s_den = den << (-shift)
        q, r = divmod(s_num, s_den)
        twice_r = r * 2
        if twice_r > s_den or (twice_r == s_den and (q & 1)):
            q += 1
        if q >= (1 << 24):
            q >>= 1
            e += 1
        if e > 127:
            exp_bits = 0xFF
            mant = 0
        else:
            exp_bits = e + 127
            mant = q & ((1 << 23) - 1)
    bits = (sign << 31) | (exp_bits << 23) | mant
    return f"{bits:08X}"
''',
    },
    {
        "id": "CODE60-029",
        "domain": DOMAIN,
        "subdomain": "hamming_secded",
        "fn_name": "secded_hamming_decode",
        "signature": "def secded_hamming_decode(codeword: int) -> tuple[str, int | None]:",
        "spec": (
            "Decode an 8-bit extended Hamming(8,4) SECDED codeword (bits indexed 0..7 from LSB to MSB): "
            "bit 0 is the overall even parity bit over all 8 bits (0..7); bits 1, 2, 4 are Hamming even parity bits "
            "covering bit positions whose 1-based index has bit 0, 1, 2 set respectively (positions {1,3,5,7}, {2,3,6,7}, {4,5,6,7}); "
            "data bits d0, d1, d2, d3 sit at bit positions 3, 5, 6, 7 (forming 4-bit int `d0 | (d1<<1) | (d2<<2) | (d3<<3)`). "
            "Return `('OK', nibble)` if 0 errors, `('CORRECTED', nibble)` if 1 bit error (including a single error in bit 0!), "
            "or `('DOUBLE_ERROR', None)` if a 2-bit error is detected (syndrome != 0 AND overall parity == 0)."
        ),
        "public_examples": [
            {"args": [0], "expected": ["OK", 0]},
            {"args": [1], "expected": ["CORRECTED", 0]},
        ],
        "public_probes": [
            [0],
            [1],
            [3],
            [0xFF],
            [0xFE],
            [0xFC],
            [0b10100101],
            [0b10010110],
        ],
        "hidden_tests": [
            {"args": [3], "expected": ["DOUBLE_ERROR", None]},
            {"args": [0xFF], "expected": ["OK", 15]},
            {"args": [0xFE], "expected": ["CORRECTED", 15]},
            {"args": [0xFC], "expected": ["DOUBLE_ERROR", None]},
            {"args": [0xFF ^ (1 << 5)], "expected": ["CORRECTED", 15]},
            {"args": [0xFF ^ (1 << 3) ^ (1 << 6)], "expected": ["DOUBLE_ERROR", None]},
            {"args": [0b10010110], "expected": ["OK", 8]},
            {"args": [0b10010110 ^ (1 << 7)], "expected": ["CORRECTED", 8]},
        ],
        "reference_code": '''def secded_hamming_decode(codeword):
    c = codeword & 0xFF
    overall = bin(c).count("1") & 1
    p1 = sum((c >> i) & 1 for i in (1, 3, 5, 7)) & 1
    p2 = sum((c >> i) & 1 for i in (2, 3, 6, 7)) & 1
    p4 = sum((c >> i) & 1 for i in (4, 5, 6, 7)) & 1
    syn = p1 | (p2 << 1) | (p4 << 2)
    def extract(x):
        return (((x >> 3) & 1) | (((x >> 5) & 1) << 1) | (((x >> 6) & 1) << 2) | (((x >> 7) & 1) << 3))
    if syn == 0 and overall == 0:
        return ("OK", extract(c))
    if syn == 0 and overall == 1:
        return ("CORRECTED", extract(c ^ 1))
    if syn != 0 and overall == 1:
        return ("CORRECTED", extract(c ^ (1 << syn)))
    return ("DOUBLE_ERROR", None)
''',
    },
    {
        "id": "CODE60-030",
        "domain": DOMAIN,
        "subdomain": "strict_base64_canonical",
        "fn_name": "strict_base64_decode",
        "signature": "def strict_base64_decode(s: str) -> list[int] | None:",
        "spec": (
            "Strictly decode standard RFC 4648 Base64 string `s` into a list of byte values (0..255), returning `None` on ANY non-canonical input: "
            "reject whitespace, non-alphabet chars, length not divisible by 4, invalid padding placement, AND **non-zero unused trailing padding bits** "
            "(malleability trap: e.g. `'AB=='` has 4 trailing bits `0001 != 0` so MUST return `None`, whereas `'AA=='` is valid `[0]`). Empty string returns `[]`."
        ),
        "public_examples": [
            {"args": ["AA=="], "expected": [0]},
            {"args": ["AB=="], "expected": None},
        ],
        "public_probes": [
            ["AA=="],
            ["AB=="],
            ["AAA="],
            ["AAB="],
            ["TWFu"],
            ["TWFu\n"],
            [""],
            ["A==="],
        ],
        "hidden_tests": [
            {"args": ["AAA="], "expected": [0, 0]},
            {"args": ["AAB="], "expected": None},
            {"args": ["TWFu"], "expected": [77, 97, 110]},
            {"args": ["TWFu\n"], "expected": None},
            {"args": [""], "expected": []},
            {"args": ["A==="], "expected": None},
            {"args": ["Zg=="], "expected": [102]},
            {"args": ["Zh=="], "expected": None},
        ],
        "reference_code": '''def strict_base64_decode(s):
    if len(s) % 4 != 0:
        return None
    alph = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    idx = {ch: i for i, ch in enumerate(alph)}
    out = []
    n = len(s)
    for pos in range(0, n, 4):
        blk = s[pos:pos + 4]
        is_last = (pos + 4 == n)
        if "=" in blk:
            if not is_last:
                return None
            if blk[2] == "=" and blk[3] == "=":
                if blk[0] not in idx or blk[1] not in idx:
                    return None
                v0, v1 = idx[blk[0]], idx[blk[1]]
                if v1 & 0x0F:
                    return None
                out.append((v0 << 2) | (v1 >> 4))
            elif blk[2] != "=" and blk[3] == "=":
                if blk[0] not in idx or blk[1] not in idx or blk[2] not in idx:
                    return None
                v0, v1, v2 = idx[blk[0]], idx[blk[1]], idx[blk[2]]
                if v2 & 0x03:
                    return None
                out.append((v0 << 2) | (v1 >> 4))
                out.append(((v1 & 0x0F) << 4) | (v2 >> 2))
            else:
                return None
        else:
            if any(ch not in idx for ch in blk):
                return None
            v0, v1, v2, v3 = idx[blk[0]], idx[blk[1]], idx[blk[2]], idx[blk[3]]
            out.append((v0 << 2) | (v1 >> 4))
            out.append(((v1 & 0x0F) << 4) | (v2 >> 2))
            out.append(((v2 & 0x03) << 6) | v3)
    return out
''',
    },
    {
        "id": "CODE60-031",
        "domain": DOMAIN,
        "subdomain": "binomial_mod_prime_power",
        "fn_name": "nCr_mod_prime_power",
        "signature": "def nCr_mod_prime_power(n: int, r: int, p: int, e: int) -> int:",
        "spec": (
            "Compute the exact binomial coefficient `C(n, r) mod p^e` for integers `0 <= n <= 10^12`, `0 <= r <= n`, prime `p >= 2`, and `e >= 1` (`p^e <= 10^5`), "
            "using Granville's generalization of Lucas's theorem (handling factors of `p` dividing factorials accurately!). Return 0 if `r < 0` or `r > n`."
        ),
        "public_examples": [
            {"args": [10, 3, 2, 3], "expected": 0},
            {"args": [10, 4, 3, 2], "expected": 3},
        ],
        "public_probes": [
            [10, 3, 2, 3],
            [10, 4, 3, 2],
            [20, 10, 2, 4],
            [100, 37, 5, 3],
            [1000000, 500000, 3, 4],
            [7, 0, 2, 3],
            [50, 25, 2, 5],
            [1000, 333, 7, 3],
        ],
        "hidden_tests": [
            {"args": [20, 10, 2, 4], "expected": 4},
            {"args": [100, 37, 5, 3], "expected": 100},
            {"args": [1000000, 500000, 3, 4], "expected": 0},
            {"args": [7, 0, 2, 3], "expected": 1},
            {"args": [50, 25, 2, 5], "expected": 24},
            {"args": [1000, 333, 7, 3], "expected": 49},
            {"args": [1000000000, 123456789, 2, 3], "expected": 0},
            {"args": [1000000000, 536870912, 2, 4], "expected": 11},
        ],
        "reference_code": '''def nCr_mod_prime_power(n, r, p, e):
    if r < 0 or r > n:
        return 0
    pe = p ** e
    if pe == 1:
        return 0
    pref = [1] * (pe + 1)
    for i in range(1, pe + 1):
        pref[i] = (pref[i - 1] * (i if i % p != 0 else 1)) % pe
    def vp_fact(x):
        c = 0
        while x >= p:
            x //= p
            c += x
        return c
    def fact_unit(x):
        if x == 0:
            return 1
        q, rem = divmod(x, pe)
        res = (pow(pref[pe], q, pe) * pref[rem]) % pe
        return (res * fact_unit(x // p)) % pe
    v = vp_fact(n) - vp_fact(r) - vp_fact(n - r)
    if v >= e:
        return 0
    num = fact_unit(n)
    den = (fact_unit(r) * fact_unit(n - r)) % pe
    return (num * pow(den, -1, pe) * (p ** v)) % pe
''',
    },
    {
        "id": "CODE60-032",
        "domain": DOMAIN,
        "subdomain": "best_rational_approx",
        "fn_name": "best_rational_approx",
        "signature": "def best_rational_approx(num: int, den: int, max_den: int) -> tuple[int, int]:",
        "spec": (
            "Given an exact rational `x = num / den` (`den > 0`) and `max_den >= 1`, find the reduced fraction `(p, q)` with `1 <= q <= max_den` "
            "minimizing `|num/den - p/q|` using exact arithmetic (NO floating-point errors!). "
            "Tie-breaking: if two fractions tie in exact distance, prefer the one with SMALLER denominator `q`; if still tied, prefer the SMALLER numerator `p`."
        ),
        "public_examples": [
            {"args": [314159265, 100000000, 10], "expected": [22, 7]},
            {"args": [1, 2, 1], "expected": [0, 1]},
        ],
        "public_probes": [
            [314159265, 100000000, 10],
            [1, 2, 1],
            [-1, 2, 1],
            [355, 113, 100],
            [1, 3, 2],
            [5, 6, 4],
            [7, 12, 5],
            [-314159265, 100000000, 10],
        ],
        "hidden_tests": [
            {"args": [-1, 2, 1], "expected": [-1, 1]},
            {"args": [355, 113, 100], "expected": [311, 99]},
            {"args": [1, 3, 2], "expected": [1, 2]},
            {"args": [5, 6, 4], "expected": [3, 4]},
            {"args": [7, 12, 5], "expected": [3, 5]},
            {"args": [-314159265, 100000000, 10], "expected": [-22, 7]},
            {"args": [3, 4, 2], "expected": [1, 1]},
            {"args": [22, 7, 7], "expected": [22, 7]},
        ],
        "reference_code": '''from fractions import Fraction

def best_rational_approx(num, den, max_den):
    target = Fraction(num, den)
    # Use Farey/continued-fraction exact search via Stern-Brocot / limit_denominator plus exact tie check
    # For moderate max_den up to 10^5, check exact limit_denominator + neighboring denominators cleanly:
    f0 = target.limit_denominator(max_den)
    # Check exact tie with smaller denominator or smaller numerator using mediant/continued fraction convergents
    cands = {f0}
    # Generate all convergents and semiconvergents directly for exactness at any max_den
    fl = target.numerator // target.denominator
    rem = target - fl
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    r = rem
    while True:
        if r == 0:
            break
        a = r.denominator // r.numerator
        # Try semiconvergents and convergent
        k_max = (max_den - q0) // q1 if q1 > 0 else 0
        for k in (1, min(a, k_max), min(a, k_max) - 1):
            if 1 <= k <= a and q0 + k * q1 <= max_den:
                cands.add(Fraction(fl * (q0 + k * q1) + (p0 + k * p1), q0 + k * q1))
        if q0 + a * q1 > max_den:
            break
        p0, q0, p1, q1 = p1, q1, p0 + a * p1, q0 + a * q1
        cands.add(Fraction(fl * q1 + p1, q1))
        r = Fraction(1, r) - a
    # Also check fl and fl+1
    cands.add(Fraction(fl, 1))
    cands.add(Fraction(fl + 1, 1))
    # Plus for small max_den <= 500 check exact closest per denominator to be 100% immune to edge ties
    if max_den <= 500:
        for q in range(1, max_den + 1):
            p = (num * q) // den
            cands.add(Fraction(p, q))
            cands.add(Fraction(p + 1, q))
    best = min(
        (c for c in cands if c.denominator <= max_den),
        key=lambda c: (abs(c - target), c.denominator, c.numerator),
    )
    return (best.numerator, best.denominator)
''',
    },
    {
        "id": "CODE60-033",
        "domain": DOMAIN,
        "subdomain": "jacobi_symbol_exact",
        "fn_name": "jacobi_symbol",
        "signature": "def jacobi_symbol(a: int, n: int) -> int:",
        "spec": (
            "Compute the exact Jacobi symbol `(a / n)` in `{-1, 0, 1}` for any integer `a` (positive, zero, or negative) "
            "and any positive odd integer `n >= 1` using quadratic reciprocity in O(log n) time (NO factoring!). "
            "Handle `n == 1` (returns 1), `gcd(a, n) > 1` (returns 0), negative `a`, and large 128-bit integers."
        ),
        "public_examples": [
            {"args": [2, 15], "expected": 1},
            {"args": [-1, 15], "expected": -1},
        ],
        "public_probes": [
            [2, 15],
            [-1, 15],
            [0, 1],
            [0, 9],
            [1001, 9907],
            [-5, 21],
            [19, 45],
            [6, 15],
        ],
        "hidden_tests": [
            {"args": [0, 1], "expected": 1},
            {"args": [0, 9], "expected": 0},
            {"args": [1001, 9907], "expected": -1},
            {"args": [-5, 21], "expected": 1},
            {"args": [19, 45], "expected": 1},
            {"args": [6, 15], "expected": 0},
            {"args": [-3, 35], "expected": -1},
            {"args": [1234567890123456789, 9876543210987654321], "expected": 0},
        ],
        "reference_code": '''def jacobi_symbol(a, n):
    if n <= 0 or n % 2 == 0:
        raise ValueError("n must be positive odd")
    a %= n
    res = 1
    while a != 0:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                res = -res
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            res = -res
        a %= n
    return res if n == 1 else 0
''',
    },
    {
        "id": "CODE60-034",
        "domain": DOMAIN,
        "subdomain": "poly_mod_inverse",
        "fn_name": "poly_mod_inv",
        "signature": "def poly_mod_inv(a: list[int], mod_poly: list[int], p: int) -> list[int] | None:",
        "spec": (
            "Compute the multiplicative inverse of polynomial `a` modulo `mod_poly` over finite field F_p (p prime), "
            "where polynomials are lowest-degree-first `[c_0, c_1, ...]`. Return the canonical reduced inverse polynomial `inv` "
            "(trailing zeros stripped, coefficients in `0..p-1`, `deg(inv) < deg(mod_poly)`) such that `(a * inv) % mod_poly == [1]`, "
            "or `None` if `gcd(a, mod_poly) != 1` or `deg(mod_poly) <= 0`."
        ),
        "public_examples": [
            {"args": [[1, 1], [1, 1, 0, 1], 2], "expected": [0, 1, 1]},
            {"args": [[1, 1], [1, 0, 1], 2], "expected": None},
        ],
        "public_probes": [
            [[1, 1], [1, 1, 0, 1], 2],
            [[1, 1], [1, 0, 1], 2],
            [[2, 1], [1, 0, 1], 3],
            [[0, 0], [1, 1, 1], 5],
            [[3], [2, 1, 1], 7],
            [[1, 2, 1], [1, 1, 0, 1], 5],
            [[2, 3], [5], 7],
            [[1, 0, 1], [1, 1, 0, 1, 1], 2],
        ],
        "hidden_tests": [
            {"args": [[2, 1], [1, 0, 1], 3], "expected": [1, 1]},
            {"args": [[0, 0], [1, 1, 1], 5], "expected": None},
            {"args": [[3], [2, 1, 1], 7], "expected": [5]},
            {"args": [[1, 2, 1], [1, 1, 0, 1], 5], "expected": [1, 2, 4]},
            {"args": [[2, 3], [5], 7], "expected": None},
            {"args": [[1, 0, 1], [1, 1, 0, 1, 1], 2], "expected": None},
            {"args": [[1, 1, 0, 1], [1, 1, 0, 0, 1], 2], "expected": [1, 0, 1]},
            {"args": [[0, 1], [2, 0, 1], 5], "expected": [0, 2]},
        ],
        "reference_code": '''def poly_mod_inv(a, mod_poly, p):
    def norm(x):
        r = [c % p for c in x]
        while r and r[-1] == 0:
            r.pop()
        return r
    def sub(u, v):
        m = max(len(u), len(v))
        return norm([((u[i] if i < len(u) else 0) - (v[i] if i < len(v) else 0)) % p for i in range(m)])
    def mul(u, v):
        if not u or not v:
            return []
        out = [0] * (len(u) + len(v) - 1)
        for i, cu in enumerate(u):
            for j, cv in enumerate(v):
                out[i + j] = (out[i + j] + cu * cv) % p
        return norm(out)
    def divmod_p(u, v):
        u = norm(u)
        v = norm(v)
        dv = len(v) - 1
        inv_lv = pow(v[-1], -1, p)
        if len(u) < len(v):
            return [], u
        q = [0] * (len(u) - len(v) + 1)
        while u and len(u) - 1 >= dv:
            sh = len(u) - 1 - dv
            c = (u[-1] * inv_lv) % p
            q[sh] = c
            for i in range(len(v)):
                u[sh + i] = (u[sh + i] - c * v[i]) % p
            u = norm(u)
        return norm(q), u
    m = norm(mod_poly)
    if len(m) <= 1:
        return None
    r0, r1 = m, norm(a)
    t0, t1 = [], [1]
    while r1:
        q, r2 = divmod_p(r0, r1)
        r0, r1 = r1, r2
        t0, t1 = t1, sub(t0, mul(q, t1))
    if len(r0) != 1:
        return None
    inv_c = pow(r0[0], -1, p)
    res = [(c * inv_c) % p for c in t0]
    _, rem = divmod_p(res, m)
    return rem
''',
    },
    {
        "id": "CODE60-035",
        "domain": DOMAIN,
        "subdomain": "berlekamp_massey_mod_p",
        "fn_name": "shortest_lfsr_mod_p",
        "signature": "def shortest_lfsr_mod_p(seq: list[int], p: int) -> list[int]:",
        "spec": (
            "Given a sequence `seq` over F_p (p prime), use the Berlekamp-Massey algorithm to find the shortest linear recurrence "
            "`s[n] = sum_{i=1..L} c[i-1] * s[n-i] (mod p)` for all `n >= L`. Return `[c[0], ..., c[L-1]]` with each `c[i] in 0..p-1`. "
            "For an all-zero sequence (or empty sequence), return `[]`."
        ),
        "public_examples": [
            {"args": [[1, 1, 2, 3, 5, 8], 101], "expected": [1, 1]},
            {"args": [[0, 0, 0], 7], "expected": []},
        ],
        "public_probes": [
            [[1, 1, 2, 3, 5, 8], 101],
            [[0, 0, 0], 7],
            [[0, 0, 1, 2, 4, 8], 17],
            [[1, 2, 5, 12, 29, 70], 101],
            [[1, 3, 2, 6, 4, 5], 7],
            [[2, 4, 8, 16], 101],
            [[0, 1, 0, 0, 0], 5],
            [[1, 0, 1, 1, 0, 0, 1, 0], 2],
        ],
        "hidden_tests": [
            {"args": [[0, 0, 1, 2, 4, 8], 17], "expected": [2, 0, 0]},
            {"args": [[1, 2, 5, 12, 29, 70], 101], "expected": [2, 1]},
            {"args": [[1, 3, 2, 6, 4, 5], 7], "expected": [3]},
            {"args": [[2, 4, 8, 16], 101], "expected": [2]},
            {"args": [[0, 1, 0, 0, 0], 5], "expected": [0, 0]},
            {"args": [[1, 0, 1, 1, 0, 0, 1, 0], 2], "expected": [1, 0, 0, 1]},
            {"args": [[1, 2, 4, 9, 20, 44, 97], 1000000007], "expected": [2, 0, 1]},
            {"args": [[], 7], "expected": []},
        ],
        "reference_code": '''def shortest_lfsr_mod_p(seq, p):
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for n in range(len(seq)):
        d = seq[n] % p
        for i in range(1, L + 1):
            d = (d + C[i] * seq[n - i]) % p
        if d == 0:
            m += 1
        else:
            T = list(C)
            coef = (d * pow(b, -1, p)) % p
            if len(C) < len(B) + m:
                C.extend([0] * (len(B) + m - len(C)))
            for i in range(len(B)):
                C[i + m] = (C[i + m] - coef * B[i]) % p
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1
    return [(-C[i]) % p for i in range(1, L + 1)]
''',
    },
    {
        "id": "CODE60-036",
        "domain": DOMAIN,
        "subdomain": "deterministic_miller_rabin_64",
        "fn_name": "next_prime_64",
        "signature": "def next_prime_64(n: int) -> int:",
        "spec": (
            "Return the smallest prime number STRICTLY GREATER than `n` (for any integer `n >= -100` up to `10^15`). "
            "MUST be 100% deterministic and exact on Carmichael numbers (e.g., 561, 1105, 1729, 341550071728321) and small inputs (`n <= 1` returns `2`)."
        ),
        "public_examples": [
            {"args": [1], "expected": 2},
            {"args": [560], "expected": 563},
        ],
        "public_probes": [
            [1],
            [560],
            [-10],
            [2],
            [341550071728320],
            [1000000000000],
            [1728],
            [999999999989],
        ],
        "hidden_tests": [
            {"args": [-10], "expected": 2},
            {"args": [2], "expected": 3},
            {"args": [341550071728320], "expected": 341550071728361},
            {"args": [1000000000000], "expected": 1000000000039},
            {"args": [1728], "expected": 1733},
            {"args": [999999999989], "expected": 1000000000039},
            {"args": [3215031750], "expected": 3215031767},
            {"args": [4759123140], "expected": 4759123151},
        ],
        "reference_code": '''def next_prime_64(n):
    def is_prime(x):
        if x < 2:
            return False
        small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
        for p in small:
            if x == p:
                return True
            if x % p == 0:
                return False
        d = x - 1
        s = 0
        while d % 2 == 0:
            d //= 2
            s += 1
        for a in small:
            if a >= x:
                continue
            v = pow(a, d, x)
            if v == 1 or v == x - 1:
                continue
            for _ in range(s - 1):
                v = (v * v) % x
                if v == x - 1:
                    break
            else:
                return False
        return True
    if n < 2:
        return 2
    cand = n + 1 if (n + 1) % 2 == 1 else n + 2
    while not is_prime(cand):
        cand += 2
    return cand
''',
    },
    {
        "id": "CODE60-037",
        "domain": DOMAIN,
        "subdomain": "crc32_ieee_exact",
        "fn_name": "crc32_ieee_bitwise",
        "signature": "def crc32_ieee_bitwise(data: list[int], init_crc: int = 0) -> int:",
        "spec": (
            "Compute the standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320, initial XOR 0xFFFFFFFF, final XOR 0xFFFFFFFF) "
            "over byte list `data` (0..255), supporting incremental continuation via `init_crc` (the previously finalized CRC-32 of an earlier chunk, "
            "matching `zlib.crc32(bytes(data), init_crc) & 0xFFFFFFFF`). Return an unsigned 32-bit integer."
        ),
        "public_examples": [
            {"args": [[49, 50, 51, 52, 53, 54, 55, 56, 57], 0], "expected": 0xCBF43926},
            {"args": [[], 0], "expected": 0},
        ],
        "public_probes": [
            [[49, 50, 51, 52, 53, 54, 55, 56, 57], 0],
            [[], 0],
            [[0], 0],
            [[255], 0],
            [[54, 55, 56, 57], 0xCBF53A1C],
            [[1, 2, 3, 4], 0x12345678],
            [[0, 0, 0, 0], 0],
            [[65, 66, 67], 0],
        ],
        "hidden_tests": [
            {"args": [[0], 0], "expected": 0xD202EF8D},
            {"args": [[255], 0], "expected": 0xFF000000},
            {"args": [[54, 55, 56, 57], 0xCBF53A1C], "expected": 0xCBF43926},
            {"args": [[1, 2, 3, 4], 0x12345678], "expected": 0x3815A303},
            {"args": [[0, 0, 0, 0], 0], "expected": 0x2144DF1C},
            {"args": [[65, 66, 67], 0], "expected": 0xA3830348},
            {"args": [[], 0xDEADBEEF], "expected": 0xDEADBEEF},
            {"args": [[53, 54, 55, 56, 57], 0x9BE3E0A3], "expected": 0xCBF43926},
        ],
        "reference_code": '''def crc32_ieee_bitwise(data, init_crc=0):
    crc = (init_crc & 0xFFFFFFFF) ^ 0xFFFFFFFF
    for b in data:
        crc ^= (b & 0xFF)
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xEDB88320
            else:
                crc >>= 1
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF
''',
    },
    {
        "id": "CODE60-038",
        "domain": DOMAIN,
        "subdomain": "gray_code_distance",
        "fn_name": "gray_code_steps_between",
        "signature": "def gray_code_steps_between(a: int, b: int) -> int:",
        "spec": (
            "In the standard binary-reflected Gray code sequence `G(k) = k ^ (k >> 1)`, given two nonnegative integers `a` and `b` "
            "(representing two Gray-coded bit patterns, up to 256 bits!), return the exact signed step count `pos(b) - pos(a)` "
            "in the Gray sequence (i.e. `G^{-1}(b) - G^{-1}(a)`)."
        ),
        "public_examples": [
            {"args": [0b010, 0b110], "expected": 1},
            {"args": [0b100, 0b001], "expected": -6},
        ],
        "public_probes": [
            [0b010, 0b110],
            [0b100, 0b001],
            [0, 0],
            [0b111, 0b100],
            [1 << 60, (1 << 60) | 1],
            [0xAAAA, 0x5555],
            [15, 8],
            [0, 1 << 100],
        ],
        "hidden_tests": [
            {"args": [0, 0], "expected": 0},
            {"args": [0b111, 0b100], "expected": 2},
            {"args": [1 << 60, (1 << 60) | 1], "expected": -1},
            {"args": [0xAAAA, 0x5555], "expected": -26214},
            {"args": [15, 8], "expected": 5},
            {"args": [0, 1 << 100], "expected": (1 << 101) - 1},
            {"args": [0b1100, 0b1010], "expected": 4},
            {"args": [1 << 10, (1 << 10) ^ (1 << 9)], "expected": -1023},
        ],
        "reference_code": '''def gray_code_steps_between(a, b):
    def inv_gray(g):
        n = 0
        while g:
            n ^= g
            g >>= 1
        return n
    return inv_gray(b) - inv_gray(a)
''',
    },
    {
        "id": "CODE60-039",
        "domain": DOMAIN,
        "subdomain": "farey_neighbors",
        "fn_name": "farey_neighbors",
        "signature": "def farey_neighbors(p: int, q: int, n: int) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:",
        "spec": (
            "Given a reduced fraction `p / q` in `[0, 1]` with `1 <= q <= n` (`gcd(p, q) == 1`), return its exact immediate predecessor "
            "and immediate successor `(prev_frac, next_frac)` in the Farey sequence `F_n` (all reduced fractions in `[0, 1]` with denominator <= n) "
            "in O(log q) time (do NOT enumerate O(n^2) fractions, since n may be up to 10^9). Use `None` when `p/q == 0/1` (no predecessor) or `1/1` (no successor)."
        ),
        "public_examples": [
            {"args": [1, 3, 5], "expected": [[1, 4], [2, 5]]},
            {"args": [0, 1, 5], "expected": [None, [1, 5]]},
        ],
        "public_probes": [
            [1, 3, 5],
            [0, 1, 5],
            [1, 1, 7],
            [2, 5, 8],
            [3, 7, 10],
            [1, 2, 1000000],
            [71, 226, 5000],
            [5, 8, 13],
        ],
        "hidden_tests": [
            {"args": [1, 1, 7], "expected": [[6, 7], None]},
            {"args": [2, 5, 8], "expected": [[3, 8], [3, 7]]},
            {"args": [3, 7, 10], "expected": [[2, 5], [4, 9]]},
            {"args": [1, 2, 1000000], "expected": [[499999, 999999], [500000, 999999]]},
            {"args": [71, 226, 5000], "expected": [[1551, 4937], [1502, 4781]]},
            {"args": [5, 8, 13], "expected": [[8, 13], [7, 11]]},
            {"args": [1, 4, 4], "expected": [[0, 1], [1, 3]]},
            {"args": [7, 11, 1000000000], "expected": [[636363635, 999999998], [636363632, 999999993]]},
        ],
        "reference_code": '''def farey_neighbors(p, q, n):
    if p == 0 and q == 1:
        return (None, (1, n))
    if p == 1 and q == 1:
        return ((n - 1, n), None)
    # Predecessor a/b satisfies p*b - q*a = 1 => p*b == 1 (mod q), maximize b <= n
    b0 = pow(p, -1, q)
    b = b0 + ((n - b0) // q) * q
    a = (p * b - 1) // q
    # Successor c/d satisfies q*c - p*d = 1 => -p*d == 1 (mod q) => d == -b0 (mod q), maximize d <= n
    d0 = (-b0) % q
    if d0 == 0:
        d0 = q
    d = d0 + ((n - d0) // q) * q
    c = (p * d + 1) // q
    return ((a, b), (c, d))
''',
    },
    {
        "id": "CODE60-040",
        "domain": DOMAIN,
        "subdomain": "matrix_linear_recurrence",
        "fn_name": "nth_linear_recurrence_mod",
        "signature": "def nth_linear_recurrence_mod(init: list[int], coeffs: list[int], n: int, mod: int) -> int:",
        "spec": (
            "Given initial terms `a[0..k-1] = init` and recurrence coefficients `coeffs = [c_1, ..., c_k]` defining "
            "`a[m] = (c_1 * a[m-1] + c_2 * a[m-2] + ... + c_k * a[m-k]) mod mod` for `m >= k`, return `a[n] mod mod` "
            "for `0 <= n <= 10^18` and `mod >= 1` (handle `n < k`, negative `init`/`coeffs`, `k == 1`, and `mod == 1`)."
        ),
        "public_examples": [
            {"args": [[0, 1], [1, 1], 10, 1000], "expected": 55},
            {"args": [[3, 5], [2, -1], 0, 7], "expected": 3},
        ],
        "public_probes": [
            [[0, 1], [1, 1], 10, 1000],
            [[3, 5], [2, -1], 0, 7],
            [[1, 2, 3], [1, 1, 1], 20, 1000000007],
            [[5], [3], 1000000000000, 1000000007],
            [[-2, 4], [1, -2], 15, 97],
            [[7, 9], [1, 1], 100, 1],
            [[1, 0, 0], [0, 1, 1], 50, 10007],
            [[1, 2], [0, 0], 5, 13],
        ],
        "hidden_tests": [
            {"args": [[1, 2, 3], [1, 1, 1], 20, 1000000007], "expected": 187427},
            {"args": [[5], [3], 1000000000000, 1000000007], "expected": (5 * pow(3, 1000000000000, 1000000007)) % 1000000007},
            {"args": [[-2, 4], [1, -2], 15, 97], "expected": 56},
            {"args": [[7, 9], [1, 1], 100, 1], "expected": 0},
            {"args": [[1, 0, 0], [0, 1, 1], 50, 10007], "expected": 5876},
            {"args": [[1, 2], [0, 0], 5, 13], "expected": 0},
            {"args": [[0, 1], [1, 1], 1000000000000000000, 1000000007], "expected": 209783453},
            {"args": [[-5, 2], [1, 1], 1, 7], "expected": 2},
        ],
        "reference_code": '''def nth_linear_recurrence_mod(init, coeffs, n, mod):
    if mod == 1:
        return 0
    k = len(coeffs)
    if n < k:
        return init[n] % mod
    def mmul(A, B):
        res = [[0] * k for _ in range(k)]
        for i in range(k):
            for t in range(k):
                ait = A[i][t]
                if ait:
                    for j in range(k):
                        res[i][j] = (res[i][j] + ait * B[t][j]) % mod
        return res
    M = [[0] * k for _ in range(k)]
    for j in range(k):
        M[0][j] = coeffs[j] % mod
    for i in range(1, k):
        M[i][i - 1] = 1
    R = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    exp = n - k + 1
    while exp > 0:
        if exp & 1:
            R = mmul(R, M)
        M = mmul(M, M)
        exp >>= 1
    vec = [init[k - 1 - i] % mod for i in range(k)]
    return sum(R[0][j] * vec[j] for j in range(k)) % mod
''',
    },
]
