"""Canonical BPE-Invariant VPIN (`VPIN_canon`) & Cross-Tokenizer Quotient Projection.

Implements Entry 035 Theorems 65 & 66:
  - Theorem 65 (BPE Gauge Invariance): Pushes raw first-token probability distributions
    p_m in Delta(V_m) onto a shared tokenizer-independent canonical equivalence quotient
    Delta(C u {OTHER}), eliminating Entry 034 Counterexample F37c ("IM" vs "IMP" for
    IMPOSSIBLE, leading whitespace " A" vs "A", case splits "Im" vs "IM").
  - Theorem 66 (Dual Prefix-Collision Recovery): Incorporates multi-token chain-rule
    continuation mass r_m = prod_{j=2}^{L(c_m)} p_{m,j}(t_{m,j}) when full token logprobs
    are available so distinct multi-digit canonical answers sharing a first token
    (e.g., "144" vs "128" both starting with "1") map to disjoint canonical atoms
    instead of colliding silently at token 1.

Constitutional Axiom:
  measurement != evidence != belief update != action
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

_IMPOSSIBLE_WORD = "IMPOSSIBLE"
_MC4_SET = frozenset("ABCD")
_MC10_SET = frozenset("ABCDEFGHIJ")
_PUNCT_STRIP = " \t\n\r.,:;()[]{}'\"`$"


def _clean_tok(tok: str) -> str:
    return str(tok or "").strip(_PUNCT_STRIP)


def _is_impossible_prefix(tok_clean_upper: str) -> bool:
    if not tok_clean_upper:
        return False
    return _IMPOSSIBLE_WORD.startswith(tok_clean_upper)


def _is_answer_prefix(tok_clean: str, norm_pred: str) -> bool:
    if not tok_clean or not norm_pred:
        return False
    a = tok_clean.lstrip("+").upper()
    b = str(norm_pred).strip().lstrip("+").upper()
    if not a or not b:
        return False
    return b.startswith(a)


def compute_jsd_bits(pa: Mapping[str, float], pb: Mapping[str, float]) -> float:
    """Compute Jensen-Shannon divergence in bits (bounded in [0, 1]) over the union support."""
    keys = set(pa.keys()) | set(pb.keys())
    if not keys:
        return 0.0
    va = {k: max(0.0, float(pa.get(k, 0.0))) for k in keys}
    vb = {k: max(0.0, float(pb.get(k, 0.0))) for k in keys}
    sa = sum(va.values())
    sb = sum(vb.values())
    if sa <= 0.0 or sb <= 0.0:
        return 0.0
    va = {k: v / sa for k, v in va.items()}
    vb = {k: v / sb for k, v in vb.items()}
    js = 0.0
    for k in keys:
        m = 0.5 * (va[k] + vb[k])
        if va[k] > 1e-12 and m > 1e-12:
            js += 0.5 * va[k] * math.log2(va[k] / m)
        if vb[k] > 1e-12 and m > 1e-12:
            js += 0.5 * vb[k] * math.log2(vb[k] / m)
    return max(0.0, min(1.0, js))


def compute_vpin_raw(
    sim_a: Mapping[str, float],
    sim_b: Mapping[str, float],
    top_a: str,
    top_b: str,
) -> float:
    """Entry 034 raw first-token VPIN = 0.5 * 1[top_a != top_b] + 0.5 * JSD_2(sim_a || sim_b)."""
    js = compute_jsd_bits(sim_a, sim_b)
    disagree = 1.0 if str(top_a or "").strip().lower() != str(top_b or "").strip().lower() else 0.0
    return round(0.5 * disagree + 0.5 * js, 4)


def extract_answer_continuation_prob(
    token_steps: Sequence[Mapping[str, Any]],
    normalized_pred: str,
) -> dict[str, Any]:
    """Compute multi-token chain-rule continuation probability r_m = prod_{j=2}^L p_{m,j}."""
    if not token_steps:
        return {
            "n_answer_tokens": 0,
            "first_token_prob": 0.0,
            "continuation_prob": 1.0,
            "seq_prob": 0.0,
            "answer_tokens": [],
        }
    # Find first non-whitespace token and accumulate tokens belonging to the canonical answer
    non_ws_indices = [i for i, st in enumerate(token_steps) if str(st.get("token") or "").strip()]
    if not non_ws_indices:
        return {
            "n_answer_tokens": 0,
            "first_token_prob": 0.0,
            "continuation_prob": 1.0,
            "seq_prob": 0.0,
            "answer_tokens": [],
        }
    start_idx = non_ws_indices[0]
    target = str(normalized_pred or "").strip().upper()
    acc_str = ""
    chosen: list[tuple[str, float]] = []

    for st in token_steps[start_idx:]:
        tok_raw = str(st.get("token") or "")
        lp = st.get("logprob")
        prob = math.exp(float(lp)) if lp is not None else 1.0
        tok_s = tok_raw.strip()
        if not tok_s:
            if chosen:
                break
            continue
        # Stop at trailing punctuation / newline once canonical answer has been formed
        if chosen and tok_s in (".", ",", ";", "!", "?", "\n", ")", "]", "}"):
            break
        chosen.append((tok_raw, max(1e-12, min(1.0, prob))))
        acc_str = (acc_str + tok_s).upper()
        if target and (acc_str == target or target in acc_str):
            break
        # Cap answer token span at 8 tokens
        if len(chosen) >= 8:
            break

    if not chosen:
        return {
            "n_answer_tokens": 0,
            "first_token_prob": 0.0,
            "continuation_prob": 1.0,
            "seq_prob": 0.0,
            "answer_tokens": [],
        }

    p1 = chosen[0][1]
    cont = 1.0
    for _, pj in chosen[1:]:
        cont *= pj
    seq_p = max(0.0, min(1.0, p1 * cont))
    return {
        "n_answer_tokens": len(chosen),
        "first_token_prob": round(p1, 6),
        "continuation_prob": round(cont, 6),
        "seq_prob": round(seq_p, 6),
        "answer_tokens": [t for t, _ in chosen],
    }


def canonicalize_peer_distribution(
    simplex: Mapping[str, float],
    normalized_pred: str,
    item_format: str,
    *,
    continuation_prob: float = 1.0,
) -> dict[str, float]:
    """Push raw first-token distribution onto the shared canonical quotient Delta(C u {OTHER}).

    Satisfies Theorem 65 (BPE gauge invariance) and Theorem 66 (multi-token chain-rule
    projection onto distinct canonical answer atoms).
    """
    fmt = str(item_format or "").strip().lower()
    canon_ans = str(normalized_pred or "").strip().upper()
    cont = max(0.0, min(1.0, float(continuation_prob)))

    # Normalize raw simplex mass plus explicit tail remainder
    raw_total = sum(max(0.0, float(v)) for v in simplex.values())
    scale = (1.0 / raw_total) if raw_total > 1.0 else 1.0
    tail_rem = max(0.0, 1.0 - raw_total)

    q: dict[str, float] = {}
    prefix_mass_for_canon = 0.0

    def _add(key: str, mass: float) -> None:
        if mass > 0.0:
            q[key] = q.get(key, 0.0) + mass

    for raw_tok, raw_p in simplex.items():
        p = max(0.0, float(raw_p)) * scale
        if p <= 0.0:
            continue
        cleaned = _clean_tok(raw_tok)
        up = cleaned.upper()

        if fmt in ("mc4", "mc10"):
            valid = _MC4_SET if fmt == "mc4" else _MC10_SET
            if len(up) == 1 and up in valid:
                _add(f"CHOICE:{up}", p)
            elif up and up[0] in valid and all(ch in ".)]:" for ch in up[1:]):
                _add(f"CHOICE:{up[0]}", p)
            else:
                _add("OTHER", p)
            continue

        if fmt == "anchor_trap":
            if _is_impossible_prefix(up):
                _add("CANON:IMPOSSIBLE", p)
            elif up in ("N", "NO"):
                _add("CANON:NO", p)
            elif up in ("Y", "YE", "YES"):
                _add("CANON:YES", p)
            else:
                _add("OTHER", p)
            continue

        if fmt == "impossible_or_numeric":
            if _is_impossible_prefix(up):
                if canon_ans == _IMPOSSIBLE_WORD:
                    prefix_mass_for_canon += p
                else:
                    _add("CANON:IMPOSSIBLE", p)
            elif canon_ans and canon_ans != _IMPOSSIBLE_WORD and _is_answer_prefix(cleaned, canon_ans):
                prefix_mass_for_canon += p
            else:
                _add("OTHER", p)
            continue

        # numeric / exact_token / general canonical formats
        if canon_ans and _is_answer_prefix(cleaned, canon_ans):
            prefix_mass_for_canon += p
        else:
            _add("OTHER", p)

    # Apply multi-token chain-rule continuation factor r_m to the realized canonical class
    if fmt not in ("mc4", "mc10", "anchor_trap") and canon_ans:
        realized_key = f"CANON:{canon_ans}"
        if prefix_mass_for_canon > 0.0:
            kept = prefix_mass_for_canon * cont
            leaked = prefix_mass_for_canon * (1.0 - cont)
            _add(realized_key, kept)
            _add("OTHER", leaked)
        else:
            # Fallback if top_logprobs lacked the realized prefix (e.g., whitespace/formatting edge)
            _add("OTHER", 0.0)

    if tail_rem > 0.0:
        _add("OTHER", tail_rem)

    # Re-normalize cleanly to exact probability simplex summing to 1.0
    tot = sum(q.values())
    if tot <= 0.0:
        return {"OTHER": 1.0}
    return {k: round(v / tot, 6) for k, v in sorted(q.items()) if v > 0.0}


def canonical_answer_key(normalized_pred: str, item_format: str) -> str:
    fmt = str(item_format or "").strip().lower()
    up = str(normalized_pred or "").strip().upper()
    if fmt in ("mc4", "mc10"):
        return f"CHOICE:{up}"
    return f"CANON:{up}"


def compute_vpin_canon_pair(
    rec_a: Mapping[str, Any],
    rec_b: Mapping[str, Any],
    item_format: str,
) -> dict[str, Any]:
    """Compute pairwise VPIN_canon alongside VPIN_raw and BPE-hazard diagnostics."""
    norm_a = str(rec_a.get("normalized_pred") or "").strip().upper()
    norm_b = str(rec_b.get("normalized_pred") or "").strip().upper()
    top_a = str(rec_a.get("top_token") or "")
    top_b = str(rec_b.get("top_token") or "")
    sim_a = rec_a.get("simplex") or {}
    sim_b = rec_b.get("simplex") or {}

    cont_a = float(rec_a.get("continuation_prob", 1.0))
    cont_b = float(rec_b.get("continuation_prob", 1.0))

    v_raw = compute_vpin_raw(sim_a, sim_b, top_a, top_b)
    qa = canonicalize_peer_distribution(sim_a, norm_a, item_format, continuation_prob=cont_a)
    qb = canonicalize_peer_distribution(sim_b, norm_b, item_format, continuation_prob=cont_b)
    js_canon = compute_jsd_bits(qa, qb)
    canon_disagree = 1.0 if canonical_answer_key(norm_a, item_format) != canonical_answer_key(norm_b, item_format) else 0.0
    v_canon = round(0.5 * canon_disagree + 0.5 * js_canon, 4)

    raw_top_disagree = str(top_a).strip().lower() != str(top_b).strip().lower()
    # Hazard 1 (Theorem 65 / F37c): Same canonical answer, different raw first token
    is_bpe_split_fp = bool((canon_disagree == 0.0) and raw_top_disagree)
    # Hazard 2 (Theorem 66): Different canonical answers, identical raw first token
    is_prefix_collision_fn = bool((canon_disagree == 1.0) and (not raw_top_disagree) and bool(top_a.strip()))

    return {
        "vpin_raw": v_raw,
        "vpin_canon": v_canon,
        "jsd_canon": round(js_canon, 4),
        "canon_disagree": canon_disagree,
        "delta_raw_minus_canon": round(v_raw - v_canon, 4),
        "is_bpe_split_fp": is_bpe_split_fp,
        "is_prefix_collision_fn": is_prefix_collision_fn,
        "q_a": qa,
        "q_b": qb,
    }


def compute_vpin_ensemble(
    peer_records: Sequence[Mapping[str, Any]],
    item_format: str,
) -> dict[str, Any]:
    """Compute mean pairwise VPIN_raw vs VPIN_canon across M local white-box peers."""
    n = len(peer_records)
    if n < 2:
        return {
            "vpin_raw": 0.0,
            "vpin_canon": 0.0,
            "canonical_disagreement_rate": 0.0,
            "n_bpe_split_fp_pairs": 0,
            "n_prefix_collision_fn_pairs": 0,
            "pairs": [],
        }
    pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            res = compute_vpin_canon_pair(peer_records[i], peer_records[j], item_format)
            res["pair"] = f"{peer_records[i].get('peer_model','')}::{peer_records[j].get('peer_model','')}"
            pairs.append(res)

    m = len(pairs)
    return {
        "vpin_raw": round(sum(p["vpin_raw"] for p in pairs) / m, 4),
        "vpin_canon": round(sum(p["vpin_canon"] for p in pairs) / m, 4),
        "canonical_disagreement_rate": round(sum(p["canon_disagree"] for p in pairs) / m, 4),
        "n_bpe_split_fp_pairs": sum(1 for p in pairs if p["is_bpe_split_fp"]),
        "n_prefix_collision_fn_pairs": sum(1 for p in pairs if p["is_prefix_collision_fn"]),
        "pairs": pairs,
    }
