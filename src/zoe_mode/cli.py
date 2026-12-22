"""Command-line interface for Zoe Mode."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from .engine import CONSTITUTIONAL_INVARIANTS, ENGINE_VERSION, evaluate_zoe_mode


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="zoe-mode",
        description="Zoe Mode: 0-Cloud-Token Operational Metacognition Self-Observer CLI.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("status", help="Display Zoe Mode version and constitutional invariants.")
    p_st.add_argument("--json", action="store_true")

    p_ob = sub.add_parser("observe", help="Evaluate candidate hypotheses under pre-declared tau.")
    p_ob.add_argument("--options", required=True, help="JSON object mapping option_id -> score.")
    p_ob.add_argument("--tau", type=float, default=0.12)
    p_ob.add_argument("--domain", default="action", choices=["action", "intent", "self"])
    p_ob.add_argument("--source-kind", default="validated_reflection")
    p_ob.add_argument("--source-id", default="zoe-mode-cli")
    p_ob.add_argument("--trust", type=float, default=0.90)
    p_ob.add_argument("--strength", type=float, default=0.85)
    p_ob.add_argument("--represented-count", type=int, default=None)
    p_ob.add_argument("--var-id", type=float, default=None, help="Gustafson identifiable variance V_id.")
    p_ob.add_argument("--var-nonid", type=float, default=None, help="Gustafson non-identifiable floor V_nonid.")
    p_ob.add_argument("--open-boundary", action="store_true")
    p_ob.add_argument("--already-probabilities", action="store_true")
    p_ob.add_argument("--json", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "status":
        doc = {"mode": "zoe-mode", "version": ENGINE_VERSION, "constitutional": CONSTITUTIONAL_INVARIANTS}
        if args.json:
            print(json.dumps(doc, indent=2, ensure_ascii=True))
        else:
            print(f"Zoe Mode v{ENGINE_VERSION} [ACTIVE]")
            print(f"  Axiom: {CONSTITUTIONAL_INVARIANTS['axiom']}")
        return 0

    try:
        opts = json.loads(args.options)
        res = evaluate_zoe_mode(
            opts,
            tau=args.tau,
            domain=args.domain,
            source_kind=args.source_kind,
            source_id=args.source_id,
            trust=args.trust,
            strength=args.strength,
            represented_count=args.represented_count,
            var_identifiable=args.var_id,
            var_nonidentifiable=args.var_nonid,
            open_boundary=args.open_boundary,
            already_probabilities=args.already_probabilities,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=True))
    else:
        m = res["metrics"]
        print(f"Zoe Mode Observer -> {res['directive']} ({res['decision_gate']['action']})")
        print(
            f"  A_tau={m['a_tau']} | Phi_4={m['phi4']:.4f} | "
            f"K_band_norm={m['k_band_lipschitz_norm']:.4f} | margin={m['top1_margin']:.4f}"
        )
        print(f"  Reason : {res['decision_gate']['reason']}")
        print(f"  Receipt: {res['receipt_sha384'][:24]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
