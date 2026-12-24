#!/usr/bin/env python3
"""Entry 021: Live Zoe-Escalated Micro-LoRA Coprocessor Repair Inside Active $GEM_SESSION.

Streams every pre-fix probe, Zoe escalation, live micro-LoRA gradient step,
post-fix verification, and N=24 held-out zero-forgetting audit directly into
`$GEM_SESSION` (or an isolated session when `--session` is passed).

Axiom: measurement != evidence != belief update != action
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

OMR_ROOT = Path(__file__).resolve().parents[2]
DASH_ROOT = Path("/home/cowboy/research/LLM-Research-Dashboard")
sys.path.insert(0, str(DASH_ROOT / "src"))
sys.path.insert(0, str(OMR_ROOT / "experiments" / "entry020_functiongemma_lora"))

from caustic.coprocessor import (  # noqa: E402
    ADAPTER_NPZ_PATH,
    DEFAULT_COPROCESSOR_MODEL,
    apply_lora_adapter_to_gguf,
    dispatch_gem_coprocessor,
    export_rank_adapter_from_ggufs,
    fix_coprocessor_live,
    install_gem_coprocessor,
    locate_ollama_base_gguf,
    verify_corrections_chain,
)
from caustic.events import CausticSession, resolve_active_session  # noqa: E402
from train_and_eval_entry020 import HELD_OUT_GEM8_CASES  # noqa: E402
from zoe_mode.engine import CONSTITUTIONAL_INVARIANTS, canonical_sha384  # noqa: E402

REPAIR_PROMPTS: list[tuple[str, str, dict[str, str]]] = [
    (
        "Consult the 9 sisters for a SHA-384 audit",
        "gem_sisters",
        {"task": "SHA-384 audit"},
    ),
    (
        "Compute the dominator CLR cut points for agent graph browser_sync_run.",
        "gem_tool_taint",
        {"trace_name": "browser_sync_run"},
    ),
]


def verify_zero_leakage() -> None:
    repair_set = {p.strip().lower() for p, _, _ in REPAIR_PROMPTS}
    held_set = {c["prompt"].strip().lower() for c in HELD_OUT_GEM8_CASES}
    overlap = repair_set & held_set
    assert not overlap, f"DATA LEAKAGE DETECTED: {overlap}"


def evaluate_held_out_gem8(
    model_name: str,
    *,
    session: CausticSession | None = None,
    tau: float = 0.12,
    commit_p1: float = 0.80,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    correct = 0
    spillover = 0
    escalated = 0
    for case in HELD_OUT_GEM8_CASES:
        res = dispatch_gem_coprocessor(
            case["prompt"],
            model=model_name,
            tau=tau,
            commit_p1=commit_p1,
            execute=False,
            zoe_fallback=False,
            session=session,
        )
        ok = res["tool_name"] == case["expected_tool"]
        if ok:
            correct += 1
        if res["spillover_detected"]:
            spillover += 1
        d = res["distribution"]
        if d["gate_action"] != "LOCAL_DISPATCH":
            escalated += 1
        rows.append({
            "id": case["id"],
            "expected": case["expected_tool"],
            "predicted": res["tool_name"],
            "correct": ok,
            "top1_prob": d["top1_prob"],
            "a_tau": d["a_tau"],
            "phi_4": d["phi_4"],
            "gate_action": d["gate_action"],
            "spillover": res["spillover_detected"],
            "firewall": res["firewall_verdict"],
            "latency_ms": res["latency_ms"],
        })
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": round(correct / max(1, len(rows)), 4),
        "spillover_count": spillover,
        "escalated_count": escalated,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Entry 021 live micro-LoRA fix inside active $GEM_SESSION.")
    ap.add_argument("--session", default=None, help="Override GEM session directory (defaults to active $GEM_SESSION).")
    ap.add_argument("--model", default=DEFAULT_COPROCESSOR_MODEL)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--update-adapter", action="store_true", help="Refresh bundled adapter NPZ if N=24 strictly improves.")
    ap.add_argument(
        "--out",
        default=str(OMR_ROOT / "evidence" / "entry021_live_coprocessor_fix_v3.json"),
    )
    args = ap.parse_args()

    verify_zero_leakage()
    session = resolve_active_session(args.session)
    print(f"[entry021] Streaming live into GEM session: {session.session_dir}", flush=True)

    # 1. Pre-fix held-out N=24 baseline (starting from clean Entry 020 adapter)
    print("[entry021] Step 1/5: Measuring pre-fix N=24 held-out baseline...", flush=True)
    pre_held = evaluate_held_out_gem8(args.model, session=session)
    print(
        f"[entry021] Pre-fix N=24: {pre_held['correct']}/{pre_held['n']} "
        f"({100*pre_held['accuracy']:.1f}%), spill={pre_held['spillover_count']}",
        flush=True,
    )

    # 2. Live Zoe-escalated micro-LoRA repairs streamed straight into $GEM_SESSION
    repairs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="entry021_ledger_") as td:
        ledger_path = Path(td) / "entry021_corrections.jsonl"
        for idx, (prompt, tool, targs) in enumerate(REPAIR_PROMPTS, 1):
            print(f"[entry021] Step 2.{idx}: Live Zoe escalation + micro-LoRA fix for -> {tool}", flush=True)
            res = fix_coprocessor_live(
                prompt,
                tool,
                targs,
                model_name=args.model,
                epochs=args.epochs,
                repeat_new=5,
                lr=args.lr,
                grad_accum=2,
                verify_live=True,
                session=session,
                ledger_path=ledger_path,
                on_step=lambda st: print(
                    f"  [lora ep {st['epoch']}/{st['epochs']} step {st['step']}/{st['total_steps']}] "
                    f"loss={st['loss']:.4f} ({st['elapsed_s']:.1f}s)",
                    flush=True,
                ),
            )
            print(
                f"  -> {res['status']} in {res['elapsed_s']:.1f}s | "
                f"{res['before']['tool_name']}(p1={res['before']['top1_prob']:.3f},A={res['before']['a_tau']}) -> "
                f"{res['after']['tool_name']}(p1={res['after']['top1_prob']:.3f},A={res['after']['a_tau']})",
                flush=True,
            )
            repairs.append(res)
        corr_ok, corr_n = verify_corrections_chain(ledger_path)

    # 3. Verify Repair 1 still holds after Repair 2 (sequential non-interference)
    print("[entry021] Step 3/5: Verifying both live repairs simultaneously (no interference)...", flush=True)
    rechecks: list[dict[str, Any]] = []
    for prompt, tool, _ in REPAIR_PROMPTS:
        rc = dispatch_gem_coprocessor(
            prompt,
            model=args.model,
            execute=False,
            zoe_fallback=False,
            session=session,
        )
        d = rc["distribution"]
        rechecks.append({
            "prompt": prompt,
            "expected": tool,
            "predicted": rc["tool_name"],
            "correct": rc["tool_name"] == tool,
            "top1_prob": d["top1_prob"],
            "a_tau": d["a_tau"],
            "phi_4": d["phi_4"],
            "can_execute": rc["can_execute"],
            "spillover": rc["spillover_detected"],
        })
        print(
            f"  [recheck] {rc['tool_name']} == {tool}: {rc['tool_name'] == tool} "
            f"(p1={d['top1_prob']:.3f}, A_tau={d['a_tau']}, exec={rc['can_execute']})",
            flush=True,
        )

    # 4. Post-fix held-out N=24 zero-forgetting & generalization audit
    print("[entry021] Step 4/5: Evaluating post-fix N=24 held-out suite (zero forgetting + GEM-12)...", flush=True)
    post_held = evaluate_held_out_gem8(args.model, session=session)
    rescued = [
        r["id"] for b, r in zip(pre_held["rows"], post_held["rows"]) if (not b["correct"]) and r["correct"]
    ]
    regressed = [
        r["id"] for b, r in zip(pre_held["rows"], post_held["rows"]) if b["correct"] and (not r["correct"])
    ]
    print(
        f"[entry021] Post-fix N=24: {post_held['correct']}/{post_held['n']} "
        f"({100*post_held['accuracy']:.1f}%), spill={post_held['spillover_count']}, "
        f"rescued={rescued}, regressed={regressed}",
        flush=True,
    )

    # 5. Optional pure-NumPy adapter round-trip check & bundle refresh
    roundtrip: dict[str, Any] | None = None
    if args.update_adapter and post_held["correct"] >= pre_held["correct"] and not regressed and post_held["spillover_count"] == 0:
        print("[entry021] Step 5/5: Exporting refreshed rank-8 adapter & verifying pure-NumPy round-trip...", flush=True)
        base_gguf = locate_ollama_base_gguf("functiongemma:latest")
        patched_gguf = locate_ollama_base_gguf(args.model)
        assert base_gguf is not None and patched_gguf is not None
        with tempfile.TemporaryDirectory(prefix="entry021_rt_") as td:
            cand_npz = Path(td) / "gem_functiongemma_lora_r8.npz"
            exp_info = export_rank_adapter_from_ggufs(base_gguf, patched_gguf, cand_npz, rank=8)
            rt_gguf = Path(td) / "rt_q8.gguf"
            patch_info = apply_lora_adapter_to_gguf(base_gguf, cand_npz, rt_gguf)
            mf = Path(td) / "Modelfile"
            mf.write_text(
                f"FROM {rt_gguf}\nTEMPLATE {{{{ .Prompt }}}}\nRENDERER functiongemma\nPARSER functiongemma\nPARAMETER top_k 64\nPARAMETER top_p 0.95\n",
                encoding="utf-8",
            )
            import subprocess
            subprocess.run(["ollama", "create", "gem-functiongemma-rt:latest", "-f", str(mf)], check=True, capture_output=True)
            rt_held = evaluate_held_out_gem8("gem-functiongemma-rt:latest", session=None)
            rt_r1 = dispatch_gem_coprocessor(REPAIR_PROMPTS[0][0], model="gem-functiongemma-rt:latest", session=None)
            rt_r2 = dispatch_gem_coprocessor(REPAIR_PROMPTS[1][0], model="gem-functiongemma-rt:latest", session=None)
            subprocess.run(["ollama", "rm", "gem-functiongemma-rt:latest"], check=False, capture_output=True)
            rt_ok = (
                rt_held["correct"] >= post_held["correct"]
                and rt_held["spillover_count"] == 0
                and rt_r1["tool_name"] == REPAIR_PROMPTS[0][1]
                and rt_r2["tool_name"] == REPAIR_PROMPTS[1][1]
            )
            if rt_ok:
                import shutil
                shutil.copy2(cand_npz, ADAPTER_NPZ_PATH)
                install_gem_coprocessor(model_name=args.model)
            roundtrip = {
                "rank": 8,
                "export": exp_info,
                "apply": patch_info,
                "rt_held_correct": rt_held["correct"],
                "rt_held_n": rt_held["n"],
                "rt_held_spillover": rt_held["spillover_count"],
                "rt_repair1_ok": rt_r1["tool_name"] == REPAIR_PROMPTS[0][1],
                "rt_repair2_ok": rt_r2["tool_name"] == REPAIR_PROMPTS[1][1],
                "bundled_adapter_updated": rt_ok,
                "new_adapter_sha384": hashlib.sha384(ADAPTER_NPZ_PATH.read_bytes()).hexdigest(),
            }
            print(
                f"[entry021] Round-trip r=8: {rt_held['correct']}/{rt_held['n']} spill={rt_held['spillover_count']} "
                f"updated={rt_ok} svd_err={exp_info['max_svd_rel_err']}",
                flush=True,
            )

    chain_ok, n_events = session.verify_chain()
    artifact: dict[str, Any] = {
        "entry": "021",
        "title": "Zoe-Escalated Live Micro-LoRA Coprocessor Repair Inside GEM",
        "zero_leakage_verified": True,
        "gem_session_dir": str(session.session_dir),
        "gem_session_chain_ok": chain_ok,
        "gem_session_events": n_events,
        "corrections_chain_ok": corr_ok,
        "corrections_count": corr_n,
        "pre_fix_held_out_gem8": pre_held,
        "live_repairs": repairs,
        "simultaneous_rechecks": rechecks,
        "post_fix_held_out_gem8": post_held,
        "rescued_ids": rescued,
        "regressed_ids": regressed,
        "roundtrip_adapter_r8": roundtrip,
        "constitutional": dict(CONSTITUTIONAL_INVARIANTS),
    }
    artifact["receipt_sha384"] = canonical_sha384(artifact)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"[entry021] Sealed -> {out_path} (SHA-384: {artifact['receipt_sha384'][:24]}...)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
