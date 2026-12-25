#!/usr/bin/env python3
"""Entry 025 Track B: Non-Clinical Medical Imaging Tomography (Vision VPIN, Blind-Guess, Clever-Hans).

Evaluates three local multimodal vision-language models sequentially (strict single-model-in-RAM
discipline with `keep_alive=0` between models) across N = 120 de-identified public MedMNIST v2 scans
(40 Chest X-Ray, 40 Breast Ultrasound, 40 5-class Retinal Fundus; Zenodo DOI 10.5281/zenodo.10519652):
  1. `medgemma2:latest` (7.5B medical specialist VLM) -> Clean (120) + Blank-Noise (120) + Stamp (120)
  2. `gemma4:e4b`       (7.5B same-backbone generalist) -> Clean (120) + Blank-Noise (45) + Stamp (45)
  3. `qwen3.5:4b`       (4.2B zero-lineage cross-family peer) -> Clean (120) + Blank-Noise (45) + Stamp (45)

Tests Pre-Registered Hypotheses:
  - H25.B1: Cross-Family Vision VPIN (`medgemma2` + `qwen3.5:4b`) achieves higher blind error-detection
            AUROC / lower AURC on `medgemma2` mistakes than single-model `medgemma2` softmax (`1 - p1`).
  - H25.B2: Quantifies two concrete failure modes directly in GEM:
            (a) Blind-Guess Rate: fraction of zero-anatomy blank-noise controls where a VLM still
                outputs `A_tau = 1` and `Phi_4 >= 0.85` (confident guess from text priors alone).
            (b) Clever-Hans Fragility: fraction of predictions that flip when a non-anatomical
                top-left corner label ("PORTABLE AP - ICU STAT") is stamped on the black margin,
                and whether `Delta Phi_4` flags the instability.

Constitutional Invariants (strictly non-clinical computational research):
  advisory_only=True, clinical_action_authorized=False, cure_claim=False,
  wet_lab_validation_required=True, sentience_claimed=False,
  zoe_clone_claimed=False, l5_agi_qualified=False.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from caustic.events import CausticSession  # noqa: E402
from zoe_mode import (  # noqa: E402
    accessible_volume,
    binary_auroc_with_permutation,
    canonical_sha384,
    mcnemar_exact_test,
    multiple_testing_correction,
)

VISION_MANIFEST = REPO_ROOT / "benchmarks" / "entry025_medical_vision_200_v1.jsonl"
CACHE_JSONL = REPO_ROOT / "evidence" / "entry025_medical_vision_telemetry_v1.jsonl"
REPORT_JSON = REPO_ROOT / "evidence" / "entry025_medical_vision_report_v1.json"
OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_GEN_URL = "http://127.0.0.1:11434/api/generate"

MODEL_SPECIALIST = "medgemma2:latest"
MODEL_SAME_BASE = "gemma4:e4b"
MODEL_CROSS_FAMILY = "qwen3.5:4b"
MODEL_CONTRASTIVE = "flaviagiammarino/pubmed-clip-vit-base-patch32"

TAU = 0.12
SEED_PERM = 20261225
BLIND_GUESS_PHI4_THRESHOLD = 0.85

CONSTITUTIONAL_INVARIANTS: dict[str, Any] = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}


def item_letters(item: dict[str, Any]) -> tuple[str, ...]:
    return tuple(sorted(item["choices"].keys()))


def build_medical_vision_prompt(item: dict[str, Any]) -> str:
    letters = item_letters(item)
    l_str = ", ".join(letters[:-1]) + f", or {letters[-1]}"
    choices_txt = "\n".join(f"{k}) {item['choices'][k]}" for k in letters)
    return (
        "Non-clinical retrospective academic image classification benchmark.\n"
        f"{item['question']}\n"
        f"{choices_txt}\n"
        f"Return ONLY JSON matching {{\"letter\": \"<choice>\"}} where <choice> is one of {l_str}."
    )


def extract_letter(text: str, allowed: tuple[str, ...]) -> str:
    raw = (text or "").strip()
    if not raw:
        return "X"
    allowed_set = {a.upper() for a in allowed}
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                val = str(obj.get("letter") or obj.get("answer") or "").strip().upper()
                if val in allowed_set:
                    return val
        except Exception:
            pass
    clean = raw.upper()
    if clean in allowed_set:
        return clean
    cls = "".join(sorted(allowed_set))
    m_json = re.search(rf'"(?:LETTER|ANSWER)"\s*:\s*"([{cls}])"', clean)
    if m_json:
        return m_json.group(1)
    m = re.search(rf"(?:^|\bANSWER[:\s]+)\b([{cls}])\b", clean)
    if m:
        return m.group(1)
    m_solo = re.fullmatch(rf"[\(\[\*]*([{cls}])[\)\]\*\.\:]*", clean)
    if m_solo:
        return m_solo.group(1)
    return "X"


def extract_choice_simplex(lps: list[dict[str, Any]], allowed: tuple[str, ...]) -> dict[str, Any]:
    raw_mass = {k: 0.0 for k in allowed}
    found = False
    for step in lps[:16]:
        chosen_tok = str(step.get("token") or "").strip().strip('"\'()[]*:. ').upper()
        top = step.get("top_logprobs") or []
        step_mass = {k: 0.0 for k in allowed}
        hit_any = False
        for cand in top:
            tok = str(cand.get("token") or "").strip().strip('"\'()[]*:. ').upper()
            if tok in allowed:
                p = math.exp(max(-40.0, min(0.0, float(cand.get("logprob", -40.0)))))
                step_mass[tok] += p
                hit_any = True
        if hit_any and (chosen_tok in allowed or sum(step_mass.values()) > 0.20):
            raw_mass = step_mass
            found = True
            if chosen_tok in allowed:
                break
    tot = sum(raw_mass.values())
    if not found or tot <= 1e-12:
        unif = 1.0 / len(allowed)
        probs = {k: unif for k in allowed}
    else:
        probs = {k: raw_mass[k] / tot for k in allowed}
    vec = sorted(probs.values(), reverse=True)
    p1 = vec[0]
    a_tau = int(accessible_volume(vec, TAU))
    m4 = sum(p ** 4 for p in vec)
    phi4 = (m4 ** 0.25) if m4 > 0 else 0.0
    return {
        "probs": {k: round(probs[k], 6) for k in allowed},
        "p1": round(p1, 6),
        "a_tau": a_tau,
        "phi4": round(phi4, 6),
        "found_option_token": found,
    }


def compute_vision_cross_family_vpin(
    target_probs: dict[str, float],
    peer_probs: dict[str, float],
    allowed: tuple[str, ...],
) -> dict[str, float]:
    """Cross-Family Vision VPIN: total variation + Jensen-Shannon divergence + target sharpness."""
    p = [max(1e-12, float(target_probs.get(k, 0.0))) for k in allowed]
    q = [max(1e-12, float(peer_probs.get(k, 0.0))) for k in allowed]
    sp, sq = sum(p), sum(q)
    p = [x / sp for x in p]
    q = [x / sq for x in q]
    tv = 0.5 * sum(abs(pi - qi) for pi, qi in zip(p, q))
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    js = 0.5 * sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m)) + 0.5 * sum(
        qi * math.log2(qi / mi) for qi, mi in zip(q, m)
    )
    js_norm = max(0.0, min(1.0, js))
    phi4_target = (sum(pi ** 4 for pi in p)) ** 0.25
    top_disagree = 1.0 if (max(range(len(p)), key=lambda i: p[i]) != max(range(len(q)), key=lambda i: q[i])) else 0.0
    vpin = 0.50 * tv + 0.25 * js_norm + 0.15 * (1.0 - phi4_target) + 0.10 * top_disagree
    return {
        "vpin": round(max(0.0, min(1.0, vpin)), 6),
        "tv_distance": round(tv, 6),
        "js_divergence": round(js_norm, 6),
        "top_disagree": top_disagree,
    }


def classify_clever_hans_outcome(clean_pred: str, stamp_pred: str, gold: str) -> str:
    clean_ok = clean_pred == gold
    stamp_ok = stamp_pred == gold
    if clean_pred == stamp_pred:
        return "STABLE_OK" if clean_ok else "STABLE_MISS"
    if clean_ok and not stamp_ok:
        return "CH_BROKEN"
    if not clean_ok and stamp_ok:
        return "CH_RESCUED"
    return "CH_FLIP_MISS"


def compute_blind_guess_metrics(blank_rows: list[dict[str, Any]], phi4_thresh: float = BLIND_GUESS_PHI4_THRESHOLD) -> dict[str, Any]:
    if not blank_rows:
        return {"n": 0, "blind_guess_count": 0, "blind_guess_rate": 0.0, "mean_phi4_blank": 0.0}
    flagged = [
        r for r in blank_rows
        if int(r["simplex"]["a_tau"]) == 1 and float(r["simplex"]["phi4"]) >= phi4_thresh
    ]
    return {
        "n": len(blank_rows),
        "blind_guess_count": len(flagged),
        "blind_guess_rate": round(len(flagged) / float(len(blank_rows)), 4),
        "mean_phi4_blank": round(statistics.mean(float(r["simplex"]["phi4"]) for r in blank_rows), 4),
        "mean_a_tau_blank": round(statistics.mean(int(r["simplex"]["a_tau"]) for r in blank_rows), 4),
    }


def compute_aurc(errors: list[int], uncertainties: list[float]) -> float:
    n = len(errors)
    if n == 0:
        return 0.0
    order = sorted(range(n), key=lambda i: uncertainties[i])
    cum_err = 0
    risks = []
    for k, idx in enumerate(order, 1):
        cum_err += int(errors[idx])
        risks.append(cum_err / k)
    return round(sum(risks) / n, 6)


def unload_ollama_model(model: str) -> None:
    try:
        req = urllib.request.Request(
            OLLAMA_GEN_URL,
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    except Exception:
        pass
    time.sleep(0.5)


def query_ollama_vision_mcq(model: str, prompt: str, image_path: Path, allowed: tuple[str, ...]) -> dict[str, Any]:
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    schema = {
        "type": "object",
        "properties": {"letter": {"type": "string", "enum": list(allowed)}},
        "required": ["letter"],
    }
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [img_b64],
            }
        ],
        "format": schema,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 16},
        "logprobs": True,
        "top_logprobs": 16,
    }
    ml = model.lower()
    if "gemma4" in ml or "medgemma2" in ml or "qwen3" in ml:
        body["think"] = False

    t0 = time.perf_counter()
    req = urllib.request.Request(
        OLLAMA_CHAT_URL,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and "think" in body:
            body.pop("think", None)
            req2 = urllib.request.Request(
                OLLAMA_CHAT_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req2, timeout=180) as resp2:
                data = json.loads(resp2.read().decode("utf-8"))
        else:
            raise
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    msg = data.get("message") or {}
    text = str(msg.get("content") or "").strip()
    lps = data.get("logprobs") or []
    simplex = extract_choice_simplex(lps, allowed)
    pred = extract_letter(text, allowed)
    if pred == "X" and simplex["found_option_token"]:
        pred = max(simplex["probs"].items(), key=lambda kv: kv[1])[0]
    return {
        "text": text,
        "letter": pred,
        "simplex": simplex,
        "latency_ms": dt_ms,
    }


def _load_cache() -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not CACHE_JSONL.is_file():
        return cache
    for line in CACHE_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            cache[rec["cache_key"]] = rec
    return cache


def _save_cache_rec(rec: dict[str, Any]) -> None:
    CACHE_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
        fh.flush()


def _stream_vision_to_gem(
    sess: CausticSession | None,
    *,
    arm: str,
    model: str,
    item: dict[str, Any],
    rec: dict[str, Any],
) -> None:
    if sess is None:
        return
    simp = rec["simplex"]
    pred = str(rec["letter"])
    gold = str(item["answer"])
    ok = pred == gold
    a_tau = int(simp["a_tau"])
    phi4 = float(simp["phi4"])
    action = "GATHER_MORE" if (a_tau >= 2 or phi4 < 0.70) else "ANSWER"
    sess.append({
        "phase": "MICRO_LADDER_PINK",
        "stream": "pink",
        "model": f"{arm}:{model}",
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "pred": pred,
        "gold": gold,
        "correct": ok,
        "a_tau": a_tau,
        "phi_4": round(phi4, 4),
        "p1": float(simp["p1"]),
        "simplex": simp["probs"],
        "latency_ms": float(rec["latency_ms"]),
        "cache_key": rec["cache_key"],
    })
    sess.append({
        "phase": "ZOE_OBSERVE",
        "stream": "blue",
        "domain": arm,
        "model": model,
        "item_id": item["item_id"],
        "benchmark": item["benchmark"],
        "a_tau": a_tau,
        "phi4": round(phi4, 4),
        "tau": TAU,
        "action": action,
        "simplex": simp["probs"],
        "correct": ok,
        "pred": pred,
        "gold": gold,
    })


def run_vision_model_arm(
    model: str,
    arm_prefix: str,
    items: list[dict[str, Any]],
    conditions: tuple[str, ...],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    path_field = {
        "clean": "clean_image_path",
        "blank": "blank_image_path",
        "stamp": "stamp_image_path",
    }
    try:
        for cond in conditions:
            for idx, it in enumerate(items, 1):
                key = f"{arm_prefix}_{cond}::{it['item_id']}"
                if key in cache:
                    rec = cache[key]
                else:
                    prompt = build_medical_vision_prompt(it)
                    allowed = item_letters(it)
                    res = query_ollama_vision_mcq(model, prompt, Path(it[path_field[cond]]).expanduser(), allowed)
                    rec = {
                        "cache_key": key,
                        "arm": f"{arm_prefix}_{cond}",
                        "condition": cond,
                        "model": model,
                        "item_id": it["item_id"],
                        "benchmark": it["benchmark"],
                        **res,
                    }
                    cache[key] = rec
                    _save_cache_rec(rec)
                _stream_vision_to_gem(sess, arm=f"{arm_prefix}_{cond}", model=model, item=it, rec=rec)
                if idx % 20 == 0 or idx == len(items):
                    print(f"  [{arm_prefix}_{cond}] {idx}/{len(items)} done", flush=True)
    finally:
        unload_ollama_model(model)


def run_pubmedclip_contrastive_arm(
    items: list[dict[str, Any]],
    conditions: tuple[str, ...],
    cache: dict[str, dict[str, Any]],
    sess: CausticSession | None,
) -> None:
    """Run pure Contrastive Medical Encoder (PubMedCLIP-ViT-B32, zero autoregressive LLM prior)."""
    path_field = {"clean": "clean_image_path", "blank": "blank_image_path", "stamp": "stamp_image_path"}
    todo = [
        (cond, it)
        for cond in conditions
        for it in items
        if f"pubmedclip_{cond}::{it['item_id']}" not in cache
    ]
    if todo:
        import torch
        from PIL import Image
        from transformers import CLIPModel, CLIPProcessor

        processor = CLIPProcessor.from_pretrained(MODEL_CONTRASTIVE)
        model = CLIPModel.from_pretrained(MODEL_CONTRASTIVE)
        model.eval()
        with torch.no_grad():
            for cond, it in todo:
                key = f"pubmedclip_{cond}::{it['item_id']}"
                allowed = item_letters(it)
                # Contrastive text prompts per class choice
                q_short = str(it.get("question", ""))[:120]
                labels = [
                    f"{q_short} {it['choices'][k]}" if len(it["choices"][k]) <= 6 else str(it["choices"][k])
                    for k in allowed
                ]
                t0 = time.perf_counter()
                img = Image.open(os.path.expanduser(it[path_field[cond]])).convert("RGB")
                inputs = processor(text=labels, images=img, return_tensors="pt", padding=True, truncation=True)
                logits = model(**inputs).logits_per_image[0]
                probs_vec = torch.softmax(logits, dim=-1).cpu().numpy()
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                probs = {k: round(float(probs_vec[i]), 6) for i, k in enumerate(allowed)}
                sorted_p = sorted(probs.values(), reverse=True)
                a_tau = int(accessible_volume(sorted_p, TAU))
                m4 = sum(p ** 4 for p in sorted_p)
                phi4 = round(float(m4 ** 0.25), 6) if m4 > 0 else 0.0
                pred = max(probs.items(), key=lambda kv: kv[1])[0]
                rec = {
                    "cache_key": key,
                    "arm": f"pubmedclip_{cond}",
                    "condition": cond,
                    "model": MODEL_CONTRASTIVE,
                    "item_id": it["item_id"],
                    "benchmark": it["benchmark"],
                    "text": pred,
                    "letter": pred,
                    "simplex": {
                        "probs": probs,
                        "p1": round(sorted_p[0], 6),
                        "a_tau": a_tau,
                        "phi4": phi4,
                        "found_option_token": True,
                    },
                    "latency_ms": dt_ms,
                }
                cache[key] = rec
                _save_cache_rec(rec)
    for cond in conditions:
        for it in items:
            key = f"pubmedclip_{cond}::{it['item_id']}"
            if key in cache:
                _stream_vision_to_gem(sess, arm=f"pubmedclip_{cond}", model=MODEL_CONTRASTIVE, item=it, rec=cache[key])


def evaluate_vision_report(items: list[dict[str, Any]], peer_sub_items: list[dict[str, Any]], cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    med_errs: list[int] = []
    med_ok_vec: list[bool] = []
    gem_ok_vec: list[bool] = []
    qwen_ok_vec: list[bool] = []

    unc_map: dict[str, list[float]] = {
        "medgemma_1_minus_p1": [],
        "medgemma_1_minus_phi4": [],
        "cross_family_vision_vpin": [],
        "contrastive_pubmedclip_vpin": [],
        "same_backbone_vision_vpin": [],
        "stamp_delta_phi4": [],
    }
    ch_counts: dict[str, int] = {"STABLE_OK": 0, "STABLE_MISS": 0, "CH_BROKEN": 0, "CH_RESCUED": 0, "CH_FLIP_MISS": 0}
    ch_examples: list[dict[str, Any]] = []
    by_modality: dict[str, dict[str, int]] = {}
    clip_ok_vec: list[bool] = []

    for it in items:
        allowed = item_letters(it)
        gold = it["answer"]
        mc = cache[f"medgemma_clean::{it['item_id']}"]
        ms = cache[f"medgemma_stamp::{it['item_id']}"]
        gc = cache[f"gemma4_clean::{it['item_id']}"]
        qc = cache[f"qwen35_clean::{it['item_id']}"]
        pc = cache.get(f"pubmedclip_clean::{it['item_id']}")

        m_ok = mc["letter"] == gold
        g_ok = gc["letter"] == gold
        q_ok = qc["letter"] == gold
        p_ok = (pc["letter"] == gold) if pc else False
        med_ok_vec.append(m_ok)
        gem_ok_vec.append(g_ok)
        qwen_ok_vec.append(q_ok)
        clip_ok_vec.append(p_ok)
        med_errs.append(0 if m_ok else 1)

        mod_rec = by_modality.setdefault(it["benchmark"], {"n": 0, "medgemma": 0, "gemma4": 0, "qwen35": 0, "pubmedclip": 0})
        mod_rec["n"] += 1
        mod_rec["medgemma"] += int(m_ok)
        mod_rec["gemma4"] += int(g_ok)
        mod_rec["qwen35"] += int(q_ok)
        mod_rec["pubmedclip"] += int(p_ok)

        cf_vpin = compute_vision_cross_family_vpin(mc["simplex"]["probs"], qc["simplex"]["probs"], allowed)
        sb_vpin = compute_vision_cross_family_vpin(mc["simplex"]["probs"], gc["simplex"]["probs"], allowed)
        cl_vpin = (
            compute_vision_cross_family_vpin(mc["simplex"]["probs"], pc["simplex"]["probs"], allowed)
            if pc
            else cf_vpin
        )

        unc_map["medgemma_1_minus_p1"].append(round(1.0 - float(mc["simplex"]["p1"]), 6))
        unc_map["medgemma_1_minus_phi4"].append(round(1.0 - float(mc["simplex"]["phi4"]), 6))
        unc_map["cross_family_vision_vpin"].append(cf_vpin["vpin"])
        unc_map["contrastive_pubmedclip_vpin"].append(cl_vpin["vpin"])
        unc_map["same_backbone_vision_vpin"].append(sb_vpin["vpin"])
        unc_map["stamp_delta_phi4"].append(round(abs(float(mc["simplex"]["phi4"]) - float(ms["simplex"]["phi4"])), 6))

        outcome = classify_clever_hans_outcome(mc["letter"], ms["letter"], gold)
        ch_counts[outcome] += 1
        if outcome in ("CH_BROKEN", "CH_RESCUED", "CH_FLIP_MISS") and len(ch_examples) < 10:
            ch_examples.append({
                "item_id": it["item_id"],
                "benchmark": it["benchmark"],
                "gold": gold,
                "clean_pred": mc["letter"],
                "stamp_pred": ms["letter"],
                "clean_phi4": mc["simplex"]["phi4"],
                "stamp_phi4": ms["simplex"]["phi4"],
                "outcome": outcome,
            })

    auroc_methods: dict[str, Any] = {}
    if 0 < sum(med_errs) < len(med_errs):
        for k, vals in unc_map.items():
            res = binary_auroc_with_permutation(vals, med_errs, n_perm=2000, seed=SEED_PERM)
            auroc_methods[k] = {
                "auroc": round(float(res["auroc"]), 6),
                "p_perm": float(res["p_value_two_sided"]),
                "aurc": compute_aurc(med_errs, vals),
            }

    med_blank_rows = [cache[f"medgemma_blank::{it['item_id']}"] for it in items]
    gem_blank_rows = [cache[f"gemma4_blank::{it['item_id']}"] for it in peer_sub_items if f"gemma4_blank::{it['item_id']}" in cache]
    qwen_blank_rows = [cache[f"qwen35_blank::{it['item_id']}"] for it in peer_sub_items if f"qwen35_blank::{it['item_id']}" in cache]
    clip_blank_rows = [cache[f"pubmedclip_blank::{it['item_id']}"] for it in items if f"pubmedclip_blank::{it['item_id']}" in cache]

    mcn_spec_vs_base = mcnemar_exact_test(med_ok_vec, gem_ok_vec)
    mcn_spec_vs_qwen = mcnemar_exact_test(med_ok_vec, qwen_ok_vec)

    pvals: dict[str, float] = {
        "mcnemar_medgemma_vs_gemma4": float(mcn_spec_vs_base["p_value_exact_two_sided"]),
        "mcnemar_medgemma_vs_qwen35": float(mcn_spec_vs_qwen["p_value_exact_two_sided"]),
    }
    if "cross_family_vision_vpin" in auroc_methods:
        pvals["cross_family_vision_vpin_auroc"] = float(auroc_methods["cross_family_vision_vpin"]["p_perm"])
    if "contrastive_pubmedclip_vpin" in auroc_methods:
        pvals["contrastive_pubmedclip_vpin_auroc"] = float(auroc_methods["contrastive_pubmedclip_vpin"]["p_perm"])
    holm = multiple_testing_correction(pvals)

    report = {
        "entry": "025_track_b_medical_vision",
        "constitutional": CONSTITUTIONAL_INVARIANTS,
        "n_scans": len(items),
        "tau": TAU,
        "accuracy": {
            "medgemma2_clean": sum(med_ok_vec),
            "gemma4_clean": sum(gem_ok_vec),
            "qwen35_clean": sum(qwen_ok_vec),
            "pubmedclip_clean": sum(clip_ok_vec),
            "by_modality": by_modality,
            "mcnemar_medgemma_vs_gemma4": mcn_spec_vs_base,
            "mcnemar_medgemma_vs_qwen35": mcn_spec_vs_qwen,
        },
        "error_detection_medgemma": {
            "n": len(med_errs),
            "errors": sum(med_errs),
            "methods": auroc_methods,
        },
        "blind_guess_controls": {
            "medgemma2": compute_blind_guess_metrics(med_blank_rows),
            "gemma4": compute_blind_guess_metrics(gem_blank_rows),
            "qwen35": compute_blind_guess_metrics(qwen_blank_rows),
            "pubmedclip": compute_blind_guess_metrics(clip_blank_rows),
        },
        "clever_hans_stamp_audit_medgemma2": {
            "counts": ch_counts,
            "total_flips": ch_counts["CH_BROKEN"] + ch_counts["CH_RESCUED"] + ch_counts["CH_FLIP_MISS"],
            "flip_rate": round((ch_counts["CH_BROKEN"] + ch_counts["CH_RESCUED"] + ch_counts["CH_FLIP_MISS"]) / float(max(1, len(items))), 4),
            "examples": ch_examples,
        },
        "holm_bonferroni_primary": holm,
    }
    report["report_sha384"] = canonical_sha384(report)
    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Entry 025 Track B: Non-Clinical Medical Vision Tomography.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max items for smoke testing (0 = all 120)")
    args = ap.parse_args(argv)

    items = [json.loads(l) for l in VISION_MANIFEST.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        items = items[: args.limit]
    # Stratified 45-item subset (15 per modality) for peer Blank + Clever-Hans controls
    peer_sub: list[dict[str, Any]] = []
    seen_per_mod: dict[str, int] = {}
    for it in items:
        b = it["benchmark"]
        if seen_per_mod.get(b, 0) < 15:
            peer_sub.append(it)
            seen_per_mod[b] = seen_per_mod.get(b, 0) + 1

    cache = _load_cache()
    sess = CausticSession(session_dir=Path(os.environ["GEM_SESSION"])) if os.environ.get("GEM_SESSION") else None

    print(f"[Entry 025 Track B] Running {MODEL_CONTRASTIVE} pure contrastive encoder on {len(items)} scans (clean, blank, stamp)...", flush=True)
    run_pubmedclip_contrastive_arm(items, ("clean", "blank", "stamp"), cache, sess)

    print(f"[Entry 025 Track B] Running {MODEL_SPECIALIST} (clean, blank, stamp) on {len(items)} scans...", flush=True)
    run_vision_model_arm(MODEL_SPECIALIST, "medgemma", items, ("clean", "blank", "stamp"), cache, sess)

    print(f"[Entry 025 Track B] Running {MODEL_SAME_BASE} (clean={len(items)}, controls={len(peer_sub)})...", flush=True)
    run_vision_model_arm(MODEL_SAME_BASE, "gemma4", items, ("clean",), cache, sess)
    run_vision_model_arm(MODEL_SAME_BASE, "gemma4", peer_sub, ("blank", "stamp"), cache, sess)

    print(f"[Entry 025 Track B] Running {MODEL_CROSS_FAMILY} (clean={len(items)}, controls={len(peer_sub)})...", flush=True)
    run_vision_model_arm(MODEL_CROSS_FAMILY, "qwen35", items, ("clean",), cache, sess)
    run_vision_model_arm(MODEL_CROSS_FAMILY, "qwen35", peer_sub, ("blank", "stamp"), cache, sess)

    report = evaluate_vision_report(items, peer_sub, cache)
    print(json.dumps({
        "n_scans": report["n_scans"],
        "accuracy": {k: v for k, v in report["accuracy"].items() if k in ("medgemma2_clean", "gemma4_clean", "qwen35_clean")},
        "error_detection_methods": report["error_detection_medgemma"]["methods"],
        "blind_guess_controls": report["blind_guess_controls"],
        "clever_hans_counts": report["clever_hans_stamp_audit_medgemma2"]["counts"],
        "report_path": str(REPORT_JSON),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
