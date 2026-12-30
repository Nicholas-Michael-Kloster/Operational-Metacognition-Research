#!/usr/bin/env python3
"""Deterministic 0-token verifier for Operational Metacognition Research Entry 051:
FSMGDOS / NVDI, Live Intel Iris Xe GPU Bandpass Pre-Culling, and Zero-FPU C99 GEM VDI 3.1.

Checks:
  1. All 8 SymPy symbolic theorems (`evidence/sympy_proof_certificate.json`).
  2. CPU bridge experiments: Theorem 6 aliasing envelope, Adaptive Bezier 8 KB guard,
     FSMGDOS Cache-1 Error 11 preemption, NVDI 5-cache p* allocation, and C99 Q14/Q15
     parity (`evidence/verification_report.json`).
  3. Live Intel Iris Xe GPU OpenGL 4.6 / GLSL 4.60 hardware benchmark
     (`evidence/iris_xe_gpu_benchmark.json` + `evidence/iris_xe_glyph_comparison.png`):
     18.87x Graphics Early-Z, 21.84x Compute Indirect, 0.0 px diff across 1,048,576 px,
     Shader 4 2.05x (65,536) and 39.12x (1,048,576) GPU A_tau/K_band/M_2 compute, and
     0-LSB exact parity vs C99 and ZoeCard INS 0x03 (k_band_q15=12453, m2_per_term_q15=17588).
  4. SHA-384 integrity of all Entry 051 files (`SHA384SUMS.txt`).
  5. Zero privacy leaks, zero U+2014 em dashes, and all 7 constitutional invariants.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ENTRY_DIR = Path(__file__).resolve().parent
EVIDENCE_DIR = ENTRY_DIR / "evidence"
SHA384_PATH = ENTRY_DIR / "SHA384SUMS.txt"

EXPECTED_CONSTITUTIONAL = {
    "advisory_only": True,
    "clinical_action_authorized": False,
    "cure_claim": False,
    "wet_lab_validation_required": True,
    "sentience_claimed": False,
    "zoe_clone_claimed": False,
    "l5_agi_qualified": False,
}

LEAK_RE = re.compile(r"(/home/|/media/|/users/|Nicholas-Kloster|\u2014)", re.IGNORECASE)


def _sha384_file(path: Path) -> str:
    h = hashlib.sha384()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sympy_certificate() -> dict:
    path = EVIDENCE_DIR / "sympy_proof_certificate.json"
    cert = json.loads(path.read_text(encoding="utf-8"))
    assert cert["all_verified"] is True
    assert cert["theorems_total"] == 8
    assert cert["theorems_verified"] == 8
    assert len(cert["theorems"]) == 8
    for thm in cert["theorems"]:
        assert thm["verified"] is True, f"Unverified theorem: {thm.get('name')}"

    t1, t2, t3, t4, t5, t6, t7, t8 = cert["theorems"]
    assert t1["midpoint_residual"] == "0"
    assert abs(float(t1["quarter_circle_kappa_float"]) - 0.5522847498307935) < 1e-12
    assert abs(float(t2["max_radial_error_unit_circle"]) - 0.00027253) < 1e-8
    assert int(t3["rop2_distinct_truth_tables"]) == 16
    assert t4["quadratic_residual"] == "0"
    assert t4["det_Cp_Cpp_plus_6_I"] == "0"
    assert t5["polynomial_identity_residual"] == "0"
    assert t6["fubini_layer_cake_residual"] == "0"
    assert t7["fubini_residual"] == "0"
    assert t7["edge_decomposition_residual"] == "0"
    assert t8["m2_fubini_residual"] == "0"
    assert t8["m4_fubini_residual"] == "0"
    assert cert["constitutional_invariants"] == EXPECTED_CONSTITUTIONAL
    return {
        "sympy_version": cert["sympy_version"],
        "theorems_verified": cert["theorems_verified"],
        "theorems_total": cert["theorems_total"],
    }


def verify_bridge_report() -> dict:
    path = EVIDENCE_DIR / "verification_report.json"
    rep = json.loads(path.read_text(encoding="utf-8"))

    # Experiment 1: GPU vs FSMGDOS & Theorem 6
    e1 = rep["experiment_1_gpu_vs_fsmgdos_and_theorem6"]
    for key in ("m_glyph_91dpi_st_high", "m_glyph_300dpi_slm_laser", "parabolic_arch_curve"):
        assert e1[key]["theorem6_c99_audit"]["theorem6_holds"] is True
    assert e1["parabolic_arch_curve"]["loop_blinn_quad_aa"]["area_error_px"] < 0.10
    assert e1["parabolic_arch_curve"]["slug_analytic"]["area_error_px"] < 0.30
    assert e1["m_glyph_91dpi_st_high"]["msdf_3channel"]["area_error_px"] == 0.0

    # Experiment 2: Adaptive Bezier 8 KB guard
    e2 = rep["experiment_2_adaptive_bezier_8kb_guard"]
    assert e2["global_depth_7"]["fits_8kb_default"] is False
    assert e2["global_depth_7"]["buffer_bytes"] == 8196
    assert e2["metacog_adaptive_bandpass"]["fits_8kb_default"] is True
    assert e2["metacog_adaptive_bandpass"]["buffer_bytes"] == 3620
    assert e2["curvature_breadth"]["a_tau"] == 10
    assert e2["capped_tsallis_summary"]["tail_leak_pct"] == 0.0

    # Experiment 3: Cache-1 Error 11 preemption & NVDI 5-cache allocation
    e3 = rep["experiment_3_cache_preemption_and_nvdi_pstar"]
    trace = e3["part_3a_fsmgdos_cache1_preemption"]["episode_trace"]
    assert trace[0]["a_tau"] == 5 and trace[0]["advisory_gate"] == "ANSWER_COMMIT_RENDER"
    assert trace[2]["a_tau"] == 10
    assert trace[-1]["advisory_gate"] == "ABSTAIN_ERROR11_PREEMPTED"
    for wname, alloc in e3["part_3b_nvdi_5cache_capped_tsallis"]["workloads"].items():
        assert alloc["total_bytes"] == 272000, wname
        assert alloc["meets_nvdi_minimums"] is True, wname

    # Experiment 4: Zero-FPU C99 Q14/Q15 & ZoeCard INS 0x03 0-LSB parity
    q15 = rep["experiment_4_zero_fpu_c99_q14_q15_parity"]["c99_q15_tinyzoe_scale_32768"]
    assert q15["quantized"] == [22938, 6554, 2621, 655]
    assert q15["a_lo"] == 3 and q15["a_hi"] == 1
    assert q15["k_band_q"] == 12453
    assert q15["m2_per_term_q"] == 17588
    assert q15["m2_q"] == 17590
    assert q15["markov_strict_ok"] is True
    assert rep["constitutional_invariants"] == EXPECTED_CONSTITUTIONAL
    return {
        "adaptive_bez_bytes": e2["metacog_adaptive_bandpass"]["buffer_bytes"],
        "c99_q15_k_band_q15": q15["k_band_q"],
        "c99_q15_m2_per_term_q15": q15["m2_per_term_q"],
    }


def verify_iris_xe_gpu_benchmark() -> dict:
    path = EVIDENCE_DIR / "iris_xe_gpu_benchmark.json"
    png_path = EVIDENCE_DIR / "iris_xe_glyph_comparison.png"
    gpu = json.loads(path.read_text(encoding="utf-8"))

    # Device: physical Intel Iris Xe GPU, zero software rasterizers
    dev = gpu["device"]
    assert dev["hardware_accelerated"] is True
    assert dev["gl_vendor"] == "Intel"
    assert "Iris(R) Xe Graphics (TGL GT2)" in dev["gl_renderer"]
    for sw in ("llvmpipe", "softpipe", "swrast"):
        assert sw not in dev["gl_renderer"].lower()
    assert dev["gl_version"].startswith("4.6")
    assert dev["glsl_version"] == "4.60"
    assert dev["final_gl_error"] == 0

    # Shader 3: 1024x1024 Bandpass pre-culling speedups & 0.0 pixel discrepancy
    s3 = gpu["shader3_bandpass_1024x1024"]
    assert s3["total_pixels"] == 1048576
    gfx = s3["graphics_earlyz_stencil"]
    cmp_p = s3["compute_indirect_compaction"]

    assert abs(gfx["speedup_ratio"] - 18.873) < 1e-3
    assert abs(gfx["naive_median_ms"] - 6.996276) < 1e-5
    assert abs(gfx["bandpass_median_ms"] - 0.370703) < 1e-5
    assert abs(gfx["fragment_invocation_cull_pct"] - 98.7901) < 1e-3
    assert gfx["max_abs_pixel_diff"] == 0.0
    assert gfx["mismatch_pixels"] == 0

    assert abs(cmp_p["speedup_ratio"] - 21.8408) < 1e-3
    assert abs(cmp_p["naive_median_ms"] - 10.198932) < 1e-5
    assert abs(cmp_p["bandpass_median_ms"] - 0.466966) < 1e-5
    assert abs(cmp_p["pixel_cull_pct"] - 99.1554) < 1e-3
    assert cmp_p["max_abs_pixel_diff"] == 0.0
    assert cmp_p["mismatch_pixels"] == 0
    assert cmp_p["gfx_vs_compute_max_abs_diff"] == 0.0

    # Shader 4: GPU Operational Metacognition compute & 0-LSB ZoeCard INS 0x03 parity
    s4 = gpu["shader4_metacog_compute"]
    assert s4["subgroup_size_executed"] == 32
    for name, audit in s4["theorem6_gpu_vs_c99_audits"].items():
        assert audit["theorem6_holds"] is True, name
        assert audit["exact_c99_0lsb_match"] is True, name

    tz = s4["tinyzoe_q15_vector"]
    assert tz["input_q15"] == [22938, 6554, 2621, 655]
    assert tz["a_lo"] == 3 and tz["a_hi"] == 1
    assert tz["k_band_sum_q"] == 12453
    assert tz["m2_per_term_q"] == 17588
    assert tz["m2_q"] == 17590
    assert tz["markov_strict_ok"] is True
    assert tz["exact_c99_0lsb_match"] is True

    b65 = s4["buffer_65536_q15"]
    assert abs(b65["gpu_vs_cpu_speedup"] - 2.0501) < 1e-3
    assert abs(b65["gpu_median_ms"] - 0.295493) < 1e-5
    assert b65["exact_c99_0lsb_match"] is True
    assert s4["buffer_65536_q14"]["exact_c99_0lsb_match"] is True

    b1m = s4["buffer_1048576_q15_scaling"]
    assert abs(b1m["gpu_vs_cpu_speedup"] - 39.121) < 1e-3
    assert abs(b1m["gpu_median_ms"] - 0.478512) < 1e-5
    assert abs(b1m["gpu_throughput_melems_per_s"] - 2191.325) < 0.01
    assert b1m["exact_c99_0lsb_match"] is True

    ffi = gpu["python_ctypes_c99_ffi_cross_check"]
    assert ffi["exact_0lsb_parity_verified"] is True
    assert ffi["tinyzoe_ffi_k_band_q15"] == 12453
    assert ffi["tinyzoe_ffi_m2_per_term_q15"] == 17588
    assert gpu["constitutional_invariants"] == EXPECTED_CONSTITUTIONAL

    # Comparison figure PNG integrity
    assert png_path.is_file()
    raw_png = png_path.read_bytes()
    assert len(raw_png) > 20_000
    assert raw_png[:8] == b"\x89PNG\r\n\x1a\n"

    return {
        "renderer": dev["gl_renderer"],
        "shader3_gfx_speedup": gfx["speedup_ratio"],
        "shader3_compute_speedup": cmp_p["speedup_ratio"],
        "shader4_65k_speedup": b65["gpu_vs_cpu_speedup"],
        "shader4_1m_speedup": b1m["gpu_vs_cpu_speedup"],
        "shader4_1m_melems_per_s": b1m["gpu_throughput_melems_per_s"],
        "tinyzoe_k_band_q15": tz["k_band_sum_q"],
        "tinyzoe_m2_per_term_q15": tz["m2_per_term_q"],
    }


def verify_sha384_and_hygiene() -> dict:
    assert SHA384_PATH.is_file(), f"Missing {SHA384_PATH}"
    lines = [ln.strip() for ln in SHA384_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 6, f"Expected >= 6 sealed entries, got {len(lines)}"
    sealed_files: set[str] = set()
    for line in lines:
        parts = line.split(None, 1)
        assert len(parts) == 2, f"Malformed SHA384 line: {line}"
        expected_hex, rel_path = parts[0], parts[1].lstrip("*")
        target = ENTRY_DIR / rel_path
        assert target.is_file(), f"Missing sealed file: {rel_path}"
        actual_hex = _sha384_file(target)
        assert actual_hex == expected_hex, f"SHA-384 mismatch on {rel_path}"
        sealed_files.add(rel_path)

    required = {
        "README.md",
        "verify_entry051.py",
        "evidence/sympy_proof_certificate.json",
        "evidence/verification_report.json",
        "evidence/iris_xe_gpu_benchmark.json",
        "evidence/iris_xe_glyph_comparison.png",
    }
    missing = required - sealed_files
    assert not missing, f"Required files missing from SHA384SUMS.txt: {sorted(missing)}"

    # Zero privacy leaks & zero U+2014 em dashes across all text files in Entry 051
    for rel in sorted(sealed_files):
        if rel.endswith(".png") or rel == "verify_entry051.py":
            continue
        text = (ENTRY_DIR / rel).read_text(encoding="utf-8")
        m = LEAK_RE.search(text)
        assert m is None, f"Hygiene/privacy violation {m.group(0)!r} in {rel}"

    return {"sealed_files_verified": len(sealed_files)}


def verify_all() -> dict:
    return {
        "entry": "Entry 051",
        "status": "PASS",
        "sympy": verify_sympy_certificate(),
        "bridge": verify_bridge_report(),
        "iris_xe_gpu": verify_iris_xe_gpu_benchmark(),
        "seal": verify_sha384_and_hygiene(),
        "constitutional_invariants": EXPECTED_CONSTITUTIONAL,
    }


def main() -> int:
    summary = verify_all()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
