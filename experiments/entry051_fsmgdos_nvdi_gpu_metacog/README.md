# Entry 051: FSMGDOS / NVDI, Live Intel Iris Xe GPU Bandpass Pre-Culling, and Zero-FPU C99 GEM VDI 3.1

**Nuclide Research |||**

Sealed verification entry uniting exact 1991-1998 Atari FSMGDOS/NVDI mathematics, modern GPU analytic curve rasterization (Loop-Blinn, Slug, MSDF), Operational Metacognition (`A_tau`, `K_phi`, `K_band`, `Phi_4`, Capped-Tsallis `p*`), live Intel Iris Xe OpenGL 4.6 / GLSL 4.60 silicon execution, and freestanding C99 integration into Sovereign GEM VDI 3.1 (`libgem_vdi.so`).

```text
  [1] SymPy 1.14.0 (8/8 Proofs) -----> [2] Freestanding C99 (GEM VDI 3.1)
      Conic->Cubic, Q14, ROP2,             31 exported symbols in libgem_vdi.so
      Loop-Blinn, Slug, Thm 6-8            nm -u == 0, bss == 0, text=80,556 B
                  \                              /
                   +-------------+--------------+
                                 v
         [3] Live Intel Iris Xe OpenGL 4.6 / GLSL 4.60 Silicon
             Shader 3 Early-Z:  18.87x (6.9963 -> 0.3707 ms, 98.79% cull, 0.0 px diff)
             Shader 3 Compute:  21.84x (10.1989 -> 0.4670 ms, 99.16% cull, 0.0 px diff)
             Shader 4 Metacog:  2.05x @ 65,536 | 39.12x @ 1,048,576 (2,191.3 Melem/s)
             ZoeCard INS 0x03:  0-LSB exact (k_band_q15=12453, m2_per_term_q15=17588)
```

## 1. Symbolic Proofs (`evidence/sympy_proof_certificate.json`)

All `8/8` theorems verified symbolically in SymPy `1.14.0`:

1. **Theorem 1 (FSMGDOS Conic-to-Cubic):** `f(s) = 4*s / (3*(s+1))` achieves `0` midpoint residual for all `s > 0`, exact endpoint tangency, exact all-`t` match for parabolas (`s = 1`, `f = 2/3`), and exact quarter-circle constant `kappa = (4/3)*(sqrt(2) - 1) = 0.55228475`.
2. **Theorem 2 (Quarter-Circle Radial Error):** Maximum unit-circle radial error `0.00027253` at `t* = 1/2 +/- sqrt(3)/6`, remaining sub-half-pixel up to radius `1834.66 px`.
3. **Theorem 3 (Q14 Rounding, Packing & ROP2 Bijection):** `floor(o + 1/2)` matches `-1.5 -> -1` and `-1.6 -> -2`; `floor((n+1)/2) == ceil(n/2)` and `floor((w+15)/16) == ceil(w/16)` hold on `0..1024`; NVDI `vro_cpyfm` modes `0..15` cover all `16` distinct 2-input boolean truth tables.
4. **Theorem 4 (Loop-Blinn Implicitization & Typo Correction):** Corrected `a3 = b2 . (b1 x b0)` yields `det(C', C'') + 6*I(u, 1) == 0`; quadratic (`u^2 - v == 0`) and cubic (`k^3 - l*m == 0`) implicitizations hold across Serpentine, Loop, Cusp-at-Infinity, and Quadratic classes with exact chain-rule partials.
5. **Theorem 5 (Slug Quadratic Ray-Intersection):** Shifted quadratic `a*t^2 - 2*b*t + c = 0` matches Bernstein form identically with exact linear limit `c / (2*b)` as `a -> 0`.
6. **Theorem 6 (Stencil-Coverage-Lebesgue Identity & Aliasing Envelope):** `int_0^1 A_tau(c) dtau == sum c_i == K_id(c)`, and `|A_0.5(c) - K_id(c)| <= (1/2)*(A_eps - A_{1-eps}) + eps*(N - (A_eps - A_{1-eps}))` verified symbolically and across `800` stress trials.
7. **Theorem 7 (Bandpass Kernel Fubini Duality):** `int_{lo}^{hi} A_tau(c) dtau == (hi - lo)*A_hi(c) + sum_{lo < c_i <= hi} (c_i - lo)` (`0` residual).
8. **Theorem 8 (Q14/Q15 Fubini & Strict Markov Bound):** Exact `M_2` and `M_4` Fubini identities and strict `tau * A_tau < 1` across `200` quantized Q14 (`16384`) and Q15 (`32768`) simplices.

## 2. Live Intel Iris Xe GPU Hardware Results (`evidence/iris_xe_gpu_benchmark.json`)

Executed on physical integrated GPU silicon (`Mesa Intel(R) Iris(R) Xe Graphics (TGL GT2)`, OpenGL `4.6 (Core Profile) Mesa 26.2.4-1ubuntu1~26.04.1`, GLSL `4.60`, `GL_KHR_shader_subgroup` width `32`, `N = 30` median after `5` warmup runs, zero software rasterizers, `final_gl_error = 0`):

| Pipeline | Baseline | Bandpass / GPU Compute | Speedup | Discrepancy / Parity |
| :--- | :--- | :--- | :--- | :--- |
| **Shader 3 Graphics Early-Z (`1024x1024`, 64 curves)** | `6.9963 ms` (`1,050,624` frag) | `0.3707 ms` (`12,712` frag) | **`18.87x`** | `98.79%` frag cull, `0.0` px diff (`0 / 1,048,576`) |
| **Shader 3 Compute Indirect (`1024x1024`, 64 curves)** | `10.1989 ms` (`1,048,576` px) | `0.4670 ms` (`8,856` edge px) | **`21.84x`** | `99.16%` pixel cull, `0.0` px diff (`0 / 1,048,576`) |
| **Shader 4 GPU Metacog (`65,536` Q15)** | `0.6058 ms` C99 CPU | `0.2955 ms` (`221.8 Melem/s`) | **`2.05x`** | `0-LSB` exact match vs C99 |
| **Shader 4 GPU Metacog (`1,048,576` Q15)** | `18.7199 ms` C99 CPU | `0.4785 ms` (`2,191.3 Melem/s`) | **`39.12x`** | `0-LSB` exact match vs C99 |
| **Shader 4 `TinyZoe` Q15 (`[22938, 6554, 2621, 655]`)** | `ZoeCard INS 0x03` | `subgroupBallot` + `bitCount` | Exact | `0-LSB` (`a_lo=3`, `a_hi=1`, `k_band_q15=12453`, `m2_per_term_q15=17588`) |

- All `4` GPU-rendered coverage fields (`32x20` arch, `512x512` arch, `14x14` `'m'` glyph, `1024x1024` arch) satisfy Theorem 6 at `0-LSB` integer parity against C99 (`evidence/iris_xe_glyph_comparison.png`).

## 3. CPU Bridge & Sovereign GEM VDI 3.1 Integration (`evidence/verification_report.json`)

- **Adaptive Bezier 8 KB Guard:** On a 16-segment contour where global depth `7` overflows the `8,192 B` default buffer (`8,196 B`), `A_0.025(p) = 10` plus Capped-Tsallis `p*` (`tail_leak_pct = 0.0%`) packs into `3,620 B` (`11.71%` smaller than global depth `6` at `4,100 B`) with max chord error `0.0025 px`.
- **Cache-1 Error 11 Preemption & NVDI 5-Cache Allocation:** `A_0.05` rises `5 -> 10` from Page 1 to Page 3 and triggers `ABSTAIN_ERROR11_PREEMPTED` before Page 4 overflows `100,000 B` (`158,760 B`). Capped-Tsallis `p*` allocates all `3` NVDI `272,000 B` workloads above all `5` minimum floors (`8/16/32/8/8 KiB`).
- **Sovereign GEM VDI 3.1 (`LLM-Research-Dashboard`):** All `31` freestanding C99 kernels are integrated into `native/c99/libgem_vdi.so` with `nm -u == 0`, `bss == 0`, `.text = 80,556 B <= 81,920 B`, UBSan/ASan clean, and passing Python ctypes FFI tests (`tests/test_gem_vdi_31_fsm_nvdi_metacog.py` + `tests/test_gem_vdi*.py`).

## 4. Linked Companion Repositories

- Standalone proof, C99, and GPU shader suite: `https://github.com/Nicholas-Michael-Kloster/fsmgdos-nvdi-metacog` (commit `948defb4061bbd60ee950a07d99f2885e4a8703f`)
- Sovereign GEM VDI 3.1 integration: `https://github.com/Nicholas-Michael-Kloster/LLM-Research-Dashboard` (commit `95d2e8fa273adbf928672a611aa65e983ce277cc`)

## 5. Honest Limits

- GPU timings reflect a single integrated GPU (`Mesa Intel(R) Iris(R) Xe Graphics (TGL GT2)`) under headless EGL 1.5; speedup ratios on other architectures vary with subgroup width, memory bandwidth, and dispatch overhead.
- Bandpass edge pre-culling speedup depends on edge-band sparsity `A_eps - A_{1-eps}`; tiny sub-12 px glyphs exhibit a larger edge-band fraction (`13.27%` at `14x14` vs. `0.84%` at `1024x1024`).
- Fixed-point Q14 (`16384`) and Q15 (`32768`) quantization introduces bounded `<= 1 / scale` coordinate rounding error relative to exact real-valued probabilities.

## 6. Verification Commands

```bash
python3 experiments/entry051_fsmgdos_nvdi_gpu_metacog/verify_entry051.py
(cd experiments/entry051_fsmgdos_nvdi_gpu_metacog && sha384sum -c SHA384SUMS.txt)
pytest tests/test_entry051_fsmgdos_nvdi_gpu_metacog.py -v
```

## 7. Constitutional Invariants

This entry is computational graphics and operational-metacognition research software: `advisory_only=True`, `clinical_action_authorized=False`, `cure_claim=False`, `wet_lab_validation_required=True`, `sentience_claimed=False`, `zoe_clone_claimed=False`, `l5_agi_qualified=False`.
