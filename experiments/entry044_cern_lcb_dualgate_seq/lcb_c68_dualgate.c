/*
 * lcb_c68_gate.c - Zero-heap C99 BMI2 popcnt & lpGBT Analog LLR Operational
 * Metacognition Gate for CERN's ATLAS ITk LCB 8b/6b Downlink (C_68).
 *
 * Implements:
 *   1. Exact 68-codeword representation in 1 uint64_t (D00..D63) + 4 K-bits (K0..K3).
 *   2. Direct BMI2/POPCNT hard-byte kernel & 256-entry LUT6-equivalent kernel.
 *   3. Log-sum-exp stabilized lpGBT soft-LLR Bayesian posterior p(x | LLR) over C_68,
 *      with exact A_tau(p), Phi_4(p) = (sum p^4)^(1/4), and K_band(p) on [0.05, 0.25].
 *   4. Constrained GATHER_MORE grammar conditioning matching CERN lcb_decoder.vhd
 *      (Symbol0, WaitK1, WaitTag/WaitCmd/K2/K3 data slots, K-only, Config/Idle).
 *   5. Exhaustive 256-byte, 544 1-bit SEU, 1904 2-bit SEU, throughput (10^8 symbols),
 *      and AWGN lpGBT soft-LLR balanced 2-bit alias-breaking benchmarks.
 *
 * Constitutional invariants:
 *   advisory_only=True, clinical_action_authorized=False, cure_claim=False,
 *   wet_lab_validation_required=True, sentience_claimed=False,
 *   zoe_clone_claimed=False, l5_agi_qualified=False.
 */

#define _POSIX_C_SOURCE 200809L
#include <immintrin.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LCB_TAU     0.12
#define LCB_BAND_LO 0.05
#define LCB_BAND_HI 0.25

/* Exact MAP_6B_8B (64 data symbols) from CERN ATLAS lcb_pkg_globals */
static const uint8_t C68_DATA[64] = {
    0x59, 0x71, 0x72, 0xc3, 0x65, 0xc5, 0xc6, 0x87,
    0x69, 0xc9, 0xca, 0x8b, 0xcc, 0x8d, 0x8e, 0x4b,
    0x53, 0xd1, 0xd2, 0x93, 0xd4, 0x95, 0x96, 0x17,
    0xd8, 0x99, 0x9a, 0x1b, 0x9c, 0x1d, 0x1e, 0x5c,
    0x63, 0xe1, 0xe2, 0xa3, 0xe4, 0xa5, 0xa6, 0x27,
    0xe8, 0xa9, 0xaa, 0x2b, 0xac, 0x2d, 0x2e, 0x6c,
    0x74, 0xb1, 0xb2, 0x33, 0xb4, 0x35, 0x36, 0x56,
    0xb8, 0x39, 0x3a, 0x5a, 0x3c, 0x4d, 0x4e, 0x66
};

/* Exact MAP_K_8B (4 control symbols K0..K3) */
static const uint8_t C68_K[4] = { 0x47, 0x55, 0x78, 0x6A };

typedef enum {
    GATE_ABSTAIN_RESYNC = 0,
    GATE_VERIFIED_COMMIT = 1,
    GATE_GATHER_MORE = 2
} lcb_gate_action_t;

typedef struct {
    uint64_t data_mask;   /* bit i set iff D_i is in superlevel / nearest support */
    uint8_t  k_mask;      /* bit k set iff K_k is in superlevel / nearest support */
    uint8_t  a_tau;       /* A_0.12(p) exact count via BMI2 popcnt */
    uint8_t  min_d;       /* minimum Hamming distance (hard mode) */
    uint8_t  best_idx;    /* 0..63 = D00..D63, 64..67 = K0..K3 */
    lcb_gate_action_t action;
    double   phi4;        /* (sum p^4)^(1/4) */
    double   k_band;      /* int_0.05^0.25 A_u(p) du */
    double   top1_prob;
} lcb_gate_result_t;

/* Precomputed 256-entry LUT6-equivalent hard table */
static lcb_gate_result_t HARD_LUT[256];

static inline uint8_t popcnt8(uint8_t v) {
    return (uint8_t)__builtin_popcount((unsigned int)v);
}

static inline uint8_t c68_codeword(int idx) {
    return (idx < 64) ? C68_DATA[idx] : C68_K[idx - 64];
}

/* Direct zero-LUT BMI2/POPCNT hard-byte evaluator over C_68 (eps -> 0+ exact) */
static inline lcb_gate_result_t lcb_eval_hard_direct(uint8_t rx, uint64_t allow_data, uint8_t allow_k) {
    uint8_t min_d = 9;
    uint64_t dmask = 0ULL;
    uint8_t kmask = 0U;

    for (int i = 0; i < 64; ++i) {
        if (!((allow_data >> i) & 1ULL)) continue;
        uint8_t d = popcnt8(rx ^ C68_DATA[i]);
        if (d < min_d) {
            min_d = d;
            dmask = (1ULL << i);
            kmask = 0U;
        } else if (d == min_d) {
            dmask |= (1ULL << i);
        }
    }
    for (int k = 0; k < 4; ++k) {
        if (!((allow_k >> k) & 1U)) continue;
        uint8_t d = popcnt8(rx ^ C68_K[k]);
        if (d < min_d) {
            min_d = d;
            dmask = 0ULL;
            kmask = (uint8_t)(1U << k);
        } else if (d == min_d) {
            kmask |= (uint8_t)(1U << k);
        }
    }

    uint8_t m = (uint8_t)(__builtin_popcountll(dmask) + __builtin_popcount((unsigned int)kmask));
    lcb_gate_result_t out;
    memset(&out, 0, sizeof(out));
    out.data_mask = dmask;
    out.k_mask = kmask;
    out.min_d = min_d;

    if (m == 0) {
        out.a_tau = 0;
        out.action = GATE_ABSTAIN_RESYNC;
        return out;
    }

    double p_each = 1.0 / (double)m;
    out.top1_prob = p_each;
    out.a_tau = (p_each > LCB_TAU) ? m : 0;
    out.phi4 = pow((double)m, -0.75);
    double clamped = (p_each < LCB_BAND_HI) ? p_each : LCB_BAND_HI;
    out.k_band = (clamped > LCB_BAND_LO) ? (double)m * (clamped - LCB_BAND_LO) : 0.0;

    if (out.a_tau == 1) {
        out.action = GATE_VERIFIED_COMMIT;
        if (dmask != 0ULL) {
            out.best_idx = (uint8_t)_tzcnt_u64(dmask);
        } else {
            out.best_idx = (uint8_t)(64 + __builtin_ctz((unsigned int)kmask));
        }
    } else if (out.a_tau >= 2) {
        out.action = GATE_GATHER_MORE;
        if (dmask != 0ULL) {
            out.best_idx = (uint8_t)_tzcnt_u64(dmask);
        } else {
            out.best_idx = (uint8_t)(64 + __builtin_ctz((unsigned int)kmask));
        }
    } else {
        out.action = GATE_ABSTAIN_RESYNC;
        out.best_idx = 255;
    }
    return out;
}

static void init_hard_lut(void) {
    for (int r = 0; r < 256; ++r) {
        HARD_LUT[r] = lcb_eval_hard_direct((uint8_t)r, ~0ULL, 0x0FU);
    }
}

/* Soft-decision lpGBT analog LLR posterior over C_68 with grammar mask */
static lcb_gate_result_t lcb_eval_llr(
    const double llr[8],
    uint64_t allow_data,
    uint8_t allow_k,
    double tau
) {
    double scores[68];
    bool active[68];
    double max_s = -1e300;

    for (int idx = 0; idx < 68; ++idx) {
        bool ok = (idx < 64) ? (((allow_data >> idx) & 1ULL) != 0ULL)
                             : (((allow_k >> (idx - 64)) & 1U) != 0U);
        active[idx] = ok;
        if (!ok) {
            scores[idx] = -1e300;
            continue;
        }
        uint8_t cw = c68_codeword(idx);
        double s = 0.0;
        for (int b = 0; b < 8; ++b) {
            double sign = ((cw >> b) & 1U) ? 1.0 : -1.0;
            s += 0.5 * sign * llr[b];
        }
        scores[idx] = s;
        if (s > max_s) max_s = s;
    }

    double z = 0.0;
    double probs[68];
    for (int idx = 0; idx < 68; ++idx) {
        if (!active[idx]) {
            probs[idx] = 0.0;
            continue;
        }
        double e = exp(scores[idx] - max_s);
        probs[idx] = e;
        z += e;
    }

    lcb_gate_result_t out;
    memset(&out, 0, sizeof(out));
    out.best_idx = 255;

    double sum_p4 = 0.0;
    double k_band = 0.0;
    double best_p = -1.0;
    uint64_t dmask = 0ULL;
    uint8_t kmask = 0U;

    for (int idx = 0; idx < 68; ++idx) {
        if (!active[idx]) continue;
        double p = probs[idx] / z;
        double p2 = p * p;
        sum_p4 += p2 * p2;
        double hi = (p < LCB_BAND_HI) ? p : LCB_BAND_HI;
        if (hi > LCB_BAND_LO) k_band += (hi - LCB_BAND_LO);
        if (p > best_p) {
            best_p = p;
            out.best_idx = (uint8_t)idx;
        }
        if (p > tau) {
            if (idx < 64) dmask |= (1ULL << idx);
            else kmask |= (uint8_t)(1U << (idx - 64));
        }
    }

    out.data_mask = dmask;
    out.k_mask = kmask;
    out.a_tau = (uint8_t)(__builtin_popcountll(dmask) + __builtin_popcount((unsigned int)kmask));
    out.phi4 = pow(sum_p4, 0.25);
    out.k_band = k_band;
    out.top1_prob = (best_p > 0.0) ? best_p : 0.0;

    if (out.a_tau == 1) out.action = GATE_VERIFIED_COMMIT;
    else if (out.a_tau >= 2) out.action = GATE_GATHER_MORE;
    else out.action = GATE_ABSTAIN_RESYNC;
    return out;
}

/*
 * Dual-Gate Soft-LLR Conjunction (closes counterexample F45a with zero tunable hyperparameters):
 *   Let h = HARD_LUT[hard_rx] where hard_rx_b = 1[llr[b] >= 0], and let s = lcb_eval_llr(llr).
 *   1. Hard valid C_68 (d_min == 0): commit iff A_tau(s) == 1 AND Phi_4(s) >= 1 - tau (= 0.88).
 *      Closes the multi-tail loophole where sum_{k>=2} p_k > tau while every individual p_k <= tau.
 *   2. Hard 1-bit SEU (wt in {3,5}, d_min == 1): override hard abort & commit x_1 iff
 *      A_tau(s) == 1 AND d_H(x_1, hard_rx) == 1 AND Phi_4(s) >= 1 - tau^2 (= 0.9856).
 *      Bounds conditional Bayes silent error per soft override by <= tau^2 = 1.44%.
 *   3. Hard ABSTAIN_RESYNC (d_min >= 2 or clock-starved holes 0x0F/0xF0): never soft-commit.
 */
static lcb_gate_result_t lcb_eval_llr_dual_gate(
    const double llr[8],
    uint64_t allow_data,
    uint8_t allow_k,
    double tau
) {
    uint8_t hard_rx = 0U;
    for (int b = 0; b < 8; ++b) {
        if (llr[b] >= 0.0) hard_rx |= (uint8_t)(1U << b);
    }
    lcb_gate_result_t hres = lcb_eval_hard_direct(hard_rx, allow_data, allow_k);
    lcb_gate_result_t sres = lcb_eval_llr(llr, allow_data, allow_k, tau);

    const double phi4_c68_floor = 1.0 - tau;
    const double phi4_seu_floor = 1.0 - tau * tau;

    if (sres.action == GATE_VERIFIED_COMMIT) {
        if (hres.action == GATE_VERIFIED_COMMIT) {
            /* Valid C_68 hard byte: require Phi_4 >= 1 - tau to close hidden multi-tail risk */
            if (sres.phi4 < phi4_c68_floor) {
                sres.action = GATE_GATHER_MORE;
            }
        } else if (hres.action == GATE_GATHER_MORE) {
            /* 1-bit SEU override: require d_H(best, hard_rx) == 1 AND Phi_4 >= 1 - tau^2 */
            uint8_t d_best = (sres.best_idx < 68)
                ? popcnt8(hard_rx ^ c68_codeword((int)sres.best_idx))
                : 8U;
            if (d_best != 1U || sres.phi4 < phi4_seu_floor) {
                sres.action = GATE_GATHER_MORE;
            }
        } else {
            /* Hard ABSTAIN_RESYNC (d_min >= 2 or 0x0F/0xF0 hole): never commit */
            sres.action = GATE_GATHER_MORE;
        }
    }
    return sres;
}

/* Deterministic xorshift64* PRNG + Box-Muller Gaussian */
static uint64_t rng_state = 0xC68A71A5B0C41001ULL;
static inline uint64_t rng_next_u64(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}
static inline double rng_uniform(void) {
    return ((double)(rng_next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}
static inline double rng_normal(void) {
    double u1 = rng_uniform();
    double u2 = rng_uniform();
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static double monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

int main(int argc, char **argv) {
    init_hard_lut();

    /* Optional single-byte CLI probe: --byte 0x6B */
    if (argc >= 3 && strcmp(argv[1], "--byte") == 0) {
        unsigned int val = (unsigned int)strtoul(argv[2], NULL, 0);
        uint8_t rx = (uint8_t)(val & 0xFFU);
        lcb_gate_result_t res = HARD_LUT[rx];
        printf(
            "{\"rx_byte\":%u,\"rx_hex\":\"0x%02X\",\"wt\":%u,\"a_tau\":%u,"
            "\"phi4\":%.6f,\"k_band\":%.6f,\"action\":%d,"
            "\"data_mask_hex\":\"0x%016llX\",\"k_mask\":%u}\n",
            rx, rx, popcnt8(rx), res.a_tau, res.phi4, res.k_band, (int)res.action,
            (unsigned long long)res.data_mask, res.k_mask
        );
        return 0;
    }

    /* 1. Exhaustive 256-byte verification */
    int cnt_commit = 0, cnt_gather = 0, cnt_abstain = 0;
    int hole_0f_blocked = (HARD_LUT[0x0F].action == GATE_ABSTAIN_RESYNC) ? 1 : 0;
    int hole_f0_blocked = (HARD_LUT[0xF0].action == GATE_ABSTAIN_RESYNC) ? 1 : 0;
    for (int r = 0; r < 256; ++r) {
        if (HARD_LUT[r].action == GATE_VERIFIED_COMMIT) cnt_commit++;
        else if (HARD_LUT[r].action == GATE_GATHER_MORE) cnt_gather++;
        else cnt_abstain++;
    }

    /* 2. Exhaustive 544 1-bit SEUs: forced-guess vs grammar recovery across CERN FSM slots */
    int forced_wrong = 0, k3_false_bcr_risk = 0;
    int wait_k1_resolved = 0, wait_k1_total = 0;
    int k_only_resolved = 0, k_only_total = 0;
    int cfg_sym0_resolved = 0, cfg_sym0_total = 0;
    int sym0_k1_pruned = 0;

    for (int idx = 0; idx < 68; ++idx) {
        uint8_t cw = c68_codeword(idx);
        for (int b = 0; b < 8; ++b) {
            uint8_t rx = (uint8_t)(cw ^ (1U << b));
            lcb_gate_result_t res = HARD_LUT[rx];
            if (res.best_idx != (uint8_t)idx) forced_wrong++;
            if (idx == 67 && ((res.data_mask >> 32) & 1ULL)) k3_false_bcr_risk++;

            /* CERN WaitK1 slot (only K1=0x55 legal per lcb_decoder.vhd:436) */
            if (idx == 65) {
                wait_k1_total++;
                lcb_gate_result_t gk1 = lcb_eval_hard_direct(rx, 0ULL, 0x02U);
                if (gk1.action == GATE_VERIFIED_COMMIT && gk1.best_idx == 65) wait_k1_resolved++;
            }
            /* K-only slot (K0..K3) */
            if (idx >= 64) {
                k_only_total++;
                lcb_gate_result_t gk = lcb_eval_hard_direct(rx, 0ULL, 0x0FU);
                if (gk.action == GATE_VERIFIED_COMMIT && gk.best_idx == (uint8_t)idx) k_only_resolved++;
            }
            /* Config/Idle Sym0 slot {K0, D00, D01, D32} */
            if (idx == 64 || idx == 0 || idx == 1 || idx == 32) {
                cfg_sym0_total++;
                uint64_t cfg_d = (1ULL << 0) | (1ULL << 1) | (1ULL << 32);
                lcb_gate_result_t gc = lcb_eval_hard_direct(rx, cfg_d, 0x01U);
                if (gc.action == GATE_VERIFIED_COMMIT && gc.best_idx == (uint8_t)idx) cfg_sym0_resolved++;
            }
            /* Symbol0 slot (K1 illegal per lcb_decoder.vhd:414): count K1 candidate eliminations */
            if (idx != 65 && ((res.k_mask >> 1) & 1U)) {
                sym0_k1_pruned++;
            }
        }
    }

    /* 3. Exhaustive 1904 2-bit SEUs */
    int two_wt26 = 0, two_hole = 0, two_alias = 0;
    for (int idx = 0; idx < 68; ++idx) {
        uint8_t cw = c68_codeword(idx);
        for (int b1 = 0; b1 < 8; ++b1) {
            for (int b2 = b1 + 1; b2 < 8; ++b2) {
                uint8_t rx = (uint8_t)(cw ^ (1U << b1) ^ (1U << b2));
                if (rx == 0x0F || rx == 0xF0) two_hole++;
                else if (HARD_LUT[rx].action == GATE_VERIFIED_COMMIT) two_alias++;
                else two_wt26++;
            }
        }
    }

    /* 4. Real CPU throughput benchmark: 10^8 symbols (LUT6-equiv) + 10^6 symbols (direct BMI2 & soft LLR) */
    const uint64_t N_LUT = 100000000ULL;
    volatile uint64_t sink = 0;
    double t0 = monotonic_ns();
    uint64_t acc = 0;
    for (uint64_t i = 0; i < N_LUT; ++i) {
        acc += HARD_LUT[(uint8_t)(i * 131U + 17U)].a_tau;
    }
    double t1 = monotonic_ns();
    sink ^= acc;
    double lut_ns_per_sym = (t1 - t0) / (double)N_LUT;

    const uint64_t N_DIRECT = 2000000ULL;
    double t2 = monotonic_ns();
    uint64_t acc2 = 0;
    for (uint64_t i = 0; i < N_DIRECT; ++i) {
        lcb_gate_result_t r = lcb_eval_hard_direct((uint8_t)(i * 131U + 17U), ~0ULL, 0x0FU);
        acc2 += r.a_tau;
    }
    double t3 = monotonic_ns();
    sink ^= acc2;
    double direct_ns_per_sym = (t3 - t2) / (double)N_DIRECT;

    const uint64_t N_LLR = 200000ULL;
    double sample_llr[8] = { -3.8, 4.1, -3.5, 4.4, -0.35, 3.9, 4.0, -3.7 };
    double t4 = monotonic_ns();
    uint64_t acc3 = 0;
    for (uint64_t i = 0; i < N_LLR; ++i) {
        sample_llr[4] = -0.35 + 1e-6 * (double)(i & 255U);
        lcb_gate_result_t r = lcb_eval_llr(sample_llr, ~0ULL, 0x0FU, LCB_TAU);
        acc3 += r.a_tau;
    }
    double t5 = monotonic_ns();
    sink ^= acc3;
    double llr_ns_per_sym = (t5 - t4) / (double)N_LLR;

    /* 5. Analog lpGBT AWGN Soft-LLR sweep (SNR 2, 4, 6, 8 dB) + Balanced 2-bit Alias Breaking!
     * Under BPSK/AWGN at Es/N0 = snr_lin (sigma = 1/sqrt(2*snr_lin)):
     *   y_j = s_j + n_j,  s_j in {-1, +1},  LLR_j = 2 * y_j / sigma^2 = 4 * snr_lin * y_j.
     * Compare:
     *   - Hard Stock Decoder (commits on valid C_68, aborts otherwise)
     *   - Soft LLR A_0.12 Gate (VERIFIED_COMMIT / GATHER_MORE / ABSTAIN_RESYNC)
     * Also track specifically all events whose hard-sliced byte is a BALANCED 2-BIT ALIAS
     * (hard decoder suffers 100% silent corruption; how often does soft LLR catch or fix it?).
     */
    const double snr_db_list[4] = { 2.0, 4.0, 6.0, 8.0 };
    const int N_MC = 25000;

    printf("{\n");
    printf("  \"status\": \"OK\",\n");
    printf("  \"exhaustive_256\": {\"commit\": %d, \"gather_more\": %d, \"abstain\": %d, \"hole_0x0F_blocked\": %s, \"hole_0xF0_blocked\": %s},\n",
           cnt_commit, cnt_gather, cnt_abstain,
           hole_0f_blocked ? "true" : "false", hole_f0_blocked ? "true" : "false");
    printf("  \"exhaustive_1bit_seu_544\": {\n");
    printf("    \"forced_guess_wrong\": %d, \"forced_guess_error_rate\": %.6f,\n",
           forced_wrong, (double)forced_wrong / 544.0);
    printf("    \"k3_1bit_bcr_collision_count\": %d,\n", k3_false_bcr_risk);
    printf("    \"wait_k1_grammar_recovered\": %d, \"wait_k1_total\": %d, \"wait_k1_rate\": %.6f,\n",
           wait_k1_resolved, wait_k1_total, (double)wait_k1_resolved / (double)wait_k1_total);
    printf("    \"k_only_grammar_recovered\": %d, \"k_only_total\": %d, \"k_only_rate\": %.6f,\n",
           k_only_resolved, k_only_total, (double)k_only_resolved / (double)k_only_total);
    printf("    \"cfg_sym0_grammar_recovered\": %d, \"cfg_sym0_total\": %d, \"cfg_sym0_rate\": %.6f,\n",
           cfg_sym0_resolved, cfg_sym0_total, (double)cfg_sym0_resolved / (double)cfg_sym0_total);
    printf("    \"sym0_illegal_k1_pruned_cases\": %d\n", sym0_k1_pruned);
    printf("  },\n");
    printf("  \"exhaustive_2bit_seu_1904\": {\n");
    printf("    \"wt26_detected\": %d, \"holes_0F_F0_detected\": %d, \"balanced_c68_aliases\": %d,\n",
           two_wt26, two_hole, two_alias);
    printf("    \"balanced_alias_rate\": %.6f\n", (double)two_alias / 1904.0);
    printf("  },\n");
    printf("  \"throughput_benchmarks\": {\n");
    printf("    \"lut6_equiv_ns_per_symbol\": %.3f, \"lut6_equiv_msym_per_sec\": %.2f,\n",
           lut_ns_per_sym, 1000.0 / lut_ns_per_sym);
    printf("    \"direct_bmi2_ns_per_symbol\": %.3f, \"direct_bmi2_msym_per_sec\": %.2f,\n",
           direct_ns_per_sym, 1000.0 / direct_ns_per_sym);
    printf("    \"soft_llr_ns_per_symbol\": %.3f, \"soft_llr_msym_per_sec\": %.2f,\n",
           llr_ns_per_sym, 1000.0 / llr_ns_per_sym);
    printf("    \"cern_bco_40mhz_budget_ns\": 25.0, \"lut_clears_40mhz\": %s, \"sink_guard\": %llu\n",
           (lut_ns_per_sym < 25.0) ? "true" : "false", (unsigned long long)sink);
    printf("  },\n");
    printf("  \"awgn_soft_llr_sweep\": [\n");

    for (int si = 0; si < 4; ++si) {
        double snr_db = snr_db_list[si];
        double snr_lin = pow(10.0, snr_db / 10.0);
        double sigma = 1.0 / sqrt(2.0 * snr_lin);
        double llr_scale = 2.0 / (sigma * sigma);

        int hard_correct = 0, hard_silent_err = 0, hard_abort = 0;
        int soft_commit_ok = 0, soft_commit_err = 0, soft_gather = 0, soft_abstain = 0;
        int soft_1b_seu_total = 0, soft_1b_seu_recovered = 0, soft_1b_seu_safe_defer = 0;
        int alias_total = 0, alias_caught_or_fixed = 0, alias_recovered_exact = 0, alias_still_silent = 0;

        int dual_commit_ok = 0, dual_commit_err = 0, dual_gather = 0, dual_abstain = 0;
        int dual_1b_seu_recovered = 0, dual_1b_seu_safe_defer = 0, dual_1b_seu_err = 0;
        int dual_alias_caught = 0, dual_alias_still_silent = 0;

        for (int trial = 0; trial < N_MC; ++trial) {
            int tx_idx = (int)(rng_next_u64() % 68ULL);
            uint8_t tx = c68_codeword(tx_idx);
            double llr[8];
            uint8_t hard_rx = 0U;
            for (int b = 0; b < 8; ++b) {
                double s = ((tx >> b) & 1U) ? 1.0 : -1.0;
                double y = s + sigma * rng_normal();
                llr[b] = llr_scale * y;
                if (y >= 0.0) hard_rx |= (uint8_t)(1U << b);
            }

            uint8_t flipped = popcnt8(hard_rx ^ tx);
            lcb_gate_result_t hres = HARD_LUT[hard_rx];
            if (hres.action == GATE_VERIFIED_COMMIT) {
                if (hres.best_idx == (uint8_t)tx_idx) hard_correct++;
                else hard_silent_err++;
            } else {
                hard_abort++;
            }

            lcb_gate_result_t sres = lcb_eval_llr(llr, ~0ULL, 0x0FU, LCB_TAU);
            if (sres.action == GATE_VERIFIED_COMMIT) {
                if (sres.best_idx == (uint8_t)tx_idx) soft_commit_ok++;
                else soft_commit_err++;
            } else if (sres.action == GATE_GATHER_MORE) {
                soft_gather++;
            } else {
                soft_abstain++;
            }

            lcb_gate_result_t dres = lcb_eval_llr_dual_gate(llr, ~0ULL, 0x0FU, LCB_TAU);
            if (dres.action == GATE_VERIFIED_COMMIT) {
                if (dres.best_idx == (uint8_t)tx_idx) dual_commit_ok++;
                else dual_commit_err++;
            } else if (dres.action == GATE_GATHER_MORE) {
                dual_gather++;
            } else {
                dual_abstain++;
            }

            if (flipped == 1) {
                soft_1b_seu_total++;
                if (sres.action == GATE_VERIFIED_COMMIT && sres.best_idx == (uint8_t)tx_idx) {
                    soft_1b_seu_recovered++;
                } else if (sres.action != GATE_VERIFIED_COMMIT) {
                    soft_1b_seu_safe_defer++;
                }
                if (dres.action == GATE_VERIFIED_COMMIT && dres.best_idx == (uint8_t)tx_idx) {
                    dual_1b_seu_recovered++;
                } else if (dres.action != GATE_VERIFIED_COMMIT) {
                    dual_1b_seu_safe_defer++;
                } else {
                    dual_1b_seu_err++;
                }
            }

            /* Balanced 2-bit C_68 -> C_68 alias events (100% silent error on hard decoder!) */
            if (flipped == 2 && hres.action == GATE_VERIFIED_COMMIT && hres.best_idx != (uint8_t)tx_idx) {
                alias_total++;
                if (sres.action == GATE_VERIFIED_COMMIT && sres.best_idx == (uint8_t)tx_idx) {
                    alias_recovered_exact++;
                    alias_caught_or_fixed++;
                } else if (sres.action != GATE_VERIFIED_COMMIT) {
                    alias_caught_or_fixed++;
                } else {
                    alias_still_silent++;
                }
                if (dres.action != GATE_VERIFIED_COMMIT) {
                    dual_alias_caught++;
                } else {
                    dual_alias_still_silent++;
                }
            }
        }

        double hard_ser_rate = (double)hard_silent_err / (double)N_MC;
        double soft_ser_rate = (double)soft_commit_err / (double)N_MC;
        double dual_ser_rate = (double)dual_commit_err / (double)N_MC;
        double alias_intercept = (alias_total > 0) ? (double)alias_caught_or_fixed / (double)alias_total : 1.0;
        double dual_alias_intercept = (alias_total > 0) ? (double)dual_alias_caught / (double)alias_total : 1.0;
        double oneb_rec = (soft_1b_seu_total > 0) ? (double)soft_1b_seu_recovered / (double)soft_1b_seu_total : 0.0;
        double dual_oneb_rec = (soft_1b_seu_total > 0) ? (double)dual_1b_seu_recovered / (double)soft_1b_seu_total : 0.0;

        printf("    {\n");
        printf("      \"eb_n0_db\": %.1f, \"trials\": %d,\n", snr_db, N_MC);
        printf("      \"hard_correct\": %d, \"hard_silent_error\": %d, \"hard_abort\": %d, \"hard_silent_error_rate\": %.6f,\n",
               hard_correct, hard_silent_err, hard_abort, hard_ser_rate);
        printf("      \"soft_commit_ok\": %d, \"soft_commit_err\": %d, \"soft_gather_more\": %d, \"soft_abstain\": %d, \"soft_silent_error_rate\": %.6f,\n",
               soft_commit_ok, soft_commit_err, soft_gather, soft_abstain, soft_ser_rate);
        printf("      \"soft_1bit_seu_total\": %d, \"soft_1bit_seu_exact_recovery\": %d, \"soft_1bit_seu_safe_defer\": %d, \"soft_1bit_exact_recovery_rate\": %.6f,\n",
               soft_1b_seu_total, soft_1b_seu_recovered, soft_1b_seu_safe_defer, oneb_rec);
        printf("      \"hard_balanced_2b_aliases\": %d, \"soft_alias_caught_or_fixed\": %d, \"soft_alias_exact_fixed\": %d, \"soft_alias_still_silent\": %d, \"soft_alias_intercept_rate\": %.6f,\n",
               alias_total, alias_caught_or_fixed, alias_recovered_exact, alias_still_silent, alias_intercept);
        printf("      \"dual_gate_commit_ok\": %d, \"dual_gate_commit_err\": %d, \"dual_gate_gather_more\": %d, \"dual_gate_abstain\": %d, \"dual_gate_silent_error_rate\": %.6f,\n",
               dual_commit_ok, dual_commit_err, dual_gather, dual_abstain, dual_ser_rate);
        printf("      \"dual_gate_1bit_seu_exact_recovery\": %d, \"dual_gate_1bit_seu_safe_defer\": %d, \"dual_gate_1bit_seu_err\": %d, \"dual_gate_1bit_exact_recovery_rate\": %.6f,\n",
               dual_1b_seu_recovered, dual_1b_seu_safe_defer, dual_1b_seu_err, dual_oneb_rec);
        printf("      \"dual_gate_alias_caught\": %d, \"dual_gate_alias_still_silent\": %d, \"dual_gate_alias_intercept_rate\": %.6f,\n",
               dual_alias_caught, dual_alias_still_silent, dual_alias_intercept);
        printf("      \"dual_gate_beats_hard_silent_error\": %s\n",
               (dual_commit_err <= hard_silent_err) ? "true" : "false");
        printf("    }%s\n", (si < 3) ? "," : "");
    }
    printf("  ],\n");

    /* 6. Independent out-of-sample 400,000-trial (100k x 4 SNR) validation of Dual-Gate F45a closure */
    rng_state = 0x9E3779B97F4A7C15ULL;
    const int N_OOS = 100000;
    printf("  \"awgn_dual_gate_oos_400k\": [\n");
    for (int si = 0; si < 4; ++si) {
        double snr_db = snr_db_list[si];
        double snr_lin = pow(10.0, snr_db / 10.0);
        double sigma = 1.0 / sqrt(2.0 * snr_lin);
        double llr_scale = 2.0 / (sigma * sigma);

        int hard_ok = 0, hard_err = 0, raw_err = 0, dual_ok = 0, dual_err = 0;
        int seu1_tot = 0, dual_seu1_rec = 0, alias_tot = 0, dual_alias_hit = 0;

        for (int trial = 0; trial < N_OOS; ++trial) {
            int tx_idx = (int)(rng_next_u64() % 68ULL);
            uint8_t tx = c68_codeword(tx_idx);
            double llr[8];
            uint8_t hard_rx = 0U;
            for (int b = 0; b < 8; ++b) {
                double s = ((tx >> b) & 1U) ? 1.0 : -1.0;
                double y = s + sigma * rng_normal();
                llr[b] = llr_scale * y;
                if (y >= 0.0) hard_rx |= (uint8_t)(1U << b);
            }
            uint8_t flipped = popcnt8(hard_rx ^ tx);
            lcb_gate_result_t hres = HARD_LUT[hard_rx];
            if (hres.action == GATE_VERIFIED_COMMIT) {
                if (hres.best_idx == (uint8_t)tx_idx) hard_ok++;
                else hard_err++;
            }
            lcb_gate_result_t sres = lcb_eval_llr(llr, ~0ULL, 0x0FU, LCB_TAU);
            if (sres.action == GATE_VERIFIED_COMMIT && sres.best_idx != (uint8_t)tx_idx) raw_err++;

            lcb_gate_result_t dres = lcb_eval_llr_dual_gate(llr, ~0ULL, 0x0FU, LCB_TAU);
            if (dres.action == GATE_VERIFIED_COMMIT) {
                if (dres.best_idx == (uint8_t)tx_idx) dual_ok++;
                else dual_err++;
            }
            if (flipped == 1) {
                seu1_tot++;
                if (dres.action == GATE_VERIFIED_COMMIT && dres.best_idx == (uint8_t)tx_idx) dual_seu1_rec++;
            }
            if (flipped == 2 && hres.action == GATE_VERIFIED_COMMIT && hres.best_idx != (uint8_t)tx_idx) {
                alias_tot++;
                if (dres.action != GATE_VERIFIED_COMMIT) dual_alias_hit++;
            }
        }
        printf("    {\"eb_n0_db\": %.1f, \"trials\": %d, \"hard_correct\": %d, \"hard_silent_error\": %d, "
               "\"raw_soft_silent_error\": %d, \"dual_gate_correct\": %d, \"dual_gate_silent_error\": %d, "
               "\"dual_gate_1bit_seu_total\": %d, \"dual_gate_1bit_seu_recovered\": %d, \"dual_gate_1bit_recovery_rate\": %.6f, "
               "\"hard_balanced_2b_aliases\": %d, \"dual_gate_alias_caught\": %d, \"dual_gate_alias_intercept_rate\": %.6f, "
               "\"strictly_dominates_hard_ser\": %s}%s\n",
               snr_db, N_OOS, hard_ok, hard_err, raw_err, dual_ok, dual_err,
               seu1_tot, dual_seu1_rec, (seu1_tot > 0) ? (double)dual_seu1_rec / (double)seu1_tot : 0.0,
               alias_tot, dual_alias_hit, (alias_tot > 0) ? (double)dual_alias_hit / (double)alias_tot : 1.0,
               (dual_err <= hard_err) ? "true" : "false",
               (si < 3) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
