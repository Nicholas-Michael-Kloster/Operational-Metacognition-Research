/* C99 Hot-Path Solver for Paper #29 Algorithm 1 (alpha = 1.5 BandpassSlate).
 * Zero exp/log calls inside the 64-step monotone bisection loop.
 * Constitutional Axiom: measurement != evidence != belief update != action
 */
#include <math.h>
#include <stddef.h>

int zoe_solve_bandpass_slate_f64(
    const double *logits,
    size_t n,
    double tau_0,
    double lam,
    double tau_lo,
    double tau_hi,
    double beta_psi,
    double gamma,
    double *out_probs,
    double *out_meta /* [0]=a_tau0, [1]=k_psi, [2]=tau_des, [3]=tau_max, [4]=mu_star, [5]=degen, [6]=tail_leak */
) {
    if (n == 0 || !logits || !out_probs || !out_meta) {
        return -1;
    }
    if (n == 1) {
        out_probs[0] = 1.0;
        double q0 = 1.0 / (1.0 + exp(-logits[0]));
        double d0 = 2.0 * q0 - 1.0;
        double psi0 = 0.1 * q0 + (d0 > 0.0 ? 0.9 * d0 * d0 * d0 : 0.0);
        out_meta[0] = (q0 > tau_0) ? 1.0 : 0.0;
        out_meta[1] = psi0;
        out_meta[2] = tau_hi;
        out_meta[3] = 1.0;
        out_meta[4] = logits[0];
        out_meta[5] = 1.0;
        out_meta[6] = (q0 <= tau_0) ? 1.0 : 0.0;
        return 0;
    }

    size_t a_tau0 = 0;
    double sum_psi = 0.0;
    size_t best_idx = 0;
    double r_max = logits[0];
    double r_min = logits[0];

    /* Step 1 & 2: Single pass for calibrated q, cubic ruler K_psi, and A_{tau_0} */
    for (size_t i = 0; i < n; ++i) {
        double r = logits[i];
        if (r > r_max) {
            r_max = r;
            best_idx = i;
        }
        if (r < r_min) {
            r_min = r;
        }
        double q = (r >= 0.0) ? (1.0 / (1.0 + exp(-r))) : (exp(r) / (1.0 + exp(r)));
        out_probs[i] = q; /* stash q temporarily to measure sub-threshold tail leak at end */
        if (q > tau_0) {
            a_tau0 += 1;
        }
        double d = 2.0 * q - 1.0;
        double psi = 0.1 * q + (d > 0.0 ? 0.9 * d * d * d : 0.0);
        sum_psi += psi;
    }

    double k_psi = sum_psi / (double)n;
    /* Step 3: AV-gated exposure cap */
    double tau_des = tau_hi - beta_psi * k_psi;
    if (tau_des < tau_lo) tau_des = tau_lo;
    if (tau_des > tau_hi) tau_des = tau_hi;

    double denom_av = (a_tau0 > 1) ? (double)a_tau0 : 1.0;
    double av_floor_cap = gamma / denom_av;
    double tau_max = (tau_des > av_floor_cap) ? tau_des : av_floor_cap;
    if (tau_max > 1.0) tau_max = 1.0;
    double min_feasible = 1.0 / (double)n;
    if (tau_max < min_feasible) tau_max = min_feasible;

    /* Step 4: Degenerate thin-pool one-hot collapse */
    if (tau_max >= 1.0 - 1e-12 && a_tau0 <= 1) {
        double q_best = out_probs[best_idx];
        for (size_t i = 0; i < n; ++i) {
            out_probs[i] = (i == best_idx) ? 1.0 : 0.0;
        }
        out_meta[0] = (double)a_tau0;
        out_meta[1] = k_psi;
        out_meta[2] = tau_des;
        out_meta[3] = 1.0;
        out_meta[4] = r_max;
        out_meta[5] = 1.0;
        out_meta[6] = (a_tau0 == 1 && q_best > tau_0) ? 0.0 : 1.0;
        return 0;
    }

    /* Step 5 & 6: Closed-form alpha = 1.5 elementwise-square 64-step bisection (0 exp/log) */
    double c = 1.0 / (3.0 * (lam > 1e-12 ? lam : 1e-12));
    double mu_hi = r_max;
    double mu_lo = r_min - sqrt(tau_max) / c;

    for (int it = 0; it < 64; ++it) {
        double mid = 0.5 * (mu_lo + mu_hi);
        double mass = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double z = c * (logits[i] - mid);
            if (z > 0.0) {
                double p = z * z;
                mass += (p > tau_max) ? tau_max : p;
            }
        }
        if (mass > 1.0) {
            mu_lo = mid;
        } else {
            mu_hi = mid;
        }
    }

    double mu_star = 0.5 * (mu_lo + mu_hi);
    double tail_leak = 0.0;
    double total_p = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double q_i = out_probs[i];
        double z = c * (logits[i] - mu_star);
        double p = 0.0;
        if (z > 0.0) {
            p = z * z;
            if (p > tau_max) p = tau_max;
        }
        out_probs[i] = p;
        total_p += p;
        if (q_i <= tau_0) {
            tail_leak += p;
        }
    }
    if (total_p > 0.0 && fabs(total_p - 1.0) > 1e-14) {
        double inv = 1.0 / total_p;
        tail_leak *= inv;
        for (size_t i = 0; i < n; ++i) {
            double p = out_probs[i] * inv;
            out_probs[i] = (p > tau_max + 1e-12) ? tau_max : p;
        }
    }

    out_meta[0] = (double)a_tau0;
    out_meta[1] = k_psi;
    out_meta[2] = tau_des;
    out_meta[3] = tau_max;
    out_meta[4] = mu_star;
    out_meta[5] = 0.0;
    out_meta[6] = tail_leak;
    return 0;
}
