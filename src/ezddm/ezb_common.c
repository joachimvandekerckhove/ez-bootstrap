/*
 * EZ Bootstrap (EZB) - Common implementation
 * 
 * Shared functions for EZ Bootstrap implementations.
 */

#include "ezb_common.h"

static int ezb_params_is_degenerate(Parameters params) {
    return params.boundary == 0.0 && params.drift == 0.0 && params.ndt == 0.0;
}

int ezb_draw_is_valid(SummaryStats boot_stats, Parameters params) {
    if (!isfinite(boot_stats.accuracy) || !isfinite(boot_stats.mean_rt) || !isfinite(boot_stats.var_rt)) {
        return 0;
    }
    if (boot_stats.accuracy <= 0.0 || boot_stats.accuracy >= 1.0) return 0;
    if (boot_stats.var_rt <= 0.0) return 0;
    if (!isfinite(params.boundary) || !isfinite(params.drift) || !isfinite(params.ndt)) return 0;
    if (ezb_params_is_degenerate(params)) return 0;
    if (params.boundary <= 0.0) return 0;
    return 1;
}

double ezb_coverage_mc_se(int covered, int n_repetitions) {
    if (n_repetitions <= 0) return 0.0;
    double p = (double)covered / n_repetitions;
    return 100.0 * sqrt(p * (1.0 - p) / n_repetitions);
}

static double ez_horner_eval(const double *coeffs, int n_coeffs, double x) {
    double acc = coeffs[n_coeffs - 1];
    for (int i = n_coeffs - 2; i >= 0; i--) {
        acc = acc * x + coeffs[i];
    }
    return acc;
}

/*
 * Dimensionless even moment kernels for the unbiased Wiener decision time
 * with argument q = a * |v| / 2 (unit within-trial diffusion sigma = 1):
 *   g1(q) = tanh(q) / q
 *   g2(q) = (tanh(q) - q * sech^2(q)) / q^3
 *   g3(q) = (3*tanh(q) - 3*q*sech^2(q) - 2*q^2*tanh(q)*sech^2(q)) / q^5
 *   g4(q) = (15*tanh(q) - 15*q*sech^2(q) - 12*q^2*tanh(q)*sech^2(q)
 *            - 4*q^3*sech^2(q) + 6*q^3*sech^4(q)) / q^7
 *
 * Uses exact 10-term Maclaurin series in q^2 for |q| < 0.25 (avoiding
 * cancellation near q = 0) and overflow-safe exp(-2|q|) forms for |q| >= 0.25.
 */
static void ez_dt_kernels(double q_abs, double *g1_out, double *g2_out,
                          double *g3_out, double *g4_out) {
    static const double g1_coeffs[10] = {
         1.00000000000000000e+00, -3.33333333333333315e-01,
         1.33333333333333331e-01, -5.39682539682539708e-02,
         2.18694885361552030e-02, -8.86323552990219733e-03,
         3.59212803657248114e-03, -1.45583438705131833e-03,
         5.90027440945585947e-04, -2.39129114243552478e-04
    };
    static const double g2_coeffs[10] = {
         6.66666666666666630e-01, -5.33333333333333326e-01,
         3.23809523809523825e-01, -1.74955908289241624e-01,
         8.86323552990219699e-02, -4.31055364388697737e-02,
         2.03816814187184545e-02, -9.44043905512937515e-03,
         4.30432405638394439e-03, -1.93830759138589014e-03
    };
    static const double g3_coeffs[10] = {
         1.06666666666666665e+00, -1.29523809523809530e+00,
         1.04973544973544963e+00, -7.09058842392175759e-01,
         4.31055364388697737e-01, -2.44580177024621481e-01,
         1.32166146771811266e-01, -6.88691849021431102e-02,
         3.48895366449460190e-02, -1.72824625086594082e-02
    };
    static const double g4_coeffs[10] = {
         2.59047619047619060e+00, -4.19894179894179853e+00,
         4.25435305435305455e+00, -3.44844291510958190e+00,
         2.44580177024621470e+00, -1.58599376126173519e+00,
         9.64168588630003653e-01, -5.58232586319136304e-01,
         3.11084325155869312e-01, -1.68103637532113881e-01
    };

    if (q_abs < 0.25) {
        double q2 = q_abs * q_abs;
        if (g1_out) *g1_out = ez_horner_eval(g1_coeffs, 10, q2);
        if (g2_out) *g2_out = ez_horner_eval(g2_coeffs, 10, q2);
        if (g3_out) *g3_out = ez_horner_eval(g3_coeffs, 10, q2);
        if (g4_out) *g4_out = ez_horner_eval(g4_coeffs, 10, q2);
        return;
    }

    double e = exp(-2.0 * q_abs);
    double op = 1.0 + e;
    double H = (1.0 - e) / op;
    double S = 4.0 * e / (op * op);
    double inv_q = 1.0 / q_abs;
    double inv_q2 = inv_q * inv_q;
    double inv_q3 = inv_q2 * inv_q;

    double qS = (S == 0.0) ? 0.0 : q_abs * S;
    if (g1_out) *g1_out = H * inv_q;
    if (g2_out) *g2_out = (H - qS) * inv_q3;

    if (g3_out || g4_out) {
        double q2HS = (S == 0.0) ? 0.0 : q_abs * q_abs * H * S;
        double inv_q5 = inv_q3 * inv_q2;
        if (g3_out) *g3_out = (3.0 * H - 3.0 * qS - 2.0 * q2HS) * inv_q5;
        if (g4_out) {
            double q3S = (S == 0.0) ? 0.0 : q_abs * q_abs * q_abs * S;
            double q3S2 = q3S * S;
            double inv_q7 = inv_q5 * inv_q2;
            *g4_out = (15.0 * H - 15.0 * qS - 12.0 * q2HS - 4.0 * q3S + 6.0 * q3S2) * inv_q7;
        }
    }
}

/* EZ inverse equations: transform summary statistics to parameters */
Parameters ez_inverse(SummaryStats stats) {
    Parameters params = {0.0, 0.0, 0.0};
    double p = stats.accuracy;
    double m = stats.mean_rt;
    double s2 = stats.var_rt;
    int n = stats.n;

    if (p <= 0.0 || p >= 1.0 || s2 <= 0.0 || n <= 0) {
        return params;
    }

    double q = (fabs(p - 0.5) < 0.25) ? atanh(2.0 * p - 1.0) : 0.5 * log(p / (1.0 - p));
    double g1, g2;
    ez_dt_kernels(fabs(q), &g1, &g2, NULL, NULL);

    double half_a = pow(s2 / g2, 0.25);
    params.boundary = 2.0 * half_a;
    params.drift = q / half_a;
    params.ndt = m - half_a * half_a * g1;
    return params;
}

SummaryStats ez_forward(Parameters params) {
    SummaryStats moments = {0.0, 0.0, 0.0, 0};

    if (params.boundary <= 0.0) {
        return moments;
    }

    double half_a = 0.5 * params.boundary;
    double av = params.boundary * params.drift;
    moments.accuracy = (av >= 0.0) ? (1.0 / (1.0 + exp(-av))) : (exp(av) / (1.0 + exp(av)));

    double g1, g2;
    ez_dt_kernels(fabs(half_a * params.drift), &g1, &g2, NULL, NULL);

    double half_a2 = half_a * half_a;
    moments.mean_rt = params.ndt + half_a2 * g1;
    moments.var_rt = half_a2 * half_a2 * g2;

    return moments;
}


/* Sample observations from moments using GSL */
SummaryStats sample_observations(SummaryStats moments, int sample_size, const gsl_rng *r) {
    SummaryStats obs;
    obs.n = sample_size;
    
    /* Sample accuracy from binomial */
    unsigned int n_correct = gsl_ran_binomial(r, moments.accuracy, (unsigned int)sample_size);
    obs.accuracy = (double)n_correct / sample_size;
    
    /* Sample mean RT from normal */
    double mean_std = sqrt(moments.var_rt / sample_size);
    obs.mean_rt = gsl_ran_gaussian(r, mean_std) + moments.mean_rt;
    
    /* Sample variance from gamma */
    double shape = (sample_size - 1.0) / 2.0;
    double scale = 2.0 * moments.var_rt / (sample_size - 1.0);
    obs.var_rt = gsl_ran_gamma(r, shape, scale);
    
    return obs;
}

/* Sample bootstrap summary statistics from their distributions using GSL */
SummaryStats sample_bootstrap_stats(SummaryStats observed, const gsl_rng *r) {
    SummaryStats boot;
    
    /* Sample accuracy from binomial using GSL */
    unsigned int n_correct = gsl_ran_binomial(r, observed.accuracy, (unsigned int)observed.n);
    boot.accuracy = (double)n_correct / observed.n;
    
    /* Sample mean RT from normal using GSL */
    double mean_std = sqrt(observed.var_rt / observed.n);
    boot.mean_rt = gsl_ran_gaussian(r, mean_std) + observed.mean_rt;
    
    /* Sample variance from gamma using GSL (shape-scale parameterization) */
    double shape = (observed.n - 1.0) / 2.0;
    double scale = 2.0 * observed.var_rt / (observed.n - 1.0);
    boot.var_rt = gsl_ran_gamma(r, shape, scale);
    
    boot.n = observed.n;
    
    return boot;
}

/* Run bootstrap using GSL random number generator */
BootstrapResults bootstrap(SummaryStats observed, int n_bootstrap, const gsl_rng *r) {
    BootstrapResults results;
    results.n_samples = n_bootstrap;
    results.boundary = malloc(n_bootstrap * sizeof(double));
    results.drift = malloc(n_bootstrap * sizeof(double));
    results.ndt = malloc(n_bootstrap * sizeof(double));
    
    if (!results.boundary || !results.drift || !results.ndt) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }
    
    /* Reject a draw that is not invertible. A negative non-decision time is kept. */
    int accepted = 0;
    int attempts = 0;
    int max_attempts = n_bootstrap * 20;
    while (accepted < n_bootstrap && attempts < max_attempts) {
        attempts++;
        SummaryStats boot_stats = sample_bootstrap_stats(observed, r);
        Parameters params = ez_inverse(boot_stats);
        if (!ezb_draw_is_valid(boot_stats, params)) continue;
        results.boundary[accepted] = params.boundary;
        results.drift[accepted] = params.drift;
        results.ndt[accepted] = params.ndt;
        accepted++;
    }
    results.n_samples = accepted;
    return results;
}

/* Print summary statistics using GSL statistics functions */
void print_summary(BootstrapResults results) {
    printf("Bootstrap Results (n=%d):\n", results.n_samples);
    
    /* Compute statistics using GSL */
    double boundary_mean = gsl_stats_mean(results.boundary, 1, results.n_samples);
    double boundary_sd = gsl_stats_sd_m(results.boundary, 1, results.n_samples, boundary_mean);
    double drift_mean = gsl_stats_mean(results.drift, 1, results.n_samples);
    double drift_sd = gsl_stats_sd_m(results.drift, 1, results.n_samples, drift_mean);
    double ndt_mean = gsl_stats_mean(results.ndt, 1, results.n_samples);
    double ndt_sd = gsl_stats_sd_m(results.ndt, 1, results.n_samples, ndt_mean);
    
    /* Compute percentiles using GSL sort */
    double *boundary_sorted = malloc(results.n_samples * sizeof(double));
    double *drift_sorted = malloc(results.n_samples * sizeof(double));
    double *ndt_sorted = malloc(results.n_samples * sizeof(double));
    
    if (!boundary_sorted || !drift_sorted || !ndt_sorted) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }
    
    memcpy(boundary_sorted, results.boundary, results.n_samples * sizeof(double));
    memcpy(drift_sorted, results.drift, results.n_samples * sizeof(double));
    memcpy(ndt_sorted, results.ndt, results.n_samples * sizeof(double));
    
    gsl_sort(boundary_sorted, 1, results.n_samples);
    gsl_sort(drift_sorted, 1, results.n_samples);
    gsl_sort(ndt_sorted, 1, results.n_samples);
    
    int idx_025 = (int)(0.025 * (results.n_samples - 1));
    int idx_975 = (int)(0.975 * (results.n_samples - 1));
    
    printf("\nBoundary separation (alpha):\n");
    printf("  Mean: %.4f\n", boundary_mean);
    printf("  Std:  %.4f\n", boundary_sd);
    printf("  2.5%%:  %.4f\n", boundary_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", boundary_sorted[idx_975]);
    
    printf("\nDrift rate (delta):\n");
    printf("  Mean: %.4f\n", drift_mean);
    printf("  Std:  %.4f\n", drift_sd);
    printf("  2.5%%:  %.4f\n", drift_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", drift_sorted[idx_975]);
    
    printf("\nNon-decision time (tau):\n");
    printf("  Mean: %.4f\n", ndt_mean);
    printf("  Std:  %.4f\n", ndt_sd);
    printf("  2.5%%:  %.4f\n", ndt_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", ndt_sorted[idx_975]);
    
    free(boundary_sorted);
    free(drift_sorted);
    free(ndt_sorted);
}

/* Free bootstrap results */
void free_bootstrap_results(BootstrapResults results) {
    free(results.boundary);
    free(results.drift);
    free(results.ndt);
}

/* Compute credible intervals from bootstrap results */
static void compute_intervals(BootstrapResults results, 
                              double *boundary_lower, double *boundary_upper,
                              double *drift_lower, double *drift_upper,
                              double *ndt_lower, double *ndt_upper) {
    /* Create sorted copies */
    double *boundary_sorted = malloc(results.n_samples * sizeof(double));
    double *drift_sorted = malloc(results.n_samples * sizeof(double));
    double *ndt_sorted = malloc(results.n_samples * sizeof(double));
    
    if (!boundary_sorted || !drift_sorted || !ndt_sorted) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }
    
    memcpy(boundary_sorted, results.boundary, results.n_samples * sizeof(double));
    memcpy(drift_sorted, results.drift, results.n_samples * sizeof(double));
    memcpy(ndt_sorted, results.ndt, results.n_samples * sizeof(double));
    
    gsl_sort(boundary_sorted, 1, results.n_samples);
    gsl_sort(drift_sorted, 1, results.n_samples);
    gsl_sort(ndt_sorted, 1, results.n_samples);
    
    int idx_025 = (int)(0.025 * (results.n_samples - 1));
    int idx_975 = (int)(0.975 * (results.n_samples - 1));
    
    *boundary_lower = boundary_sorted[idx_025];
    *boundary_upper = boundary_sorted[idx_975];
    *drift_lower = drift_sorted[idx_025];
    *drift_upper = drift_sorted[idx_975];
    *ndt_lower = ndt_sorted[idx_025];
    *ndt_upper = ndt_sorted[idx_975];
    
    free(boundary_sorted);
    free(drift_sorted);
    free(ndt_sorted);
}

/* Check if true parameters are within estimated intervals */
int check_coverage(Parameters true_params, BootstrapResults results) {
    if (results.n_samples <= 0) return 0;
    double boundary_lower, boundary_upper;
    double drift_lower, drift_upper;
    double ndt_lower, ndt_upper;
    
    compute_intervals(results, &boundary_lower, &boundary_upper,
                     &drift_lower, &drift_upper,
                     &ndt_lower, &ndt_upper);
    
    int boundary_covered = (boundary_lower <= true_params.boundary && 
                            true_params.boundary <= boundary_upper);
    int drift_covered = (drift_lower <= true_params.drift && 
                        true_params.drift <= drift_upper);
    int ndt_covered = (ndt_lower <= true_params.ndt && 
                      true_params.ndt <= ndt_upper);
    
    return (boundary_covered << 2) | (drift_covered << 1) | ndt_covered;
}

