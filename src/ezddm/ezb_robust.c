/*
 * Standard versus robust EZ summaries under contamination.
 *
 * A contaminated trial is, with equal probability, either a slow uniform
 * delay or a redraw from the same diffusion process with drift set to zero.
 * The standard column uses the mean and variance. The robust column uses the
 * median and (IQR / 1.349)^2, then a quartile covariance for those two summaries.
 */

#include "ezb_common.h"

#include <gsl/gsl_cdf.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define DEFAULT_REPS 2000
#define DEFAULT_BOOTSTRAP 1000
#define DEFAULT_SEED 1
#define DEFAULT_N 200
#define DEFAULT_DT 0.001
#define IQR_SCALE 1.349
#define Z_Q75 0.6744897501960817
#define IQR_VAR_CONST_NORM 5.4418193

static const double CONTAM_LEVELS[] = {0.0, 0.05, 0.10};
static const int N_LEVELS = 3;

typedef struct {
    int boundary, drift, ndt, joint;
    double boundary_sum, boundary_sumsq;
    double drift_sum, drift_sumsq;
    double ndt_sum, ndt_sumsq;
} CoverageCounts;

typedef struct {
    double sd_m, sd_v, rho;
} RobustRTCov;

/* Half the contaminated trials are delayed. Half are redrawn at zero drift. */
static void apply_contamination(DDMTrial *trials, int n_trials, double p_contam,
                                Parameters params, const DDMSimulationConfig *config,
                                gsl_rng *r) {
    Parameters zero_drift = params;
    zero_drift.drift = 0.0;
    for (int i = 0; i < n_trials; i++) {
        if (gsl_rng_uniform(r) >= p_contam) continue;
        if (gsl_rng_uniform(r) < 0.5) {
            trials[i].reaction_time += gsl_rng_uniform(r) + 2.0;
        } else {
            simulate_ddm_trials(zero_drift, 1, config, r, &trials[i]);
        }
    }
}

/* Replace mean RT and RT variance with the median and a normal-matched IQR variance. */
static SummaryStats robust_summarize(const DDMTrial *trials, int n_trials) {
    SummaryStats stats = summarize_ddm_trials(trials, n_trials);
    if (trials == NULL || n_trials <= 0) return stats;

    double *rts = malloc((size_t)n_trials * sizeof(double));
    if (!rts) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    for (int i = 0; i < n_trials; i++) rts[i] = trials[i].reaction_time;
    gsl_sort(rts, 1, (size_t)n_trials);
    stats.mean_rt = gsl_stats_median_from_sorted_data(rts, 1, (size_t)n_trials);
    if (n_trials >= 2) {
        double q1 = gsl_stats_quantile_from_sorted_data(rts, 1, (size_t)n_trials, 0.25);
        double q3 = gsl_stats_quantile_from_sorted_data(rts, 1, (size_t)n_trials, 0.75);
        double iqr = q3 - q1;
        stats.var_rt = (iqr / IQR_SCALE) * (iqr / IQR_SCALE);
    } else {
        stats.var_rt = 0.001;
    }
    free(rts);
    return stats;
}

/* Mosteller quartile constants on a gamma matched to the diffusion skewness.
 * k = 4 / gamma1^2. The Gaussian limit is c_M = pi/2, c_V ≈ 5.4418, c_MV = 0.
 */
static void quartile_constants(double skew, double *cM, double *cV, double *cMV) {
    if (!isfinite(skew) || skew <= 1e-3) {
        *cM = M_PI / 2.0;
        *cV = IQR_VAR_CONST_NORM;
        *cMV = 0.0;
        return;
    }
    double k = 4.0 / (skew * skew);
    if (k > 1e5) {
        *cM = M_PI / 2.0;
        *cV = IQR_VAR_CONST_NORM;
        *cMV = 0.0;
        return;
    }
    if (k < 0.25) k = 0.25;

    double u1 = gsl_cdf_gamma_Pinv(0.25, k, 1.0);
    double u2 = gsl_cdf_gamma_Pinv(0.50, k, 1.0);
    double u3 = gsl_cdf_gamma_Pinv(0.75, k, 1.0);
    double g1 = gsl_ran_gamma_pdf(u1, k, 1.0);
    double g2 = gsl_ran_gamma_pdf(u2, k, 1.0);
    double g3 = gsl_ran_gamma_pdf(u3, k, 1.0);
    double w = u3 - u1;
    if (w <= 0.0 || g1 <= 0.0 || g2 <= 0.0 || g3 <= 0.0) {
        *cM = M_PI / 2.0;
        *cV = IQR_VAR_CONST_NORM;
        *cMV = 0.0;
        return;
    }
    *cM = (Z_Q75 * Z_Q75) / (w * w * g2 * g2);
    *cV = (1.0 / (4.0 * w * w)) * (3.0 / (g1 * g1) + 3.0 / (g3 * g3) - 2.0 / (g1 * g3));
    *cMV = (Z_Q75 / (2.0 * w * w * g2)) * (1.0 / g3 - 1.0 / g1);
}

static RobustRTCov robust_rt_cov(SummaryStats observed) {
    RobustRTCov out;
    double cM = M_PI / 2.0, cV = IQR_VAR_CONST_NORM, cMV = 0.0;
    Parameters inferred = ez_inverse(observed);
    EZDecisionMoments mom;
    double skew = 0.0;
    if (inferred.boundary > 0.0 &&
        ez_decision_moments(inferred.boundary, inferred.drift, &mom) == 0 &&
        mom.mu2 > 0.0) {
        skew = mom.mu3 / pow(mom.mu2, 1.5);
    }
    quartile_constants(skew, &cM, &cV, &cMV);
    out.sd_m = sqrt(cM * observed.var_rt / observed.n);
    out.sd_v = sqrt(cV * observed.var_rt * observed.var_rt / observed.n);
    double cov_mv = cMV * observed.var_rt * sqrt(observed.var_rt) / observed.n;
    out.rho = (out.sd_m > 0.0 && out.sd_v > 0.0) ? cov_mv / (out.sd_m * out.sd_v) : 0.0;
    if (out.rho > 0.999) out.rho = 0.999;
    if (out.rho < -0.999) out.rho = -0.999;
    return out;
}

static SummaryStats sample_robust_stats(SummaryStats observed, RobustRTCov cov, const gsl_rng *r) {
    SummaryStats boot;
    unsigned int n_correct = gsl_ran_binomial(r, observed.accuracy, (unsigned int)observed.n);
    /* Half a correct and half an error, so accuracy is never 0 or 1. */
    boot.accuracy = (n_correct + 0.5) / (observed.n + 1.0);
    double z1 = gsl_ran_gaussian(r, 1.0);
    double z2 = gsl_ran_gaussian(r, 1.0);
    double y2 = cov.rho * z1 + sqrt(1.0 - cov.rho * cov.rho) * z2;
    boot.mean_rt = observed.mean_rt + cov.sd_m * z1;
    boot.var_rt = observed.var_rt + cov.sd_v * y2;
    boot.n = observed.n;
    return boot;
}

static BootstrapResults robust_bootstrap(SummaryStats observed, int n_bootstrap, const gsl_rng *r) {
    BootstrapResults results;
    results.n_samples = n_bootstrap;
    results.boundary = malloc((size_t)n_bootstrap * sizeof(double));
    results.drift = malloc((size_t)n_bootstrap * sizeof(double));
    results.ndt = malloc((size_t)n_bootstrap * sizeof(double));
    if (!results.boundary || !results.drift || !results.ndt) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    RobustRTCov cov = robust_rt_cov(observed);
    int accepted = 0;
    int attempts = 0;
    int max_attempts = n_bootstrap * 20;
    while (accepted < n_bootstrap && attempts < max_attempts) {
        attempts++;
        SummaryStats boot_stats = sample_robust_stats(observed, cov, r);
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

static void add_coverage(CoverageCounts *counts, int coverage) {
    if (coverage & 4) counts->boundary++;
    if (coverage & 2) counts->drift++;
    if (coverage & 1) counts->ndt++;
    if (coverage == 7) counts->joint++;
}

static void add_point(CoverageCounts *counts, Parameters params) {
    counts->boundary_sum += params.boundary;
    counts->boundary_sumsq += params.boundary * params.boundary;
    counts->drift_sum += params.drift;
    counts->drift_sumsq += params.drift * params.drift;
    counts->ndt_sum += params.ndt;
    counts->ndt_sumsq += params.ndt * params.ndt;
}

static void run_level(double p_contam, int n_reps, int n_bootstrap, int n_trials,
                      unsigned long seed, Parameters true_params,
                      const DDMSimulationConfig *config,
                      CoverageCounts *standard, CoverageCounts *robust) {
    memset(standard, 0, sizeof(*standard));
    memset(robust, 0, sizeof(*robust));
    gsl_rng *r;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    r = gsl_rng_alloc(T);
    gsl_rng_set(r, seed);

    DDMTrial *trials = malloc((size_t)n_trials * sizeof(DDMTrial));
    if (!trials) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    for (int rep = 0; rep < n_reps; rep++) {
        simulate_ddm_trials(true_params, n_trials, config, r, trials);
        apply_contamination(trials, n_trials, p_contam, true_params, config, r);

        SummaryStats standard_stats = summarize_ddm_trials(trials, n_trials);
        SummaryStats robust_stats = robust_summarize(trials, n_trials);
        add_point(standard, ez_inverse(standard_stats));
        add_point(robust, ez_inverse(robust_stats));

        BootstrapResults std_boot = bootstrap_mode(standard_stats, n_bootstrap, r,
                                                   EZB_BOOTSTRAP_COVARIANCE);
        add_coverage(standard, check_coverage(true_params, std_boot));
        free_bootstrap_results(std_boot);

        BootstrapResults rob_boot = robust_bootstrap(robust_stats, n_bootstrap, r);
        add_coverage(robust, check_coverage(true_params, rob_boot));
        free_bootstrap_results(rob_boot);
    }
    free(trials);
    gsl_rng_free(r);
}

static void print_row(double pct, const char *method, const CoverageCounts *c, int n_reps) {
    double b_mean = c->boundary_sum / n_reps;
    double d_mean = c->drift_sum / n_reps;
    double n_mean = c->ndt_sum / n_reps;
    double b_sd = sqrt(c->boundary_sumsq / n_reps - b_mean * b_mean);
    double d_sd = sqrt(c->drift_sumsq / n_reps - d_mean * d_mean);
    double n_sd = sqrt(c->ndt_sumsq / n_reps - n_mean * n_mean);
    printf("%-6.0f %-10s %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE)  %6.3f+/-%.3f %6.3f+/-%.3f %6.3f+/-%.3f\n",
           pct, method,
           100.0 * c->boundary / n_reps, ezb_coverage_mc_se(c->boundary, n_reps),
           100.0 * c->drift / n_reps, ezb_coverage_mc_se(c->drift, n_reps),
           100.0 * c->ndt / n_reps, ezb_coverage_mc_se(c->ndt, n_reps),
           100.0 * c->joint / n_reps, ezb_coverage_mc_se(c->joint, n_reps),
           b_mean, b_sd, d_mean, d_sd, n_mean, n_sd);
}

int main(int argc, char *argv[]) {
    int n_reps = DEFAULT_REPS;
    int n_bootstrap = DEFAULT_BOOTSTRAP;
    int n_trials = DEFAULT_N;
    unsigned long seed = DEFAULT_SEED;
    double dt = DEFAULT_DT;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) n_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bootstrap") == 0 && i + 1 < argc) n_bootstrap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n_trials = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) dt = atof(argv[++i]);
    }
    if (n_reps <= 0 || n_bootstrap <= 0 || n_trials <= 0 || dt <= 0.0) {
        fprintf(stderr, "reps, bootstrap, n, and dt must be positive\n");
        return 1;
    }

    Parameters true_params = {1.0, 0.5, 0.2};
    DDMSimulationConfig config = {dt, EZB_DEFAULT_MAX_TIME, EZB_DEFAULT_SIGMA};
    CoverageCounts standard[3], robust[3];

    printf("EZ Bootstrap - robust vs standard contamination\n");
    printf("True parameters: a=1.00, v=0.50, t0=0.20, n=%d\n", n_trials);
    printf("Repetitions: %d, Bootstrap: %d, Seed: %lu, dt: %.6f\n\n",
           n_reps, n_bootstrap, seed, dt);
    printf("%-6s %-10s %8s %8s %8s %8s  %14s %14s %14s\n",
           "Cont%", "Method", "Boundary", "Drift", "NDT", "Joint",
           "Boundary", "Drift", "NDT");

    for (int level = 0; level < N_LEVELS; level++) {
        unsigned long level_seed = seed + (unsigned long)level * 1000003UL;
        run_level(CONTAM_LEVELS[level], n_reps, n_bootstrap, n_trials, level_seed,
                  true_params, &config, &standard[level], &robust[level]);
        double pct = CONTAM_LEVELS[level] * 100.0;
        print_row(pct, "standard", &standard[level], n_reps);
        print_row(pct, "robust", &robust[level], n_reps);
    }
    return 0;
}
