/*
 * Standard versus robust EZ-CDM summaries under contamination.
 *
 * A contaminated trial is, with equal probability, either a slow uniform
 * delay or a redraw with drift magnitude set to zero. The robust column
 * keeps the circular mean and variance, replaces mean RT and RT variance
 * with the median and (IQR / 1.349)^2, and draws those RT summaries from
 * the quartile covariance. The angular block stays the covariance-aware draw.
 */

#include "ezcdm_common.h"
#include "ezcdm_covariance.h"
#include "ezcdm_simulate.h"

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
#define CDM_MAX_KAPPA_LOCAL 700.0

static const double CONTAM_LEVELS[] = {0.0, 0.05, 0.10};
static const int N_LEVELS = 3;

typedef struct {
    int angle, mag, radius, ndt, joint;
    double angle_sum, angle_sumsq;
    double mag_sum, mag_sumsq;
    double radius_sum, radius_sumsq;
    double ndt_sum, ndt_sumsq;
} CoverageCounts;

typedef struct {
    double sd_m, sd_v, rho;
} RobustRTCov;

static void apply_contamination(CDMTrial *trials, int n_trials, double p_contam,
                                CDMParameters params, const CDMSimulationConfig *config,
                                gsl_rng *r) {
    CDMParameters zero_drift = params;
    zero_drift.drift_mag = 0.0;
    for (int i = 0; i < n_trials; i++) {
        if (gsl_rng_uniform(r) >= p_contam) continue;
        if (gsl_rng_uniform(r) < 0.5) {
            trials[i].reaction_time += gsl_rng_uniform(r) + 2.0;
        } else {
            simulate_cdm_trials(zero_drift, 1, config, r, &trials[i]);
        }
    }
}

static CDMSummaryStats robust_summarize(const CDMTrial *trials, int n_trials) {
    CDMSummaryStats stats = summarize_cdm_trials(trials, n_trials);
    if (trials == NULL || n_trials <= 0) return stats;
    double *rts = malloc((size_t)n_trials * sizeof(double));
    if (!rts) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    for (int i = 0; i < n_trials; i++) rts[i] = trials[i].reaction_time;
    gsl_sort(rts, 1, (size_t)n_trials);
    stats.mrt = gsl_stats_median_from_sorted_data(rts, 1, (size_t)n_trials);
    if (n_trials >= 2) {
        double q1 = gsl_stats_quantile_from_sorted_data(rts, 1, (size_t)n_trials, 0.25);
        double q3 = gsl_stats_quantile_from_sorted_data(rts, 1, (size_t)n_trials, 0.75);
        double iqr = q3 - q1;
        stats.vrt = (iqr / IQR_SCALE) * (iqr / IQR_SCALE);
    } else {
        stats.vrt = 0.001;
    }
    free(rts);
    return stats;
}

/* Skewness gamma1 = mu3 / mu2^(3/2) of the circular decision time. */
static double rt_skewness(double a, double v) {
    if (a <= 0.0 || v <= 0.0) return 0.0;
    double z = a * v;
    if (z > CDM_MAX_KAPPA_LOCAL) z = CDM_MAX_KAPPA_LOCAL;
    double I0 = gsl_sf_bessel_I0(z);
    if (I0 <= 0.0 || !isfinite(I0)) return 0.0;
    double A1 = gsl_sf_bessel_I1(z) / I0;
    double A2 = gsl_sf_bessel_In(2, z) / I0;
    double A3 = gsl_sf_bessel_In(3, z) / I0;
    double A1d1 = 0.5 * (1.0 + A2) - A1 * A1;
    double A2d1 = 0.5 * (A1 + A3) - A1 * A2;
    double A1d2 = 0.5 * A2d1 - 2.0 * A1 * A1d1;
    double N = A1d1 * z - A1;
    double Np = A1d2 * z;
    double z2 = z * z;
    double z3 = z2 * z;
    double g1 = N / z2;
    double g2 = (Np * z - 2.0 * N) / z3;
    double a2 = a * a;
    double zp = -a2 / z;
    double zpp = -a2 * a2 / z3;
    double mu2 = a2 * g1 * zp;
    double mu3 = a2 * (g2 * zp * zp + g1 * zpp);
    if (mu2 <= 0.0 || !isfinite(mu2) || !isfinite(mu3)) return 0.0;
    return mu3 / pow(mu2, 1.5);
}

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

static RobustRTCov robust_rt_cov(CDMSummaryStats observed) {
    RobustRTCov out;
    double cM = M_PI / 2.0, cV = IQR_VAR_CONST_NORM, cMV = 0.0;
    CDMParameters inferred = ezcdm_inverse(observed);
    quartile_constants(rt_skewness(inferred.boundary_radius, inferred.drift_mag), &cM, &cV, &cMV);
    out.sd_m = sqrt(cM * observed.vrt / observed.n);
    out.sd_v = sqrt(cV * observed.vrt * observed.vrt / observed.n);
    double cov_mv = cMV * observed.vrt * sqrt(observed.vrt) / observed.n;
    out.rho = (out.sd_m > 0.0 && out.sd_v > 0.0) ? cov_mv / (out.sd_m * out.sd_v) : 0.0;
    if (out.rho > 0.999) out.rho = 0.999;
    if (out.rho < -0.999) out.rho = -0.999;
    return out;
}

/* Angular draw from the covariance bootstrap, then a fresh RT pair for the median and IQR. */
static CDMSummaryStats sample_robust_stats(CDMSummaryStats observed, RobustRTCov cov, const gsl_rng *r) {
    CDMSummaryStats boot = sample_cdm_bootstrap_stats_mode(observed, r, EZCDM_BOOTSTRAP_COVARIANCE);
    if (boot.vca < 0.0 || boot.vca > 1.0) return boot;
    double z1 = gsl_ran_gaussian(r, 1.0);
    double z2 = gsl_ran_gaussian(r, 1.0);
    double y2 = cov.rho * z1 + sqrt(1.0 - cov.rho * cov.rho) * z2;
    boot.mrt = observed.mrt + cov.sd_m * z1;
    boot.vrt = observed.vrt + cov.sd_v * y2;
    return boot;
}

static int draw_ok(CDMSummaryStats boot_stats, CDMParameters params) {
    if (!isfinite(boot_stats.mca) || !isfinite(boot_stats.vca) ||
        !isfinite(boot_stats.mrt) || !isfinite(boot_stats.vrt)) return 0;
    if (boot_stats.vca <= 0.0 || boot_stats.vca >= 1.0) return 0;
    if (boot_stats.mrt <= 0.0 || boot_stats.vrt <= 0.0) return 0;
    if (!isfinite(params.drift_angle) || !isfinite(params.drift_mag) ||
        !isfinite(params.boundary_radius) || !isfinite(params.ndt)) return 0;
    if (params.drift_mag <= 0.0 || params.boundary_radius <= 0.0) return 0;
    if (params.drift_angle == 0.0 && params.drift_mag == 0.0 &&
        params.boundary_radius == 0.0 && params.ndt == 0.0) return 0;
    return 1;
}

static CDMBootstrapResults robust_bootstrap(CDMSummaryStats observed, int n_bootstrap, const gsl_rng *r) {
    CDMBootstrapResults results;
    results.n_samples = n_bootstrap;
    results.drift_angle = malloc((size_t)n_bootstrap * sizeof(double));
    results.drift_mag = malloc((size_t)n_bootstrap * sizeof(double));
    results.boundary_radius = malloc((size_t)n_bootstrap * sizeof(double));
    results.ndt = malloc((size_t)n_bootstrap * sizeof(double));
    if (!results.drift_angle || !results.drift_mag || !results.boundary_radius || !results.ndt) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    RobustRTCov cov = robust_rt_cov(observed);
    int accepted = 0, attempts = 0, max_attempts = n_bootstrap * 20;
    while (accepted < n_bootstrap && attempts < max_attempts) {
        attempts++;
        CDMSummaryStats boot_stats = sample_robust_stats(observed, cov, r);
        CDMParameters params = ezcdm_inverse(boot_stats);
        if (!draw_ok(boot_stats, params)) continue;
        results.drift_angle[accepted] = params.drift_angle;
        results.drift_mag[accepted] = params.drift_mag;
        results.boundary_radius[accepted] = params.boundary_radius;
        results.ndt[accepted] = params.ndt;
        accepted++;
    }
    results.n_samples = accepted;
    return results;
}

static void add_coverage(CoverageCounts *counts, int coverage) {
    if (coverage & 8) counts->angle++;
    if (coverage & 4) counts->mag++;
    if (coverage & 2) counts->radius++;
    if (coverage & 1) counts->ndt++;
    if (coverage == 15) counts->joint++;
}

static void add_point(CoverageCounts *counts, CDMParameters params) {
    counts->angle_sum += params.drift_angle;
    counts->angle_sumsq += params.drift_angle * params.drift_angle;
    counts->mag_sum += params.drift_mag;
    counts->mag_sumsq += params.drift_mag * params.drift_mag;
    counts->radius_sum += params.boundary_radius;
    counts->radius_sumsq += params.boundary_radius * params.boundary_radius;
    counts->ndt_sum += params.ndt;
    counts->ndt_sumsq += params.ndt * params.ndt;
}

static void run_level(double p_contam, int n_reps, int n_bootstrap, int n_trials,
                      unsigned long seed, CDMParameters true_params,
                      const CDMSimulationConfig *config,
                      CoverageCounts *standard, CoverageCounts *robust) {
    memset(standard, 0, sizeof(*standard));
    memset(robust, 0, sizeof(*robust));
    gsl_rng *r;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    r = gsl_rng_alloc(T);
    gsl_rng_set(r, seed);
    CDMTrial *trials = malloc((size_t)n_trials * sizeof(CDMTrial));
    if (!trials) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    for (int rep = 0; rep < n_reps; rep++) {
        simulate_cdm_trials(true_params, n_trials, config, r, trials);
        apply_contamination(trials, n_trials, p_contam, true_params, config, r);
        CDMSummaryStats standard_stats = summarize_cdm_trials(trials, n_trials);
        CDMSummaryStats robust_stats = robust_summarize(trials, n_trials);
        add_point(standard, ezcdm_inverse(standard_stats));
        add_point(robust, ezcdm_inverse(robust_stats));
        CDMBootstrapResults std_boot = cdm_bootstrap_mode(standard_stats, n_bootstrap, r,
                                                         EZCDM_BOOTSTRAP_COVARIANCE);
        add_coverage(standard, check_cdm_coverage(true_params, std_boot));
        free_cdm_bootstrap_results(std_boot);
        CDMBootstrapResults rob_boot = robust_bootstrap(robust_stats, n_bootstrap, r);
        add_coverage(robust, check_cdm_coverage(true_params, rob_boot));
        free_cdm_bootstrap_results(rob_boot);
    }
    free(trials);
    gsl_rng_free(r);
}

static void print_row(double pct, const char *method, const CoverageCounts *c, int n_reps) {
    printf("%-6.0f %-10s %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE) %6.1f%% (± %.2f%% MCSE)\n",
           pct, method,
           100.0 * c->angle / n_reps, ezcdm_coverage_mc_se(c->angle, n_reps),
           100.0 * c->mag / n_reps, ezcdm_coverage_mc_se(c->mag, n_reps),
           100.0 * c->radius / n_reps, ezcdm_coverage_mc_se(c->radius, n_reps),
           100.0 * c->ndt / n_reps, ezcdm_coverage_mc_se(c->ndt, n_reps),
           100.0 * c->joint / n_reps, ezcdm_coverage_mc_se(c->joint, n_reps));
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
    CDMParameters true_params = {0.0, 1.0, 1.0, 0.2};
    CDMSimulationConfig config = {dt, CDM_DEFAULT_MAX_TIME, CDM_DEFAULT_SIGMA};
    CoverageCounts standard[3], robust[3];
    printf("EZ-CDM - robust vs standard contamination\n");
    printf("True parameters: theta=0.00, mu=1.00, r=1.00, tau=0.20, n=%d\n", n_trials);
    printf("Repetitions: %d, Bootstrap: %d, Seed: %lu, dt: %.6f\n\n",
           n_reps, n_bootstrap, seed, dt);
    printf("%-6s %-10s %8s %8s %8s %8s %8s\n",
           "Cont%", "Method", "Angle", "Mag", "Radius", "NDT", "Joint");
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
