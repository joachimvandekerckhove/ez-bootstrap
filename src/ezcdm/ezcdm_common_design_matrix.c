/*
 * EZ Circular Diffusion Model (EZ-CDM) - Common implementation
 * 
 * Shared functions for EZ-CDM Bootstrap implementations.
 */

#include "ezcdm_common.h"

#define CDM_MAX_KAPPA 700.0

void ezcdm_normalize_angle(double *angle) {
    if (angle == NULL) return;
    while (*angle <= -M_PI) *angle += 2.0 * M_PI;
    while (*angle > M_PI) *angle -= 2.0 * M_PI;
}

double ezcdm_angle_diff(double a, double b) {
    double diff = a - b;
    ezcdm_normalize_angle(&diff);
    return diff;
}

int ezcdm_angle_in_interval(double angle, double lower, double upper) {
    ezcdm_normalize_angle(&angle);
    ezcdm_normalize_angle(&lower);
    ezcdm_normalize_angle(&upper);

    if (lower <= upper) {
        return angle >= lower && angle <= upper;
    }
    return angle >= lower || angle <= upper;
}

void ezcdm_circular_percentile_interval(const double *angles, int n, double reference,
                                        double *lower, double *upper) {
    if (angles == NULL || n <= 0 || lower == NULL || upper == NULL) return;

    double *rotated = malloc(n * sizeof(double));
    if (!rotated) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }

    for (int i = 0; i < n; i++) {
        rotated[i] = ezcdm_angle_diff(angles[i], reference);
    }

    gsl_sort(rotated, 1, n);

    int idx_025 = (int)(0.025 * (n - 1));
    int idx_975 = (int)(0.975 * (n - 1));

    *lower = reference + rotated[idx_025];
    *upper = reference + rotated[idx_975];
    ezcdm_normalize_angle(lower);
    ezcdm_normalize_angle(upper);

    free(rotated);
}

/* Helper function to compute R = I1(kappa)/I0(kappa) using Taylor expansions for small kappa */
static double compute_R_from_kappa_taylor(double kappa) {
    if (kappa < 1e-6) {
        /* For very small kappa: Use Taylor expansion
         * I0(kappa) ≈ 1 + kappa^2/4 + kappa^4/64
         * I1(kappa) ≈ kappa/2 + kappa^3/16
         * R = I1/I0 ≈ (kappa/2 + kappa^3/16) / (1 + kappa^2/4 + kappa^4/64)
         * For very small kappa, R ≈ kappa/2
         */
        if (kappa < 1e-10) {
            return kappa / 2.0;
        }
        double k2 = kappa * kappa;
        double k4 = k2 * k2;
        double I0_approx = 1.0 + k2 / 4.0 + k4 / 64.0;
        double I1_approx = kappa / 2.0 + kappa * k2 / 16.0;
        return I1_approx / I0_approx;
    }
    if (kappa > CDM_MAX_KAPPA) {
        return 1.0 - 1.0 / (2.0 * kappa);
    }
    /* For larger kappa, use GSL Bessel functions */
    double I0 = gsl_sf_bessel_I0(kappa);
    double I1 = gsl_sf_bessel_I1(kappa);
    if (I0 <= 0.0) {
        return 0.0;
    }
    return I1 / I0;
}

/* Helper function to solve for kappa from R = I1(kappa)/I0(kappa)
 * Uses Banerjee et al. (2005) initial approximation followed by one
 * Newton-Raphson step (Qarehdaghi & Rad, 2024), capped at CDM_MAX_KAPPA.
 */
double solve_kappa_from_R(double R) {
    if (R <= 0.0 || R >= 1.0) {
        return 0.0;  /* Invalid R */
    }
    
    /* Newton-Raphson method from Qarehdaghi & Rad (2024)
     * Solving R = I₁(κ)/I₀(κ) for κ
     * 
     * Step 1: Initial approximation from Banerjee et al. (2005)
     * κ₀ = R(2 - R²)/(1 - R²)
     */
    double R_sq = R * R;
    double kappa_0 = R * (2.0 - R_sq) / (1.0 - R_sq);
    
    /* Handle edge case where R is very close to 1 */
    if (kappa_0 <= 0.0 || kappa_0 != kappa_0 || kappa_0 > 1e10) {  /* Check for NaN/inf */
        /* Fallback for R very close to 1 */
        if (R > 0.99) {
            return CDM_MAX_KAPPA;
        }
        kappa_0 = 2.0 * R;  /* Simple approximation for very small R */
    }

    if (kappa_0 > CDM_MAX_KAPPA) {
        return CDM_MAX_KAPPA;
    }
    
    /* Step 2: One Newton-Raphson iteration
     * κ₁ = κ₀ - [I₁(κ₀)/I₀(κ₀) - R] / [1 - I₁²(κ₀)/I₀²(κ₀) - I₁(κ₀)/(κ₀·I₀(κ₀))]
     */
    double I0_k0 = gsl_sf_bessel_I0(kappa_0);
    double I1_k0 = gsl_sf_bessel_I1(kappa_0);
    
    if (I0_k0 <= 0.0 || I0_k0 != I0_k0 || I1_k0 != I1_k0) {  /* Check for NaN/inf */
        return kappa_0;  /* Return initial approximation if Bessel functions fail */
    }
    
    double R_k0 = I1_k0 / I0_k0;  /* I₁(κ₀)/I₀(κ₀) */
    double R_k0_sq = R_k0 * R_k0;
    
    /* Denominator: 1 - [I₁(κ₀)/I₀(κ₀)]² - I₁(κ₀)/(κ₀·I₀(κ₀)) */
    double denominator = 1.0 - R_k0_sq - I1_k0 / (kappa_0 * I0_k0);
    
    /* Check if denominator is valid */
    if (fabs(denominator) < 1e-10 || denominator != denominator) {  /* Check for NaN */
        return kappa_0;  /* Return initial approximation if denominator is too small */
    }
    
    /* Numerator: I₁(κ₀)/I₀(κ₀) - R */
    double numerator = R_k0 - R;
    
    /* Newton-Raphson step */
    double kappa_1 = kappa_0 - numerator / denominator;
    
    /* Validate result */
    if (kappa_1 <= 0.0 || kappa_1 != kappa_1 || kappa_1 > 1e10) {
        return kappa_0 > CDM_MAX_KAPPA ? CDM_MAX_KAPPA : kappa_0;
    }
    
    return kappa_1 > CDM_MAX_KAPPA ? CDM_MAX_KAPPA : kappa_1;
}

/* EZ-CDM forward equations: transform parameters to summary statistics */
CDMSummaryStats ezcdm_forward(CDMParameters params) {
    CDMSummaryStats moments = {0.0, 0.0, 0.0, 0.0, 0};
    
    if (params.boundary_radius <= 0.0 || params.drift_mag <= 0.0) {
        return moments;
    }
    
    /* MCA = drift_angle (direct) */
    moments.mca = params.drift_angle;
    
    /* Compute kappa = boundary_radius * drift_mag */
    double kappa = params.boundary_radius * params.drift_mag;
    
    /* Compute R = I1(kappa) / I0(kappa) using Taylor expansion for small kappa */
    double R = compute_R_from_kappa_taylor(kappa);
    
    if (R <= 0.0 || R >= 1.0) {
        return moments;  /* Invalid R */
    }
    
    /* VCA = 1 - R */
    moments.vca = 1.0 - R;
    
    /* MRT = ndt + (boundary_radius/drift_mag) * R */
    moments.mrt = params.ndt + (params.boundary_radius / params.drift_mag) * R;
    
    /* VRT = (a^2/v^2) R^2 + (2a/v^3) R - a^2/v^2 */
    double r_over_mu = params.boundary_radius / params.drift_mag;
    double r_over_mu_sq = r_over_mu * r_over_mu;
    double a_over_v_cubed = r_over_mu / (params.drift_mag * params.drift_mag);
    moments.vrt = r_over_mu_sq * R * R + 2.0 * a_over_v_cubed * R - r_over_mu_sq;
    
    /* Check if VRT is valid (must be positive for a variance) */
    if (moments.vrt <= 0.0) {
        /* Invalid VRT - return zero moments to indicate failure */
        CDMSummaryStats invalid = {0.0, 0.0, 0.0, 0.0, 0};
        return invalid;
    }
    
    return moments;
}

/* EZ-CDM inverse equations: transform summary statistics to parameters */
CDMParameters ezcdm_inverse(CDMSummaryStats stats) {
    CDMParameters params = {0.0, 0.0, 0.0, 0.0};
    
    double mca = stats.mca;
    double vca = stats.vca;
    double mrt = stats.mrt;
    double vrt = stats.vrt;
    int n = stats.n;
    
    /* Handle edge cases */
    if (!isfinite(mca) || !isfinite(vca) || !isfinite(mrt) || !isfinite(vrt) ||
        vca <= 0.0 || vca >= 1.0 || mrt <= 0.0 || vrt <= 0.0 || n <= 0) {
        return params;
    }

    /* Step 1: drift_angle = MCA (direct) */
    double drift_angle = mca;
    ezcdm_normalize_angle(&drift_angle);

    /* Step 2: R = 1 - VCA */
    double R = 1.0 - vca;
    if (R <= 0.0 || R >= 1.0) {
        return params;
    }

    /* Step 3: Solve R = I1(kappa)/I0(kappa) for kappa */
    double kappa = solve_kappa_from_R(R);
    if (kappa <= 0.0 || !isfinite(kappa)) {
        return params;
    }

    /* Step 4: Solve for drift_mag = [(kappa^2 R^2 + 2 kappa R - kappa^2) / VRT]^(1/4) */
    double kappa_sq = kappa * kappa;
    double R_sq = R * R;
    double numerator = kappa_sq * R_sq + 2.0 * kappa * R - kappa_sq;
    if (numerator <= 0.0 || !isfinite(numerator)) {
        return params;
    }

    double v_4 = numerator / vrt;
    if (v_4 <= 0.0 || !isfinite(v_4)) {
        return params;
    }

    double drift_mag = sqrt(sqrt(v_4));
    if (drift_mag <= 0.0 || !isfinite(drift_mag)) {
        return params;
    }

    /* Step 5: boundary_radius = kappa / drift_mag */
    double boundary_radius = kappa / drift_mag;
    if (boundary_radius <= 0.0 || !isfinite(boundary_radius)) {
        return params;
    }

    /* Step 6: ndt = MRT - (boundary_radius/drift_mag) * R (may be negative under misspecification) */
    double R_for_ndt = (kappa < 1e-3) ? compute_R_from_kappa_taylor(kappa) : R;
    double ndt_term = (boundary_radius / drift_mag) * R_for_ndt;
    if (ndt_term < 0.0 || !isfinite(ndt_term)) {
        return params;
    }

    double ndt = mrt - ndt_term;
    if (!isfinite(ndt)) {
        return params;
    }

    params.drift_angle = drift_angle;
    params.drift_mag = drift_mag;
    params.boundary_radius = boundary_radius;
    params.ndt = ndt;
    return params;
}

/* Sample observations from moments using GSL (reject/resample out-of-domain draws) */
CDMSummaryStats sample_cdm_observations(CDMSummaryStats moments, int sample_size, const gsl_rng *r) {
    CDMSummaryStats obs = {0.0, -1.0, -1.0, -1.0, sample_size};
    double R_obs = 1.0 - moments.vca;
    double kappa_est = solve_kappa_from_R(R_obs);
    double A1 = (kappa_est > 0.0) ? compute_R_from_kappa_taylor(kappa_est) : 0.0;

    if (sample_size <= 0 || R_obs <= 0.0 || R_obs >= 1.0 || kappa_est <= 0.0 || A1 <= 0.0 ||
        moments.mrt <= 0.0 || moments.vrt <= 0.0) {
        return obs;
    }

    double mca_var = 1.0 / (sample_size * kappa_est * A1);
    double vca_mean = 1.0 - A1;
    /* Delta-method variance of circular variance: (1 - R^2 - R/kappa) / n. */
    double vca_var = (1.0 - A1 * A1 - A1 / kappa_est) / sample_size;
    double mrt_var = moments.vrt / sample_size;
    double vrt_var = (2.0 * moments.vrt * moments.vrt) / sample_size;

    if (mca_var <= 0.0 || vca_var <= 0.0 || mrt_var <= 0.0 || vrt_var <= 0.0) {
        return obs;
    }

    for (int attempt = 0; attempt < 1000; attempt++) {
        obs.mca = gsl_ran_gaussian(r, sqrt(mca_var)) + moments.mca;
        ezcdm_normalize_angle(&obs.mca);
        obs.vca = gsl_ran_gaussian(r, sqrt(vca_var)) + vca_mean;
        obs.mrt = gsl_ran_gaussian(r, sqrt(mrt_var)) + moments.mrt;
        obs.vrt = gsl_ran_gaussian(r, sqrt(vrt_var)) + moments.vrt;
        obs.n = sample_size;

        if (obs.vca > 0.0 && obs.vca < 1.0 && obs.mrt > 0.0 && obs.vrt > 0.0) {
            return obs;
        }
    }

    return obs;
}

/* Sample bootstrap summary statistics from their asymptotic distributions (no silent clamping) */
CDMSummaryStats sample_cdm_bootstrap_stats(CDMSummaryStats observed, const gsl_rng *r) {
    CDMSummaryStats boot = {0.0, -1.0, -1.0, -1.0, observed.n};

    if (observed.n <= 0 || observed.vca <= 0.0 || observed.vca >= 1.0 ||
        observed.mrt <= 0.0 || observed.vrt <= 0.0) {
        return boot;
    }

    double R_obs = 1.0 - observed.vca;
    double kappa_est = solve_kappa_from_R(R_obs);
    double A1 = (kappa_est > 0.0) ? compute_R_from_kappa_taylor(kappa_est) : 0.0;
    if (kappa_est <= 0.0 || A1 <= 0.0) {
        return boot;
    }

    double mca_var = 1.0 / (observed.n * kappa_est * A1);
    double vca_mean = 1.0 - A1;
    /* Delta-method variance of circular variance: (1 - R^2 - R/kappa) / n. */
    double vca_var = (1.0 - A1 * A1 - A1 / kappa_est) / observed.n;
    double mrt_var = observed.vrt / observed.n;
    double vrt_var = (2.0 * observed.vrt * observed.vrt) / observed.n;
    if (mca_var <= 0.0 || vca_var <= 0.0 || mrt_var <= 0.0 || vrt_var <= 0.0) {
        return boot;
    }

    boot.mca = gsl_ran_gaussian(r, sqrt(mca_var)) + observed.mca;
    ezcdm_normalize_angle(&boot.mca);
    boot.vca = gsl_ran_gaussian(r, sqrt(vca_var)) + vca_mean;
    boot.mrt = gsl_ran_gaussian(r, sqrt(mrt_var)) + observed.mrt;
    boot.vrt = gsl_ran_gaussian(r, sqrt(vrt_var)) + observed.vrt;
    boot.n = observed.n;

    return boot;
}

/* Run bootstrap using GSL random number generator (harmonized 20*B rejection/resampling) */
CDMBootstrapResults cdm_bootstrap(CDMSummaryStats observed, int n_bootstrap, const gsl_rng *r) {
    CDMBootstrapResults results;
    results.n_samples = n_bootstrap;
    results.drift_angle = malloc(n_bootstrap * sizeof(double));
    results.drift_mag = malloc(n_bootstrap * sizeof(double));
    results.boundary_radius = malloc(n_bootstrap * sizeof(double));
    results.ndt = malloc(n_bootstrap * sizeof(double));

    if (!results.drift_angle || !results.drift_mag ||
        !results.boundary_radius || !results.ndt) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }

    int accepted = 0;
    int attempts = 0;
    int max_attempts = n_bootstrap * 20;

    while (accepted < n_bootstrap && attempts < max_attempts) {
        attempts++;
        CDMSummaryStats boot_stats = sample_cdm_bootstrap_stats(observed, r);
        if (boot_stats.vca <= 0.0 || boot_stats.vca >= 1.0 ||
            boot_stats.mrt <= 0.0 || boot_stats.vrt <= 0.0) {
            continue;
        }
        CDMParameters params = ezcdm_inverse(boot_stats);
        if (!isfinite(params.drift_angle) || !isfinite(params.drift_mag) ||
            !isfinite(params.boundary_radius) || !isfinite(params.ndt) ||
            params.drift_mag <= 0.0 || params.boundary_radius <= 0.0) {
            continue;
        }
        results.drift_angle[accepted] = params.drift_angle;
        results.drift_mag[accepted] = params.drift_mag;
        results.boundary_radius[accepted] = params.boundary_radius;
        results.ndt[accepted] = params.ndt;
        accepted++;
    }

    results.n_samples = accepted;
    return results;
}

/* Print summary statistics using GSL statistics functions */
void print_cdm_summary(CDMBootstrapResults results) {
    printf("Bootstrap Results (n=%d):\n", results.n_samples);
    
    /* Compute statistics using GSL */
    double drift_angle_mean = gsl_stats_mean(results.drift_angle, 1, results.n_samples);
    double drift_angle_sd = gsl_stats_sd_m(results.drift_angle, 1, results.n_samples, drift_angle_mean);
    double drift_mag_mean = gsl_stats_mean(results.drift_mag, 1, results.n_samples);
    double drift_mag_sd = gsl_stats_sd_m(results.drift_mag, 1, results.n_samples, drift_mag_mean);
    double boundary_radius_mean = gsl_stats_mean(results.boundary_radius, 1, results.n_samples);
    double boundary_radius_sd = gsl_stats_sd_m(results.boundary_radius, 1, results.n_samples, boundary_radius_mean);
    double ndt_mean = gsl_stats_mean(results.ndt, 1, results.n_samples);
    double ndt_sd = gsl_stats_sd_m(results.ndt, 1, results.n_samples, ndt_mean);
    
    /* Compute percentiles using GSL sort */
    double *drift_angle_sorted = malloc(results.n_samples * sizeof(double));
    double *drift_mag_sorted = malloc(results.n_samples * sizeof(double));
    double *boundary_radius_sorted = malloc(results.n_samples * sizeof(double));
    double *ndt_sorted = malloc(results.n_samples * sizeof(double));
    
    if (!drift_angle_sorted || !drift_mag_sorted || 
        !boundary_radius_sorted || !ndt_sorted) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }
    
    memcpy(drift_angle_sorted, results.drift_angle, results.n_samples * sizeof(double));
    memcpy(drift_mag_sorted, results.drift_mag, results.n_samples * sizeof(double));
    memcpy(boundary_radius_sorted, results.boundary_radius, results.n_samples * sizeof(double));
    memcpy(ndt_sorted, results.ndt, results.n_samples * sizeof(double));
    
    gsl_sort(drift_angle_sorted, 1, results.n_samples);
    gsl_sort(drift_mag_sorted, 1, results.n_samples);
    gsl_sort(boundary_radius_sorted, 1, results.n_samples);
    gsl_sort(ndt_sorted, 1, results.n_samples);
    
    int idx_025 = (int)(0.025 * (results.n_samples - 1));
    int idx_975 = (int)(0.975 * (results.n_samples - 1));
    
    printf("\nDrift angle (theta):\n");
    printf("  Mean: %.4f\n", drift_angle_mean);
    printf("  Std:  %.4f\n", drift_angle_sd);
    printf("  2.5%%:  %.4f\n", drift_angle_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", drift_angle_sorted[idx_975]);
    
    printf("\nDrift magnitude (mu):\n");
    printf("  Mean: %.4f\n", drift_mag_mean);
    printf("  Std:  %.4f\n", drift_mag_sd);
    printf("  2.5%%:  %.4f\n", drift_mag_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", drift_mag_sorted[idx_975]);
    
    printf("\nBoundary radius (r):\n");
    printf("  Mean: %.4f\n", boundary_radius_mean);
    printf("  Std:  %.4f\n", boundary_radius_sd);
    printf("  2.5%%:  %.4f\n", boundary_radius_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", boundary_radius_sorted[idx_975]);
    
    printf("\nNon-decision time (tau):\n");
    printf("  Mean: %.4f\n", ndt_mean);
    printf("  Std:  %.4f\n", ndt_sd);
    printf("  2.5%%:  %.4f\n", ndt_sorted[idx_025]);
    printf("  97.5%%: %.4f\n", ndt_sorted[idx_975]);
    
    free(drift_angle_sorted);
    free(drift_mag_sorted);
    free(boundary_radius_sorted);
    free(ndt_sorted);
}

/* Free bootstrap results */
void free_cdm_bootstrap_results(CDMBootstrapResults results) {
    free(results.drift_angle);
    free(results.drift_mag);
    free(results.boundary_radius);
    free(results.ndt);
}

/* Compute credible intervals from bootstrap results */
static void compute_cdm_intervals(CDMBootstrapResults results, 
                                  double *drift_angle_lower, double *drift_angle_upper,
                                  double *drift_mag_lower, double *drift_mag_upper,
                                  double *boundary_radius_lower, double *boundary_radius_upper,
                                  double *ndt_lower, double *ndt_upper) {
    double *drift_mag_sorted = malloc(results.n_samples * sizeof(double));
    double *boundary_radius_sorted = malloc(results.n_samples * sizeof(double));
    double *ndt_sorted = malloc(results.n_samples * sizeof(double));
    
    if (!drift_mag_sorted || !boundary_radius_sorted || !ndt_sorted) {
        fprintf(stderr, "Error: Memory allocation failed\n");
        exit(1);
    }
    
    memcpy(drift_mag_sorted, results.drift_mag, results.n_samples * sizeof(double));
    memcpy(boundary_radius_sorted, results.boundary_radius, results.n_samples * sizeof(double));
    memcpy(ndt_sorted, results.ndt, results.n_samples * sizeof(double));
    
    gsl_sort(drift_mag_sorted, 1, results.n_samples);
    gsl_sort(boundary_radius_sorted, 1, results.n_samples);
    gsl_sort(ndt_sorted, 1, results.n_samples);
    
    int idx_025 = (int)(0.025 * (results.n_samples - 1));
    int idx_975 = (int)(0.975 * (results.n_samples - 1));

    double sum_sin = 0.0;
    double sum_cos = 0.0;
    for (int i = 0; i < results.n_samples; i++) {
        sum_sin += sin(results.drift_angle[i]);
        sum_cos += cos(results.drift_angle[i]);
    }
    double drift_angle_ref = atan2(sum_sin, sum_cos);
    ezcdm_circular_percentile_interval(results.drift_angle, results.n_samples, drift_angle_ref,
                                     drift_angle_lower, drift_angle_upper);

    *drift_mag_lower = drift_mag_sorted[idx_025];
    *drift_mag_upper = drift_mag_sorted[idx_975];
    *boundary_radius_lower = boundary_radius_sorted[idx_025];
    *boundary_radius_upper = boundary_radius_sorted[idx_975];
    *ndt_lower = ndt_sorted[idx_025];
    *ndt_upper = ndt_sorted[idx_975];
    
    free(drift_mag_sorted);
    free(boundary_radius_sorted);
    free(ndt_sorted);
}

/* Check if true parameters are within estimated intervals */
int check_cdm_coverage(CDMParameters true_params, CDMBootstrapResults results) {
    if (results.n_samples <= 0) {
        return 0;
    }
    double drift_angle_lower, drift_angle_upper;
    double drift_mag_lower, drift_mag_upper;
    double boundary_radius_lower, boundary_radius_upper;
    double ndt_lower, ndt_upper;
    
    compute_cdm_intervals(results, &drift_angle_lower, &drift_angle_upper,
                         &drift_mag_lower, &drift_mag_upper,
                         &boundary_radius_lower, &boundary_radius_upper,
                         &ndt_lower, &ndt_upper);
    
    int drift_angle_covered = ezcdm_angle_in_interval(true_params.drift_angle,
                                                       drift_angle_lower, drift_angle_upper);
    int drift_mag_covered = (drift_mag_lower <= true_params.drift_mag && 
                            true_params.drift_mag <= drift_mag_upper);
    int boundary_radius_covered = (boundary_radius_lower <= true_params.boundary_radius && 
                                   true_params.boundary_radius <= boundary_radius_upper);
    int ndt_covered = (ndt_lower <= true_params.ndt && 
                      true_params.ndt <= ndt_upper);
    
    return (drift_angle_covered << 3) | (drift_mag_covered << 2) | 
           (boundary_radius_covered << 1) | ndt_covered;
}
