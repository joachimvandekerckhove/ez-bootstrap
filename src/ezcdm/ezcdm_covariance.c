/*
 * Covariance-aware bootstrap for the circular diffusion model.
 * The independent mode is the binomial / normal / gamma draw used by the
 * calibration studies. The covariance mode draws the mean resultant and the
 * RT summaries from their sampling covariances.
 */

#include "ezcdm_covariance.h"

#define CDM_MAX_KAPPA 700.0

static int cdm_params_is_degenerate(CDMParameters params) {
    return params.drift_angle == 0.0 && params.drift_mag == 0.0 &&
           params.boundary_radius == 0.0 && params.ndt == 0.0;
}

static int cdm_bootstrap_draw_is_valid(CDMSummaryStats boot_stats, CDMParameters params) {
    if (!isfinite(boot_stats.mca) || !isfinite(boot_stats.vca) ||
        !isfinite(boot_stats.mrt) || !isfinite(boot_stats.vrt)) {
        return 0;
    }
    if (boot_stats.vca <= 0.0 || boot_stats.vca >= 1.0) return 0;
    if (boot_stats.mrt <= 0.0) return 0;
    if (boot_stats.vrt <= 0.0) return 0;
    if (!isfinite(params.drift_angle) || !isfinite(params.drift_mag) ||
        !isfinite(params.boundary_radius) || !isfinite(params.ndt)) {
        return 0;
    }
    if (cdm_params_is_degenerate(params)) return 0;
    if (params.drift_mag <= 0.0) return 0;
    if (params.boundary_radius <= 0.0) return 0;
    return 1;
}

static double compute_R_from_kappa(double kappa) {
    if (kappa < 1e-6) {
        if (kappa < 1e-10) return kappa / 2.0;
        double k2 = kappa * kappa;
        double k4 = k2 * k2;
        double I0_approx = 1.0 + k2 / 4.0 + k4 / 64.0;
        double I1_approx = kappa / 2.0 + kappa * k2 / 16.0;
        return I1_approx / I0_approx;
    }
    if (kappa > CDM_MAX_KAPPA) return 1.0 - 1.0 / (2.0 * kappa);
    double I0 = gsl_sf_bessel_I0(kappa);
    double I1 = gsl_sf_bessel_I1(kappa);
    if (I0 <= 0.0) return 0.0;
    return I1 / I0;
}

static double ezcdm_A1(double kappa) { return compute_R_from_kappa(kappa); }

static double ezcdm_A2(double kappa) {
    if (kappa < 1e-10) return 0.0;
    if (kappa > CDM_MAX_KAPPA) return 1.0 - 3.0 / kappa;
    double I0 = gsl_sf_bessel_I0(kappa);
    if (I0 <= 0.0) return 0.0;
    return gsl_sf_bessel_In(2, kappa) / I0;
}

static double ezcdm_reference_vrt(double a, double v, double R) {
    return (a * a / (v * v)) * R * R + (2.0 * a / (v * v * v)) * R - (a * a / (v * v));
}

/* Cholesky draw: L00 = sqrt(s00), L10 = s01/L00, L11 = sqrt(s11 - L10^2). */
static int ezcdm_sample_bivariate_normal(const gsl_rng *r,
                                         double mean0, double mean1,
                                         double s00, double s01, double s11,
                                         double *out0, double *out1) {
    if (s00 <= 0.0 || s11 <= 0.0) return -1;
    double det = s00 * s11 - s01 * s01;
    if (det < -1e-12 * s00 * s11) return -1;

    double L00 = sqrt(s00);
    double L10 = s01 / L00;
    double L11_sq = s11 - L10 * L10;
    if (L11_sq < -1e-12 * s11) return -1;
    if (L11_sq < 0.0) L11_sq = 0.0;
    double L11 = sqrt(L11_sq);

    double z0 = gsl_ran_gaussian(r, 1.0);
    double z1 = gsl_ran_gaussian(r, 1.0);
    *out0 = mean0 + L00 * z0;
    *out1 = mean1 + L10 * z0 + L11 * z1;
    return 0;
}

typedef struct {
    double var_cbar;
    double cov_cbar_sbar;
    double var_sbar;
} EZCDMAngularCovariance;

typedef struct {
    double mu2;
    double mu3;
    double mu4;
} EZCDMRTDecisionMoments;

typedef struct {
    double var_mrt;
    double cov_mrt_vrt;
    double var_vrt;
} EZCDMRTSummaryCovariance;

static void cdm_cov_normalize_angle(double *angle) {
    while (*angle <= -M_PI) *angle += 2.0 * M_PI;
    while (*angle > M_PI) *angle -= 2.0 * M_PI;
}

static void ezcdm_mean_resultant(const CDMSummaryStats *observed,
                                 double *cbar, double *sbar) {
    double R = 1.0 - observed->vca;
    *cbar = R * cos(observed->mca);
    *sbar = R * sin(observed->mca);
}

static int ezcdm_angular_mean_covariance(double kappa, double phi, int n,
                                         EZCDMAngularCovariance *out) {
    if (out == NULL || n < 1 || kappa <= 0.0) return -1;

    double R = ezcdm_A1(kappa);
    double A2 = ezcdm_A2(kappa);
    if (R <= 0.0 || R >= 1.0) return -1;

    double var_aligned_c = (((1.0 + A2) / 2.0) - R * R) / n;
    double var_aligned_s = ((1.0 - A2) / 2.0) / n;
    if (var_aligned_c <= 0.0 || var_aligned_s <= 0.0) return -1;

    double c = cos(phi);
    double s = sin(phi);
    out->var_cbar = c * c * var_aligned_c + s * s * var_aligned_s;
    out->var_sbar = s * s * var_aligned_c + c * c * var_aligned_s;
    out->cov_cbar_sbar = c * s * (var_aligned_c - var_aligned_s);

    double det = out->var_cbar * out->var_sbar - out->cov_cbar_sbar * out->cov_cbar_sbar;
    if (det < -1e-12 * out->var_cbar * out->var_sbar) return -1;
    return 0;
}

static int ezcdm_bessel_ratio_derivatives(double z, int max_k, double *A1d) {
    if (max_k < 0 || max_k > 3 || z <= 0.0 || A1d == NULL) return -1;
    if (z > CDM_MAX_KAPPA) z = CDM_MAX_KAPPA;

    double I0 = gsl_sf_bessel_I0(z);
    if (I0 <= 0.0 || !isfinite(I0)) return -1;

    double A1 = gsl_sf_bessel_I1(z) / I0;
    double A2 = gsl_sf_bessel_In(2, z) / I0;
    double A3 = gsl_sf_bessel_In(3, z) / I0;
    double A4 = gsl_sf_bessel_In(4, z) / I0;

    A1d[0] = A1;
    if (max_k == 0) return 0;

    double A1d1 = 0.5 * (1.0 + A2) - A1 * A1;
    double A2d1 = 0.5 * (A1 + A3) - A1 * A2;
    double A3d1 = 0.5 * (A2 + A4) - A1 * A3;
    A1d[1] = A1d1;
    if (max_k == 1) return 0;

    double A1d2 = 0.5 * A2d1 - 2.0 * A1 * A1d1;
    A1d[2] = A1d2;
    if (max_k == 2) return 0;

    /* (A1*A2)' = A1'*A2 + A1*A2'. */
    double A2d2 = 0.5 * (A1d1 + A3d1) - A1d1 * A2 - A1 * A2d1;
    A1d[3] = 0.5 * A2d2 - 2.0 * A1d1 * A1d1 - 2.0 * A1 * A1d2;
    return 0;
}

static int ezcdm_g_of_z_derivatives(const double A1d[4], double z, double g[4]) {
    if (z <= 0.0) return -1;
    double N  = A1d[1] * z - A1d[0];
    double Np = A1d[2] * z;
    double Npp = A1d[3] * z + A1d[2];
    double z2 = z * z;
    double z3 = z2 * z;
    double z4 = z2 * z2;
    g[0] = A1d[0] / z;
    g[1] = N / z2;
    g[2] = (Np * z - 2.0 * N) / z3;
    g[3] = (Npp * z2 - 4.0 * Np * z + 6.0 * N) / z4;
    return 0;
}

static int ezcdm_rt_cgf_derivative_closed(double a, double v, int order, double *out) {
    if (out == NULL || order < 2 || order > 4 || a <= 0.0 || v <= 0.0) return -1;

    double kappa = a * v;
    double z = kappa;
    double A1d[4];
    if (ezcdm_bessel_ratio_derivatives(z, 3, A1d) != 0) return -1;

    double g[4];
    if (ezcdm_g_of_z_derivatives(A1d, z, g) != 0) return -1;

    double a2 = a * a;
    double zp = -a2 / z;
    double zpp = -a2 * a2 / (z * z * z);
    double zppp = -3.0 * a2 * a2 * a2 / (z * z * z * z * z);
    double zp2 = zp * zp;
    double zp3 = zp2 * zp;

    if (order == 2) *out = a2 * g[1] * zp;
    else if (order == 3) *out = a2 * (g[2] * zp2 + g[1] * zpp);
    else *out = a2 * (g[3] * zp3 + 3.0 * g[2] * zp * zpp + g[1] * zppp);

    return isfinite(*out) ? 0 : -1;
}

static int ezcdm_rt_decision_moments(double a, double v, EZCDMRTDecisionMoments *out) {
    if (out == NULL || a <= 0.0 || v <= 0.0) return -1;

    double kappa = a * v;
    double R = ezcdm_A1(kappa);
    if (R <= 0.0) return -1;

    out->mu2 = ezcdm_reference_vrt(a, v, R);
    if (out->mu2 <= 0.0) return -1;

    if (ezcdm_rt_cgf_derivative_closed(a, v, 3, &out->mu3) != 0 || !isfinite(out->mu3)) {
        out->mu3 = 0.0;
    }

    double kappa4 = 0.0;
    if (ezcdm_rt_cgf_derivative_closed(a, v, 4, &kappa4) != 0 || !isfinite(kappa4) || kappa4 < 0.0) {
        kappa4 = 0.0;
    }
    out->mu4 = kappa4 + 3.0 * out->mu2 * out->mu2;
    if (out->mu4 <= 0.0) return -1;
    return 0;
}

static int ezcdm_rt_summary_covariance(double a, double v, int n,
                                       EZCDMRTSummaryCovariance *out) {
    if (out == NULL || n < 2) return -1;

    EZCDMRTDecisionMoments moments;
    if (ezcdm_rt_decision_moments(a, v, &moments) != 0) return -1;

    out->var_mrt = moments.mu2 / n;
    out->cov_mrt_vrt = moments.mu3 / n;
    out->var_vrt = (moments.mu4 - ((n - 3.0) / (n - 1.0)) * moments.mu2 * moments.mu2) / n;

    if (out->var_mrt <= 0.0 || out->var_vrt <= 0.0) return -1;

    double max_cov = sqrt(out->var_mrt * out->var_vrt) * (1.0 - 1e-12);
    if (fabs(out->cov_mrt_vrt) > max_cov) {
        out->cov_mrt_vrt = copysign(max_cov, out->cov_mrt_vrt);
    }

    double det = out->var_mrt * out->var_vrt - out->cov_mrt_vrt * out->cov_mrt_vrt;
    if (det < -1e-12 * out->var_mrt * out->var_vrt) return -1;
    return 0;
}

static int ezcdm_sample_angular_block(CDMSummaryStats observed, CDMParameters inferred, int n,
                                      const gsl_rng *r, double *mca_out, double *vca_out) {
    double cbar0, sbar0;
    ezcdm_mean_resultant(&observed, &cbar0, &sbar0);

    double kappa = inferred.boundary_radius * inferred.drift_mag;
    if (kappa > CDM_MAX_KAPPA) kappa = CDM_MAX_KAPPA;

    EZCDMAngularCovariance cov;
    if (ezcdm_angular_mean_covariance(kappa, inferred.drift_angle, n, &cov) != 0) {
        return -1;
    }

    double cbar, sbar;
    if (ezcdm_sample_bivariate_normal(r, cbar0, sbar0, cov.var_cbar, cov.cov_cbar_sbar,
                                      cov.var_sbar, &cbar, &sbar) != 0) {
        return -1;
    }

    double Rhat = sqrt(cbar * cbar + sbar * sbar);
    if (Rhat > 1.0 + 1e-9) {
        return -1;
    }
    if (Rhat <= 0.0) return -1;

    *mca_out = atan2(sbar, cbar);
    *vca_out = 1.0 - Rhat;
    cdm_cov_normalize_angle(mca_out);
    if (*vca_out < 0.0 || *vca_out > 1.0) return -1;
    return 0;
}

static int ezcdm_sample_rt_block(CDMSummaryStats observed, CDMParameters inferred,
                                 const gsl_rng *r, double *mrt_out, double *vrt_out) {
    if (observed.n < 2) {
        *mrt_out = observed.mrt;
        *vrt_out = observed.vrt;
        return 0;
    }

    EZCDMRTSummaryCovariance cov;
    if (ezcdm_rt_summary_covariance(inferred.boundary_radius, inferred.drift_mag,
                                    observed.n, &cov) != 0) {
        return -1;
    }

    if (ezcdm_sample_bivariate_normal(r, observed.mrt, observed.vrt, cov.var_mrt,
                                      cov.cov_mrt_vrt, cov.var_vrt, mrt_out, vrt_out) != 0) {
        return -1;
    }
    return 0;
}

static CDMSummaryStats sample_cdm_bootstrap_stats_covariance(CDMSummaryStats observed,
                                                             const gsl_rng *r) {
    CDMSummaryStats stats = {0.0, 0.0, 0.0, 0.0, observed.n};

    CDMParameters inferred = ezcdm_inverse(observed);
    if (ezcdm_sample_angular_block(observed, inferred, stats.n, r,
                                   &stats.mca, &stats.vca) != 0) {
        stats.vca = -1.0;
        return stats;
    }
    if (ezcdm_sample_rt_block(observed, inferred, r, &stats.mrt, &stats.vrt) != 0) {
        stats.vrt = -1.0;
    }
    return stats;
}

CDMSummaryStats sample_cdm_bootstrap_stats_mode(CDMSummaryStats observed, const gsl_rng *r,
                                                EZCDMBootstrapMode mode) {
    if (mode == EZCDM_BOOTSTRAP_INDEPENDENT) {
        return sample_cdm_bootstrap_stats(observed, r);
    }
    return sample_cdm_bootstrap_stats_covariance(observed, r);
}

CDMBootstrapResults cdm_bootstrap_mode(CDMSummaryStats observed, int n_bootstrap,
    const gsl_rng *r, EZCDMBootstrapMode mode) {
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
    int max_attempts = n_bootstrap * 20;
    int attempts = 0;

    while (accepted < n_bootstrap && attempts < max_attempts) {
        attempts++;
        CDMSummaryStats boot_stats = sample_cdm_bootstrap_stats_mode(observed, r, mode);

        CDMParameters params = ezcdm_inverse(boot_stats);

        if (!cdm_bootstrap_draw_is_valid(boot_stats, params)) {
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
