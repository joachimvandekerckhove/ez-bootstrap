/*
 * Covariance-aware bootstrap for the circular diffusion model.
 */

#ifndef EZCDM_COVARIANCE_H
#define EZCDM_COVARIANCE_H

#include "ezcdm_common.h"

typedef enum {
    EZCDM_BOOTSTRAP_INDEPENDENT = 0,
    EZCDM_BOOTSTRAP_COVARIANCE = 1
} EZCDMBootstrapMode;

CDMSummaryStats sample_cdm_bootstrap_stats_mode(CDMSummaryStats observed, const gsl_rng *r,
    EZCDMBootstrapMode mode);
CDMBootstrapResults cdm_bootstrap_mode(CDMSummaryStats observed, int n_bootstrap,
    const gsl_rng *r, EZCDMBootstrapMode mode);

#endif /* EZCDM_COVARIANCE_H */
