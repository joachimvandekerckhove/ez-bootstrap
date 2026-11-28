/*
 * Euler–Maruyama trials for the circular diffusion model.
 */

#ifndef EZCDM_SIMULATE_H
#define EZCDM_SIMULATE_H

#include "ezcdm_common.h"

#define CDM_DEFAULT_DT 0.0001
#define CDM_DEFAULT_MAX_TIME 10.0
#define CDM_DEFAULT_SIGMA 1.0

/* angle: choice direction in radians. reaction_time includes non-decision time. */
typedef struct {
    double angle;
    double reaction_time;
} CDMTrial;

typedef struct {
    double dt;
    double max_time;
    double sigma;
} CDMSimulationConfig;

CDMSimulationConfig cdm_simulate_default_config(double dt);
int simulate_cdm_trials(CDMParameters params, int n_trials,
    const CDMSimulationConfig *config, gsl_rng *r, CDMTrial *trials_out);
CDMSummaryStats summarize_cdm_trials(const CDMTrial *trials, int n_trials);
CDMSummaryStats cdm_simulate_and_summarize(CDMParameters params, int n_trials,
    const CDMSimulationConfig *config, gsl_rng *r, CDMTrial *trials);

#endif /* EZCDM_SIMULATE_H */
