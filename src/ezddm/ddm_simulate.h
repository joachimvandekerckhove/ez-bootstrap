/*
 * DDM3 wrapper and DDM7 trial-to-trial variability.
 */

#ifndef DDM_SIMULATE_H
#define DDM_SIMULATE_H

#include "ezb_common.h"

#define DDM_CROSSMODEL_DEFAULT_DT 0.0001

typedef struct {
    double sv;   /* std. dev. of drift across trials */
    double sz;   /* width of the uniform start */
    double st0;  /* width of the uniform non-decision time */
} DDM7Variability;

int simulate_ddm3_trials(Parameters params, int n_trials,
    const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trials_out);

int simulate_ddm7_trials(Parameters mean_params, DDM7Variability variability,
    int n_trials, const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trials_out);

#endif /* DDM_SIMULATE_H */
