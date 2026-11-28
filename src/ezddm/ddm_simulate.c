/*
 * DDM3 is the three-parameter diffusion process. DDM7 adds a normal drift,
 * a uniform start, and a uniform non-decision time on each trial.
 * Diffusion noise is drawn from the same generator as those trial parameters.
 */

#include "ddm_simulate.h"

static double clamp_double(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int simulate_ddm3_trials(Parameters params, int n_trials,
    const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trials_out) {
    return simulate_ddm_trials(params, n_trials, config, r, trials_out);
}

/* One DDM7 trial. Fields written on `trial`: choice (1 upper, 0 lower)
 * and reaction_time (decision time plus the trial non-decision time).
 */
static void simulate_ddm7_trial(Parameters mean_params, DDM7Variability variability,
    const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trial) {
    double dt = config != NULL ? config->dt : EZB_DEFAULT_DT;
    double max_time = config != NULL ? config->max_time : EZB_DEFAULT_MAX_TIME;
    double sigma = config != NULL ? config->sigma : EZB_DEFAULT_SIGMA;
    double sqrt_dt = sqrt(dt);
    double a = mean_params.boundary;
    double t0 = mean_params.ndt;

    double v_trial = mean_params.drift + gsl_ran_gaussian(r, variability.sv);

    double z_lo = a / 2.0 - variability.sz / 2.0;
    double z_hi = a / 2.0 + variability.sz / 2.0;
    double z_trial = z_lo + gsl_rng_uniform(r) * (z_hi - z_lo);
    z_trial = clamp_double(z_trial, 1e-9, a - 1e-9);

    double t0_lo = t0 - variability.st0 / 2.0;
    double t0_hi = t0 + variability.st0 / 2.0;
    double t0_trial = t0_lo + gsl_rng_uniform(r) * (t0_hi - t0_lo);
    if (t0_trial < 0.0) t0_trial = 0.0;

    double x = z_trial;
    double t = 0.0;
    int choice = 0;

    while (t < max_time) {
        double z = gsl_ran_gaussian(r, 1.0);
        x += v_trial * dt + sigma * sqrt_dt * z;
        t += dt;
        if (x >= a) {
            choice = 1;
            break;
        }
        if (x <= 0.0) {
            choice = 0;
            break;
        }
    }

    trial->choice = choice;
    trial->reaction_time = t + t0_trial;
}

int simulate_ddm7_trials(Parameters mean_params, DDM7Variability variability,
    int n_trials, const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trials_out) {
    if (trials_out == NULL || n_trials <= 0) return 0;

    for (int i = 0; i < n_trials; i++) {
        simulate_ddm7_trial(mean_params, variability, config, r, &trials_out[i]);
    }
    return n_trials;
}
