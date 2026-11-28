/*
 * Circular diffusion: a 2D Wiener process with drift (mu cos theta, mu sin theta)
 * absorbed on the circle of radius r. The recorded angle is atan2(y, x).
 */

#include "ezcdm_simulate.h"

CDMSimulationConfig cdm_simulate_default_config(double dt) {
    CDMSimulationConfig config;
    config.dt = dt > 0.0 ? dt : CDM_DEFAULT_DT;
    config.max_time = CDM_DEFAULT_MAX_TIME;
    config.sigma = CDM_DEFAULT_SIGMA;
    return config;
}

static void simulate_cdm_trial(CDMParameters params, const CDMSimulationConfig *config,
                               gsl_rng *r, CDMTrial *trial) {
    double dt = config != NULL ? config->dt : CDM_DEFAULT_DT;
    double max_time = config != NULL ? config->max_time : CDM_DEFAULT_MAX_TIME;
    double sigma = config != NULL ? config->sigma : CDM_DEFAULT_SIGMA;
    double sqrt_dt = sqrt(dt);

    double vx = params.drift_mag * cos(params.drift_angle);
    double vy = params.drift_mag * sin(params.drift_angle);
    double x = 0.0;
    double y = 0.0;
    double t = 0.0;
    double angle = 0.0;

    while (t < max_time) {
        double z1 = gsl_ran_gaussian(r, 1.0);
        double z2 = gsl_ran_gaussian(r, 1.0);
        x += vx * dt + sigma * sqrt_dt * z1;
        y += vy * dt + sigma * sqrt_dt * z2;
        t += dt;

        double radius = sqrt(x * x + y * y);
        if (radius >= params.boundary_radius) {
            angle = atan2(y, x);
            break;
        }
    }

    trial->angle = angle;
    trial->reaction_time = t + params.ndt;
}

int simulate_cdm_trials(CDMParameters params, int n_trials,
    const CDMSimulationConfig *config, gsl_rng *r, CDMTrial *trials_out) {
    if (trials_out == NULL || n_trials <= 0) return 0;

    for (int i = 0; i < n_trials; i++) {
        simulate_cdm_trial(params, config, r, &trials_out[i]);
    }
    return n_trials;
}

/* mca = atan2(mean sin, mean cos), vca = 1 - R, mrt and unbiased vrt from the RTs. */
CDMSummaryStats summarize_cdm_trials(const CDMTrial *trials, int n_trials) {
    CDMSummaryStats stats = {0.0, 0.0, 0.0, 0.0, n_trials};
    if (trials == NULL || n_trials <= 0) {
        stats.n = 0;
        return stats;
    }

    double sum_cos = 0.0;
    double sum_sin = 0.0;
    double rt_sum = 0.0;

    for (int i = 0; i < n_trials; i++) {
        sum_cos += cos(trials[i].angle);
        sum_sin += sin(trials[i].angle);
        rt_sum += trials[i].reaction_time;
    }

    double mean_cos = sum_cos / n_trials;
    double mean_sin = sum_sin / n_trials;
    double R = sqrt(mean_cos * mean_cos + mean_sin * mean_sin);

    stats.mca = atan2(mean_sin, mean_cos);
    stats.vca = 1.0 - R;
    stats.mrt = rt_sum / n_trials;

    if (n_trials > 1) {
        double ss = 0.0;
        for (int i = 0; i < n_trials; i++) {
            double diff = trials[i].reaction_time - stats.mrt;
            ss += diff * diff;
        }
        stats.vrt = ss / (n_trials - 1);
    }

    return stats;
}

CDMSummaryStats cdm_simulate_and_summarize(CDMParameters params, int n_trials,
    const CDMSimulationConfig *config, gsl_rng *r, CDMTrial *trials) {
    CDMSummaryStats stats = {0.0, 0.0, 0.0, 0.0, 0};
    if (n_trials <= 0 || r == NULL || trials == NULL) return stats;
    simulate_cdm_trials(params, n_trials, config, r, trials);
    return summarize_cdm_trials(trials, n_trials);
}
