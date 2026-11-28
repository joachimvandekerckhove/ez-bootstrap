/*
 * EZ Bootstrap (EZB) - Common definitions and functions
 * 
 * Shared structures and utility functions for EZ Bootstrap implementations.
 */

#ifndef EZB_COMMON_H
#define EZB_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#include <gsl/gsl_statistics.h>
#include <gsl/gsl_sort.h>

/* Structure to hold summary statistics */
typedef struct {
    double accuracy;    /* p: proportion correct */
    double mean_rt;    /* m: mean response time */
    double var_rt;     /* s^2: variance of response time */
    int n;             /* sample size */
} SummaryStats;

/* Structure to hold parameters */
typedef struct {
    double boundary;   /* alpha: boundary separation */
    double drift;      /* delta: drift rate */
    double ndt;        /* tau: non-decision time */
} Parameters;

/* Structure to hold bootstrap results */
typedef struct {
    double *boundary;
    double *drift;
    double *ndt;
    int n_samples;
} BootstrapResults;

/* One simulated diffusion trial: 1 = upper boundary, 0 = lower. */
typedef struct {
    int choice;
    double reaction_time;
} DDMTrial;

typedef struct {
    double dt;
    double max_time;
    double sigma;
} DDMSimulationConfig;

/* Decision-time moments used by the covariance-aware bootstrap. */
typedef struct {
    double mu2;
    double mu3;
    double mu4;
} EZDecisionMoments;

/* Sampling covariance of (mean RT, RT variance). */
typedef struct {
    double var_mean_rt;
    double cov_mean_rt_var_rt;
    double var_var_rt;
} EZRTSummaryCovariance;

typedef enum {
    EZB_BOOTSTRAP_INDEPENDENT = 0,
    EZB_BOOTSTRAP_COVARIANCE = 1
} EZBootstrapMode;

#define EZB_DEFAULT_DT 0.001
#define EZB_DEFAULT_MAX_TIME 10.0
#define EZB_DEFAULT_SIGMA 1.0

/* Forward declarations */
Parameters ez_inverse(SummaryStats stats);
SummaryStats ez_forward(Parameters params);
int ez_decision_moments(double boundary, double drift, EZDecisionMoments *out);
int ez_rt_summary_covariance(double boundary, double drift, int n,
    EZRTSummaryCovariance *out);
SummaryStats sample_observations(SummaryStats moments, int sample_size, const gsl_rng *r);
SummaryStats sample_bootstrap_stats(SummaryStats observed, const gsl_rng *r);
SummaryStats sample_bootstrap_stats_mode(SummaryStats observed, const gsl_rng *r,
    EZBootstrapMode mode);
BootstrapResults bootstrap(SummaryStats observed, int n_bootstrap, const gsl_rng *r);
BootstrapResults bootstrap_mode(SummaryStats observed, int n_bootstrap,
    const gsl_rng *r, EZBootstrapMode mode);
int ezb_draw_is_valid(SummaryStats boot_stats, Parameters params);
double ezb_coverage_mc_se(int covered, int n_repetitions);
void print_summary(BootstrapResults results);
void free_bootstrap_results(BootstrapResults results);
int check_coverage(Parameters true_params, BootstrapResults results);
int simulate_ddm_trials(Parameters params, int n_trials,
    const DDMSimulationConfig *config, gsl_rng *r, DDMTrial *trials_out);
SummaryStats summarize_ddm_trials(const DDMTrial *trials, int n_trials);

#endif /* EZB_COMMON_H */

