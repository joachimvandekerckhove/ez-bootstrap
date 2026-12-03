/*
 * EZ-CDM cross-model calibration.
 *
 * Trials for each cell live in data/cdm/cell_XX.bin. Both bootstrap modes
 * read that file. The bootstrap generator is seeded apart from the simulator,
 * so a later load reproduces the same coverage table.
 *
 * Archive header, field by field: study[8], cell, n, reps, seed (uint64), dt.
 * Then n * reps records of angle (double) and reaction_time (double).
 */

#include "ezcdm_common.h"
#include "ezcdm_covariance.h"
#include "ezcdm_simulate.h"

#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#define DEFAULT_REPS 2000
#define DEFAULT_BOOTSTRAP 1000
#define DEFAULT_SEED 1UL
#define DEFAULT_OUTPUT_DIR "results/tables"
#define DEFAULT_DATA_DIR "data"
#define N_CELLS 9

typedef struct {
    CDMParameters params;
    int n;
} GridCell;

typedef struct {
    char study[8];
    int cell;
    int n;
    int reps;
    uint64_t seed;
    double dt;
} TrialHeader;

static int mkdir_p(const char *path) {
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    if (len == 0) return -1;
    if (tmp[len - 1] == '/') tmp[len - 1] = '\0';
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    return mkdir(tmp, 0755);
}

static EZCDMBootstrapMode parse_mode(const char *s) {
    if (strcmp(s, "covariance") == 0) return EZCDM_BOOTSTRAP_COVARIANCE;
    return EZCDM_BOOTSTRAP_INDEPENDENT;
}

static const char *mode_name(EZCDMBootstrapMode mode) {
    return mode == EZCDM_BOOTSTRAP_COVARIANCE ? "covariance" : "independent";
}

static void build_grid(GridCell cells[N_CELLS]) {
    static const CDMParameters params[3] = {
        {0.0, 0.5, 0.8, 0.2},
        {0.0, 1.0, 1.0, 0.2},
        {M_PI / 2.0, 2.0, 1.5, 0.15}
    };
    static const int ns[3] = {50, 200, 1000};
    int idx = 0;
    for (int p = 0; p < 3; p++) {
        for (int s = 0; s < 3; s++) {
            cells[idx].params = params[p];
            cells[idx].n = ns[s];
            idx++;
        }
    }
}

static int read_header(FILE *fp, TrialHeader *h) {
    if (fread(h->study, 1, 8, fp) != 8) return 0;
    if (fread(&h->cell, sizeof(int), 1, fp) != 1) return 0;
    if (fread(&h->n, sizeof(int), 1, fp) != 1) return 0;
    if (fread(&h->reps, sizeof(int), 1, fp) != 1) return 0;
    if (fread(&h->seed, sizeof(uint64_t), 1, fp) != 1) return 0;
    if (fread(&h->dt, sizeof(double), 1, fp) != 1) return 0;
    return 1;
}

static int write_header(FILE *fp, int cell, int n, int reps, unsigned long seed, double dt) {
    char tag[8] = {0};
    uint64_t seed64 = (uint64_t)seed;
    snprintf(tag, sizeof(tag), "cdm");
    if (fwrite(tag, 1, 8, fp) != 8) return 0;
    if (fwrite(&cell, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&n, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&reps, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&seed64, sizeof(uint64_t), 1, fp) != 1) return 0;
    if (fwrite(&dt, sizeof(double), 1, fp) != 1) return 0;
    return 1;
}

static int header_matches(const TrialHeader *h, int cell, int n, int reps,
                          unsigned long seed, double dt) {
    char tag[8] = {0};
    snprintf(tag, sizeof(tag), "cdm");
    if (memcmp(h->study, tag, 8) != 0) return 0;
    if (h->cell != cell || h->n != n || h->reps != reps) return 0;
    if (h->seed != (uint64_t)seed) return 0;
    if (h->dt != dt) return 0;
    return 1;
}

static int read_trials(FILE *fp, CDMTrial *trials, int n_trials) {
    for (int i = 0; i < n_trials; i++) {
        double angle = 0.0, rt = 0.0;
        if (fread(&angle, sizeof(double), 1, fp) != 1) return 0;
        if (fread(&rt, sizeof(double), 1, fp) != 1) return 0;
        trials[i].angle = angle;
        trials[i].reaction_time = rt;
    }
    return 1;
}

static int write_trials(FILE *fp, const CDMTrial *trials, int n_trials) {
    for (int i = 0; i < n_trials; i++) {
        double angle = trials[i].angle;
        double rt = trials[i].reaction_time;
        if (fwrite(&angle, sizeof(double), 1, fp) != 1) return 0;
        if (fwrite(&rt, sizeof(double), 1, fp) != 1) return 0;
    }
    return 1;
}

static CDMTrial *load_or_simulate(const char *data_dir, int cell, const GridCell *spec,
                                  int n_reps, unsigned long seed, const CDMSimulationConfig *config) {
    char dir[512], path[512];
    snprintf(dir, sizeof(dir), "%s/cdm", data_dir);
    mkdir_p(dir);
    snprintf(path, sizeof(path), "%s/cdm/cell_%02d.bin", data_dir, cell);

    size_t n_trials = (size_t)spec->n * (size_t)n_reps;
    CDMTrial *trials = malloc(n_trials * sizeof(CDMTrial));
    if (!trials) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }

    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        TrialHeader header;
        if (read_header(fp, &header) &&
            header_matches(&header, cell, spec->n, n_reps, seed, config->dt) &&
            read_trials(fp, trials, (int)n_trials)) {
            fclose(fp);
            printf("  loaded %s\n", path);
            return trials;
        }
        fclose(fp);
    }

    gsl_rng *sim;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    sim = gsl_rng_alloc(T);
    gsl_rng_set(sim, seed + (unsigned long)cell);

    for (int rep = 0; rep < n_reps; rep++) {
        simulate_cdm_trials(spec->params, spec->n, config, sim,
                            trials + (size_t)rep * (size_t)spec->n);
    }
    gsl_rng_free(sim);

    fp = fopen(path, "wb");
    if (fp == NULL ||
        !write_header(fp, cell, spec->n, n_reps, seed, config->dt) ||
        !write_trials(fp, trials, (int)n_trials)) {
        fprintf(stderr, "Error: cannot write %s\n", path);
        if (fp) fclose(fp);
        exit(1);
    }
    fclose(fp);
    printf("  wrote %s\n", path);
    return trials;
}

static void coverage_for_cell(const GridCell *spec, const CDMTrial *trials,
                              int n_reps, int n_bootstrap, unsigned long seed, int cell,
                              EZCDMBootstrapMode mode, int *angle_cov, int *mag_cov,
                              int *radius_cov, int *ndt_cov, int *total_cov) {
    gsl_rng *r;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    r = gsl_rng_alloc(T);
    unsigned long boot_seed = seed + 1000003UL * (unsigned long)(mode + 1) + (unsigned long)cell;
    gsl_rng_set(r, boot_seed);

    *angle_cov = *mag_cov = *radius_cov = *ndt_cov = *total_cov = 0;
    for (int rep = 0; rep < n_reps; rep++) {
        CDMSummaryStats observed = summarize_cdm_trials(
            trials + (size_t)rep * (size_t)spec->n, spec->n);
        CDMBootstrapResults boot = cdm_bootstrap_mode(observed, n_bootstrap, r, mode);
        int coverage = check_cdm_coverage(spec->params, boot);
        if (coverage & 8) (*angle_cov)++;
        if (coverage & 4) (*mag_cov)++;
        if (coverage & 2) (*radius_cov)++;
        if (coverage & 1) (*ndt_cov)++;
        if (coverage == 15) (*total_cov)++;
        free_cdm_bootstrap_results(boot);
    }
    gsl_rng_free(r);
}

int main(int argc, char *argv[]) {
    int n_reps = DEFAULT_REPS;
    int n_bootstrap = DEFAULT_BOOTSTRAP;
    unsigned long seed = DEFAULT_SEED;
    double dt = CDM_DEFAULT_DT;
    EZCDMBootstrapMode mode = EZCDM_BOOTSTRAP_INDEPENDENT;
    char *output_dir = DEFAULT_OUTPUT_DIR;
    char *data_dir = DEFAULT_DATA_DIR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) n_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bootstrap") == 0 && i + 1 < argc) n_bootstrap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) dt = atof(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = parse_mode(argv[++i]);
        else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc) output_dir = argv[++i];
        else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
    }
    if (n_reps <= 0 || n_bootstrap <= 0 || dt <= 0.0) {
        fprintf(stderr, "reps, bootstrap, and dt must be positive\n");
        return 1;
    }

    mkdir_p(output_dir);
    CDMSimulationConfig config = cdm_simulate_default_config(dt);
    GridCell cells[N_CELLS];
    build_grid(cells);
    int angle_cov[N_CELLS], mag_cov[N_CELLS], radius_cov[N_CELLS], ndt_cov[N_CELLS], total_cov[N_CELLS];

    printf("EZ-CDM Cross-Model (%s)\n", mode_name(mode));
    printf("Reps: %d, Bootstrap: %d, Seed: %lu, dt: %.6f\n", n_reps, n_bootstrap, seed, dt);

    for (int c = 0; c < N_CELLS; c++) {
        printf("Cell %d/%d (n=%d)\n", c + 1, N_CELLS, cells[c].n);
        CDMTrial *trials = load_or_simulate(data_dir, c + 1, &cells[c], n_reps, seed, &config);
        coverage_for_cell(&cells[c], trials, n_reps, n_bootstrap, seed, c + 1, mode,
                          &angle_cov[c], &mag_cov[c], &radius_cov[c], &ndt_cov[c], &total_cov[c]);
        printf("  angle %.1f%% (± %.2f%% MCSE)  mag %.1f%% (± %.2f%% MCSE)  radius %.1f%% (± %.2f%% MCSE)  ndt %.1f%% (± %.2f%% MCSE)\n",
               100.0 * angle_cov[c] / n_reps, ezcdm_coverage_mc_se(angle_cov[c], n_reps),
               100.0 * mag_cov[c] / n_reps, ezcdm_coverage_mc_se(mag_cov[c], n_reps),
               100.0 * radius_cov[c] / n_reps, ezcdm_coverage_mc_se(radius_cov[c], n_reps),
               100.0 * ndt_cov[c] / n_reps, ezcdm_coverage_mc_se(ndt_cov[c], n_reps));
        free(trials);
    }

    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s/crossmodel_cdm_%s.csv", output_dir, mode_name(mode));
    FILE *fp = fopen(csv_path, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot write %s\n", csv_path);
        return 1;
    }
    fprintf(fp, "model,bootstrap_mode,reps,bootstrap,seed,dt,cell,n,theta,mu,r,tau,");
    fprintf(fp, "drift_angle_cov,drift_angle_mcse,drift_mag_cov,drift_mag_mcse,");
    fprintf(fp, "boundary_radius_cov,boundary_radius_mcse,ndt_cov,ndt_mcse,total_cov,total_mcse\n");
    for (int i = 0; i < N_CELLS; i++) {
        fprintf(fp, "cdm,%s,%d,%d,%lu,%.6f,%d,%d,%.4f,%.4f,%.4f,%.4f,",
                mode_name(mode), n_reps, n_bootstrap, seed, dt, i + 1, cells[i].n,
                cells[i].params.drift_angle, cells[i].params.drift_mag,
                cells[i].params.boundary_radius, cells[i].params.ndt);
        fprintf(fp, "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                100.0 * angle_cov[i] / n_reps, ezcdm_coverage_mc_se(angle_cov[i], n_reps),
                100.0 * mag_cov[i] / n_reps, ezcdm_coverage_mc_se(mag_cov[i], n_reps),
                100.0 * radius_cov[i] / n_reps, ezcdm_coverage_mc_se(radius_cov[i], n_reps),
                100.0 * ndt_cov[i] / n_reps, ezcdm_coverage_mc_se(ndt_cov[i], n_reps),
                100.0 * total_cov[i] / n_reps, ezcdm_coverage_mc_se(total_cov[i], n_reps));
    }
    fclose(fp);
    printf("Wrote %s\n", csv_path);
    return 0;
}
