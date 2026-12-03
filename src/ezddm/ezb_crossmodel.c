/*
 * EZ Bootstrap cross-model calibration for DDM3 and DDM7.
 *
 * Each cell's trials are stored under data/<model>/cell_XX.bin. A later run
 * with the same header loads that file and only repeats the bootstrap.
 * The two bootstrap modes share one trial file. Their bootstrap generators
 * are seeded separately, so the coverage table does not depend on whether
 * the trials were just simulated or read back.
 */

#include "ezb_common.h"
#include "ddm_simulate.h"

#include <stdint.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>

#define DEFAULT_REPS 2000
#define DEFAULT_BOOTSTRAP 1000
#define DEFAULT_SEED 1
#define DEFAULT_OUTPUT_DIR "results/tables"
#define DEFAULT_DATA_DIR "data"

typedef struct {
    int n;
    Parameters mean_params;
    DDM7Variability variability;
    int is_ddm7;
} GridCell;

/* Archive header, written field by field:
 *   study[8], cell, n, reps, seed (uint64), dt
 * then n * reps records of choice (int) and reaction_time (double).
 */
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

static EZBootstrapMode parse_mode(const char *s) {
    if (strcmp(s, "covariance") == 0) return EZB_BOOTSTRAP_COVARIANCE;
    return EZB_BOOTSTRAP_INDEPENDENT;
}

static const char *mode_name(EZBootstrapMode mode) {
    return mode == EZB_BOOTSTRAP_COVARIANCE ? "covariance" : "independent";
}

static void parse_args(int argc, char *argv[], char **model_out, int *reps_out,
                       int *bootstrap_out, unsigned long *seed_out, double *dt_out,
                       EZBootstrapMode *mode_out, char **output_dir_out,
                       char **data_dir_out) {
    *model_out = "ddm3";
    *reps_out = DEFAULT_REPS;
    *bootstrap_out = DEFAULT_BOOTSTRAP;
    *seed_out = DEFAULT_SEED;
    *dt_out = DDM_CROSSMODEL_DEFAULT_DT;
    *mode_out = EZB_BOOTSTRAP_INDEPENDENT;
    *output_dir_out = DEFAULT_OUTPUT_DIR;
    *data_dir_out = DEFAULT_DATA_DIR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            *model_out = argv[++i];
        } else if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) {
            *reps_out = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--bootstrap") == 0 && i + 1 < argc) {
            *bootstrap_out = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            *seed_out = strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) {
            *dt_out = atof(argv[++i]);
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            *mode_out = parse_mode(argv[++i]);
        } else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc) {
            *output_dir_out = argv[++i];
        } else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) {
            *data_dir_out = argv[++i];
        }
    }
}

static int build_ddm3_grid(GridCell *cells) {
    static const int ns[] = {50, 200, 1000};
    static const Parameters params[] = {
        {0.8, 0.3, 0.3},
        {1.0, 1.0, 0.2},
        {1.5, 2.0, 0.15}
    };
    int idx = 0;
    for (int p = 0; p < 3; p++) {
        for (int n = 0; n < 3; n++) {
            cells[idx].n = ns[n];
            cells[idx].mean_params = params[p];
            cells[idx].variability = (DDM7Variability){0.0, 0.0, 0.0};
            cells[idx].is_ddm7 = 0;
            idx++;
        }
    }
    return idx;
}

static int build_ddm7_grid(GridCell *cells) {
    static const int ns[] = {50, 200, 1000};
    static const DDM7Variability vars[] = {
        {0.1, 0.02, 0.05},
        {0.5, 0.05, 0.1},
        {1.0, 0.1, 0.2}
    };
    Parameters mean = {1.0, 1.0, 0.2};
    int idx = 0;
    for (int v = 0; v < 3; v++) {
        for (int n = 0; n < 3; n++) {
            cells[idx].n = ns[n];
            cells[idx].mean_params = mean;
            cells[idx].variability = vars[v];
            cells[idx].is_ddm7 = 1;
            idx++;
        }
    }
    return idx;
}

static void cell_path(char *path, size_t npath, const char *data_dir,
                      const char *model, int cell) {
    snprintf(path, npath, "%s/%s/cell_%02d.bin", data_dir, model, cell);
}

static int header_matches(const TrialHeader *h, const char *study, int cell,
                          int n, int reps, unsigned long seed, double dt) {
    char tag[8] = {0};
    snprintf(tag, sizeof(tag), "%s", study);
    if (memcmp(h->study, tag, 8) != 0) return 0;
    if (h->cell != cell || h->n != n || h->reps != reps) return 0;
    if (h->seed != (uint64_t)seed) return 0;
    if (h->dt != dt) return 0;
    return 1;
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

static int write_header(FILE *fp, const char *study, int cell, int n, int reps,
                        unsigned long seed, double dt) {
    char tag[8] = {0};
    uint64_t seed64 = (uint64_t)seed;
    snprintf(tag, sizeof(tag), "%s", study);
    if (fwrite(tag, 1, 8, fp) != 8) return 0;
    if (fwrite(&cell, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&n, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&reps, sizeof(int), 1, fp) != 1) return 0;
    if (fwrite(&seed64, sizeof(uint64_t), 1, fp) != 1) return 0;
    if (fwrite(&dt, sizeof(double), 1, fp) != 1) return 0;
    return 1;
}

static int read_trials(FILE *fp, DDMTrial *trials, int n_trials) {
    for (int i = 0; i < n_trials; i++) {
        int choice = 0;
        double rt = 0.0;
        if (fread(&choice, sizeof(int), 1, fp) != 1) return 0;
        if (fread(&rt, sizeof(double), 1, fp) != 1) return 0;
        trials[i].choice = choice;
        trials[i].reaction_time = rt;
    }
    return 1;
}

static int write_trials(FILE *fp, const DDMTrial *trials, int n_trials) {
    for (int i = 0; i < n_trials; i++) {
        int choice = trials[i].choice;
        double rt = trials[i].reaction_time;
        if (fwrite(&choice, sizeof(int), 1, fp) != 1) return 0;
        if (fwrite(&rt, sizeof(double), 1, fp) != 1) return 0;
    }
    return 1;
}

/* Load the cell when the header matches. Otherwise simulate every repetition
 * and write the file. The simulation generator is not the bootstrap generator.
 */
static DDMTrial *load_or_simulate(const char *data_dir, const char *model,
                                  int cell, const GridCell *spec, int n_reps,
                                  unsigned long seed, const DDMSimulationConfig *config) {
    char dir[512];
    char path[512];
    snprintf(dir, sizeof(dir), "%s/%s", data_dir, model);
    mkdir_p(dir);
    cell_path(path, sizeof(path), data_dir, model, cell);

    size_t n_trials = (size_t)spec->n * (size_t)n_reps;
    DDMTrial *trials = malloc(n_trials * sizeof(DDMTrial));
    if (!trials) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }

    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        TrialHeader header;
        if (read_header(fp, &header) &&
            header_matches(&header, model, cell, spec->n, n_reps, seed, config->dt) &&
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
        DDMTrial *dest = trials + (size_t)rep * (size_t)spec->n;
        if (spec->is_ddm7) {
            simulate_ddm7_trials(spec->mean_params, spec->variability,
                                 spec->n, config, sim, dest);
        } else {
            simulate_ddm3_trials(spec->mean_params, spec->n, config, sim, dest);
        }
    }
    gsl_rng_free(sim);

    fp = fopen(path, "wb");
    if (fp == NULL ||
        !write_header(fp, model, cell, spec->n, n_reps, seed, config->dt) ||
        !write_trials(fp, trials, (int)n_trials)) {
        fprintf(stderr, "Error: cannot write %s\n", path);
        if (fp) fclose(fp);
        exit(1);
    }
    fclose(fp);
    printf("  wrote %s\n", path);
    return trials;
}

static void coverage_for_cell(const GridCell *spec, const DDMTrial *trials,
                              int n_reps, int n_bootstrap, unsigned long seed,
                              int cell, EZBootstrapMode mode,
                              int *boundary_cov, int *drift_cov, int *ndt_cov) {
    gsl_rng *r;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    r = gsl_rng_alloc(T);
    /* Offset keeps this stream off the simulation seed and off the other mode. */
    unsigned long boot_seed = seed + 1000003UL * (unsigned long)(mode + 1) + (unsigned long)cell;
    gsl_rng_set(r, boot_seed);

    *boundary_cov = 0;
    *drift_cov = 0;
    *ndt_cov = 0;

    for (int rep = 0; rep < n_reps; rep++) {
        const DDMTrial *rep_trials = trials + (size_t)rep * (size_t)spec->n;
        SummaryStats observed = summarize_ddm_trials(rep_trials, spec->n);
        BootstrapResults boot = bootstrap_mode(observed, n_bootstrap, r, mode);
        int coverage = check_coverage(spec->mean_params, boot);
        if (coverage & 4) (*boundary_cov)++;
        if (coverage & 2) (*drift_cov)++;
        if (coverage & 1) (*ndt_cov)++;
        free_bootstrap_results(boot);
    }

    gsl_rng_free(r);
}

static void write_csv(const char *path, const char *model, EZBootstrapMode mode,
                      int n_reps, int n_bootstrap, unsigned long seed, double dt,
                      GridCell *cells, int *boundary_cov, int *drift_cov, int *ndt_cov,
                      int n_cells) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Error: cannot write %s\n", path);
        exit(1);
    }

    fprintf(fp, "model,bootstrap_mode,reps,bootstrap,seed,dt,cell,n,a,v,t0,sv,sz,st0,");
    fprintf(fp, "boundary_cov,boundary_mcse,drift_cov,drift_mcse,ndt_cov,ndt_mcse\n");

    for (int c = 0; c < n_cells; c++) {
        const GridCell *cell = &cells[c];
        fprintf(fp, "%s,%s,%d,%d,%lu,%.6f,%d,%d,%.4f,%.4f,%.4f,",
                model, mode_name(mode), n_reps, n_bootstrap, seed, dt, c + 1,
                cell->n, cell->mean_params.boundary, cell->mean_params.drift,
                cell->mean_params.ndt);
        fprintf(fp, "%.4f,%.4f,%.4f,",
                cell->variability.sv, cell->variability.sz, cell->variability.st0);
        fprintf(fp, "%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",
                100.0 * boundary_cov[c] / n_reps,
                ezb_coverage_mc_se(boundary_cov[c], n_reps),
                100.0 * drift_cov[c] / n_reps,
                ezb_coverage_mc_se(drift_cov[c], n_reps),
                100.0 * ndt_cov[c] / n_reps,
                ezb_coverage_mc_se(ndt_cov[c], n_reps));
    }

    fclose(fp);
    printf("Wrote %s\n", path);
}

int main(int argc, char *argv[]) {
    char *model;
    int n_reps, n_bootstrap;
    unsigned long seed;
    double dt;
    EZBootstrapMode mode;
    char *output_dir;
    char *data_dir;

    parse_args(argc, argv, &model, &n_reps, &n_bootstrap, &seed, &dt, &mode,
               &output_dir, &data_dir);

    int is_ddm7 = strcmp(model, "ddm7") == 0;
    if (!is_ddm7 && strcmp(model, "ddm3") != 0) {
        fprintf(stderr, "Unknown model '%s' (use ddm3 or ddm7)\n", model);
        return 1;
    }
    if (n_reps <= 0 || n_bootstrap <= 0) {
        fprintf(stderr, "reps and bootstrap must be positive\n");
        return 1;
    }

    mkdir_p(output_dir);

    DDMSimulationConfig config = {dt, EZB_DEFAULT_MAX_TIME, EZB_DEFAULT_SIGMA};
    GridCell cells[9];
    int n_cells = is_ddm7 ? build_ddm7_grid(cells) : build_ddm3_grid(cells);
    int boundary_cov[9], drift_cov[9], ndt_cov[9];

    printf("EZ Bootstrap Cross-Model (%s, %s)\n", model, mode_name(mode));
    printf("Reps: %d, Bootstrap: %d, Seed: %lu, dt: %.6f\n",
           n_reps, n_bootstrap, seed, dt);

    for (int c = 0; c < n_cells; c++) {
        printf("Cell %d/%d (n=%d)\n", c + 1, n_cells, cells[c].n);
        DDMTrial *trials = load_or_simulate(data_dir, model, c + 1, &cells[c],
                                            n_reps, seed, &config);
        coverage_for_cell(&cells[c], trials, n_reps, n_bootstrap, seed, c + 1, mode,
                          &boundary_cov[c], &drift_cov[c], &ndt_cov[c]);
        printf("  boundary %.1f%% (± %.2f%% MCSE)  drift %.1f%% (± %.2f%% MCSE)  ndt %.1f%% (± %.2f%% MCSE)\n",
               100.0 * boundary_cov[c] / n_reps, ezb_coverage_mc_se(boundary_cov[c], n_reps),
               100.0 * drift_cov[c] / n_reps, ezb_coverage_mc_se(drift_cov[c], n_reps),
               100.0 * ndt_cov[c] / n_reps, ezb_coverage_mc_se(ndt_cov[c], n_reps));
        free(trials);
    }

    char csv_path[512];
    snprintf(csv_path, sizeof(csv_path), "%s/crossmodel_%s_%s.csv",
             output_dir, model, mode_name(mode));
    write_csv(csv_path, model, mode, n_reps, n_bootstrap, seed, dt,
              cells, boundary_cov, drift_cov, ndt_cov, n_cells);
    return 0;
}
