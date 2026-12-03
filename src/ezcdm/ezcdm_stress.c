/*
 * EZ-CDM stress tests: weak mean resultant, and a drift angle at pi.
 *
 * Trials are stored under data/stress/weak_R_XX.bin and wrap_pi_XX.bin.
 * The two bootstrap modes share a file. Header fields: study[8], cell, n,
 * reps, seed (uint64), dt. Each record is angle (double) and reaction_time (double).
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
#define DEFAULT_DT 0.0005
#define DEFAULT_DATA_DIR "data"

typedef struct {
    const char *study;
    CDMParameters params;
    int n;
    int file_index;
} StressCell;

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
        if (*p == '/') { *p = '\0'; mkdir(tmp, 0755); *p = '/'; }
    }
    return mkdir(tmp, 0755);
}

static int build_grid(StressCell *cells) {
    static const double weak_v[] = {0.15, 0.30, 0.50};
    static const int ns[] = {50, 200, 1000};
    int idx = 0;
    int file_index = 1;
    for (int v = 0; v < 3; v++) {
        for (int s = 0; s < 3; s++) {
            cells[idx].study = "weak_R";
            cells[idx].params.drift_angle = 0.0;
            cells[idx].params.drift_mag = weak_v[v];
            cells[idx].params.boundary_radius = 0.80;
            cells[idx].params.ndt = 0.20;
            cells[idx].n = ns[s];
            cells[idx].file_index = file_index++;
            idx++;
        }
    }
    file_index = 1;
    for (int s = 0; s < 3; s++) {
        cells[idx].study = "wrap_pi";
        cells[idx].params.drift_angle = M_PI;
        cells[idx].params.drift_mag = 1.0;
        cells[idx].params.boundary_radius = 1.0;
        cells[idx].params.ndt = 0.20;
        cells[idx].n = ns[s];
        cells[idx].file_index = file_index++;
        idx++;
    }
    return idx;
}

static int observed_ok(CDMSummaryStats observed) {
    if (observed.vca <= 0.0 || observed.vca >= 1.0) return 0;
    if (observed.mrt <= 0.0 || observed.vrt <= 0.0) return 0;
    CDMParameters inferred = ezcdm_inverse(observed);
    if (!isfinite(inferred.drift_angle) || !isfinite(inferred.drift_mag) ||
        !isfinite(inferred.boundary_radius) || !isfinite(inferred.ndt)) return 0;
    if (inferred.drift_mag <= 0.0 || inferred.boundary_radius <= 0.0) return 0;
    if (inferred.drift_angle == 0.0 && inferred.drift_mag == 0.0 &&
        inferred.boundary_radius == 0.0 && inferred.ndt == 0.0) return 0;
    return 1;
}

static int linear_angle_covered(double truth, const double *angles, int n) {
    double *sorted = malloc((size_t)n * sizeof(double));
    if (!sorted) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    memcpy(sorted, angles, (size_t)n * sizeof(double));
    gsl_sort(sorted, 1, n);
    int lo = (int)(0.025 * (n - 1));
    int hi = (int)(0.975 * (n - 1));
    int covered = sorted[lo] <= truth && truth <= sorted[hi];
    free(sorted);
    return covered;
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

static int header_matches(const TrialHeader *h, const char *study, int cell, int n,
                          int reps, unsigned long seed, double dt) {
    char tag[8] = {0};
    snprintf(tag, sizeof(tag), "%s", study);
    if (memcmp(h->study, tag, 8) != 0) return 0;
    if (h->cell != cell || h->n != n || h->reps != reps) return 0;
    if (h->seed != (uint64_t)seed || h->dt != dt) return 0;
    return 1;
}

static CDMTrial *load_or_simulate(const char *data_dir, const StressCell *cell,
                                  int n_reps, unsigned long seed, const CDMSimulationConfig *config) {
    char dir[512], path[512];
    snprintf(dir, sizeof(dir), "%s/stress", data_dir);
    mkdir_p(dir);
    snprintf(path, sizeof(path), "%s/stress/%s_%02d.bin", data_dir, cell->study, cell->file_index);
    size_t n_trials = (size_t)cell->n * (size_t)n_reps;
    CDMTrial *trials = malloc(n_trials * sizeof(CDMTrial));
    if (!trials) {
        fprintf(stderr, "Error: memory allocation failed\n");
        exit(1);
    }
    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        TrialHeader header;
        if (read_header(fp, &header) &&
            header_matches(&header, cell->study, cell->file_index, cell->n, n_reps, seed, config->dt)) {
            int ok = 1;
            for (size_t i = 0; i < n_trials && ok; i++) {
                if (fread(&trials[i].angle, sizeof(double), 1, fp) != 1) ok = 0;
                if (fread(&trials[i].reaction_time, sizeof(double), 1, fp) != 1) ok = 0;
            }
            if (ok) {
                fclose(fp);
                printf("  loaded %s\n", path);
                return trials;
            }
        }
        fclose(fp);
    }
    gsl_rng *sim;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    sim = gsl_rng_alloc(T);
    gsl_rng_set(sim, seed + (unsigned long)cell->file_index + (cell->study[0] == 'w' && cell->study[1] == 'r' ? 100UL : 0UL));
    for (int rep = 0; rep < n_reps; rep++) {
        simulate_cdm_trials(cell->params, cell->n, config, sim,
                            trials + (size_t)rep * (size_t)cell->n);
    }
    gsl_rng_free(sim);
    fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "Error: cannot write %s\n", path);
        exit(1);
    }
    char tag[8] = {0};
    uint64_t seed64 = (uint64_t)seed;
    int cell_id = cell->file_index;
    int n = cell->n;
    double dt = config->dt;
    snprintf(tag, sizeof(tag), "%s", cell->study);
    fwrite(tag, 1, 8, fp);
    fwrite(&cell_id, sizeof(int), 1, fp);
    fwrite(&n, sizeof(int), 1, fp);
    fwrite(&n_reps, sizeof(int), 1, fp);
    fwrite(&seed64, sizeof(uint64_t), 1, fp);
    fwrite(&dt, sizeof(double), 1, fp);
    for (size_t i = 0; i < n_trials; i++) {
        fwrite(&trials[i].angle, sizeof(double), 1, fp);
        fwrite(&trials[i].reaction_time, sizeof(double), 1, fp);
    }
    fclose(fp);
    printf("  wrote %s\n", path);
    return trials;
}

static void cover_mode(const StressCell *cell, const CDMTrial *trials, int n_reps, int n_bootstrap,
                       unsigned long seed, EZCDMBootstrapMode mode,
                       int *circ, int *linear, int *mag, int *rad, int *ndt, int *joint) {
    gsl_rng *r;
    const gsl_rng_type *T;
    T = gsl_rng_mt19937;
    r = gsl_rng_alloc(T);
    gsl_rng_set(r, seed + 1000003UL * (unsigned long)(mode + 1) + (unsigned long)cell->file_index);
    *circ = *linear = *mag = *rad = *ndt = *joint = 0;
    for (int rep = 0; rep < n_reps; rep++) {
        CDMSummaryStats observed = summarize_cdm_trials(
            trials + (size_t)rep * (size_t)cell->n, cell->n);
        if (!observed_ok(observed)) continue;
        CDMBootstrapResults boot = cdm_bootstrap_mode(observed, n_bootstrap, r, mode);
        int coverage = check_cdm_coverage(cell->params, boot);
        int lin = 0;
        if (boot.n_samples > 0) lin = linear_angle_covered(cell->params.drift_angle, boot.drift_angle, boot.n_samples);
        if (coverage & 8) (*circ)++;
        if (lin) (*linear)++;
        if (coverage & 4) (*mag)++;
        if (coverage & 2) (*rad)++;
        if (coverage & 1) (*ndt)++;
        if ((coverage & 8) && (coverage & 4) && (coverage & 2) && (coverage & 1)) (*joint)++;
        free_cdm_bootstrap_results(boot);
    }
    gsl_rng_free(r);
}

int main(int argc, char *argv[]) {
    int n_reps = DEFAULT_REPS;
    int n_bootstrap = DEFAULT_BOOTSTRAP;
    unsigned long seed = DEFAULT_SEED;
    double dt = DEFAULT_DT;
    char *data_dir = DEFAULT_DATA_DIR;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--reps") == 0 && i + 1 < argc) n_reps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bootstrap") == 0 && i + 1 < argc) n_bootstrap = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc) dt = atof(argv[++i]);
        else if (strcmp(argv[i], "--data-dir") == 0 && i + 1 < argc) data_dir = argv[++i];
    }
    if (n_reps <= 0 || n_bootstrap <= 0 || dt <= 0.0) {
        fprintf(stderr, "reps, bootstrap, and dt must be positive\n");
        return 1;
    }
    StressCell cells[12];
    int n_cells = build_grid(cells);
    CDMSimulationConfig config = cdm_simulate_default_config(dt);
    printf("EZ-CDM stress (weak R and wrap at pi)\n");
    printf("Reps: %d, Bootstrap: %d, Seed: %lu, dt: %.6f\n", n_reps, n_bootstrap, seed, dt);
    for (int c = 0; c < n_cells; c++) {
        printf("%s %02d (n=%d, mu=%.2f, theta=%.3f)\n",
               cells[c].study, cells[c].file_index, cells[c].n,
               cells[c].params.drift_mag, cells[c].params.drift_angle);
        CDMTrial *trials = load_or_simulate(data_dir, &cells[c], n_reps, seed, &config);
        for (int m = 0; m < 2; m++) {
            EZCDMBootstrapMode mode = m == 0 ? EZCDM_BOOTSTRAP_INDEPENDENT : EZCDM_BOOTSTRAP_COVARIANCE;
            int circ, linear, mag, rad, ndt, joint;
            cover_mode(&cells[c], trials, n_reps, n_bootstrap, seed, mode,
                       &circ, &linear, &mag, &rad, &ndt, &joint);
            printf("  %-12s circ %.1f%% (± %.2f%% MCSE)  linear %.1f%% (± %.2f%% MCSE)  mag %.1f%% (± %.2f%% MCSE)  radius %.1f%% (± %.2f%% MCSE)  ndt %.1f%% (± %.2f%% MCSE)\n",
                   m == 0 ? "independent" : "covariance",
                   100.0 * circ / n_reps, ezcdm_coverage_mc_se(circ, n_reps),
                   100.0 * linear / n_reps, ezcdm_coverage_mc_se(linear, n_reps),
                   100.0 * mag / n_reps, ezcdm_coverage_mc_se(mag, n_reps),
                   100.0 * rad / n_reps, ezcdm_coverage_mc_se(rad, n_reps),
                   100.0 * ndt / n_reps, ezcdm_coverage_mc_se(ndt, n_reps));
        }
        free(trials);
    }
    return 0;
}
