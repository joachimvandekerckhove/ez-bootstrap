# EZ Bootstrap (EZB)

C implementation of the EZ Bootstrap algorithm for uncertainty quantification in EZ diffusion models, using the GNU Scientific Library (GSL).

## Overview

This repository contains a C implementation of the computationally efficient bootstrap for the EZ diffusion model. The method quantifies uncertainty from summary statistics rather than from a fresh diffusion path on every bootstrap draw.

## Layout

- **`src/`**: EZ-DDM and EZ-CDM programs. `make` in that directory builds them.
- **`scripts/`**: one shell script per simulation study, plus `run_all.sh`, `run_ezddm_simulations.sh`, and `run_ezcdm_simulations.sh`
- **`data/`**: saved diffusion trials for the slow simulation studies
- **`results/tables/`**: cross-model coverage tables
- **`./run_all.sh`**: runs every study, in order

## Reproducing the studies

Install GSL, then from the repository root:

```bash
./run_all.sh
```

Or run one study:

```bash
./scripts/sbc_ezddm_single.sh
./scripts/sbc_ezddm_design.sh
./scripts/sbc_ezcdm_single.sh
./scripts/sbc_ezcdm_design.sh
./scripts/crossmodel_ddm3.sh
./scripts/crossmodel_ddm7.sh
./scripts/crossmodel_cdm.sh
./scripts/robust_ddm.sh
./scripts/robust_cdm.sh
./scripts/cdm_stress.sh
./scripts/sbc_cdm_large_n.sh
```

Each script builds its own executable as needed. Draws use the GSL Mersenne Twister and the seed in the table below, including when `GSL_RNG_TYPE` is set. Override `REPS`, `BOOTSTRAP`, `N`, `SEED`, and `DT`. Set `DATA_DIR` to a temporary directory so a short run does not replace the saved trials.

| Study                      | Defaults                                                             |
| -------------------------- | -------------------------------------------------------------------- |
| Calibration (`sbc_ez*`)    | 10,000 repetitions, `n = 100`, `B = 1000`, seed 1                    |
| Cross-model                | 2,000 repetitions, `B = 1000`, seed 1, `dt = 0.0001`                 |
| Contamination (`robust_*`) | `n = 200`, contamination 0, 0.05, and 0.10, `dt = 0.001`, seed 1     |
| Stress (`cdm_stress`)      | 2,000 repetitions, `B = 1000`, seed 1, `dt = 0.0005`                 |
| Large `n`                  | `n` in {100, 500, 1000, 2000}, 2,000 repetitions, `B = 1000`, seed 1 |

Calibration transcripts are in `results/calibration/`. The six cross-model tables are already in `results/tables/`. The trials that produced them are in `data/ddm3/`, `data/ddm7/`, and `data/cdm/` (`cell_01.bin` through `cell_09.bin`). Stress trials are in `data/stress/`. Subsequent runs with the same header load those files and only repeat the bootstrap. Contamination is fast, so those scripts resimulate every repetition and do not keep a trial archive. Calibration and the large-`n` sweep draw summary statistics directly and have no trial files.

`./scripts/run_ezddm_simulations.sh` runs the two EZ-DDM calibration scripts. `./scripts/run_ezcdm_simulations.sh` runs the two EZ-CDM calibration scripts. `./run_simulations.sh` calls the EZ-DDM pair.

## Dependencies

- **GSL (GNU Scientific Library)**
- **Make** and a C99 compiler

On Ubuntu/Debian:

```bash
sudo apt-get install libgsl-dev
```

On macOS:

```bash
brew install gsl
```
