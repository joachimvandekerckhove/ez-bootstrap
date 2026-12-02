# EZ Bootstrap - C Implementation

Programs are in `ezddm/` and `ezcdm/`. From this directory, `make` builds them. The study scripts are documented in `../README.md`.

## EZ-DDM (`ezddm/`)

Shared code is `ezb_common.h` and `ezb_common.c`. Trial simulation for the cross-model study is `ddm_simulate.h` and `ddm_simulate.c`.

- `ezb_single` — one condition
- `ezb_design_matrix` — design matrix (`ezb_design_matrix.h`, `ezb_design_matrix_impl.c`)
- `ezb_crossmodel` — three- and seven-parameter diffusion trials
- `ezb_robust` — contamination study
- `test_ezb` — forward, inverse, and bootstrap checks

## EZ-CDM (`ezcdm/`)

Shared code is `ezcdm_common.h`, with `ezcdm_common_single.c` for the single-condition programs and `ezcdm_common_design_matrix.c` for the design matrix. `ezcdm_covariance.c` is the covariance-aware sampler. Trial simulation is `ezcdm_simulate.h` and `ezcdm_simulate.c`.

- `ezcdm_single` — one condition
- `ezcdm_design_matrix` — design matrix (`ezcdm_design_matrix.h`, `ezcdm_design_matrix_impl.c`)
- `ezcdm_crossmodel` — circular diffusion trials
- `ezcdm_robust` — contamination study
- `ezcdm_stress` — weak resultant length and an angle at π
- `test_ezcdm` — forward, inverse, and bootstrap checks

## Building

```bash
make
```

The calibration programs also accept `--demo`, `--simulation`, and `--test`. For example:

```bash
./ezddm/ezb_single --simulation 10000 100 1000 --seed 1
./ezcdm/ezcdm_single --simulation 10000 100 1000 --seed 1
```

## Seed

`--seed` is passed to `gsl_rng_mt19937` as given, including 0. The study scripts default to seed 1. `GSL_RNG_TYPE` is not read.

## Summaries

For EZ-DDM, the correct-count is binomial and the accuracy passed to the inverse is `(K + 1/2) / (n + 1)`. Mean RT is normal. RT variance is gamma.

For EZ-CDM, the basic sampler draws circular mean, circular variance, mean RT, and RT variance independently. Circular variance uses `(1 - R^2 - R/κ) / n`. The covariance-aware sampler draws the angular pair and the RT pair from their sampling covariances.
