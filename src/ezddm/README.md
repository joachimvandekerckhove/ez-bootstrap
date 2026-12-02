# EZ Bootstrap (EZB) - C Implementation

C implementation of the EZ Bootstrap algorithm for uncertainty quantification in EZ diffusion models, using the GNU Scientific Library (GSL).

## Structure

The implementation follows the same structure as the Python `ezas/qnd` implementation:

- **`ezb_common.h` / `ezb_common.c`**: Shared structures and functions (forward/inverse equations, bootstrap, etc.)
- **`ezb_single.c`**: Single-condition EZ bootstrap implementation
- **`ezb_design_matrix.c`**: Design matrix EZ bootstrap implementation (simplified)
- **`ezb_crossmodel.c`**: Trial-level three- and seven-parameter diffusion studies
- **`ezb_robust.c`**: Contamination study
- **`test_ezb.c`**: Test runner that executes all tests

## Building

The Makefile is in `src/`, not in this directory.

```bash
cd ..
make ezddm/ezb_single ezddm/ezb_design_matrix ezddm/ezb_crossmodel ezddm/ezb_robust ezddm/test_ezb
```

## Usage

### EZB Single

```bash
# Run demo
./ezb_single --demo [sample_size]

# Run simulation study
./ezb_single --simulation [n_repetitions] [sample_size] [n_bootstrap] [--seed SEED]

# Run tests
./ezb_single --test
```

### EZB Design Matrix

```bash
# Run demo
./ezb_design_matrix --demo [sample_size]

# Run simulation study
./ezb_design_matrix --simulation [n_repetitions] [sample_size] [n_bootstrap] [--seed SEED]

# Run tests
./ezb_design_matrix --test
```

### Test Runner

```bash
# Run all tests
./test_ezb
```

## Reproducible example of main simulations for the paper

```bash
# Calibration studies, seed 1
./ezb_single --simulation 10000 100 1000 --seed 1
./ezb_design_matrix --simulation 10000 100 1000  --seed 1

```

## Seed Parameter

`--seed` is passed to `gsl_rng_mt19937` as given, including 0. If the flag is omitted, the seed is 1. `GSL_RNG_TYPE` is not read. The seed is printed in the simulation output.

## Algorithm

The EZ Bootstrap procedure:

1. **For each bootstrap repetition $b = 1, \ldots, B$:**
   - Sample bootstrap summary statistics $S^*_b$ from their known sampling distributions:
     - Accuracy is $(K + 1/2)/(n + 1)$, with $K \sim \text{Binomial}(n, \hat{p})$
     - $\hat{m}^* \sim \mathcal{N}(\hat{m}, \hat{s}^2/n)$
     - $\hat{s}^{2*} \sim \text{Gamma}((n-1)/2, 2\hat{s}^2/(n-1))$
   - Transform $S^*_b$ through the EZ inverse equations to obtain parameter estimates $\theta^*_b$

2. **Aggregate** the bootstrap parameter estimates to compute means, standard deviations, and bootstrap intervals

## Dependencies

- GSL (GNU Scientific Library)
- Standard C library

## Notes

- The design matrix implementation uses GSL matrix operations for beta weight estimation
- Design matrix inverses are precomputed for efficient bootstrap (O(k^2) per iteration instead of O(k^3))
- All random number generation uses GSL's high-quality generators
