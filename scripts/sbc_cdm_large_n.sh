#!/bin/bash
# EZ-CDM design-matrix calibration at n = 100, 500, 1000, 2000. Seed 1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezcdm/ezcdm_design_matrix
REPS="${REPS:-2000}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
LOG_DIR="${LOG_DIR:-$ROOT/results/logs}"
OUT="${OUT:-$ROOT/results/tables/sbc_cdm_design_matrix_large_n.csv}"
mkdir -p "$LOG_DIR"
for N in 100 500 1000 2000; do
    ./ezcdm/ezcdm_design_matrix --simulation "$REPS" "$N" "$BOOTSTRAP" --seed "$SEED" \
        | tee "$LOG_DIR/sbc_dm_n${N}.txt"
done
python3 "$ROOT/src/scripts/build_sbc_large_n_csv.py" --tmpdir "$LOG_DIR" --output "$OUT"
