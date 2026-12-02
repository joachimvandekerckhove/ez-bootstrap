#!/bin/bash
# EZ-CDM design-matrix simulation-based calibration.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezcdm/ezcdm_design_matrix
REPS="${REPS:-10000}"
N="${N:-100}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
mkdir -p "$ROOT/results/calibration"
./ezcdm/ezcdm_design_matrix --simulation "$REPS" "$N" "$BOOTSTRAP" --seed "$SEED" \
    | tee "$ROOT/results/calibration/output-ezcdm-design_matrix.txt"
