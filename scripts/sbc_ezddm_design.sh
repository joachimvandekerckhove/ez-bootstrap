#!/bin/bash
# EZ-DDM design-matrix simulation-based calibration.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezddm/ezb_design_matrix
REPS="${REPS:-10000}"
N="${N:-100}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
./ezddm/ezb_design_matrix --simulation "$REPS" "$N" "$BOOTSTRAP" --seed "$SEED" \
    | tee output-ezddm-design_matrix.txt
