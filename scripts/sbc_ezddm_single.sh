#!/bin/bash
# EZ-DDM single-condition simulation-based calibration.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezddm/ezb_single
REPS="${REPS:-10000}"
N="${N:-100}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
mkdir -p "$ROOT/results/calibration"
./ezddm/ezb_single --simulation "$REPS" "$N" "$BOOTSTRAP" --seed "$SEED" \
    | tee "$ROOT/results/calibration/output-ezddm-single.txt"
