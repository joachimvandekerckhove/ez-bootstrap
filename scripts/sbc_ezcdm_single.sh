#!/bin/bash
# EZ-CDM single-condition simulation-based calibration.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezcdm/ezcdm_single
REPS="${REPS:-10000}"
N="${N:-100}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
./ezcdm/ezcdm_single --simulation "$REPS" "$N" "$BOOTSTRAP" --seed "$SEED" \
    | tee output-ezcdm-single.txt
