#!/bin/bash
# Weak-resultant and wrap-at-pi stress tests. Trials are shared across modes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezcdm/ezcdm_stress
REPS="${REPS:-2000}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
DT="${DT:-0.0005}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
./ezcdm/ezcdm_stress --reps "$REPS" --bootstrap "$BOOTSTRAP" --seed "$SEED" --dt "$DT" --data-dir "$DATA_DIR"
