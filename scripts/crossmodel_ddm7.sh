#!/bin/bash
# DDM7 cross-model recovery. Both bootstrap modes share data/ddm7.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezddm/ezb_crossmodel
REPS="${REPS:-2000}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
SEED="${SEED:-1}"
DT="${DT:-0.0001}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
OUT_DIR="${OUT_DIR:-$ROOT/results/tables}"
for MODE in independent covariance; do
    ./ezddm/ezb_crossmodel --model ddm7 --reps "$REPS" --bootstrap "$BOOTSTRAP" \
        --seed "$SEED" --dt "$DT" --mode "$MODE" --data-dir "$DATA_DIR" --output-dir "$OUT_DIR"
done
