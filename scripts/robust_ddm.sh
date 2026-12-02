#!/bin/bash
# DDM contamination study. Resimulates each repetition; no trial archive.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/src"
make ezddm/ezb_robust
REPS="${REPS:-2000}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
N="${N:-200}"
SEED="${SEED:-1}"
DT="${DT:-0.001}"
./ezddm/ezb_robust --reps "$REPS" --bootstrap "$BOOTSTRAP" --n "$N" --seed "$SEED" --dt "$DT"
