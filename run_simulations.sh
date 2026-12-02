#!/bin/bash
# EZ-DDM calibration studies (single condition, then design matrix).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
"$ROOT/scripts/run_ezddm_simulations.sh"
