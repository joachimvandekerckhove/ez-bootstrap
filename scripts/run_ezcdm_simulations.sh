#!/bin/bash
# EZ-CDM calibration studies (single condition, then design matrix).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$ROOT/scripts/sbc_ezcdm_single.sh"
"$ROOT/scripts/sbc_ezcdm_design.sh"
