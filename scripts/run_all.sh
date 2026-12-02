#!/bin/bash
# Run every simulation study. Each script builds what it needs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

"$ROOT/scripts/sbc_ezddm_single.sh"
"$ROOT/scripts/sbc_ezddm_design.sh"
"$ROOT/scripts/sbc_ezcdm_single.sh"
"$ROOT/scripts/sbc_ezcdm_design.sh"
"$ROOT/scripts/crossmodel_ddm3.sh"
"$ROOT/scripts/crossmodel_ddm7.sh"
"$ROOT/scripts/crossmodel_cdm.sh"
"$ROOT/scripts/robust_ddm.sh"
"$ROOT/scripts/robust_cdm.sh"
"$ROOT/scripts/cdm_stress.sh"
"$ROOT/scripts/sbc_cdm_large_n.sh"
