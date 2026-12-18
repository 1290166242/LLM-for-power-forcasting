#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# Naive persistence baseline.
# Requires a registered model named "Persistence".
# It should simply repeat the last observed Patv across the forecast horizon.
run_sdwpf_model "Persistence"
