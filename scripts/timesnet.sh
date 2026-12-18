#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# TimesNet baseline.
# Generic shared model budget only; TimesNet-specific top_k / num_kernels
# should be added once the exact CLI flags in your implementation are confirmed.
run_sdwpf_model "TimesNet" \
  --d_model 128 \
  --d_ff 256 \
  --e_layers 3 \
  --dropout 0.1
