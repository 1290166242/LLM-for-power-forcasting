#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# iTransformer baseline.
run_sdwpf_model "iTransformer" \
  --d_model 128 \
  --d_ff 256 \
  --n_heads 8 \
  --e_layers 3 \
  --dropout 0.1
