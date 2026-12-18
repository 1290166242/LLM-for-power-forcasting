#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# RNN baseline.
# Generic architecture budget: 2 layers, hidden size 128, dropout 0.1.
run_sdwpf_model "LSTM" \
  --d_model 128 \
  --e_layers 2 \
  --dropout 0.1
