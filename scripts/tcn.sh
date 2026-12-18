#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# CNN/TCN baseline.
# Use the common hidden-width budget. If your TCN exposes kernel/channel flags,
# add them here after confirming the exact parser names.
run_sdwpf_model "TCN" \
  --d_model 128 \
  --e_layers 3 \
  --dropout 0.1
