#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# PatchTST baseline.
run_sdwpf_model "PatchTST" \
  --d_model 128 \
  --d_ff 256 \
  --n_heads 8 \
  --e_layers 3 \
  --dropout 0.1 \
  --fc_dropout 0.1 \
  --head_dropout 0.0 \
  --patch_len 16 \
  --stride 8
