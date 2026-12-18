#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/_common.sh"

# Machine-learning baseline.
# Keep the same input window/features/split as deep models.
# XGBoost-specific hyperparameters should live in its model config/defaults
# or be added here only after run_longExp.py exposes those CLI arguments.
run_sdwpf_model "XGBoost"
