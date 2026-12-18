#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Recommended:
#   BENCH_PROFILE=quick    bash scripts/sdwpf/baselines/run_all.sh
#   BENCH_PROFILE=standard bash scripts/sdwpf/baselines/run_all.sh
#   BENCH_PROFILE=full     bash scripts/sdwpf/baselines/run_all.sh
#
# The order starts from cheap/simple baselines, so interface issues are found early.
BENCH_PROFILE=quick
MODELS=(
  #Persistence
  #LSTM
#  TCN
#  iTransformer
#  TimesNet
#  dLinear
#  PatchTST
#  Autoformer
#  Informer
#  NLinear
  persistence
  lstm
  tcn
  dlinear
  patchtst
  itransformer
  timesnet
)

for model in "${MODELS[@]}"; do
  echo
  echo "################################################################################"
  echo "Running SDWPF baseline: ${model}"
  echo "################################################################################"
  bash "${SCRIPT_DIR}/${model}.sh"
done
