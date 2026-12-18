#!/usr/bin/env bash
set -euo pipefail

# ==========================================================
# SDWPF fair-comparison common configuration
# Single-turbine multivariate forecasting:
#   [B, seq_len, 10] -> [B, pred_len, 1] (Patv)
#
# Fairness principles:
# - identical raw data, split, features, target mask, scaler
# - identical seq_len / pred_len / seeds / turbine IDs
# - identical MSE training objective for trainable models
# - identical early-stopping rule and evaluator
# - model architecture parameters may differ
# ==========================================================

ROOT_PATH="${ROOT_PATH:-./dataset/SDWPF/}"
DATA_PATH="${DATA_PATH:-wtbdata_245days.csv}"
DATA_NAME="${DATA_NAME:-sdwpf}"
TARGET="${TARGET:-Patv}"
FREQ="${FREQ:-10min}"

TRAIN_RATIO="${TRAIN_RATIO:-0.7}"
VAL_RATIO="${VAL_RATIO:-0.1}"
TEST_RATIO="${TEST_RATIO:-0.2}"

SEQ_LEN="${SEQ_LEN:-288}"
LABEL_LEN="${LABEL_LEN:-144}"

INPUT_SCALER="${INPUT_SCALER:-standard}"
TARGET_SCALER="${TARGET_SCALER:-standard}"
LOSS_NAME="${LOSS_NAME:-mse}"
MAPE_THRESHOLD="${MAPE_THRESHOLD:-1.0}"

BATCH_SIZE="${BATCH_SIZE:-64}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-100}"
PATIENCE="${PATIENCE:-15}"
NUM_WORKERS="${NUM_WORKERS:-2}"

# quick    : integration check, 1 turbine x 1 seed x 1 horizon
# standard : recommended baseline table, 5 fixed turbines x 3 seeds x 3 horizons
# full     : dataset-wide, 134 turbines x 3 seeds x 3 horizons (very expensive)
BENCH_PROFILE="${BENCH_PROFILE:-quick}"

case "$BENCH_PROFILE" in
  quick)
    TURBINE_IDS=(1)
    RANDOM_SEEDS=(2021)
    PRED_LENS=(288)
    ;;
  standard)
    TURBINE_IDS=(1 34 67 100 134)
    RANDOM_SEEDS=(2021 2022 2023)
    PRED_LENS=(72 144 288)
    ;;
  full)
    mapfile -t TURBINE_IDS < <(seq 1 134)
    RANDOM_SEEDS=(2021 2022 2023)
    PRED_LENS=(72 144 288)
    ;;
  *)
    echo "Unknown BENCH_PROFILE=$BENCH_PROFILE (use quick|standard|full)"
    exit 2
    ;;
esac

run_sdwpf_model() {
  local model_name="$1"
  shift
  local -a model_args=()
  if (($# > 0)); then
      model_args=("$@")
  fi

  for turbine_id in "${TURBINE_IDS[@]}"; do
    for random_seed in "${RANDOM_SEEDS[@]}"; do
      for pred_len in "${PRED_LENS[@]}"; do
        echo "================================================================================"
        echo "SDWPF baseline | model=${model_name} | TurbID=${turbine_id} | ${SEQ_LEN}->${pred_len} | seed=${random_seed}"
        echo "profile=${BENCH_PROFILE}"
        echo "================================================================================"

        python -u run_longExp.py \
          --mode train \
          --random_seed "${random_seed}" \
          --data "${DATA_NAME}" \
          --root_path "${ROOT_PATH}" \
          --data_path "${DATA_PATH}" \
          --target "${TARGET}" \
          --freq "${FREQ}" \
          --train_ratio "${TRAIN_RATIO}" \
          --val_ratio "${VAL_RATIO}" \
          --test_ratio "${TEST_RATIO}" \
          --sdwpf_turbine_id "${turbine_id}" \
          --seq_len "${SEQ_LEN}" \
          --label_len "${LABEL_LEN}" \
          --pred_len "${pred_len}" \
          --model "${model_name}" \
          --auto_model_dims true \
          --loss "${LOSS_NAME}" \
          --batch_size "${BATCH_SIZE}" \
          --learning_rate "${LEARNING_RATE}" \
          --train_epochs "${TRAIN_EPOCHS}" \
          --patience "${PATIENCE}" \
          --num_workers "${NUM_WORKERS}" \
          --input_scaler "${INPUT_SCALER}" \
          --target_scaler "${TARGET_SCALER}" \
          --mape_threshold "${MAPE_THRESHOLD}" \
          "${model_args[@]}"
      done
    done
  done
}
