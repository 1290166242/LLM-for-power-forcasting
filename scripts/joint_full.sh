#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

ROOT_PATH="${ROOT_PATH:-./dataset/SDWPF/}"
DATA_PATH="${DATA_PATH:-wtbdata_245days.csv}"
DATA_NAME="${DATA_NAME:-sdwpf}"
TARGET="${TARGET:-Patv}"
FREQ="${FREQ:-10min}"
SEQ_LEN="${SEQ_LEN:-288}"
LABEL_LEN="${LABEL_LEN:-144}"
TRAIN_RATIO="${TRAIN_RATIO:-0.7}"
VAL_RATIO="${VAL_RATIO:-0.1}"
TEST_RATIO="${TEST_RATIO:-0.2}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-100}"
PATIENCE="${PATIENCE:-15}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MISSING_METHOD="${MISSING_METHOD:-mean}"
INPUT_SCALER="${INPUT_SCALER:-standard}"
TARGET_SCALER="${TARGET_SCALER:-standard}"
DEVICES="${DEVICES:-0,1}"
PRIMARY_GPU="${PRIMARY_GPU:-0}"
USE_MULTI_GPU="${USE_MULTI_GPU:-true}"

SEEDS=(2021 2022 2023)
PRED_LENS=(72 144 288)
MODELS=(Persistence LSTM TCN DLinear PatchTST iTransformer TimesNet)

GPU_ARGS=(--use_gpu true --gpu "${PRIMARY_GPU}")
if [[ "${USE_MULTI_GPU}" == "true" ]]; then
  GPU_ARGS+=(--use_multi_gpu --devices "${DEVICES}")
fi

for model in "${MODELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for pred_len in "${PRED_LENS[@]}"; do
      echo "======================================================================"
      echo "SDWPF JOINT | model=${model} | seed=${seed} | seq=${SEQ_LEN}->${pred_len}"
      echo "All turbines pooled into one shared model"
      echo "======================================================================"

      python -u run_longExp.py \
        --mode train \
        --data "${DATA_NAME}" \
        --root_path "${ROOT_PATH}" \
        --data_path "${DATA_PATH}" \
        --target "${TARGET}" \
        --freq "${FREQ}" \
        --sdwpf_joint_training true \
        --sdwpf_joint_num_turbines 134 \
        --train_ratio "${TRAIN_RATIO}" \
        --val_ratio "${VAL_RATIO}" \
        --test_ratio "${TEST_RATIO}" \
        --seq_len "${SEQ_LEN}" \
        --label_len "${LABEL_LEN}" \
        --pred_len "${pred_len}" \
        --model "${model}" \
        --auto_model_dims true \
        --loss mse \
        --missing_method "${MISSING_METHOD}" \
        --input_scaler "${INPUT_SCALER}" \
        --target_scaler "${TARGET_SCALER}" \
        --batch_size "${BATCH_SIZE}" \
        --learning_rate "${LEARNING_RATE}" \
        --train_epochs "${TRAIN_EPOCHS}" \
        --patience "${PATIENCE}" \
        --num_workers "${NUM_WORKERS}" \
        --random_seed "${seed}" \
        "${GPU_ARGS[@]}"
    done
  done
done
