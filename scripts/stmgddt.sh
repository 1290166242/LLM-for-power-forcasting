#!/usr/bin/env bash
set -euo pipefail

# ============================================================
# Paper reproduction launcher: STMGDDT on Longyuan / SDWPF
# Paper: Hou et al., Energy Conversion and Management 325 (2025) 119393
#
# IMPORTANT:
# 1) Apply the integration edits in docs/INTEGRATION_GUIDE.md first.
# 2) Check the raw data and coordinate paths below.
# 3) This implementation's frequency branch is FFT-attention, not the paper's
#    exact VMD implementation; see the guide before claiming exact reproduction.
# ============================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# ---------------------- 1. Dataset paths ----------------------
DATA_ROOT="./dataset/sdwpf"
RAW_CSV="wtbdata_245days.csv"
LOCATION_CSV="sdwpf_baidukddcup2022_turb_location.csv"
CACHE_DIR="${DATA_ROOT}/processed_spatial"

# ---------------------- 2. Preprocessing / graph settings ----------------
TRAIN_RATIO=0.80
VAL_RATIO=0.10
GRAPH_K=5
DTW_MAX_POINTS=256
DTW_RADIUS=6
CHUNKSIZE=400000
REBUILD_CACHE="${REBUILD_CACHE:-0}"

if [[ ! -f "${CACHE_DIR}/metadata.json" || "${REBUILD_CACHE}" == "1" ]]; then
  python tools/prepare_sdwpf_spatial.py \
    --csv "${DATA_ROOT}/${RAW_CSV}" \
    --location_csv "${DATA_ROOT}/${LOCATION_CSV}" \
    --output_dir "${CACHE_DIR}" \
    --chunksize "${CHUNKSIZE}" \
    --train_ratio "${TRAIN_RATIO}" \
    --val_ratio "${VAL_RATIO}" \
    --graph_k "${GRAPH_K}" \
    --dtw_max_points "${DTW_MAX_POINTS}" \
    --dtw_radius "${DTW_RADIUS}"
else
  echo "Using existing spatial cache: ${CACHE_DIR}"
  echo "Set REBUILD_CACHE=1 to rebuild preprocessing and graphs."
fi

# ---------------------- 3. Task settings ----------------------
SEQ_LEN=36
PRED_LENS=(1 3 6 12 18 24 30 36)
SEEDS=(2021)

# ---------------------- 4. Model settings ----------------------
MODEL_NAME="STMGDDT"
NUM_NODES=134
D_MODEL=128
D_FF=256
N_HEADS=8
E_LAYERS=2
D_LAYERS=2
ST_BLOCKS=2
DROPOUT=0.1

# ---------------------- 5. Optimization settings ----------------
BATCH_SIZE=64
LEARNING_RATE=0.005
TRAIN_EPOCHS=50
PATIENCE=50
LR_SCHEDULER="exponential"
LR_DECAY=0.9
LOSS_NAME="mse"
NUM_WORKERS=4

# ---------------------- 6. Run experiments ---------------------
mkdir -p logs/stmgddt
for SEED in "${SEEDS[@]}"; do
  for PRED_LEN in "${PRED_LENS[@]}"; do
    RUN_TAG="STMGDDT_SDWPF_T${SEQ_LEN}_H${PRED_LEN}_seed${SEED}"
    LOG_FILE="logs/stmgddt/${RUN_TAG}.log"

    echo "============================================================"
    echo "Run: ${RUN_TAG}"
    echo "============================================================"

    # These flags must be registered in run_longExp.py as described in the guide.
    python -u run_longExp.py \
      --mode train \
      --model "${MODEL_NAME}" \
      --model_id "${RUN_TAG}" \
      --data "sdwpf_spatial" \
      --root_path "${DATA_ROOT}" \
      --data_path "${RAW_CSV}" \
      --cache_dir "${CACHE_DIR}" \
      --target "Patv" \
      --freq "10min" \
      --train_ratio "${TRAIN_RATIO}" \
      --val_ratio "${VAL_RATIO}" \
      --test_ratio "0.10" \
      --random_seed "${SEED}" \
      --seq_len "${SEQ_LEN}" \
      --pred_len "${PRED_LEN}" \
      --num_nodes "${NUM_NODES}" \
      --enc_in 10 \
      --st_blocks "${ST_BLOCKS}" \
      --d_model "${D_MODEL}" \
      --d_ff "${D_FF}" \
      --n_heads "${N_HEADS}" \
      --e_layers "${E_LAYERS}" \
      --d_layers "${D_LAYERS}" \
      --dropout "${DROPOUT}" \
      --batch_size "${BATCH_SIZE}" \
      --learning_rate "${LEARNING_RATE}" \
      --train_epochs "${TRAIN_EPOCHS}" \
      --patience "${PATIENCE}" \
      --lr_scheduler "${LR_SCHEDULER}" \
      --lr_decay "${LR_DECAY}" \
      --loss "${LOSS_NAME}" \
      --num_workers "${NUM_WORKERS}" \
      2>&1 | tee "${LOG_FILE}"
  done
done

echo "All runs finished. See logs/stmgddt/ and outputs/."
