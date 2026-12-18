#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# SDWPF / Longyuan wind-power dataset - Final V2 experiment script
# =============================================================================
# Usage:
#   bash scripts/sdwpf.sh
#
# Current purpose:
#   1) Read ONE turbine from the 134-turbine SDWPF CSV with chunked I/O.
#   2) Convert raw schema -> common power_v2 dataset protocol.
#   3) Use Patv as the one-dimensional forecasting target.
#   4) Apply the validity rules described by the SDWPF paper.
#   5) Use the unified Step-3 Model Registry / Adapter interface.
#
# IMPORTANT:
#   - This script is NOT intended to reproduce the official KDD Cup score yet.
#   - train/val/test are chronological and aligned to complete Day values.
#   - The official challenge forecast horizon is 48 h = 288 points at 10-min cadence.
#   - Multi-turbine spatial modeling will be added later; this script intentionally
#     tests the common single-target data pipeline first.
# =============================================================================

# -----------------------------
# 1. Basic experiment identity
# -----------------------------
model_name="PatchTST"

# ================================================================================
# Step 3 - model integration
# Built-in models: leave model_module empty; registry chooses the adapter.
# Third-party example:
# model_name="MyModel"
# model_module="third_party.my_model"
# model_class="Model"
# model_adapter="direct"
# model_init="args"
# model_kwargs='{"hidden_size":256}'
# ================================================================================
model_module=""
model_class="Model"
model_adapter="direct"
model_init="args"
model_kwargs='{}'
model_id_name="SDWPF_Turbine"
des="FinalV2_SDWPF_single_turbine"

random_seeds=(2021)
turbine_ids=(1)

# -----------------------------
# 2. Raw dataset location
# -----------------------------
# Change data_path_name to the ACTUAL filename on your machine.
# The paper defines the schema, but it does not prescribe your local filename.
root_path_name="./dataset/SDWPF/"
data_path_name="wtbdata_245days.csv"
data_name="sdwpf"

# SDWPF paper schema:
# TurbID, Day, Tmstamp, Wspd, Wdir, Etmp, Itmp, Ndir,
# Pab1, Pab2, Pab3, Prtv, Patv
#
date_col="date"          # generated internally from Day + Tmstamp
target_name="Patv"       # active power, kW
input_features="all"     # -> the 10 physical columns, including historical Patv
include_target_history=true
freq="10min"

# Chunked CSV reading is important because the full dataset has ~4.7M rows.
sdwpf_chunk_size=500000
sdwpf_interval_minutes=10
sdwpf_reindex_grid=true

# Day + Tmstamp do not provide a real calendar date. The adapter creates a
# relative datetime only to satisfy the common timestamp interface.
sdwpf_synthetic_start_date="2000-01-01"

# -----------------------------
# 3. Dataset-specific validity rules
# -----------------------------
# Paper rules implemented by the adapter:
#   - negative Patv / Prtv -> 0
#   - invalid target if Patv <= 0 and Wspd > 2.5
#   - invalid target if any Pab1/Pab2/Pab3 > 89
#   - invalid target if Ndir outside [-720, 720]
#   - invalid target if Wdir outside [-180, 180]
#   - missing target values are invalid
# Invalid target points are excluded from training loss AND evaluation metrics.
sdwpf_clip_negative_power=true
sdwpf_use_paper_validity_mask=true

# -----------------------------
# 4. Chronological split
# -----------------------------
# For the current research-framework test we use 70/10/20, but boundaries are
# aligned to whole Day values. This is deliberately different from the paper's
# simple baseline (first 214 days train, remaining 31 days validation).
train_ratio=0.70
val_ratio=0.10
test_ratio=0.20
sdwpf_split_by_day=true

# -----------------------------
# 5. Forecasting task
# -----------------------------
# 10-minute cadence:
#   144 = 24 hours
#   288 = 48 hours (official challenge horizon)
#   2016 = 14 days (paper's maximum input length in evaluation)
seq_len=288
label_len=144
pred_lens=(288)

# -----------------------------
# 6. Shared preprocessing pipeline
# -----------------------------
# ffill is causal and avoids using future measurements to fill past values.
# Remaining leading NaNs fall back to training-set statistics.
missing_method="ffill"

# Keep generic statistical outlier clipping OFF here. SDWPF already has explicit
# paper-defined validity rules; additional outlier experiments can be done later.
outlier_method="none"

# Meteorological/internal features and Patv are scaled separately.
input_scaler="standard"
target_scaler="standard"

# Metrics are inverse-transformed back to original Patv scale (kW).
metric_scale="original"

# MAPE is unstable close to zero. Here values |Patv| <= 1 kW are excluded only
# from MAPE/MSPE; MAE/MSE/RMSE/WAPE still use every paper-valid target point.
mape_threshold=1.0

# -----------------------------
# 7. Model dimension handling
# -----------------------------
# Do not manually count enc_in. The SDWPF adapter automatically resolves:
#   input_features="all" -> 10 physical features
#   target -> Patv
#   task output_dim -> 1
#
# PatchTST may internally output all channels; the Model Adapter selects the
# Patv target channel and always exposes [B, pred_len, 1] to the trainer.
auto_model_dims=true

# -----------------------------
# 8. PatchTST parameters
# -----------------------------
e_layers=3
n_heads=8
d_model=128
d_ff=256
dropout=0.20
fc_dropout=0.20
head_dropout=0.0

patch_len=16
stride=8
padding_patch="end"
revin=1
affine=0
subtract_last=0
decomposition=1
kernel_size=0.3
individual=0

# -----------------------------
# 9. Training / loss
# -----------------------------
loss_name="mse"
huber_delta=1.0
loss_alpha=0.5
train_epochs=100
patience=20
batch_size=128
learning_rate=0.0001
lradj="type3"
pct_start=0.3
num_workers=2
itr=1

# -----------------------------
# 10. Runtime / profiling
# -----------------------------
use_gpu=true
gpu=0
use_amp=false
max_visualizations=10
inference_warmup_batches=5

# -----------------------------
# 11. Run experiments
# -----------------------------
for turbine_id in "${turbine_ids[@]}"; do
  for random_seed in "${random_seeds[@]}"; do
    for pred_len in "${pred_lens[@]}"; do

      echo "================================================================================"
      echo "SDWPF run | TurbID=${turbine_id} | seq_len=${seq_len} | pred_len=${pred_len} | seed=${random_seed}"
      echo "================================================================================"

      python -u run_longExp.py \
        --mode train \
        --is_training 1 \
        --random_seed "${random_seed}" \
        --model_id "${model_id_name}_${turbine_id}_${seq_len}_${pred_len}" \
        --model "${model_name}" \
        --model_module "${model_module}" \
        --model_class "${model_class}" \
        --model_adapter "${model_adapter}" \
        --model_init "${model_init}" \
        --model_kwargs "${model_kwargs}" \
        --des "${des}" \
        --itr "${itr}" \
        \
        --data "${data_name}" \
        --root_path "${root_path_name}" \
        --data_path "${data_path_name}" \
        --date_col "${date_col}" \
        --target "${target_name}" \
        --input_features "${input_features}" \
        --include_target_history "${include_target_history}" \
        --site_id "${turbine_id}" \
        --freq "${freq}" \
        --sort_by_time true \
        --drop_duplicate_timestamps true \
        \
        --sdwpf_turbine_id "${turbine_id}" \
        --sdwpf_chunk_size "${sdwpf_chunk_size}" \
        --sdwpf_interval_minutes "${sdwpf_interval_minutes}" \
        --sdwpf_reindex_grid "${sdwpf_reindex_grid}" \
        --sdwpf_split_by_day "${sdwpf_split_by_day}" \
        --sdwpf_clip_negative_power "${sdwpf_clip_negative_power}" \
        --sdwpf_use_paper_validity_mask "${sdwpf_use_paper_validity_mask}" \
        --sdwpf_synthetic_start_date "${sdwpf_synthetic_start_date}" \
        \
        --train_ratio "${train_ratio}" \
        --val_ratio "${val_ratio}" \
        --test_ratio "${test_ratio}" \
        \
        --seq_len "${seq_len}" \
        --label_len "${label_len}" \
        --pred_len "${pred_len}" \
        --auto_model_dims "${auto_model_dims}" \
        \
        --missing_method "${missing_method}" \
        --outlier_method "${outlier_method}" \
        --input_scaler "${input_scaler}" \
        --target_scaler "${target_scaler}" \
        \
        --e_layers "${e_layers}" \
        --n_heads "${n_heads}" \
        --d_model "${d_model}" \
        --d_ff "${d_ff}" \
        --dropout "${dropout}" \
        --fc_dropout "${fc_dropout}" \
        --head_dropout "${head_dropout}" \
        --patch_len "${patch_len}" \
        --stride "${stride}" \
        --padding_patch "${padding_patch}" \
        --revin "${revin}" \
        --affine "${affine}" \
        --subtract_last "${subtract_last}" \
        --decomposition "${decomposition}" \
        --kernel_size "${kernel_size}" \
        --individual "${individual}" \
        \
        --loss "${loss_name}" \
        --huber_delta "${huber_delta}" \
        --loss_alpha "${loss_alpha}" \
        --train_epochs "${train_epochs}" \
        --patience "${patience}" \
        --batch_size "${batch_size}" \
        --learning_rate "${learning_rate}" \
        --lradj "${lradj}" \
        --pct_start "${pct_start}" \
        --num_workers "${num_workers}" \
        \
        --metric_scale "${metric_scale}" \
        --mape_threshold "${mape_threshold}" \
        --max_visualizations "${max_visualizations}" \
        --inference_warmup_batches "${inference_warmup_batches}" \
        \
        --use_gpu "${use_gpu}" \
        --gpu "${gpu}" \
        $( [ "${use_amp}" = true ] && echo "--use_amp" )

    done
  done
done
