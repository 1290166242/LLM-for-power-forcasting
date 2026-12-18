#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Step 2 regression-test launcher: weather.csv -> unified single-target protocol
#
# Usage:
#   bash scripts/weather.sh
#
# Purpose of this script:
#   1) keep your familiar .sh-based experiment workflow;
#   2) use weather.csv only as a TEMPORARY regression dataset;
#   3) test the new unified data architecture before real wind/PV datasets arrive;
#   4) make every run automatically save config/preprocessor/schema/checkpoints/results.
#
# Important Step-2 change:
#   historical input may contain many variables, but the supervised target is ONE
#   variable only. For weather.csv we temporarily use target=OT as the stand-in.
#   Later OT will be replaced by wind/PV power in dataset-specific adapters.
# ============================================================================== 

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

# ------------------------------------------------------------------------------
# 1. Experiment identity
# ------------------------------------------------------------------------------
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
model_id_name="weather_step2"
description="UnifiedDataV2"
output_root="./outputs"
seeds=(2021)

# ------------------------------------------------------------------------------
# 2. Dataset identity
# ------------------------------------------------------------------------------
root_path_name="./dataset/"
data_path_name="weather.csv"

# Step 2 uses the NEW V2 adapter registered as "weather".
# If you ever need to temporarily fall back to the old Dataset_Custom, use:
#   data_name="custom_legacy"
# and restore the legacy --features behavior manually.
data_name="weather"

date_col="date"
target_name="OT"
site_id=0
freq="h"
num_workers=2

# Use all numeric columns except date as historical inputs.
# You can later change this to a comma-separated list, for example:
# input_features="OT,HUFL,HULL,MUFL,MULL"
input_features="all"

# Step 2 legacy-model bridge currently expects historical target to be present in
# past_values, so keep this true. Step 3 will remove this restriction.
include_target_history=true

# Data hygiene before splitting/window generation.
sort_by_time=true
drop_duplicate_timestamps=true

# ------------------------------------------------------------------------------
# 3. Chronological split
# ------------------------------------------------------------------------------
# These reproduce the old Dataset_Custom 70% / 10% / 20% split policy.
train_ratio=0.7
val_ratio=0.1
test_ratio=0.2

# ------------------------------------------------------------------------------
# 4. Preprocessing pipeline
# ------------------------------------------------------------------------------
# Missing-value methods:
#   none / ffill / bfill / linear / mean / median
# Keep "none" first so the Step-2 regression test does not silently modify data.
missing_method="none"

# Outlier methods:
#   none / quantile / iqr / zscore
# Keep "none" for the initial regression test.
outlier_method="none"
outlier_lower_quantile=0.001
outlier_upper_quantile=0.999
outlier_iqr_factor=3.0
outlier_zscore_limit=5.0

# Scaling:
#   input_scaler : standard / minmax / robust / none
#   target_scaler: standard / minmax / robust / none / capacity
# standard + standard reproduces the column-wise behavior of the old
# StandardScaler while now storing target scaling independently.
input_scaler="standard"
target_scaler="standard"

# Only used when target_scaler="capacity".
# Example for a 100 MW wind farm later:
# target_capacity=100.0

# ------------------------------------------------------------------------------
# 5. Forecasting task
# ------------------------------------------------------------------------------
seq_len=96
label_len=48
pred_lens=(96)
# Example sweep:
# pred_lens=(96 192 336 720)

# ------------------------------------------------------------------------------
# 6. Data-driven model dimensions
# ------------------------------------------------------------------------------
# IMPORTANT: Step 2 now infers these automatically from the processed dataset:
#   enc_in = number of historical input features
#   dec_in = number of historical input features
#   c_out  = 1 (the forecasting task target dimension)
#
# Therefore weather.sh no longer needs to hard-code enc_in=21. This prevents
# feature-count mistakes when you add/remove columns in future datasets.
auto_model_dims=true

# ------------------------------------------------------------------------------
# 7. Shared Transformer / Former parameters
# ------------------------------------------------------------------------------
e_layers=3
d_layers=1
n_heads=16
d_model=128
d_ff=256
factor=1
moving_avg=25
embed_type=0
embed="timeF"
activation="gelu"
dropout=0.2
distil=true

# ------------------------------------------------------------------------------
# 8. PatchTST parameters
# ------------------------------------------------------------------------------
fc_dropout=0.2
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

# ------------------------------------------------------------------------------
# 9. Training / loss
# ------------------------------------------------------------------------------
train_epochs=100
patience=20
batch_size=256
learning_rate=0.0001
lradj="type3"
pct_start=0.3
loss_name="mse"
huber_delta=1.0
loss_alpha=0.5

# ------------------------------------------------------------------------------
# 10. Hardware
# ------------------------------------------------------------------------------
use_gpu=true
gpu=0
devices="0"

# ------------------------------------------------------------------------------
# 11. Evaluation
# ------------------------------------------------------------------------------
# V2 defaults to reporting metrics after inverse-transforming the ONE target back
# to the original physical/data scale. Use normalized only for debugging.
metric_scale="original"
max_visualizations=10
mape_threshold=0.00001
inference_warmup_batches=5

# ------------------------------------------------------------------------------
# 12. Run experiments
# ------------------------------------------------------------------------------
for random_seed in "${seeds[@]}"; do
  for pred_len in "${pred_lens[@]}"; do

    echo "================================================================================"
    echo "Launching Step-2 experiment"
    echo "  model          : ${model_name}"
    echo "  dataset        : ${data_name} / ${data_path_name}"
    echo "  target         : ${target_name} (single target)"
    echo "  input_features : ${input_features}"
    echo "  preprocessing  : missing=${missing_method}, outlier=${outlier_method}"
    echo "  scaling        : input=${input_scaler}, target=${target_scaler}"
    echo "  seq_len        : ${seq_len}"
    echo "  pred_len       : ${pred_len}"
    echo "  seed           : ${random_seed}"
    echo "================================================================================"

    python -u run_longExp.py \
      --is_training 1 \
      --random_seed "${random_seed}" \
      --model_id "${model_id_name}_${seq_len}_${pred_len}" \
      --model "${model_name}" \
      --model_module "${model_module}" \
      --model_class "${model_class}" \
      --model_adapter "${model_adapter}" \
      --model_init "${model_init}" \
      --model_kwargs "${model_kwargs}" \
      --des "${description}" \
      --itr 1 \
      --output_root "${output_root}" \
      --data "${data_name}" \
      --root_path "${root_path_name}" \
      --data_path "${data_path_name}" \
      --date_col "${date_col}" \
      --target "${target_name}" \
      --input_features "${input_features}" \
      --include_target_history "${include_target_history}" \
      --site_id "${site_id}" \
      --freq "${freq}" \
      --num_workers "${num_workers}" \
      --sort_by_time "${sort_by_time}" \
      --drop_duplicate_timestamps "${drop_duplicate_timestamps}" \
      --train_ratio "${train_ratio}" \
      --val_ratio "${val_ratio}" \
      --test_ratio "${test_ratio}" \
      --missing_method "${missing_method}" \
      --outlier_method "${outlier_method}" \
      --outlier_lower_quantile "${outlier_lower_quantile}" \
      --outlier_upper_quantile "${outlier_upper_quantile}" \
      --outlier_iqr_factor "${outlier_iqr_factor}" \
      --outlier_zscore_limit "${outlier_zscore_limit}" \
      --input_scaler "${input_scaler}" \
      --target_scaler "${target_scaler}" \
      --seq_len "${seq_len}" \
      --label_len "${label_len}" \
      --pred_len "${pred_len}" \
      --auto_model_dims "${auto_model_dims}" \
      --e_layers "${e_layers}" \
      --d_layers "${d_layers}" \
      --n_heads "${n_heads}" \
      --d_model "${d_model}" \
      --d_ff "${d_ff}" \
      --factor "${factor}" \
      --moving_avg "${moving_avg}" \
      --embed_type "${embed_type}" \
      --embed "${embed}" \
      --activation "${activation}" \
      --dropout "${dropout}" \
      --distil "${distil}" \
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
      --train_epochs "${train_epochs}" \
      --patience "${patience}" \
      --batch_size "${batch_size}" \
      --learning_rate "${learning_rate}" \
      --loss "${loss_name}" \
      --huber_delta "${huber_delta}" \
      --loss_alpha "${loss_alpha}" \
      --lradj "${lradj}" \
      --pct_start "${pct_start}" \
      --use_gpu "${use_gpu}" \
      --gpu "${gpu}" \
      --devices "${devices}" \
      --metric_scale "${metric_scale}" \
      --max_visualizations "${max_visualizations}" \
      --mape_threshold "${mape_threshold}" \
      --inference_warmup_batches "${inference_warmup_batches}"

  done
done
