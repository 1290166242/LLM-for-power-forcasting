#!/usr/bin/env bash
set -euo pipefail
python run_longExp.py --mode train --model TimesFM --data sdwpf --seq_len 96 --pred_len 16 --batch_size 16 --root_path ./dataset/SDWPF/ --data_path wtbdata_245days.csv --target Patv
