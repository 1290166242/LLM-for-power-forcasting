#!/usr/bin/env bash
set -euo pipefail
python run_longExp.py --mode train --model TimeLLM --data sdwpf --seq_len 96 --pred_len 16 --batch_size 16 --pretrained_path gpt2
