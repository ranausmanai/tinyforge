#!/usr/bin/env bash
set -euo pipefail

HF_MODEL="${1:-Qwen/Qwen2.5-Coder-0.5B-Instruct}"
MLX_MODEL="${2:-models/mlx-q4-qwen25-coder-05b}"
SAMPLES="${3:-1500}"
MAX_TASKS="${4:-8}"

bash scripts/20_tinytune6g_convert_q4.sh "$HF_MODEL" "$MLX_MODEL"
bash scripts/21_tinytune6g_prepare_data.sh "$SAMPLES" "data/tinytune6g"
bash scripts/22_tinytune6g_seed_train.sh "$MLX_MODEL" "data/tinytune6g/mlx" "outputs/tinytune6g/seed" "configs/tinytune6g/seed.yaml" "logs/tinytune6g/seed_train.log"
bash scripts/23_tinytune6g_eval.sh "$MLX_MODEL" "outputs/tinytune6g/seed" "results/tinytune6g" "$MAX_TASKS"
