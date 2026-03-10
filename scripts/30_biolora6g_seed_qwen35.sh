#!/usr/bin/env bash
set -euo pipefail

HF_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
MLX_MODEL="${2:-models/mlx-q4-qwen35-08b}"
SAMPLES="${3:-800}"
MAX_TASKS="${4:-4}"
CFG="${5:-configs/biolora6g/seed_qwen35_08b.yaml}"

mkdir -p logs/biolora6g outputs/biolora6g/seed results/biolora6g

bash scripts/20_tinytune6g_convert_q4.sh "$HF_MODEL" "$MLX_MODEL"
bash scripts/21_tinytune6g_prepare_data.sh "$SAMPLES" data/biolora6g
bash scripts/22_tinytune6g_seed_train.sh "$MLX_MODEL" data/biolora6g/mlx outputs/biolora6g/seed "$CFG" logs/biolora6g/seed_train.log

# Evaluate only a few probe tasks for fast iteration
bash scripts/23_tinytune6g_eval.sh "$MLX_MODEL" outputs/biolora6g/seed results/biolora6g "$MAX_TASKS"

PYTHONPATH=src python -m finetuneqwen.summarize_train_log --log-file logs/biolora6g/seed_train.log
