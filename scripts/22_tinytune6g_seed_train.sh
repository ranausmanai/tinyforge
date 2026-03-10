#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen25-coder-05b}"
DATA_DIR="${2:-data/tinytune6g/mlx}"
ADAPTER_DIR="${3:-outputs/tinytune6g/seed}"
CONFIG="${4:-configs/tinytune6g/seed.yaml}"
LOG_FILE="${5:-logs/tinytune6g/seed_train.log}"

mkdir -p "$(dirname "$LOG_FILE")" "$ADAPTER_DIR"

python -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --data "$DATA_DIR" \
  --adapter-path "$ADAPTER_DIR" \
  --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

echo "Training log: $LOG_FILE"
