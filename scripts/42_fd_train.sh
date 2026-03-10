#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
DATA_DIR="${2:-data/failure_driven/mlx}"
ADAPTER_DIR="${3:-outputs/failure_driven/adapter}"
CONFIG="${4:-configs/biolora6g/failure_driven_qwen35_08b.yaml}"
LOG_FILE="${5:-logs/failure_driven/train.log}"

mkdir -p "$ADAPTER_DIR" "$(dirname "$LOG_FILE")"

python -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --data "$DATA_DIR" \
  --adapter-path "$ADAPTER_DIR" \
  --config "$CONFIG" 2>&1 | tee "$LOG_FILE"
