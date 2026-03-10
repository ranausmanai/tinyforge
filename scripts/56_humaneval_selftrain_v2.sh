#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
DATA_DIR="${2:-data/humaneval_selftrain_v2/mlx}"
ADAPTER_DIR="${3:-outputs/humaneval_selftrain_v2/adapter}"
CONFIG="${4:-configs/biolora6g/humaneval_selftrain_v2_qwen35_08b.yaml}"
LOG_FILE="${5:-logs/humaneval_selftrain_v2/train.log}"
RESUME_ADAPTER="${6:-outputs/biolora6g/grow/adapters.safetensors}"

mkdir -p "$ADAPTER_DIR" "$(dirname "$LOG_FILE")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

python3 -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --train \
  --data "$DATA_DIR" \
  --adapter-path "$ADAPTER_DIR" \
  --resume-adapter-file "$RESUME_ADAPTER" \
  --config "$CONFIG" 2>&1 | tee "$LOG_FILE"
