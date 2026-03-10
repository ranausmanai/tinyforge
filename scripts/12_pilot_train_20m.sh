#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
DATA_DIR="${2:-data/pilot/mlx}"
ADAPTER_DIR="${3:-outputs/pilot_lora_qwen35_08b}"
ITERS="${4:-120}"

python -m mlx_lm lora \
  --model "$BASE_MODEL" \
  --train \
  --data "$DATA_DIR" \
  --fine-tune-type lora \
  --optimizer adamw \
  --num-layers 4 \
  --batch-size 1 \
  --iters "$ITERS" \
  --val-batches 4 \
  --learning-rate 5e-6 \
  --steps-per-report 10 \
  --steps-per-eval 40 \
  --grad-accumulation-steps 4 \
  --max-seq-length 512 \
  --grad-checkpoint \
  --save-every 40 \
  --adapter-path "$ADAPTER_DIR"
