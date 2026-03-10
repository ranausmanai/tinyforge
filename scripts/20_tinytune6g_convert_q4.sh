#!/usr/bin/env bash
set -euo pipefail

HF_MODEL="${1:-Qwen/Qwen2.5-Coder-0.5B-Instruct}"
MLX_PATH="${2:-models/mlx-q4-qwen25-coder-05b}"

python -m mlx_lm convert \
  --hf-path "$HF_MODEL" \
  --mlx-path "$MLX_PATH" \
  --quantize \
  --q-bits 4 \
  --q-group-size 64

echo "Saved quantized model to: $MLX_PATH"
