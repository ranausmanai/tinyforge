#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
OUT_DIR="${2:-outputs/qwen-coder-qlora}"

python -m finetuneqwen.train_qlora \
  --base-model "$BASE_MODEL" \
  --train-file data/processed/train.jsonl \
  --eval-file data/processed/val.jsonl \
  --output-dir "$OUT_DIR"
