#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
ADAPTER_PATH="${2:-outputs/qwen-coder-qlora}"
OUT_DIR="${3:-models/qwen-coder-merged}"

python -m finetuneqwen.merge_lora \
  --base-model "$BASE_MODEL" \
  --adapter-path "$ADAPTER_PATH" \
  --output-dir "$OUT_DIR"
