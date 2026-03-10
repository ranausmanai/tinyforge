#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-ise-uiuc/Magicoder-OSS-Instruct-75K}"
MAX_SAMPLES="${2:-3000}"
OUT_DIR="${3:-data/pilot}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.prepare_pilot_data \
  --dataset-name "$DATASET" \
  --split train \
  --max-samples "$MAX_SAMPLES" \
  --val-size 0.05 \
  --require-python \
  --out-dir "$OUT_DIR"
