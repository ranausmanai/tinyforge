#!/usr/bin/env bash
set -euo pipefail

MAX_SAMPLES="${1:-1500}"
OUT_DIR="${2:-data/tinytune6g}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.prepare_pilot_data \
  --dataset-name "ise-uiuc/Magicoder-OSS-Instruct-75K" \
  --split train \
  --max-samples "$MAX_SAMPLES" \
  --val-size 0.05 \
  --require-python \
  --out-dir "$OUT_DIR"
