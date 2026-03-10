#!/usr/bin/env bash
set -euo pipefail

python -m finetuneqwen.prepare_data \
  --dataset-name "${1:-ise-uiuc/Magicoder-OSS-Instruct-75K}" \
  --split "${2:-train}" \
  --max-samples "${3:-30000}" \
  --val-size "${4:-0.02}"
