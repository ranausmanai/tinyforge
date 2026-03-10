#!/usr/bin/env bash
set -euo pipefail

FIXES_FILE="${1:-data/failure_driven/fixes_train.jsonl}"
REHEARSAL_FILE="${2:-data/biolora6g/processed/train.jsonl}"
OUT_DIR="${3:-data/failure_driven_mixed/mlx}"
REHEARSAL_SAMPLES="${4:-30}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$FIXES_FILE" \
  --rehearsal-file "$REHEARSAL_FILE" \
  --out-dir "$OUT_DIR" \
  --rehearsal-samples "$REHEARSAL_SAMPLES"
