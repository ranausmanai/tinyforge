#!/usr/bin/env bash
set -euo pipefail

SELFTRAIN_FILE="${1:-data/humaneval_selftrain/raw/evo_hidden_plus_pass.jsonl}"
REHEARSAL_FILE="${2:-data/biolora6g/processed/train.jsonl}"
OUT_DIR="${3:-data/humaneval_selftrain/mlx}"
REHEARSAL_SAMPLES="${4:-40}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$SELFTRAIN_FILE" \
  --rehearsal-file "$REHEARSAL_FILE" \
  --out-dir "$OUT_DIR" \
  --rehearsal-samples "$REHEARSAL_SAMPLES"
