#!/usr/bin/env bash
set -euo pipefail

TEACHER_MODEL="${1:-qwen2.5-coder:14b}"
BASE_URL="${2:-http://localhost:11434/v1}"
MAX_FAILURES="${3:-0}"
MAX_ATTEMPTS="${4:-1}"

mkdir -p results/failure_driven data/failure_driven/mlx
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.generate_failure_fixes \
  --failures-file data/failure_driven/failures.jsonl \
  --output-train-file data/failure_driven/fixes_train.jsonl \
  --output-report-file results/failure_driven/fix_report.json \
  --teacher-model "$TEACHER_MODEL" \
  --base-url "$BASE_URL" \
  --max-failures "$MAX_FAILURES" \
  --max-attempts "$MAX_ATTEMPTS"

FIXED_ROWS="$(wc -l < data/failure_driven/fixes_train.jsonl | tr -d ' ')"
if [[ "${FIXED_ROWS}" -lt 2 ]]; then
  echo "Not enough verified fixes for training (rows=${FIXED_ROWS})."
  exit 2
fi

python -m finetuneqwen.failure_data_to_mlx \
  --input-file data/failure_driven/fixes_train.jsonl \
  --out-dir data/failure_driven/mlx \
  --val-size 0.2
