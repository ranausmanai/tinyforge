#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
BASE_ADAPTER="${2:-outputs/biolora6g/grow}"
NEW_ADAPTER="${3:-outputs/humaneval_selftrain_v2/adapter}"
OUT_DIR="${4:-results/humaneval_selftrain_v2}"
START_TASK="${5:-32}"
MAX_TASKS="${6:-16}"

mkdir -p "$OUT_DIR"

bash scripts/50_humaneval_evo.sh \
  "$MODEL_PATH" \
  "$BASE_ADAPTER" \
  "$OUT_DIR" \
  "$MAX_TASKS" \
  "$START_TASK" \
  1 \
  1 \
  1 \
  0.0 \
  1337 \
  base_holdout_single

bash scripts/50_humaneval_evo.sh \
  "$MODEL_PATH" \
  "$NEW_ADAPTER" \
  "$OUT_DIR" \
  "$MAX_TASKS" \
  "$START_TASK" \
  1 \
  1 \
  1 \
  0.0 \
  1337 \
  new_holdout_single

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.summarize_humaneval_slice \
  --summary-file "$OUT_DIR/base_holdout_single_summary.json" \
  --eval-file "$OUT_DIR/base_holdout_single_eval_results.json"

python3 -m finetuneqwen.summarize_humaneval_slice \
  --summary-file "$OUT_DIR/new_holdout_single_summary.json" \
  --eval-file "$OUT_DIR/new_holdout_single_eval_results.json"
