#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
TASKS_FILE="${2:-data/probes/pilot_coding_probes.jsonl}"
MAX_TASKS="${3:-12}"
OUT_DIR="${4:-results/failure_driven}"

mkdir -p "$OUT_DIR" data/failure_driven
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.pilot_probe_eval \
  --model "$MODEL_PATH" \
  --tasks-file "$TASKS_FILE" \
  --output-file "$OUT_DIR/base_eval.json" \
  --max-tasks "$MAX_TASKS"

python -m finetuneqwen.build_failure_bank \
  --tasks-file "$TASKS_FILE" \
  --eval-file "$OUT_DIR/base_eval.json" \
  --output-file data/failure_driven/failures.jsonl
