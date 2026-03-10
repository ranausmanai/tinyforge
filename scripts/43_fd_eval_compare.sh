#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
ADAPTER_DIR="${2:-outputs/failure_driven/adapter}"
TASKS_FILE="${3:-data/probes/pilot_coding_probes.jsonl}"
MAX_TASKS="${4:-12}"
OUT_DIR="${5:-results/failure_driven}"
LOG_FILE="${6:-logs/failure_driven/train.log}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.pilot_probe_eval \
  --model "$MODEL_PATH" \
  --tasks-file "$TASKS_FILE" \
  --output-file "$OUT_DIR/base_eval_after.json" \
  --max-tasks "$MAX_TASKS"

python -m finetuneqwen.pilot_probe_eval \
  --model "$MODEL_PATH" \
  --adapter-path "$ADAPTER_DIR" \
  --tasks-file "$TASKS_FILE" \
  --output-file "$OUT_DIR/tuned_eval.json" \
  --max-tasks "$MAX_TASKS"

bash scripts/14_pilot_compare.sh "$OUT_DIR/base_eval_after.json" "$OUT_DIR/tuned_eval.json"
python -m finetuneqwen.summarize_train_log --log-file "$LOG_FILE"
