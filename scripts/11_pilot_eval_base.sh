#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
OUT_FILE="${2:-results/pilot/base_probe_eval.json}"
MAX_TASKS="${3:-0}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.pilot_probe_eval \
  --model "$BASE_MODEL" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "$OUT_FILE" \
  --max-tasks "$MAX_TASKS"
