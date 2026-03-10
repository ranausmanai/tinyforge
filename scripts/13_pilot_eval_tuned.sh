#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
ADAPTER_DIR="${2:-outputs/pilot_lora_qwen35_08b}"
OUT_FILE="${3:-results/pilot/tuned_probe_eval.json}"
MAX_TASKS="${4:-0}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.pilot_probe_eval \
  --model "$BASE_MODEL" \
  --adapter-path "$ADAPTER_DIR" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "$OUT_FILE" \
  --max-tasks "$MAX_TASKS"
