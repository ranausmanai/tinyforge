#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-models/mlx-q4-qwen25-coder-05b}"
ADAPTER_DIR="${2:-outputs/tinytune6g/seed}"
OUT_DIR="${3:-results/tinytune6g}"
MAX_TASKS="${4:-8}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python -m finetuneqwen.pilot_probe_eval \
  --model "$BASE_MODEL" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "$OUT_DIR/base_probe_eval.json" \
  --max-tasks "$MAX_TASKS"

python -m finetuneqwen.pilot_probe_eval \
  --model "$BASE_MODEL" \
  --adapter-path "$ADAPTER_DIR" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "$OUT_DIR/tuned_probe_eval.json" \
  --max-tasks "$MAX_TASKS"

bash scripts/14_pilot_compare.sh "$OUT_DIR/base_probe_eval.json" "$OUT_DIR/tuned_probe_eval.json"
