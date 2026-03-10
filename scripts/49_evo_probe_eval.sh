#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
ADAPTER_PATH="${2:-}"
MAX_TASKS="${3:-8}"
OUT_FILE="${4:-results/evo/base_evo_probe_eval.json}"
POPULATION="${5:-4}"
GENERATIONS="${6:-3}"
ELITES="${7:-2}"
TEMP="${8:-0.6}"
SEED="${9:-1337}"

mkdir -p "$(dirname "$OUT_FILE")"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

if [[ -n "$ADAPTER_PATH" ]]; then
  python3 -m finetuneqwen.evolutionary_probe_eval \
    --model "$MODEL_PATH" \
    --adapter-path "$ADAPTER_PATH" \
    --tasks-file data/probes/pilot_coding_probes.jsonl \
    --max-tasks "$MAX_TASKS" \
    --output-file "$OUT_FILE" \
    --population "$POPULATION" \
    --generations "$GENERATIONS" \
    --elites "$ELITES" \
    --temperature "$TEMP" \
    --seed "$SEED"
else
  python3 -m finetuneqwen.evolutionary_probe_eval \
    --model "$MODEL_PATH" \
    --tasks-file data/probes/pilot_coding_probes.jsonl \
    --max-tasks "$MAX_TASKS" \
    --output-file "$OUT_FILE" \
    --population "$POPULATION" \
    --generations "$GENERATIONS" \
    --elites "$ELITES" \
    --temperature "$TEMP" \
    --seed "$SEED"
fi
