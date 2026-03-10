#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
DATA_DIR="${2:-data/biolora6g/mlx}"
PARENT_ADAPTER="${3:-outputs/biolora6g/grow/adapters.safetensors}"
OUT_ADAPTER_DIR="${4:-outputs/biolora6g/mutation_stable}"
CFG="${5:-configs/biolora6g/mutate_stable_qwen35_08b.yaml}"
OUT_PREFIX="${6:-mutation_stable}"
MAX_TASKS="${7:-4}"

mkdir -p "$OUT_ADAPTER_DIR" logs/biolora6g results/biolora6g

python -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --data "$DATA_DIR" \
  --resume-adapter-file "$PARENT_ADAPTER" \
  --adapter-path "$OUT_ADAPTER_DIR" \
  --config "$CFG" 2>&1 | tee "logs/biolora6g/${OUT_PREFIX}_train.log"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python -m finetuneqwen.pilot_probe_eval \
  --model "$MODEL_PATH" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "results/biolora6g/${OUT_PREFIX}_base_probe_eval.json" \
  --max-tasks "$MAX_TASKS"

python -m finetuneqwen.pilot_probe_eval \
  --model "$MODEL_PATH" \
  --adapter-path "$OUT_ADAPTER_DIR" \
  --tasks-file data/probes/pilot_coding_probes.jsonl \
  --output-file "results/biolora6g/${OUT_PREFIX}_tuned_probe_eval.json" \
  --max-tasks "$MAX_TASKS"

bash scripts/14_pilot_compare.sh \
  "results/biolora6g/${OUT_PREFIX}_base_probe_eval.json" \
  "results/biolora6g/${OUT_PREFIX}_tuned_probe_eval.json"

PYTHONPATH=src python -m finetuneqwen.summarize_train_log --log-file "logs/biolora6g/${OUT_PREFIX}_train.log"
