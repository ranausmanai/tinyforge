#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
ADAPTER_PATH="${2:-}"
OUT_DIR="${3:-results/humaneval_evo}"
MAX_TASKS="${4:-16}"
START_TASK="${5:-0}"
POPULATION="${6:-4}"
GENERATIONS="${7:-3}"
ELITES="${8:-2}"
TEMP="${9:-0.6}"
SEED="${10:-1337}"
RUN_NAME="${11:-run}"
EVAL_PARALLEL="${12:-2}"
FEEDBACK_EXAMPLES="${13:-3}"
GENERALIZE_PUBLIC_PERFECT="${14:-1}"

mkdir -p "$OUT_DIR"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

SAMPLES_FILE="$OUT_DIR/${RUN_NAME}.jsonl"
SUMMARY_FILE="$OUT_DIR/${RUN_NAME}_summary.json"
STDERR_LOG="$OUT_DIR/${RUN_NAME}_stderr.log"

if [[ -n "$ADAPTER_PATH" ]]; then
  python3 -m finetuneqwen.humaneval_evolutionary_eval \
    --model "$MODEL_PATH" \
    --adapter-path "$ADAPTER_PATH" \
    --output-file "$SAMPLES_FILE" \
    --summary-file "$SUMMARY_FILE" \
    --max-tasks "$MAX_TASKS" \
    --start-task "$START_TASK" \
    --population "$POPULATION" \
    --generations "$GENERATIONS" \
    --elites "$ELITES" \
    --temperature "$TEMP" \
    --seed "$SEED" \
    --feedback-examples "$FEEDBACK_EXAMPLES" \
    --generalize-public-perfect "$GENERALIZE_PUBLIC_PERFECT" \
    2>"$STDERR_LOG"
else
  python3 -m finetuneqwen.humaneval_evolutionary_eval \
    --model "$MODEL_PATH" \
    --output-file "$SAMPLES_FILE" \
    --summary-file "$SUMMARY_FILE" \
    --max-tasks "$MAX_TASKS" \
    --start-task "$START_TASK" \
    --population "$POPULATION" \
    --generations "$GENERATIONS" \
    --elites "$ELITES" \
    --temperature "$TEMP" \
    --seed "$SEED" \
    --feedback-examples "$FEEDBACK_EXAMPLES" \
    --generalize-public-perfect "$GENERALIZE_PUBLIC_PERFECT" \
    2>"$STDERR_LOG"
fi

python3 -m finetuneqwen.evaluate_humaneval_slice \
  --summary-file "$SUMMARY_FILE" \
  --samples-file "$SAMPLES_FILE" \
  --output-file "${SAMPLES_FILE%.jsonl}_eval_results.json"
