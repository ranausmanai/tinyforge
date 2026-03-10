#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
BASE_ADAPTER_DIR="${2:-outputs/humaneval_repair_hard_v1/adapter}"
DATA_DIR="${3:-data/humaneval_feedback_repair_v1}"
OUT_DIR="${4:-outputs/humaneval_feedback_repair_v1/adapter}"
RESULTS_DIR="${5:-results/humaneval_feedback_repair_v1}"
LOG_FILE="${6:-logs/humaneval_feedback_repair_v1/train.log}"
CONFIG="${7:-configs/biolora6g/humaneval_feedback_repair_v1_qwen35_08b.yaml}"
HOLDOUT_START="${8:-56}"
HOLDOUT_TASKS="${9:-8}"

mkdir -p "$DATA_DIR/raw" "$DATA_DIR/mlx" "$OUT_DIR" "$RESULTS_DIR" "$(dirname "$LOG_FILE")"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="false"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/humaneval_repair_v1/repair_single_40_47_summary.json \
  --base-samples-file results/humaneval_repair_v1/repair_single_40_47.jsonl \
  --improved-summary-file results/humaneval_repair_v1/repair_evo_40_47_summary.json \
  --improved-samples-file results/humaneval_repair_v1/repair_evo_40_47.jsonl \
  --output-file "$DATA_DIR/raw/repair_40_47.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/autonomous_loop/slice_64_71_baseline_summary.json \
  --base-samples-file results/autonomous_loop/slice_64_71_baseline.jsonl \
  --improved-summary-file results/autonomous_loop/slice_64_71_feedback_summary.json \
  --improved-samples-file results/autonomous_loop/slice_64_71_feedback.jsonl \
  --output-file "$DATA_DIR/raw/repair_64_71.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/autonomous_loop/slice_72_79_baseline_summary.json \
  --base-samples-file results/autonomous_loop/slice_72_79_baseline.jsonl \
  --improved-summary-file results/autonomous_loop/slice_72_79_feedback_summary.json \
  --improved-samples-file results/autonomous_loop/slice_72_79_feedback.jsonl \
  --output-file "$DATA_DIR/raw/repair_72_79.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.merge_jsonl_files \
  --inputs \
    "$DATA_DIR/raw/repair_40_47.jsonl" \
    "$DATA_DIR/raw/repair_64_71.jsonl" \
    "$DATA_DIR/raw/repair_72_79.jsonl" \
  --output "$DATA_DIR/raw/repair_merged.jsonl"

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$DATA_DIR/raw/repair_merged.jsonl" \
  --rehearsal-file data/biolora6g/processed/train.jsonl \
  --out-dir "$DATA_DIR/mlx" \
  --rehearsal-samples 80

python3 -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --train \
  --data "$DATA_DIR/mlx" \
  --adapter-path "$OUT_DIR" \
  --resume-adapter-file "$BASE_ADAPTER_DIR/adapters.safetensors" \
  --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

bash scripts/57_humaneval_v2_holdout_compare.sh \
  "$MODEL_PATH" \
  "$BASE_ADAPTER_DIR" \
  "$OUT_DIR" \
  "$RESULTS_DIR" \
  "$HOLDOUT_START" \
  "$HOLDOUT_TASKS"

bash scripts/50_humaneval_evo.sh \
  "$MODEL_PATH" \
  "$BASE_ADAPTER_DIR" \
  "$RESULTS_DIR" \
  "$HOLDOUT_TASKS" \
  "$HOLDOUT_START" \
  4 \
  3 \
  2 \
  0.6 \
  1338 \
  base_feedback_holdout \
  1 \
  3 \
  0

bash scripts/50_humaneval_evo.sh \
  "$MODEL_PATH" \
  "$OUT_DIR" \
  "$RESULTS_DIR" \
  "$HOLDOUT_TASKS" \
  "$HOLDOUT_START" \
  4 \
  3 \
  2 \
  0.6 \
  1338 \
  new_feedback_holdout \
  1 \
  3 \
  0

python3 -m finetuneqwen.summarize_humaneval_slice \
  --summary-file "$RESULTS_DIR/base_feedback_holdout_summary.json" \
  --eval-file "$RESULTS_DIR/base_feedback_holdout_eval_results.json"

python3 -m finetuneqwen.summarize_humaneval_slice \
  --summary-file "$RESULTS_DIR/new_feedback_holdout_summary.json" \
  --eval-file "$RESULTS_DIR/new_feedback_holdout_eval_results.json"
