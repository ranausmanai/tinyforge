#!/usr/bin/env bash
set -euo pipefail

SUMMARY_FILE="${1:-results/humaneval_evo/grow_evo_16_summary.json}"
EVAL_FILE="${2:-results/humaneval_evo/grow_evo_16_eval_results.json}"
SAMPLES_FILE="${3:-results/humaneval_evo/grow_evo_16.jsonl}"
OUTPUT_FILE="${4:-data/humaneval_selftrain/raw/evo_hidden_plus_pass.jsonl}"
FILTER_MODE="${5:-hidden_plus_pass}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file "$SUMMARY_FILE" \
  --eval-file "$EVAL_FILE" \
  --samples-file "$SAMPLES_FILE" \
  --output-file "$OUTPUT_FILE" \
  --filter-mode "$FILTER_MODE"
