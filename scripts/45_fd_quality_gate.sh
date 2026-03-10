#!/usr/bin/env bash
set -euo pipefail

BASE_EVAL="${1:-results/failure_driven/base_eval_after.json}"
TUNED_EVAL="${2:-results/failure_driven/tuned_eval.json}"
ADAPTER_PATH="${3:-outputs/failure_driven/adapter}"
REPORT="${4:-results/failure_driven/quality_gate.json}"

export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
python -m finetuneqwen.quality_gate \
  --base-eval "$BASE_EVAL" \
  --tuned-eval "$TUNED_EVAL" \
  --adapter-path "$ADAPTER_PATH" \
  --report-file "$REPORT"
