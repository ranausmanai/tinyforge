#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-qwen3.5:0.8b}"
OUT_ROOT="${2:-results/baseline_qwen35_08b}"
BACKEND="${3:-openai}"
BASE_URL="${4:-http://localhost:11434/v1}"

mkdir -p "$OUT_ROOT/humaneval"

COMMON_ARGS=(
  --model "$MODEL"
  --dataset humaneval
  --greedy
  --temperature 0.0
  --root "$OUT_ROOT"
  --backend "$BACKEND"
)

if [[ -n "$BASE_URL" ]]; then
  COMMON_ARGS+=(--base_url "$BASE_URL")
fi

python -m evalplus.codegen "${COMMON_ARGS[@]}"

SAMPLES="$(find "$OUT_ROOT/humaneval" -maxdepth 1 -type f -name '*_temp_0.0.jsonl' | sort | tail -n 1)"
if [[ -z "$SAMPLES" ]]; then
  echo "No HumanEval samples found in $OUT_ROOT/humaneval"
  exit 1
fi

EVAL_JSON="${SAMPLES%.jsonl}_eval_results.json"
rm -f "$EVAL_JSON"

EVALPLUS_MAX_MEMORY_BYTES=-1 python -m evalplus.evaluate \
  --dataset humaneval \
  --samples "$SAMPLES"

echo "HumanEval complete: $SAMPLES"
