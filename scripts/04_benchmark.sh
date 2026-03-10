#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/qwen-coder-merged}"
OUT_ROOT="${2:-results/evalplus}"
BACKEND="${3:-hf}"
BASE_URL="${4:-}"
DTYPE="${5:-float16}"

mkdir -p "$OUT_ROOT"

COMMON_ARGS=(
  --model "$MODEL_PATH"
  --greedy
  --temperature 0.0
  --root "$OUT_ROOT"
  --backend "$BACKEND"
)

if [[ "$BACKEND" == "hf" ]]; then
  COMMON_ARGS+=(--dtype "$DTYPE")
fi

if [[ -n "$BASE_URL" ]]; then
  COMMON_ARGS+=(--base_url "$BASE_URL")
fi

# HumanEval+
python -m evalplus.codegen \
  --dataset humaneval \
  "${COMMON_ARGS[@]}"

HUMAN_SAMPLES="$(find "$OUT_ROOT/humaneval" -maxdepth 1 -type f -name '*_temp_0.0.jsonl' | sort | tail -n 1)"
if [[ -z "${HUMAN_SAMPLES}" ]]; then
  echo "Could not locate HumanEval samples under $OUT_ROOT/humaneval"
  exit 1
fi

python -m evalplus.evaluate \
  --dataset humaneval \
  --samples "$HUMAN_SAMPLES"

# MBPP+
python -m evalplus.codegen \
  --dataset mbpp \
  "${COMMON_ARGS[@]}"

MBPP_SAMPLES="$(find "$OUT_ROOT/mbpp" -maxdepth 1 -type f -name '*_temp_0.0.jsonl' | sort | tail -n 1)"
if [[ -z "${MBPP_SAMPLES}" ]]; then
  echo "Could not locate MBPP samples under $OUT_ROOT/mbpp"
  exit 1
fi

python -m evalplus.evaluate \
  --dataset mbpp \
  --samples "$MBPP_SAMPLES"
