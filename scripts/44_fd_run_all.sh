#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
TEACHER_MODEL="${2:-qwen2.5-coder:14b}"
BASE_URL="${3:-http://localhost:11434/v1}"
MAX_TASKS="${4:-12}"
MAX_FAILURES="${5:-0}"
MAX_ATTEMPTS="${6:-1}"

bash scripts/40_fd_collect_failures.sh "$MODEL_PATH" data/probes/pilot_coding_probes.jsonl "$MAX_TASKS" results/failure_driven
bash scripts/41_fd_generate_fixes.sh "$TEACHER_MODEL" "$BASE_URL" "$MAX_FAILURES" "$MAX_ATTEMPTS"
bash scripts/42_fd_train.sh "$MODEL_PATH" data/failure_driven/mlx outputs/failure_driven/adapter configs/biolora6g/failure_driven_qwen35_08b.yaml logs/failure_driven/train.log
bash scripts/43_fd_eval_compare.sh "$MODEL_PATH" outputs/failure_driven/adapter data/probes/pilot_coding_probes.jsonl "$MAX_TASKS" results/failure_driven logs/failure_driven/train.log
