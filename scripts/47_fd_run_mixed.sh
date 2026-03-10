#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
TASKS_FILE="${2:-data/probes/pilot_coding_probes.jsonl}"
MAX_TASKS="${3:-8}"

bash scripts/46_fd_prepare_mixed_data.sh data/failure_driven/fixes_train.jsonl data/biolora6g/processed/train.jsonl data/failure_driven_mixed/mlx 30
bash scripts/42_fd_train.sh "$MODEL_PATH" data/failure_driven_mixed/mlx outputs/failure_driven_mixed/adapter configs/biolora6g/failure_driven_mixed_qwen35_08b.yaml logs/failure_driven_mixed/train.log
bash scripts/43_fd_eval_compare.sh "$MODEL_PATH" outputs/failure_driven_mixed/adapter "$TASKS_FILE" "$MAX_TASKS" results/failure_driven_mixed logs/failure_driven_mixed/train.log
bash scripts/45_fd_quality_gate.sh results/failure_driven_mixed/base_eval_after.json results/failure_driven_mixed/tuned_eval.json outputs/failure_driven_mixed/adapter results/failure_driven_mixed/quality_gate.json
