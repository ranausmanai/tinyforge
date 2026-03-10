#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-models/mlx-q4-qwen35-08b}"
TASKS_FILE="${2:-data/probes/pilot_coding_probes.jsonl}"
MAX_TASKS="${3:-8}"

# Ensure mixed data exists
bash scripts/46_fd_prepare_mixed_data.sh data/failure_driven/fixes_train.jsonl data/biolora6g/processed/train.jsonl data/failure_driven_mixed/mlx 30

mkdir -p outputs/failure_driven_pulse/phase1 outputs/failure_driven_pulse/phase2 logs/failure_driven_pulse results/failure_driven_pulse

# Phase 1: failure-only imprint
python -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --data data/failure_driven/mlx \
  --adapter-path outputs/failure_driven_pulse/phase1 \
  --config configs/biolora6g/fd_pulse_phase1_qwen35_08b.yaml 2>&1 | tee logs/failure_driven_pulse/phase1.log

# Phase 2: rehearsal stabilization
python -m mlx_lm lora \
  --model "$MODEL_PATH" \
  --data data/failure_driven_mixed/mlx \
  --resume-adapter-file outputs/failure_driven_pulse/phase1/adapters.safetensors \
  --adapter-path outputs/failure_driven_pulse/phase2 \
  --config configs/biolora6g/fd_pulse_phase2_qwen35_08b.yaml 2>&1 | tee logs/failure_driven_pulse/phase2.log

# Eval compare
bash scripts/43_fd_eval_compare.sh "$MODEL_PATH" outputs/failure_driven_pulse/phase2 "$TASKS_FILE" "$MAX_TASKS" results/failure_driven_pulse logs/failure_driven_pulse/phase2.log
bash scripts/45_fd_quality_gate.sh results/failure_driven_pulse/base_eval_after.json results/failure_driven_pulse/tuned_eval.json outputs/failure_driven_pulse/phase2 results/failure_driven_pulse/quality_gate.json
