#!/usr/bin/env bash
set -euo pipefail

BASE_MODEL="${1:-Qwen/Qwen3.5-0.8B}"
MAX_SAMPLES="${2:-3000}"
ITERS="${3:-120}"

bash scripts/10_pilot_prepare_data.sh "ise-uiuc/Magicoder-OSS-Instruct-75K" "$MAX_SAMPLES" "data/pilot"
bash scripts/11_pilot_eval_base.sh "$BASE_MODEL" "results/pilot/base_probe_eval.json"
bash scripts/12_pilot_train_20m.sh "$BASE_MODEL" "data/pilot/mlx" "outputs/pilot_lora_qwen35_08b" "$ITERS"
bash scripts/13_pilot_eval_tuned.sh "$BASE_MODEL" "outputs/pilot_lora_qwen35_08b" "results/pilot/tuned_probe_eval.json"
bash scripts/14_pilot_compare.sh "results/pilot/base_probe_eval.json" "results/pilot/tuned_probe_eval.json"
