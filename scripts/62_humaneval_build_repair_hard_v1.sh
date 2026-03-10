#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/humaneval_repair_hard_v1}"

mkdir -p "$OUT_DIR/raw" "$OUT_DIR/mlx"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.filter_repair_pairs \
  --input-file data/humaneval_repair_v2/raw/repair_merged.jsonl \
  --output-file "$OUT_DIR/raw/hard_repairs.jsonl" \
  --min-delta 3 \
  --max-base-passed 1

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$OUT_DIR/raw/hard_repairs.jsonl" \
  --rehearsal-file data/biolora6g/processed/train.jsonl \
  --out-dir "$OUT_DIR/mlx" \
  --rehearsal-samples 80
