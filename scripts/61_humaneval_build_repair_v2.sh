#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/humaneval_repair_v2}"

mkdir -p "$OUT_DIR/raw" "$OUT_DIR/mlx"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/humaneval_evo/grow_single_16_summary.json \
  --base-samples-file results/humaneval_evo/grow_single_16.jsonl \
  --improved-summary-file results/humaneval_evo/grow_evo_16_summary.json \
  --improved-samples-file results/humaneval_evo/grow_evo_16.jsonl \
  --output-file "$OUT_DIR/raw/repair_0_15.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/humaneval_selftrain/base_holdout_single_summary.json \
  --base-samples-file results/humaneval_selftrain/base_holdout_single.jsonl \
  --improved-summary-file results/humaneval_evo/grow_evo_16_23_summary.json \
  --improved-samples-file results/humaneval_evo/grow_evo_16_23.jsonl \
  --output-file "$OUT_DIR/raw/repair_16_23.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.export_humaneval_repair_pairs \
  --base-summary-file results/humaneval_selftrain_v3/base_holdout_single_summary.json \
  --base-samples-file results/humaneval_selftrain_v3/base_holdout_single.jsonl \
  --improved-summary-file results/humaneval_repair_v1/base_evo_40_47_summary.json \
  --improved-samples-file results/humaneval_repair_v1/base_evo_40_47.jsonl \
  --output-file "$OUT_DIR/raw/repair_40_47.jsonl" \
  --min-delta 1

python3 -m finetuneqwen.merge_jsonl_files \
  --inputs \
    "$OUT_DIR/raw/repair_0_15.jsonl" \
    "$OUT_DIR/raw/repair_16_23.jsonl" \
    "$OUT_DIR/raw/repair_40_47.jsonl" \
  --output "$OUT_DIR/raw/repair_merged.jsonl"

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$OUT_DIR/raw/repair_merged.jsonl" \
  --rehearsal-file data/biolora6g/processed/train.jsonl \
  --out-dir "$OUT_DIR/mlx" \
  --rehearsal-samples 80
