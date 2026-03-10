#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/humaneval_selftrain_v2}"

mkdir -p "$OUT_DIR/raw" "$OUT_DIR/mlx"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_evo/grow_evo_16_summary.json \
  --eval-file results/humaneval_evo/grow_evo_16_eval_results.json \
  --samples-file results/humaneval_evo/grow_evo_16.jsonl \
  --output-file "$OUT_DIR/raw/evo_0_15_hidden_plus.jsonl" \
  --filter-mode hidden_plus_pass

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_selftrain/base_holdout_single_summary.json \
  --eval-file results/humaneval_selftrain/base_holdout_single_eval_results.json \
  --samples-file results/humaneval_selftrain/base_holdout_single.jsonl \
  --output-file "$OUT_DIR/raw/single_16_31_hidden_plus.jsonl" \
  --filter-mode hidden_plus_pass

python3 -m finetuneqwen.merge_jsonl_files \
  --inputs \
    "$OUT_DIR/raw/evo_0_15_hidden_plus.jsonl" \
    "$OUT_DIR/raw/single_16_31_hidden_plus.jsonl" \
  --output "$OUT_DIR/raw/merged_hidden_plus.jsonl"

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$OUT_DIR/raw/merged_hidden_plus.jsonl" \
  --rehearsal-file data/biolora6g/processed/train.jsonl \
  --out-dir "$OUT_DIR/mlx" \
  --rehearsal-samples 80
