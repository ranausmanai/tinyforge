#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/humaneval_selftrain_v3}"

mkdir -p "$OUT_DIR/raw" "$OUT_DIR/mlx"
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_evo/grow_evo_16_summary.json \
  --eval-file results/humaneval_evo/grow_evo_16_eval_results.json \
  --samples-file results/humaneval_evo/grow_evo_16.jsonl \
  --output-file "$OUT_DIR/raw/evo_0_15_public_full.jsonl" \
  --filter-mode public_full_pass

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_evo/grow_evo_16_23_summary.json \
  --eval-file results/humaneval_evo/grow_evo_16_23_eval_results.json \
  --samples-file results/humaneval_evo/grow_evo_16_23.jsonl \
  --output-file "$OUT_DIR/raw/evo_16_23_public_full.jsonl" \
  --filter-mode public_full_pass

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_selftrain/base_holdout_single_summary.json \
  --eval-file results/humaneval_selftrain/base_holdout_single_eval_results.json \
  --samples-file results/humaneval_selftrain/base_holdout_single.jsonl \
  --output-file "$OUT_DIR/raw/single_16_31_hidden_plus.jsonl" \
  --filter-mode hidden_plus_pass

python3 -m finetuneqwen.export_humaneval_selftrain \
  --summary-file results/humaneval_selftrain_v2/base_holdout_single_summary.json \
  --eval-file results/humaneval_selftrain_v2/base_holdout_single_eval_results.json \
  --samples-file results/humaneval_selftrain_v2/base_holdout_single.jsonl \
  --output-file "$OUT_DIR/raw/single_32_39_hidden_plus.jsonl" \
  --filter-mode hidden_plus_pass

python3 -m finetuneqwen.merge_jsonl_files \
  --inputs \
    "$OUT_DIR/raw/evo_0_15_public_full.jsonl" \
    "$OUT_DIR/raw/evo_16_23_public_full.jsonl" \
    "$OUT_DIR/raw/single_16_31_hidden_plus.jsonl" \
    "$OUT_DIR/raw/single_32_39_hidden_plus.jsonl" \
  --output "$OUT_DIR/raw/merged_unique.jsonl"

python3 -m finetuneqwen.mix_failure_with_rehearsal \
  --fixes-file "$OUT_DIR/raw/merged_unique.jsonl" \
  --rehearsal-file data/biolora6g/processed/train.jsonl \
  --out-dir "$OUT_DIR/mlx" \
  --rehearsal-samples 80
