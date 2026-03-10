#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  tinyforge demo
#
#  A tiny model teaching itself to code better.
#  Run this, then screen-record your terminal.
#
#  Quick demo (~10-15 min):
#    bash demo.sh
#
#  Full run (~45-60 min):
#    bash demo.sh full
# ─────────────────────────────────────────────────────────────

set -e

MODEL="models/mlx-q4-qwen35-08b"
ADAPTER="outputs/biolora6g/grow"
OUTPUT="outputs/tinyforge_demo"

# Clean previous demo output
rm -rf "$OUTPUT"

if [ "$1" = "full" ]; then
    echo "Running full tinyforge (20 tasks)..."
    python -m finetuneqwen.tinyforge.cli \
        --model "$MODEL" \
        --adapter "$ADAPTER" \
        --output-dir "$OUTPUT"
else
    echo "Running quick tinyforge demo (5 tasks)..."
    python -m finetuneqwen.tinyforge.cli \
        --model "$MODEL" \
        --adapter "$ADAPTER" \
        --output-dir "$OUTPUT" \
        --quick
fi
