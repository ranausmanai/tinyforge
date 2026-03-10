# Failure-Driven BioLoRA (Run 1)

Model: `models/mlx-q4-qwen35-08b`
Teacher: `qwen2.5-coder:14b` (Ollama)
Task slice: first 8 probe tasks

## Pipeline outcome

1. Base evaluation:
- task pass: `0.250` (2/8)
- test pass: `0.417` (10/24)

2. Failure bank:
- failures collected: `6`
- teacher verified fixes: `6/6` (100%)
- training rows: `6` (mlx split: train=5, valid=1)

3. Failure-only fine-tune (LoRA):
- peak memory: `1.641 GB`
- final train loss: `0.655`
- final val loss: `1.128`

4. Post-train evaluation:
- task pass: `0.125` (1/8)
- test pass: `0.417` (10/24)

5. Quality gate:
- decision: `reject`
- reason: task delta `-0.125`

## Interpretation

- The low-memory objective succeeded.
- Failure-only dataset was too tiny and overfit-prone.
- Verified fixes alone are not enough; next run needs regularization/mixing.
