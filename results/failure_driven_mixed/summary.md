# Failure-Driven BioLoRA (Run 2: Mixed rehearsal)

Model: `models/mlx-q4-qwen35-08b`
Train data: 6 verified failure fixes + 30 rehearsal rows (total 36)
Eval: first 8 probe tasks

## Metrics

- Base task pass: `0.250` (2/8)
- Tuned task pass: `0.250` (2/8)
- Task delta: `+0.000`

- Base test pass: `0.417` (10/24)
- Tuned test pass: `0.458` (11/24)
- Test delta: `+0.042`

- Peak memory: `1.607 GB`
- Quality gate: `keep`

## Task-level changes

- Improved: `two_sum_indices`
- Regressed: `is_anagram`
