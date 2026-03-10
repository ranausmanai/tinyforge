# HumanEval Self-Train V3

## Setup

- Base weights: `models/mlx-q4-qwen35-08b`
- Starting adapter: `outputs/biolora6g/grow`
- New adapter: `outputs/humaneval_selftrain_v3/adapter`
- Self-train mix:
  - 15 unique solved HumanEval rows
  - 80 rehearsal rows
- Training config: `configs/biolora6g/humaneval_selftrain_v3_qwen35_08b.yaml`
- Peak memory during training: about `6.5 GB`

## Fresh Holdout (`40-47`)

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow adapter | 16 / 50 | 2 / 8 | 2 / 8 |
| self-train v3 | 16 / 50 | 2 / 8 | 2 / 8 |

## Takeaway

- The v3 adapter still does not show transfer on a fresh slice.
- Low-RAM adapter training is stable on this machine.
- The strong result remains the system-level gain from evolutionary decoding, not permanent weight improvement from self-distillation.
