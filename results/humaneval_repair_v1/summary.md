# HumanEval Repair Adapter V1

## Setup

- Base weights: `models/mlx-q4-qwen35-08b`
- Starting adapter: `outputs/biolora6g/grow`
- Repair adapter: `outputs/humaneval_repair_v1/adapter`
- Training data:
  - 13 repair pairs built from tasks where evolutionary decoding beat a weaker run
  - 80 rehearsal rows
- Training config: `configs/biolora6g/humaneval_repair_v1_qwen35_08b.yaml`
- Peak training memory: about `12.7 GB`

## Fresh Slice (`40-47`)

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 16 / 50 | 2 / 8 | 2 / 8 |
| repair adapter single-pass | 28 / 50 | 4 / 8 | 4 / 8 |
| grow evolutionary | 42 / 50 | 6 / 8 | 5 / 8 |
| repair adapter evolutionary | 44 / 50 | 7 / 8 | 6 / 8 |

## Notable effects

- Single-pass gains from repair training:
  - `HumanEval/40`: `0/9 -> 9/9`
  - `HumanEval/43`: `6/9 -> 9/9`
- Evolutionary gains over the grow adapter:
  - `HumanEval/41`: `0/5 -> 5/5`
  - `HumanEval/43`: `6/9 -> 9/9`
- Regression to watch:
  - `HumanEval/44`: `12/12 -> 6/12` under evolutionary decoding

## Takeaway

- This is the first clean transfer result from a new adapter on a fresh slice.
- Training on repair behavior works better than training only on final correct answers.
- The best current system is:
  - small low-RAM adapter
  - plus evolutionary decoding
  - with repair-oriented fine-tuning
