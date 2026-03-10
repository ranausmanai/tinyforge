# HumanEval Repair Adapter V2

## Setup

- Base weights: `models/mlx-q4-qwen35-08b`
- Starting adapter: `outputs/biolora6g/grow`
- Repair adapter: `outputs/humaneval_repair_v2/adapter`
- Training data:
  - 17 repair pairs
  - 80 rehearsal rows
- Training config: `configs/biolora6g/humaneval_repair_v2_qwen35_08b.yaml`
- Peak training memory: about `13.6 GB`

## Fresh Slice (`48-55`)

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 140 / 244 | 6 / 8 | 6 / 8 |
| repair-v2 single-pass | 140 / 244 | 6 / 8 | 6 / 8 |
| grow evolutionary | 144 / 244 | 7 / 8 | 6 / 8 |
| repair-v2 evolutionary | 144 / 244 | 7 / 8 | 6 / 8 |

## Takeaway

- The broader repair-v2 mix did not improve this easier fresh slice.
- The repair idea still looks real because repair-v1 improved a harder fresh slice (`40-47`).
- Current evidence suggests repair training helps most on harder tasks where the base adapter is not already near saturation.
