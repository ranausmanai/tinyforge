# HumanEval Evolutionary Decoding Check

This run compares the same fine-tuned adapter on the same first 16 HumanEval tasks:

- single-pass decoding
- evolutionary decoding (`population=4`, `generations=3`, `elites=2`, `temperature=0.6`, `seed=1337`)

## Model

- Base weights: `models/mlx-q4-qwen35-08b`
- Adapter: `outputs/biolora6g/grow`

## Results on selected 16-task slice

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| single-pass | 12 / 63 | 3 / 16 | 3 / 16 |
| evolutionary | 39 / 63 | 7 / 16 | 6 / 16 |

## Notable recovered tasks

- `HumanEval/0`: `0/7 -> 7/7` public
- `HumanEval/3`: `0/6 -> 6/6` public
- `HumanEval/7`: `0/4 -> 4/4` public
- `HumanEval/15`: `0/3 -> 3/3` public

## Interpretation

- This is a real gain on a larger benchmark slice, not just the earlier toy probe set.
- Hidden-test gain on the selected slice is:
  - `3/16 -> 6/16` on HumanEval+
  - `3/16 -> 7/16` on HumanEval base tests
- This is still a subset result, not a full 164-task claim.

## Second Slice Check (`16-23`)

Using the same grow adapter on tasks `16-23`:

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| single-pass | 12 / 35 | 2 / 8 | 2 / 8 |
| evolutionary | 17 / 35 | 3 / 8 | 2 / 8 |

- This second slice reproduces the public/base-test gain, though not an extra HumanEval+ gain.
- The clearest recovered public task was:
  - `HumanEval/22`: `0/3 -> 3/3`
