# Hard-Slice Repair Follow-Up

## Slice

HumanEval `72-79`

This slice was chosen after a public-only probe showed it was the hardest upcoming unseen slice among:

- `56-63`: `38 / 58` public
- `64-71`: `41 / 78` public
- `72-79`: `28 / 70` public

## Single-Pass Comparison

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 28 / 70 | 0 / 8 | 0 / 8 |
| repair-hard-v1 single-pass | 29 / 70 | 1 / 8 | 1 / 8 |

## Evolutionary Comparison

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow evolutionary | 43 / 70 | 1 / 8 | 0 / 8 |
| repair-hard-v1 evolutionary | 48 / 70 | 3 / 8 | 3 / 8 |

## Interpretation

This is the strongest evidence so far that hard-focused repair training transfers to harder unseen tasks.

Key points:

- single-pass improved slightly on the hardest slice
- evolutionary decoding improved more strongly with the repair-hard adapter
- hidden HumanEval+ improved from `0 / 8` to `3 / 8`

This does **not** prove a universal improvement across all slices, but it is a meaningful new result on the toughest unseen slice tested so far.
