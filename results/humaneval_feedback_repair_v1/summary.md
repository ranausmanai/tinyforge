# Overnight Feedback-Repair Distillation

## Training

- Repair rows distilled from strongest feedback runs: `11`
- Mixed training dataset: `91` rows (`82` train / `9` valid)
- Resume adapter: `outputs/humaneval_repair_hard_v1/adapter/adapters.safetensors`
- Peak memory: about `10.6 GB`
- Validation loss: `1.304 -> 0.740` over `40` iterations

## Fresh Holdout Slice

Holdout slice: `56-63`

### Single-pass

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| repair-hard-v1 single-pass | 35 / 58 | 4 / 8 | 4 / 8 |
| feedback-repair-v1 single-pass | 32 / 58 | 3 / 8 | 3 / 8 |

### Feedback Runtime Loop

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| repair-hard-v1 + feedback | 42 / 58 | 4 / 8 | 4 / 8 |
| feedback-repair-v1 + feedback | 47 / 58 | 5 / 8 | 5 / 8 |

## Main Finding

The new distilled adapter did **not** improve one-shot coding, but it **did** improve when paired with the feedback runtime loop.

This means the overnight distillation learned behavior that helps the runtime repair process more than plain single-pass generation.

## Concrete Gain

The new adapter added one new hidden-plus pass on the fresh holdout slice:

- `HumanEval/59` became hidden-plus pass under the feedback loop

