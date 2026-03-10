# Repair-Tuned Tiny Coding Model: Release Candidate

## What This Is

This project improves a tiny local coding model in two layers:

1. A low-RAM LoRA adapter on top of `Qwen3.5-0.8B`
2. An evolutionary decoding loop that generates, tests, keeps the best, and mutates

The newest useful finding is:

- training on **code repair behavior** works better than training only on final correct answers

In plain language:

- old training: "here is the problem, here is the right code"
- new training: "here is the problem, here is a weak answer, now fix it"

## Recommended Release Artifact

- Base model: `models/mlx-q4-qwen35-08b`
- Starting adapter: `outputs/biolora6g/grow`
- Recommended repair adapter: `outputs/humaneval_repair_v1/adapter`

Why `repair_v1`:

- it is the first adapter with a clear fresh-slice gain
- `repair_v2` broadened the repair data, but came out neutral on the easier `48-55` slice

## Strongest Result

Fresh HumanEval slice `40-47`:

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 16 / 50 | 2 / 8 | 2 / 8 |
| repair-v1 single-pass | 28 / 50 | 4 / 8 | 4 / 8 |
| grow evolutionary | 42 / 50 | 6 / 8 | 5 / 8 |
| repair-v1 evolutionary | 44 / 50 | 7 / 8 | 6 / 8 |

This is the main release claim.

## Additional Validation

Fresh HumanEval slice `48-55`:

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 140 / 244 | 6 / 8 | 6 / 8 |
| repair-v2 single-pass | 140 / 244 | 6 / 8 | 6 / 8 |
| grow evolutionary | 144 / 244 | 7 / 8 | 6 / 8 |
| repair-v2 evolutionary | 144 / 244 | 7 / 8 | 6 / 8 |

Interpretation:

- the repair effect is real on harder fresh slices
- on easier, already-solved slices, the gain may disappear

Hard unseen HumanEval slice `72-79`:

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| grow single-pass | 28 / 70 | 0 / 8 | 0 / 8 |
| repair-hard-v1 single-pass | 29 / 70 | 1 / 8 | 1 / 8 |
| grow evolutionary | 43 / 70 | 1 / 8 | 0 / 8 |
| repair-hard-v1 evolutionary | 48 / 70 | 3 / 8 | 3 / 8 |
| repair-hard + failed-example feedback | 57 / 70 | 3 / 8 | 2 / 8 |
| repair-hard + feedback + generalization rewrite | 53 / 70 | 3 / 8 | 3 / 8 |

Interpretation:

- this was the hardest unseen slice we probed ahead of time
- hard-focused repair training helped most when paired with evolutionary decoding
- failed-example feedback raised public coverage further, but by itself overfit the visible tests
- adding a final generalization rewrite preserved `3 / 8` hidden HumanEval+ while raising public coverage from `48 / 70` to `53 / 70`
- this is the strongest follow-up result after `repair_v1`, but it is still a slice result, not a full-benchmark claim

## Resource Envelope

This was run on a MacBook Air M4 with 24 GB RAM.

Safety constraints used:

- one heavy process at a time
- capped threads
- slice-only hidden evaluation

Observed training peaks:

- final-answer self-train runs: about `6.5 GB`
- repair-adapter runs: about `12.7 GB` to `13.6 GB`

## Key Files

- Evolution runner: `scripts/50_humaneval_evo.sh`
- Slice hidden evaluator: `src/finetuneqwen/evaluate_humaneval_slice.py`
- Repair pair exporter: `src/finetuneqwen/export_humaneval_repair_pairs.py`
- Repair-v1 data build: `scripts/60_humaneval_build_repair_v1.sh`
- Repair-v1 config: `configs/biolora6g/humaneval_repair_v1_qwen35_08b.yaml`
- Repair-v1 summary: `results/humaneval_repair_v1/summary.md`
- Hard-slice follow-up summary: `results/humaneval_repair_hard_v1/summary.md`
- Feedback/generalization follow-up: `results/humaneval_feedback_v3/summary.md`

## Honest Release Wording

Recommended wording:

> We improved a tiny local coding model by combining low-RAM LoRA fine-tuning with evolutionary decoding. The strongest new result came from repair-oriented fine-tuning: training the model to fix weak code attempts improved both single-pass and search-time coding performance on a fresh HumanEval slice.

Avoid claiming:

- full-benchmark superiority
- general coding dominance
- stable gains on every slice

## Reproduction

Single-pass fresh-slice comparison:

```bash
bash scripts/57_humaneval_v2_holdout_compare.sh \
  models/mlx-q4-qwen35-08b \
  outputs/biolora6g/grow \
  outputs/humaneval_repair_v1/adapter \
  results/humaneval_repair_v1 \
  40 8
```

Evolutionary fresh-slice comparison:

```bash
bash scripts/50_humaneval_evo.sh \
  models/mlx-q4-qwen35-08b \
  outputs/biolora6g/grow \
  results/humaneval_repair_v1 \
  8 40 4 3 2 0.6 1337 base_evo_40_47 1

bash scripts/50_humaneval_evo.sh \
  models/mlx-q4-qwen35-08b \
  outputs/humaneval_repair_v1/adapter \
  results/humaneval_repair_v1 \
  8 40 4 3 2 0.6 1337 repair_evo_40_47 1
```

## Bottom Line

Today’s release candidate is:

- a tiny coding model pipeline
- low-RAM trainable on a Mac
- materially improved by repair-oriented fine-tuning
- further improved by evolutionary decoding
