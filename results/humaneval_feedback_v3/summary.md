# Feedback And Generalization Follow-Up

## Slice

HumanEval `72-79`

## Compared Methods

| setup | public tests | hidden HumanEval base | hidden HumanEval+ |
|---|---:|---:|---:|
| repair-hard-v1 evolutionary | 48 / 70 | 3 / 8 | 3 / 8 |
| repair-hard + failed-example feedback | 57 / 70 | 3 / 8 | 2 / 8 |
| repair-hard + feedback + generalization rewrite | 53 / 70 | 3 / 8 | 3 / 8 |

## Interpretation

- failed-example feedback strongly improves visible public-test performance
- feedback alone can overfit public tests and lose hidden HumanEval+
- adding a final generalization rewrite recovers hidden HumanEval+ while keeping a higher public score than the earlier repair-hard baseline

## Current Best Reading

For the hard unseen slice `72-79`, the strongest balanced variant is:

- repair-hard adapter
- failed-example feedback during mutation
- final generalization rewrite before accepting a public-perfect solution

This variant improves public coverage from `48 / 70` to `53 / 70` while preserving `3 / 8` hidden HumanEval+.
