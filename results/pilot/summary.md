| Run | Model | Adapter | Task Pass | Test Pass | Notes |
|---|---|---|---:|---:|---|
| baseline | Qwen/Qwen3.5-0.8B | none | 0.500 (6/12) | 0.694 (25/36) | pilot probe suite |
| pilot-v1 | Qwen/Qwen3.5-0.8B | outputs/pilot_lora_qwen35_08b_v2 | 0.417 (5/12) | 0.639 (23/36) | 80 iters, 2850 train rows, max_seq_len=512 |

Changed tasks:
- improved: `first_unique_char`, `valid_parentheses`
- regressed: `merge_intervals`, `two_sum_indices`, `rotate_right`
