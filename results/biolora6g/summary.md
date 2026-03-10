# BioLoRA-6G Qwen3.5-0.8B

Model: `Qwen/Qwen3.5-0.8B` converted to 4-bit MLX (`models/mlx-q4-qwen35-08b`)
Dataset: 800 Python-focused samples (Magicoder streaming subset)
Eval: 4 fixed probe tasks (`sum_even_numbers`, `first_unique_char`, `is_anagram`, `binary_search_first`)

| Phase | Adapter | Peak Memory (GB) | Train Loss (final) | Val Loss (final) | Task Pass (base->tuned) | Test Pass (base->tuned) |
|---|---|---:|---:|---:|---:|---:|
| seed | outputs/biolora6g/seed | 1.204 | 1.480 | 1.892 | 0.500 -> 0.500 | 0.583 -> 0.583 |
| grow | outputs/biolora6g/grow | 1.548 | 1.636 | 1.815 | 0.500 -> 0.500 | 0.583 -> 0.583 |
| mutation_stable | outputs/biolora6g/mutation_stable | 1.548 | 1.519 | 1.709 | 0.500 -> 0.500 | 0.583 -> 0.583 |
| mutation_capacity | outputs/biolora6g/mutation_capacity | 1.548 | 1.502 | 1.699 | 0.500 -> 0.500 | 0.583 -> 0.583 |

Notes:
- Memory target (4-6 GB) was comfortably satisfied in all phases.
- Adapter weights changed across phases (different SHA256 hashes), but this probe slice showed no quality delta.
