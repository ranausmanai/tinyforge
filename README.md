# tinyforge

**A tiny model that teaches itself to code better. On your laptop. No cloud. No teacher model. No human feedback.**

We discovered that a 0.8B parameter model can meaningfully improve at coding by learning from its own test failures — using only 6GB of RAM on a MacBook Air.

```bash
pip install -e .
tinyforge --model models/mlx-q4-qwen35-08b --quick
```

## What this actually does

The model tries to solve coding problems. It fails. It sees *exactly* what failed (which test, what input, what it expected vs what it got). It tries again. When it finds a better solution, we extract the weak-to-strong pair and train the model on it.

```
model writes code
    -> tests catch bugs
    -> model sees the failures
    -> model writes better code
    -> extract (broken version, fixed version) pairs
    -> train on those pairs
    -> model is permanently better
    -> repeat
```

This is self-play for code. The "game" is passing tests.

## Key results

All results are on **fresh holdout slices** the model never saw during training.

### The repair training effect

Fresh HumanEval slice 40-47:

| Setup | Public tests | Hidden HumanEval+ |
|---|---:|---:|
| Base model, single-pass | 16/50 | 2/8 |
| Repair-trained, single-pass | 28/50 | 4/8 |
| Base model + evolutionary search | 42/50 | 5/8 |
| Repair-trained + evolutionary search | 44/50 | 6/8 |

**Single-pass improved 75%** (16 to 28) just from training on 13 self-generated repair pairs.

### The feedback loop effect

Fresh HumanEval slice 56-63 (overnight run):

| Setup | Public tests | Hidden HumanEval+ |
|---|---:|---:|
| Base adapter + feedback loop | 42/58 | 4/8 |
| Repair-trained + feedback loop | 47/58 | 5/8 |

The trained model doesn't just write better code — it becomes a **better participant in the repair loop**. It learns how to fix code when told what's wrong.

### Hard problems (slice 72-79)

| Setup | Public tests | Hidden HumanEval+ |
|---|---:|---:|
| Base model, single-pass | 28/70 | 0/8 |
| Repair-trained + search + feedback | 53/70 | 3/8 |

From 0/8 to 3/8 on the hardest unseen problems. Not magic. But real.

## What we discovered

1. **A tiny model can be fine-tuned on a laptop.** QLoRA + LoRA rank 4 on a 4-bit quantized Qwen3.5-0.8B. Peak memory: 6.5-13GB depending on the training phase. Runs on a MacBook Air M4 with 24GB RAM.

2. **Repair training beats final-answer training.** Training on "here's broken code, here's the fix" works better than training on "here's the problem, here's the answer." Small models don't have capacity to memorize solutions, but they CAN learn the pattern of fixing.

3. **Evolutionary search gives the biggest jump.** Generate multiple attempts, test them, keep the best, mutate using failure feedback. This is where most of the gains come from.

4. **Failed-test feedback is valuable.** When the model sees `input=[15] expected='FizzBuzz' got='Fizz'`, it improves more than when it just sees `3/6 tests passed`. Specific failure evidence helps.

5. **The model learns to be a better repair partner.** The biggest overnight finding: the trained model doesn't necessarily write better code on its own, but it writes much better code *inside the feedback loop*. It learned how to respond to test failures.

6. **Some obvious things don't help.** Wider search, colder sampling, extra generalization steps, some self-distillation recipes — we tried them, they didn't reliably improve results. More compute is not automatically useful.

## Honest limitations

- This is **not** a magic one-shot model. The gains come from the system (model + search + feedback), not from the model alone.
- Tested on HumanEval slices, not full benchmarks. Results are real but scoped.
- Transfer is stronger on harder problems and weaker on easy ones (where the base model is already decent).
- A 0.8B model will never match GPT-4. That's not the point.

## Quick start

### Requirements

- macOS with Apple Silicon (M1/M2/M3/M4)
- 8GB+ RAM (16GB+ recommended)
- Python 3.10+

### Install

```bash
git clone https://github.com/ranausmanai/tinyforge.git
cd tinyforge
pip install -e .
pip install mlx-lm pyyaml
```

### Download a base model

```bash
# Quantized Qwen3.5-0.8B (smallest, ~400MB)
python -c "from mlx_lm import load; load('mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit')"
```

Or use the model we trained on:

```bash
python -m mlx_lm.convert \
  --hf-path Qwen/Qwen3.5-0.8B \
  --mlx-path models/mlx-q4-qwen35-08b \
  -q --q-bits 4
```

### Run the demo

```bash
# Quick demo (~5-10 minutes, 5 tasks)
tinyforge --model models/mlx-q4-qwen35-08b --quick

# Full run (~45-60 minutes, 20 tasks)
tinyforge --model models/mlx-q4-qwen35-08b
```

The demo shows:
1. The model failing at coding tasks (with the actual broken code)
2. Evolutionary search finding better solutions generation by generation
3. Repair pair extraction (weak code -> strong code)
4. Training on self-generated data
5. Before/after comparison

### Use with your own adapter

```bash
tinyforge --model models/mlx-q4-qwen35-08b --adapter outputs/biolora6g/grow
```

## How it works (technical)

### The evolutionary loop

For each coding task:

1. **Seed**: Generate `population_size` candidate solutions
2. **Evaluate**: Run each candidate against test cases in a sandboxed subprocess
3. **Select**: Keep the top `elites` unique solutions
4. **Mutate**: Generate new candidates using failure feedback from the best parents
5. **Repeat** for `generations` rounds
6. Return the best solution found

### Repair pair extraction

After evolution, we have candidates of varying quality for each task. We pair weak solutions with strong ones:

```
Weak (3/6 tests):                    Strong (6/6 tests):
def fizzbuzz(n):                     def fizzbuzz(n):
    if n % 3 == 0: return "Fizz"         if n % 15 == 0: return "FizzBuzz"
    if n % 5 == 0: return "Buzz"         if n % 3 == 0: return "Fizz"
    return str(n)                        if n % 5 == 0: return "Buzz"
                                         return str(n)
```

The training prompt includes the weak code + test failures. The training target is the strong code. The model learns: "when you see this kind of failure, fix it like this."

### Training

- **Method**: MLX LoRA (4-bit quantized base + low-rank adapters)
- **LoRA rank**: 4 (extremely small — adds minimal parameters)
- **Optimizer**: Adafactor (memory-efficient)
- **Data**: Self-generated repair pairs mixed with rehearsal data (to prevent forgetting)
- **Iterations**: 40 (takes ~2-3 minutes)
- **Peak memory**: 6.5-13GB depending on sequence length

### Verification

Three built-in task types with automatic verification:

- **Code**: Execute in sandboxed subprocess, check against test cases
- **JSON**: Parse + validate schema + check field values
- **Text**: Rule-based checks (length, contains, regex, etc.)

## Custom tasks

Create a JSONL file with your own tasks:

```jsonl
{"id": "add", "type": "code", "prompt": "Write a function add(a, b) that returns the sum", "entry_point": "add", "tests": [{"input": [1, 2], "expected": 3}, {"input": [-1, 1], "expected": 0}]}
```

```bash
tinyforge --model my-model --tasks my_tasks.jsonl
```

See `examples/` for more task formats (code, JSON, text).

## Project structure

```
src/finetuneqwen/
  tinyforge/              # The self-improvement engine
    cli.py                # Main CLI
    evolve.py             # Evolutionary search
    verify.py             # Test verification (code/json/text)
    extract.py            # Repair pair extraction
    builtin_tasks.py      # 20 built-in coding problems
    task.py               # Task definition

  # Original research pipeline
  humaneval_evolutionary_eval.py   # HumanEval-specific evolutionary eval
  export_humaneval_repair_pairs.py # HumanEval repair data extraction
  train_qlora.py                   # PyTorch QLoRA training
  prepare_data.py                  # Dataset preparation

configs/                  # MLX training configs for each experiment
scripts/                  # Shell scripts for each experiment step
data/                     # Training data (repair pairs, rehearsal)
examples/                 # Example task files
results/                  # Evaluation summaries (in .gitignore)
```

## Reproduce our results

### Best result (repair-v1, slice 40-47)

```bash
# Run evolutionary search with base adapter
bash scripts/50_humaneval_evo.sh \
  models/mlx-q4-qwen35-08b \
  outputs/biolora6g/grow \
  results/humaneval_repair_v1 \
  8 40 4 3 2 0.6 1337 base_evo_40_47 1

# Run with repair adapter
bash scripts/50_humaneval_evo.sh \
  models/mlx-q4-qwen35-08b \
  outputs/humaneval_repair_v1/adapter \
  results/humaneval_repair_v1 \
  8 40 4 3 2 0.6 1337 repair_evo_40_47 1
```

### Build repair training data

```bash
bash scripts/60_humaneval_build_repair_v1.sh
```

### Train repair adapter

```bash
python -m mlx_lm.lora \
  --model models/mlx-q4-qwen35-08b \
  --data data/humaneval_repair_v1/mlx \
  --config configs/biolora6g/humaneval_repair_v1_qwen35_08b.yaml \
  --adapter-path outputs/humaneval_repair_v1/adapter \
  --resume-adapter-file outputs/biolora6g/grow/adapters.safetensors
```

## Why this matters

If a 0.8B model can teach itself to code better on a laptop with 6GB RAM — what happens when you run this technique on a 7B model? A 70B model? With a real GPU cluster?

The technique is the contribution, not the model size. Self-play works for Go (AlphaGo). Self-play works for math (AlphaProof). We're showing it works for code, on hardware anyone can afford.

## Resource envelope

| Phase | Peak memory | Time (MacBook Air M4) |
|---|---|---|
| Evolutionary search (8 tasks) | ~4GB | ~10 min |
| Repair pair extraction | ~100MB | seconds |
| LoRA training (40 iters) | 6.5-13GB | ~3 min |
| Full tinyforge demo (5 tasks) | ~10GB | ~8 min |

## License

MIT

## Citation

If you use this technique in your work:

```
@misc{tinyforge2025,
  title={tinyforge: Self-improving tiny language models through test-driven repair training},
  author={Usman Muhammad},
  year={2025},
  url={https://github.com/ranausmanai/tinyforge}
}
```
