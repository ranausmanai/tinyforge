"""tinyforge: a model that teaches itself by learning from its own mistakes.

    tinyforge --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit
"""

import argparse
import json
import os
import random
import subprocess
import sys
from typing import List


# ── Terminal formatting ──────────────────────────────────────────────────

DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"
RESET = "\033[0m"
CLEAR_LINE = "\r\033[K"


def _banner():
    print()
    print(f"  {BOLD}tinyforge{RESET}")
    print(f"  {DIM}a model that teaches itself{RESET}")
    print()


def _divider(label=""):
    if label:
        print(f"\n  {DIM}{'─' * 4}{RESET} {BOLD}{label}{RESET} {DIM}{'─' * (40 - len(label))}{RESET}")
    else:
        print(f"  {DIM}{'─' * 50}{RESET}")


def _show_code(code: str, max_lines: int = 12):
    """Print code with indentation, truncated if too long."""
    lines = code.strip().splitlines()
    for line in lines[:max_lines]:
        print(f"    {DIM}|{RESET} {line}")
    if len(lines) > max_lines:
        print(f"    {DIM}| ... ({len(lines) - max_lines} more lines){RESET}")


def _show_test_result(passed: int, total: int, feedback: list):
    if passed == total:
        print(f"    {GREEN}PASS {passed}/{total}{RESET}")
    else:
        print(f"    {RED}FAIL {passed}/{total}{RESET}")
        for line in feedback[:2]:
            print(f"    {DIM}{line}{RESET}")


def _bar(passed: int, total: int, width: int = 30) -> str:
    if total == 0:
        return ""
    filled = int(width * passed / total)
    bar = "#" * filled + "." * (width - filled)
    color = GREEN if passed == total else YELLOW if passed > total // 2 else RED
    return f"{color}{bar}{RESET} {passed}/{total}"


def _write_jsonl(path: str, rows: List):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ── Core pipeline ────────────────────────────────────────────────────────

def cmd_run(args):
    import mlx.core as mx
    from mlx_lm import load

    from finetuneqwen.tinyforge.builtin_tasks import get_builtin_tasks
    from finetuneqwen.tinyforge.evolve import _key, evolve_task
    from finetuneqwen.tinyforge.extract import extract_repair_pairs
    from finetuneqwen.tinyforge.task import load_tasks

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Load tasks
    if args.tasks:
        tasks = load_tasks(args.tasks)
        tasks_path = args.tasks
    else:
        tasks = get_builtin_tasks("coding")
        tasks_path = os.path.join(output_dir, "tasks.jsonl")
        _save_tasks(tasks, tasks_path)

    # Quick mode: pick 5 tasks that are interesting to watch
    if args.quick:
        quick_ids = {"fizzbuzz", "valid_parens", "caesar_cipher", "roman_to_int", "spiral_order"}
        tasks = [t for t in tasks if t.id in quick_ids]

    _banner()
    print(f"  {DIM}model{RESET}  {args.model}")
    if args.adapter:
        print(f"  {DIM}adapter{RESET} {args.adapter}")
    print(f"  {DIM}tasks{RESET}  {len(tasks)} coding problems")
    print(f"  {DIM}search{RESET} population={args.population} generations={args.generations}")

    mx.random.seed(args.seed)
    adapter_path = args.adapter or None

    print(f"\n  {DIM}Loading model...{RESET}", end="", flush=True)
    model, tokenizer = load(args.model, adapter_path=adapter_path)
    print(f"{CLEAR_LINE}  {DIM}Model loaded.{RESET}")

    # ── STEP 1: BASELINE ──
    _divider("BEFORE (single-pass)")

    baseline_passed = 0
    baseline_total = 0
    baseline_details = []
    shown_before = []

    for i, task in enumerate(tasks, 1):
        best, _ = evolve_task(
            model, tokenizer, task,
            population_size=1, generations=1, elites=1,
            max_tokens=args.max_tokens, temperature=0.3,
        )
        baseline_passed += best.passed
        baseline_total += best.total
        baseline_details.append((task, best))

        # Show actual code for first 3 failures
        if best.passed < best.total and len(shown_before) < 3:
            shown_before.append((task, best))
            print(f"\n  {BOLD}{task.id}{RESET} {DIM}— {task.prompt[:60]}...{RESET}")
            _show_code(best.output)
            _show_test_result(best.passed, best.total, best.feedback)
        else:
            status = f"{GREEN}PASS{RESET}" if best.passed == best.total else f"{RED}{best.passed}/{best.total}{RESET}"
            print(f"  {task.id}: {status}", end="  ")
            if i % 4 == 0:
                print()

    print()
    print(f"\n  Baseline: {_bar(baseline_passed, baseline_total)}")

    # ── STEP 2: EVOLUTION ──
    _divider("SELF-IMPROVING (trying, failing, learning)")

    evo_dir = os.path.join(output_dir, "evolution")
    os.makedirs(evo_dir, exist_ok=True)
    candidates_path = os.path.join(evo_dir, "candidates.jsonl")
    open(candidates_path, "w").close()

    evo_passed = 0
    evo_total = 0

    for i, task in enumerate(tasks, 1):
        is_showcase = any(t.id == task.id for t, _ in shown_before)

        if is_showcase:
            print(f"\n  {BOLD}{task.id}{RESET}")

        best, all_cands = evolve_task(
            model, tokenizer, task,
            population_size=args.population,
            generations=args.generations,
            elites=args.elites,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )

        if is_showcase:
            # Show evolution trajectory
            by_gen = {}
            for c in all_cands:
                prev = by_gen.get(c.generation)
                if prev is None or c.passed > prev.passed:
                    by_gen[c.generation] = c
            for gen in sorted(by_gen.keys()):
                c = by_gen[gen]
                label = "seed" if gen == 0 else f"gen {gen}"
                if c.passed == c.total:
                    print(f"    {label}: {GREEN}{c.passed}/{c.total} SOLVED{RESET}")
                else:
                    fb = f" {DIM}{c.feedback[0]}{RESET}" if c.feedback else ""
                    print(f"    {label}: {YELLOW}{c.passed}/{c.total}{RESET}{fb}")

            if best.passed == best.total:
                print(f"    {GREEN}Fixed!{RESET} New code:")
                _show_code(best.output)
        else:
            status = f"{GREEN}PASS{RESET}" if best.passed == best.total else f"{YELLOW}{best.passed}/{best.total}{RESET}"
            print(f"  {task.id}: {status}", end="  ")
            if (i - len([1 for t, _ in shown_before if tasks.index(t) < i])) % 4 == 0:
                print()

        evo_passed += best.passed
        evo_total += best.total

        with open(candidates_path, "a", encoding="utf-8") as f:
            for c in all_cands:
                f.write(json.dumps({
                    "task_id": task.id, "output": c.output,
                    "passed": c.passed, "total": c.total,
                    "generation": c.generation, "source": c.source,
                    "feedback": c.feedback,
                }, ensure_ascii=False) + "\n")

    print()
    print(f"\n  After evolution: {_bar(evo_passed, evo_total)}")

    # ── STEP 3: EXTRACT REPAIR PAIRS ──
    _divider("EXTRACTING (weak -> strong pairs)")

    repairs_dir = os.path.join(output_dir, "repair_pairs")
    os.makedirs(repairs_dir, exist_ok=True)
    repairs_path = os.path.join(repairs_dir, "train.jsonl")

    pairs = extract_repair_pairs(
        tasks_path=tasks_path,
        candidates_path=candidates_path,
        output_path=repairs_path,
        min_delta=1,
    )

    if not pairs:
        print(f"\n  {YELLOW}No repair pairs — model may already be perfect.{RESET}")
        _print_results(baseline_passed, baseline_total, evo_passed, evo_total)
        return

    print(f"  {len(pairs)} pairs: the model will learn from its own mistakes")

    # ── STEP 4: TRAIN (with rehearsal to prevent forgetting) ──
    _divider("TRAINING (fine-tuning on self-generated repairs)")

    # Mix repair pairs with rehearsal data to prevent catastrophic forgetting
    rehearsal_path = _find_rehearsal_data(args.adapter)
    if rehearsal_path:
        repairs_path = _mix_with_rehearsal(repairs_path, rehearsal_path,
                                           os.path.join(output_dir, "repair_pairs"))

    trained_dir = os.path.join(output_dir, "trained")
    _do_train(
        model_path=args.model,
        adapter_path=args.adapter,
        data_path=repairs_path,
        output_dir=trained_dir,
        train_iters=args.train_iters,
        lora_rank=args.lora_rank,
    )

    # ── STEP 5: MEASURE (with feedback loop — the real product) ──
    _divider("AFTER (trained model + feedback loop)")

    improved_adapter = os.path.join(trained_dir, "adapter")
    del model
    try:
        mx.clear_cache()
    except Exception:
        pass

    model2, tokenizer2 = load(args.model, adapter_path=improved_adapter)

    improved_passed = 0
    improved_total = 0

    for i, task in enumerate(tasks, 1):
        # Test with the feedback loop (evolution), not single-pass
        # This matches the actual finding: the adapter improves search, not one-shot
        best, _ = evolve_task(
            model2, tokenizer2, task,
            population_size=args.population,
            generations=args.generations,
            elites=args.elites,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        improved_passed += best.passed
        improved_total += best.total

        is_showcase = any(t.id == task.id for t, _ in shown_before)
        if is_showcase:
            old_evo = next((b for t, b in zip(tasks, [None]*len(tasks))), None)
            # Compare against the PRE-TRAINING evolution score
            if best.passed == best.total:
                print(f"  {task.id}: {GREEN}PASS {best.passed}/{best.total}{RESET}")
            else:
                print(f"  {task.id}: {YELLOW}{best.passed}/{best.total}{RESET}")
            if best.passed == best.total:
                print(f"    {GREEN}Solved!{RESET}")
                _show_code(best.output)
        else:
            status = f"{GREEN}PASS{RESET}" if best.passed == best.total else f"{YELLOW}{best.passed}/{best.total}{RESET}"
            print(f"  {task.id}: {status}", end="  ")
            if i % 4 == 0:
                print()

    print()
    print(f"\n  Trained + feedback: {_bar(improved_passed, improved_total)}")

    _print_results(baseline_passed, baseline_total, evo_passed, evo_total,
                   improved_passed, improved_total)

    print(f"\n  {DIM}Adapter: {improved_adapter}{RESET}")
    print()


def _find_rehearsal_data(adapter_path: str) -> str:
    """Find existing training data to use as rehearsal (prevents forgetting)."""
    if not adapter_path:
        return ""
    # Look for training data near the adapter
    candidates = [
        "data/biolora6g/mlx/train.jsonl",
        "data/pilot/train.jsonl",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def _mix_with_rehearsal(repairs_path: str, rehearsal_path: str,
                         output_dir: str, max_rehearsal: int = 40) -> str:
    """Mix repair pairs with rehearsal data to prevent catastrophic forgetting."""
    repairs = []
    with open(repairs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                repairs.append(json.loads(line))

    rehearsal = []
    with open(rehearsal_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                # Normalize to prompt/completion format
                if "completion" in row:
                    rehearsal.append({"prompt": row["prompt"], "completion": row["completion"]})
                elif "response" in row:
                    rehearsal.append({"prompt": row["prompt"], "completion": row["response"]})
                if len(rehearsal) >= max_rehearsal:
                    break

    mixed = repairs + rehearsal
    rng = random.Random(42)
    rng.shuffle(mixed)

    mixed_path = os.path.join(output_dir, "mixed_train.jsonl")
    _write_jsonl(mixed_path, mixed)
    print(f"  Mixed: {len(repairs)} repair + {len(rehearsal)} rehearsal = {len(mixed)} total")
    return mixed_path


def _print_results(base_p, base_t, evo_p, evo_t, imp_p=None, imp_t=None):
    _divider("RESULTS")
    print()
    print(f"  Before  (single-pass):       {_bar(base_p, base_t)}")
    print(f"  Search  (base + evolution):  {_bar(evo_p, evo_t)}")
    if imp_p is not None:
        print(f"  After   (trained + search):  {_bar(imp_p, imp_t)}")
        delta = imp_p - evo_p
        if evo_p > 0 and delta > 0:
            pct = round((delta / evo_p) * 100)
            print(f"\n  {BOLD}Training improved the search system by +{delta} tests ({pct:+d}%){RESET}")
        elif delta > 0:
            print(f"\n  {BOLD}Training improved the search system by +{delta} tests{RESET}")
        total_delta = imp_p - base_p
        if base_p > 0:
            total_pct = round((total_delta / base_p) * 100)
            print(f"  {BOLD}Total improvement over baseline: +{total_delta} tests ({total_pct:+d}%){RESET}")

    print(f"\n  {DIM}No teacher model. No human feedback. Just try, fail, learn.{RESET}")


def _save_tasks(tasks, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps({
                "id": t.id, "type": t.task_type, "prompt": t.prompt,
                "entry_point": t.entry_point, "tests": t.tests,
                "schema": t.schema, "checks": t.checks, "rules": t.rules,
            }, ensure_ascii=False) + "\n")


def _do_train(model_path, adapter_path, data_path, output_dir,
              train_iters=40, lora_rank=4):
    data_dir = os.path.dirname(data_path)
    train_path = os.path.join(data_dir, "train.jsonl")
    valid_path = os.path.join(data_dir, "valid.jsonl")

    if data_path != train_path:
        rows = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        rng = random.Random(42)
        rng.shuffle(rows)
        val_n = max(1, int(len(rows) * 0.1))
        _write_jsonl(train_path, rows[val_n:])
        _write_jsonl(valid_path, rows[:val_n])
        print(f"  {len(rows) - val_n} train + {val_n} valid samples")

    import yaml
    config = {
        "train": True, "fine_tune_type": "lora", "optimizer": "adafactor",
        "num_layers": 2, "batch_size": 1, "iters": train_iters,
        "val_batches": 1, "learning_rate": 7e-7,
        "steps_per_report": 10, "steps_per_eval": 20,
        "grad_accumulation_steps": 2,
        "max_seq_length": 768, "grad_checkpoint": True, "save_every": 20,
        "lora_parameters": {"rank": lora_rank, "dropout": 0.0, "scale": 8.0},
    }

    adapter_dir = os.path.join(output_dir, "adapter")
    config_path = os.path.join(output_dir, "train_config.yaml")
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False)

    cmd = [
        sys.executable, "-m", "mlx_lm.lora",
        "--model", model_path, "--train",
        "--data", data_dir, "--config", config_path,
        "--adapter-path", adapter_dir,
    ]
    if adapter_path:
        # Resolve to actual .safetensors file if a directory was given
        resume_file = adapter_path
        if os.path.isdir(resume_file):
            sf = os.path.join(resume_file, "adapters.safetensors")
            if os.path.exists(sf):
                resume_file = sf
        cmd.extend(["--resume-adapter-file", resume_file])

    print(f"  {DIM}Training ({train_iters} iters, LoRA rank={lora_rank})...{RESET}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  {RED}Training failed:{RESET}")
        err = result.stderr[-500:] if result.stderr else "No error output"
        print(f"  {err}")
        sys.exit(1)
    print(f"  {GREEN}Done.{RESET}")


def main():
    parser = argparse.ArgumentParser(
        prog="tinyforge",
        description="A model that teaches itself by learning from its own mistakes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Quickstart:\n"
            "  tinyforge --model mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit\n"
            "\n"
            "Custom tasks:\n"
            "  tinyforge --model my-model --tasks my_tasks.jsonl\n"
            "\n"
            "More search:\n"
            "  tinyforge --model my-model --population 6 --generations 4\n"
        ),
    )

    parser.add_argument("--model", required=True, help="MLX model path or HuggingFace ID")
    parser.add_argument("--adapter", default="", help="starting adapter (optional)")
    parser.add_argument("--tasks", default="", help="custom tasks JSONL (default: built-in coding benchmark)")
    parser.add_argument("--output-dir", default="outputs/tinyforge")
    parser.add_argument("--population", type=int, default=4, help="candidates per generation (default: 4)")
    parser.add_argument("--generations", type=int, default=3, help="evolution generations (default: 3)")
    parser.add_argument("--elites", type=int, default=2, help="top candidates kept (default: 2)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--train-iters", type=int, default=40, help="training iterations (default: 40)")
    parser.add_argument("--lora-rank", type=int, default=4, help="LoRA rank (default: 4)")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--quick", action="store_true", help="demo mode: 5 tasks, fast settings")

    args = parser.parse_args()

    # Quick demo mode — override settings for a short, impressive run
    if args.quick:
        args.population = 3
        args.generations = 2
        args.train_iters = 20

    cmd_run(args)


if __name__ == "__main__":
    main()
