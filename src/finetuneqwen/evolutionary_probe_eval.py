import argparse
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.generate import make_sampler

from finetuneqwen.code_eval_utils import evaluate_code_on_task, extract_code, load_tasks


@dataclass
class Candidate:
    code: str
    passed_tests: int
    total_tests: int
    error: str
    completion_preview: str
    generation: int
    source: str

    @property
    def passed(self) -> bool:
        return self.passed_tests == self.total_tests


def initial_prompt(task: Dict[str, Any]) -> str:
    return (
        "You are a precise coding assistant.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanations, no docstrings, no tests.\n"
        "Output only a concise function implementation.\n\n"
        f"{task['prompt']}\n"
    )


def mutation_prompt(task: Dict[str, Any], parent: Candidate) -> str:
    return (
        "You are improving a Python function.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanations, no docstrings, no tests.\n"
        "Keep the same function signature and fix edge cases.\n\n"
        f"Task:\n{task['prompt']}\n\n"
        "Previous attempt:\n"
        f"{parent.code}\n\n"
        f"Observed failures: {parent.error or 'unknown'}\n"
    )


def sample_candidate(
    model,
    tokenizer,
    prompt: str,
    task: Dict[str, Any],
    max_tokens: int,
    temperature: float,
    timeout_sec: float,
    generation: int,
    source: str,
) -> Candidate:
    if hasattr(tokenizer, "apply_chat_template"):
        final_prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        final_prompt = prompt

    completion = generate(
        model,
        tokenizer,
        prompt=final_prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temperature),
        verbose=False,
    )
    code = extract_code(completion)
    passed_tests, total_tests, errors = evaluate_code_on_task(
        code=code,
        task=task,
        timeout_sec=timeout_sec,
    )
    return Candidate(
        code=code,
        passed_tests=passed_tests,
        total_tests=total_tests,
        error="; ".join(errors[:3]),
        completion_preview=completion[:220].replace("\n", "\\n"),
        generation=generation,
        source=source,
    )


def candidate_key(c: Candidate):
    return (c.passed_tests, int(c.passed), -len(c.code))


def top_unique(candidates: List[Candidate], n: int) -> List[Candidate]:
    out: List[Candidate] = []
    seen = set()
    for cand in sorted(candidates, key=candidate_key, reverse=True):
        if cand.code in seen:
            continue
        seen.add(cand.code)
        out.append(cand)
        if len(out) >= n:
            break
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Evolutionary decoding benchmark for coding probes"
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-path", type=str, default="")
    parser.add_argument("--tasks-file", type=str, default="data/probes/pilot_coding_probes.jsonl")
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--max-tasks", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--timeout-sec", type=float, default=4.0)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--elites", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    tasks = load_tasks(args.tasks_file, args.max_tasks)
    adapter_path = args.adapter_path or None
    model, tokenizer = load(args.model, adapter_path=adapter_path)

    all_results: List[Dict[str, Any]] = []
    task_passed = 0
    test_passed = 0
    test_total = 0

    for i, task in enumerate(tasks, start=1):
        pool: List[Candidate] = []
        base_prompt = initial_prompt(task)
        for _ in range(max(1, args.population)):
            pool.append(
                sample_candidate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=base_prompt,
                    task=task,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout_sec=args.timeout_sec,
                    generation=0,
                    source="seed",
                )
            )

        for gen in range(1, max(1, args.generations)):
            parents = top_unique(pool, max(1, args.elites))
            new_candidates: List[Candidate] = []
            for j in range(max(1, args.population)):
                parent = parents[j % len(parents)]
                new_candidates.append(
                    sample_candidate(
                        model=model,
                        tokenizer=tokenizer,
                        prompt=mutation_prompt(task, parent),
                        task=task,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout_sec=args.timeout_sec,
                        generation=gen,
                        source="mutate",
                    )
                )
            pool.extend(new_candidates)

        best = max(pool, key=candidate_key)
        if best.passed:
            task_passed += 1
        test_passed += best.passed_tests
        test_total += best.total_tests

        all_results.append(
            {
                "task_id": task["id"],
                "passed": best.passed,
                "passed_tests": best.passed_tests,
                "total_tests": best.total_tests,
                "error": best.error,
                "best_generation": best.generation,
                "best_source": best.source,
                "completion_preview": best.completion_preview,
            }
        )
        print(
            f"[{i}/{len(tasks)}] {task['id']}: "
            f"{'PASS' if best.passed else 'FAIL'} "
            f"({best.passed_tests}/{best.total_tests}) "
            f"gen={best.generation} src={best.source}"
        )

    out = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "tasks_file": args.tasks_file,
        "max_tasks": len(tasks),
        "population": args.population,
        "generations": args.generations,
        "elites": args.elites,
        "temperature": args.temperature,
        "seed": args.seed,
        "task_passed": task_passed,
        "task_total": len(tasks),
        "task_pass_rate": task_passed / len(tasks),
        "test_passed": test_passed,
        "test_total": test_total,
        "test_pass_rate": test_passed / test_total if test_total else 0.0,
        "results": all_results,
    }

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("---")
    print(f"task_pass_rate={out['task_pass_rate']:.3f} ({task_passed}/{len(tasks)})")
    print(f"test_pass_rate={out['test_pass_rate']:.3f} ({test_passed}/{test_total})")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
