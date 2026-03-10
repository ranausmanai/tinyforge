import argparse
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import Any, Dict, List

from mlx_lm import load, generate
from mlx_lm.generate import make_sampler

from finetuneqwen.code_eval_utils import (
    evaluate_code_on_task,
    extract_code,
    load_tasks,
)


@dataclass
class EvalResult:
    task_id: str
    passed: bool
    passed_tests: int
    total_tests: int
    error: str
    completion_preview: str


def evaluate_task(
    model,
    tokenizer,
    task: Dict[str, Any],
    max_tokens: int,
    timeout_sec: float,
) -> EvalResult:
    user_prompt = (
        "You are a precise coding assistant.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanations, no docstrings, no tests.\n"
        "Output only a concise function implementation.\n\n"
        f"{task['prompt']}\n"
    )

    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = user_prompt

    completion = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),
        verbose=False,
    )

    code = extract_code(completion)
    passed_tests, total_tests, errors = evaluate_code_on_task(
        code=code,
        task=task,
        timeout_sec=timeout_sec,
    )

    return EvalResult(
        task_id=task["id"],
        passed=(passed_tests == total_tests),
        passed_tests=passed_tests,
        total_tests=total_tests,
        error="; ".join(errors[:3]),
        completion_preview=completion[:240].replace("\n", "\\n"),
    )


def main():
    parser = argparse.ArgumentParser(description="Run small coding probe eval with MLX model")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-path", type=str, default="")
    parser.add_argument(
        "--tasks-file",
        type=str,
        default="data/probes/pilot_coding_probes.jsonl",
    )
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--timeout-sec", type=float, default=4.0)
    parser.add_argument("--max-tasks", type=int, default=0)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks_file, args.max_tasks)

    adapter_path = args.adapter_path or None
    model, tokenizer = load(args.model, adapter_path=adapter_path)

    results: List[Dict[str, Any]] = []
    for i, task in enumerate(tasks, start=1):
        r = evaluate_task(
            model=model,
            tokenizer=tokenizer,
            task=task,
            max_tokens=args.max_tokens,
            timeout_sec=args.timeout_sec,
        )
        results.append(
            {
                "task_id": r.task_id,
                "passed": r.passed,
                "passed_tests": r.passed_tests,
                "total_tests": r.total_tests,
                "error": r.error,
                "completion_preview": r.completion_preview,
            }
        )
        status = "PASS" if r.passed else "FAIL"
        print(f"[{i}/{len(tasks)}] {task['id']}: {status} ({r.passed_tests}/{r.total_tests})")

    task_pass = sum(1 for r in results if r["passed"])
    task_total = len(results)
    test_pass = sum(r["passed_tests"] for r in results)
    test_total = sum(r["total_tests"] for r in results)

    out = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "tasks_file": args.tasks_file,
        "task_pass_rate": task_pass / task_total,
        "test_pass_rate": test_pass / test_total,
        "task_passed": task_pass,
        "task_total": task_total,
        "test_passed": test_pass,
        "test_total": test_total,
        "results": results,
    }

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("---")
    print(f"task_pass_rate={out['task_pass_rate']:.3f} ({task_pass}/{task_total})")
    print(f"test_pass_rate={out['test_pass_rate']:.3f} ({test_pass}/{test_total})")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
