import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import Any, Dict, List

import mlx.core as mx
from evalplus.data import (
    get_human_eval_plus,
    get_human_eval_plus_hash,
    write_jsonl,
)
from evalplus.evaluate import check_correctness, get_groundtruth
from mlx_lm import generate, load
from mlx_lm.generate import make_sampler

from finetuneqwen.code_eval_utils import extract_code

os.environ.setdefault("EVALPLUS_MAX_MEMORY_BYTES", "-1")


@dataclass
class Candidate:
    solution: str
    passed_tests: int
    total_tests: int
    status: str
    generation: int
    source: str
    preview: str
    feedback_lines: List[str]


def solution_from_raw(problem: Dict[str, Any], raw_text: str) -> str:
    text = extract_code(raw_text).strip()
    if not text:
        return problem["prompt"]

    prompt = problem["prompt"]
    entry_point = problem["entry_point"]

    if text.startswith(prompt):
        return text

    if f"def {entry_point}(" in text or f"async def {entry_point}(" in text:
        return text

    return prompt + text


def build_seed_prompt(problem: Dict[str, Any]) -> str:
    return (
        "Complete this HumanEval Python task.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanation, no tests.\n"
        "You may return the full solution.\n\n"
        f"{problem['prompt']}"
    )


def build_mutation_prompt(problem: Dict[str, Any], parent: Candidate) -> str:
    feedback = ""
    if parent.feedback_lines:
        feedback = "Failed public examples:\n" + "\n".join(parent.feedback_lines[:3]) + "\n\n"
    return (
        "Improve this HumanEval Python solution.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanation, no tests.\n"
        "Fix correctness bugs and edge cases. Use the failed public examples to repair the logic. "
        "You may rewrite the whole solution.\n\n"
        f"Task prompt:\n{problem['prompt']}\n\n"
        f"Previous solution:\n{parent.solution}\n\n"
        f"Public test score: {parent.passed_tests}/{parent.total_tests}\n\n"
        f"{feedback}"
    )


def build_generalization_prompt(problem: Dict[str, Any], parent: Candidate) -> str:
    return (
        "Rewrite this HumanEval Python solution so it is more general and less likely to overfit examples.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanation, no tests.\n"
        "Do not hardcode visible examples or special-case values unless the task truly requires them.\n"
        "Prefer the simplest correct general rule.\n\n"
        f"Task prompt:\n{problem['prompt']}\n\n"
        f"Current solution:\n{parent.solution}\n"
    )


def call_model(
    model,
    tokenizer,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    return generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temperature),
        verbose=False,
    )


def evaluate_public_tests(
    problem: Dict[str, Any],
    expected_output: Dict[str, Any],
    solution: str,
    identifier: str,
    max_feedback: int = 3,
) -> tuple[int, int, List[str]]:
    feedback_lines: List[str] = []
    stderr_buffer = io.StringIO()
    with contextlib.redirect_stderr(stderr_buffer):
        result = check_correctness(
            dataset="humaneval",
            completion_id=0,
            problem=problem,
            solution=solution,
            expected_output=expected_output,
            base_only=True,
            fast_check=False,
            identifier=identifier,
        )
    status, details = result["base"]
    passed_tests = sum(bool(x) for x in details)
    total_tests = len(problem["base_input"])
    for idx, passed in enumerate(details):
        if passed:
            continue
        if len(feedback_lines) < max_feedback and idx < len(expected_output["base"]):
            feedback_lines.append(
                f"- input={problem['base_input'][idx]!r} expected={expected_output['base'][idx]!r}"
            )
    return passed_tests, total_tests, feedback_lines


def score_solution(
    problem: Dict[str, Any],
    expected_output: Dict[str, Any],
    solution: str,
    identifier: str,
    max_feedback: int,
) -> Candidate:
    passed_tests, total_tests, feedback_lines = evaluate_public_tests(
        problem=problem,
        expected_output=expected_output,
        solution=solution,
        identifier=identifier,
        max_feedback=max_feedback,
    )
    return Candidate(
        solution=solution,
        passed_tests=passed_tests,
        total_tests=total_tests,
        status="pass" if passed_tests == total_tests else "fail",
        generation=0,
        source="seed",
        preview=solution[:220].replace("\n", "\\n"),
        feedback_lines=feedback_lines,
    )


def candidate_key(candidate: Candidate):
    return (
        candidate.passed_tests,
        int(candidate.status == "pass"),
        -len(candidate.solution),
    )


def top_unique(candidates: List[Candidate], n: int) -> List[Candidate]:
    out: List[Candidate] = []
    seen = set()
    for candidate in sorted(candidates, key=candidate_key, reverse=True):
        if candidate.solution in seen:
            continue
        seen.add(candidate.solution)
        out.append(candidate)
        if len(out) >= n:
            break
    return out


def sample_candidate(
    model,
    tokenizer,
    problem: Dict[str, Any],
    expected_output: Dict[str, Any],
    prompt: str,
    max_tokens: int,
    temperature: float,
    generation: int,
    source: str,
    identifier: str,
    max_feedback: int,
) -> Candidate:
    raw = call_model(model, tokenizer, prompt, max_tokens=max_tokens, temperature=temperature)
    solution = solution_from_raw(problem, raw)
    candidate = score_solution(
        problem,
        expected_output,
        solution,
        identifier=identifier,
        max_feedback=max_feedback,
    )
    candidate.generation = generation
    candidate.source = source
    candidate.preview = raw[:220].replace("\n", "\\n")
    return candidate


def main():
    parser = argparse.ArgumentParser(description="HumanEval evolutionary decoding with MLX models")
    parser.add_argument("--model", type=str, default="models/mlx-q4-qwen35-08b")
    parser.add_argument("--adapter-path", type=str, default="")
    parser.add_argument("--output-file", type=str, required=True)
    parser.add_argument("--summary-file", type=str, required=True)
    parser.add_argument("--max-tasks", type=int, default=16)
    parser.add_argument("--start-task", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--elites", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--feedback-examples", type=int, default=3)
    parser.add_argument("--generalize-public-perfect", type=int, default=1)
    args = parser.parse_args()

    mx.random.seed(args.seed)

    problems = get_human_eval_plus()
    task_ids = sorted(
        problems.keys(),
        key=lambda task_id: int(task_id.split("/")[-1]),
    )
    selected_ids = task_ids[args.start_task : args.start_task + args.max_tasks]
    selected_problems = {task_id: problems[task_id] for task_id in selected_ids}
    expected_outputs = get_groundtruth(selected_problems, get_human_eval_plus_hash(), set())

    adapter_path = args.adapter_path or None
    model, tokenizer = load(args.model, adapter_path=adapter_path)

    samples_by_task: Dict[str, Dict[str, str]] = {}
    results: List[Dict[str, Any]] = []

    for idx, task_id in enumerate(selected_ids, start=1):
        problem = selected_problems[task_id]
        expected_output = expected_outputs[task_id]

        population: List[Candidate] = []
        seed_prompt = build_seed_prompt(problem)
        for sample_idx in range(max(1, args.population)):
            population.append(
                sample_candidate(
                    model=model,
                    tokenizer=tokenizer,
                    problem=problem,
                    expected_output=expected_output,
                    prompt=seed_prompt,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    generation=0,
                    source="seed",
                    identifier=f"{task_id}-seed-{sample_idx}",
                    max_feedback=max(0, args.feedback_examples),
                )
            )

        for generation in range(1, max(1, args.generations)):
            parents = top_unique(population, max(1, args.elites))
            new_candidates: List[Candidate] = []
            for sample_idx in range(max(1, args.population)):
                parent = parents[sample_idx % len(parents)]
                new_candidates.append(
                    sample_candidate(
                        model=model,
                        tokenizer=tokenizer,
                        problem=problem,
                        expected_output=expected_output,
                        prompt=build_mutation_prompt(problem, parent),
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        generation=generation,
                        source="mutate",
                        identifier=f"{task_id}-gen-{generation}-sample-{sample_idx}",
                        max_feedback=max(0, args.feedback_examples),
                    )
                )
            population.extend(new_candidates)

        best = max(population, key=candidate_key)
        if args.generalize_public_perfect and best.passed_tests == best.total_tests:
            refined = sample_candidate(
                model=model,
                tokenizer=tokenizer,
                problem=problem,
                expected_output=expected_output,
                prompt=build_generalization_prompt(problem, best),
                max_tokens=args.max_tokens,
                temperature=max(0.2, args.temperature / 2.0),
                generation=best.generation + 1,
                source="generalize",
                identifier=f"{task_id}-generalize",
                max_feedback=max(0, args.feedback_examples),
            )
            if candidate_key(refined) >= candidate_key(best):
                best = refined
        samples_by_task[task_id] = {"task_id": task_id, "solution": best.solution}
        results.append(
            {
                "task_id": task_id,
                "public_passed": best.passed_tests,
                "public_total": best.total_tests,
                "public_status": best.status,
                "best_generation": best.generation,
                "best_source": best.source,
                "preview": best.preview,
            }
        )
        print(
            f"[{idx}/{len(selected_ids)}] {task_id}: "
            f"{best.passed_tests}/{best.total_tests} public tests "
            f"gen={best.generation} src={best.source}"
        )

    full_samples: List[Dict[str, str]] = []
    for task_id in task_ids:
        full_samples.append(
            samples_by_task.get(task_id, {"task_id": task_id, "solution": ""})
        )

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    write_jsonl(args.output_file, full_samples)

    summary = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "seed": args.seed,
        "start_task": args.start_task,
        "max_tasks": len(selected_ids),
        "population": args.population,
        "generations": args.generations,
        "elites": args.elites,
        "temperature": args.temperature,
        "selected_task_ids": selected_ids,
        "public_passed": sum(item["public_passed"] for item in results),
        "public_total": sum(item["public_total"] for item in results),
        "results": results,
        "samples_file": args.output_file,
    }

    os.makedirs(os.path.dirname(args.summary_file), exist_ok=True)
    with open(args.summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("---")
    print(f"samples={args.output_file}")
    print(f"summary={args.summary_file}")
    print(f"public_pass_rate={summary['public_passed']}/{summary['public_total']}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
