"""Generalized evolutionary search for any verifiable task.

The loop:
  1. Generate a population of candidate solutions
  2. Verify each candidate, collect feedback on failures
  3. Keep the best (elites), mutate them using failure feedback
  4. Repeat for N generations
  5. Return the best solution found
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from finetuneqwen.tinyforge.task import Task
from finetuneqwen.tinyforge.verify import extract_output, verify


@dataclass
class Candidate:
    output: str
    passed: int
    total: int
    generation: int
    source: str
    feedback: List[str] = field(default_factory=list)


def _key(c: Candidate) -> Tuple:
    return (c.passed, -len(c.output))


def _top_unique(candidates: List[Candidate], n: int) -> List[Candidate]:
    seen: set = set()
    out: List[Candidate] = []
    for c in sorted(candidates, key=_key, reverse=True):
        if c.output not in seen:
            seen.add(c.output)
            out.append(c)
            if len(out) >= n:
                break
    return out


# ---------------------------------------------------------------------------
# Prompt builders — one per task type
# ---------------------------------------------------------------------------

def _seed_prompt(task: Task) -> str:
    if task.task_type == "code":
        return (
            f"Write a Python function called `{task.entry_point}` that solves this task.\n"
            "Return only Python code. No markdown fences, no explanation, no tests.\n\n"
            f"{task.prompt}"
        )
    if task.task_type == "json":
        return (
            "Generate a JSON object for the following request.\n"
            "Return only valid JSON. No markdown fences, no explanation.\n\n"
            f"{task.prompt}"
        )
    # text or other
    return task.prompt


def _mutation_prompt(task: Task, parent: Candidate) -> str:
    fb = ""
    if parent.feedback:
        fb = "Issues found:\n" + "\n".join(f"- {line}" for line in parent.feedback[:3]) + "\n\n"

    if task.task_type == "code":
        return (
            "Improve this Python solution. Fix correctness bugs and edge cases.\n"
            "Return only Python code. No markdown fences, no explanation, no tests.\n"
            "You may rewrite the whole solution.\n\n"
            f"Task:\n{task.prompt}\n\n"
            f"Current solution:\n{parent.output}\n\n"
            f"Test score: {parent.passed}/{parent.total}\n\n"
            f"{fb}"
        )
    if task.task_type == "json":
        return (
            "Fix this JSON output. Address the issues listed below.\n"
            "Return only valid JSON. No markdown fences, no explanation.\n\n"
            f"Task:\n{task.prompt}\n\n"
            f"Current output:\n{parent.output}\n\n"
            f"Checks passed: {parent.passed}/{parent.total}\n\n"
            f"{fb}"
        )
    # text or other
    return (
        "Improve this output. Address the issues listed below.\n"
        "Return only the improved output, no explanation.\n\n"
        f"Task:\n{task.prompt}\n\n"
        f"Current output:\n{parent.output}\n\n"
        f"Checks passed: {parent.passed}/{parent.total}\n\n"
        f"{fb}"
    )


# ---------------------------------------------------------------------------
# Model interface
# ---------------------------------------------------------------------------

def _call_model(model, tokenizer, prompt: str, max_tokens: int, temperature: float) -> str:
    from mlx_lm import generate
    from mlx_lm.generate import make_sampler

    if hasattr(tokenizer, "apply_chat_template"):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

    return generate(
        model, tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=temperature),
        verbose=False,
    )


# ---------------------------------------------------------------------------
# Core evolution loop
# ---------------------------------------------------------------------------

def evolve_task(
    model,
    tokenizer,
    task: Task,
    *,
    population_size: int = 4,
    generations: int = 3,
    elites: int = 2,
    max_tokens: int = 512,
    temperature: float = 0.6,
    max_feedback: int = 3,
) -> Tuple[Candidate, List[Candidate]]:
    """Run evolutionary search on one task. Returns (best, all_candidates)."""

    all_candidates: List[Candidate] = []

    # Seed generation
    seed_prompt = _seed_prompt(task)
    population: List[Candidate] = []
    for _ in range(population_size):
        raw = _call_model(model, tokenizer, seed_prompt, max_tokens, temperature)
        output = extract_output(raw, task)
        passed, total, feedback = verify(task, output)
        c = Candidate(
            output=output, passed=passed, total=total,
            generation=0, source="seed",
            feedback=feedback[:max_feedback],
        )
        population.append(c)
        all_candidates.append(c)

    # Mutation generations
    for gen in range(1, generations):
        parents = _top_unique(population, elites)
        for i in range(population_size):
            parent = parents[i % len(parents)]
            prompt = _mutation_prompt(task, parent)
            raw = _call_model(model, tokenizer, prompt, max_tokens, temperature)
            output = extract_output(raw, task)
            passed, total, feedback = verify(task, output)
            c = Candidate(
                output=output, passed=passed, total=total,
                generation=gen, source="mutate",
                feedback=feedback[:max_feedback],
            )
            population.append(c)
            all_candidates.append(c)

    best = max(population, key=_key)
    return best, all_candidates


def run_evolution(
    model,
    tokenizer,
    tasks: List[Task],
    *,
    population_size: int = 4,
    generations: int = 3,
    elites: int = 2,
    max_tokens: int = 512,
    temperature: float = 0.6,
    output_dir: str = "outputs/tinyforge/evolution",
) -> Dict[str, Any]:
    """Run evolutionary search on all tasks. Saves solutions + candidates."""

    os.makedirs(output_dir, exist_ok=True)
    results: List[Dict[str, Any]] = []
    solutions: List[Dict[str, Any]] = []

    # Clear candidates file (we append per-task)
    candidates_path = os.path.join(output_dir, "candidates.jsonl")
    open(candidates_path, "w").close()

    for i, task in enumerate(tasks, 1):
        best, all_cands = evolve_task(
            model, tokenizer, task,
            population_size=population_size,
            generations=generations,
            elites=elites,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        results.append({
            "task_id": task.id,
            "passed": best.passed,
            "total": best.total,
            "generation": best.generation,
            "source": best.source,
        })
        solutions.append({
            "task_id": task.id,
            "output": best.output,
            "passed": best.passed,
            "total": best.total,
        })

        # Append all candidates for repair extraction
        with open(candidates_path, "a", encoding="utf-8") as f:
            for c in all_cands:
                row = {
                    "task_id": task.id,
                    "output": c.output,
                    "passed": c.passed,
                    "total": c.total,
                    "generation": c.generation,
                    "source": c.source,
                    "feedback": c.feedback,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        status = "PASS" if best.passed == best.total else f"{best.passed}/{best.total}"
        print(f"  [{i}/{len(tasks)}] {task.id}: {status}  (gen={best.generation})")

    # Save solutions
    solutions_path = os.path.join(output_dir, "solutions.jsonl")
    with open(solutions_path, "w", encoding="utf-8") as f:
        for sol in solutions:
            f.write(json.dumps(sol, ensure_ascii=False) + "\n")

    # Save summary
    total_passed = sum(r["passed"] for r in results)
    total_tests = sum(r["total"] for r in results)
    summary = {
        "total_passed": total_passed,
        "total_tests": total_tests,
        "pass_rate": f"{total_passed}/{total_tests}",
        "population_size": population_size,
        "generations": generations,
        "elites": elites,
        "temperature": temperature,
        "results": results,
    }
    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n  Score: {total_passed}/{total_tests}")
    return summary
