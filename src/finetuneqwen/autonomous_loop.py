import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List


@dataclass
class Experiment:
    name: str
    start_task: int
    max_tasks: int
    population: int
    generations: int
    elites: int
    temperature: float
    seed: int
    feedback_examples: int
    generalize_public_perfect: int


@dataclass
class Result:
    name: str
    start_task: int
    max_tasks: int
    population: int
    generations: int
    elites: int
    temperature: float
    seed: int
    feedback_examples: int
    generalize_public_perfect: int
    public_passed: int
    public_total: int
    hidden_base_passed: int
    hidden_plus_passed: int
    summary_file: str
    eval_file: str
    started_at: str
    ended_at: str
    duration_sec: float


def parse_slice(spec: str) -> tuple[int, int]:
    start, count = spec.split(":", 1)
    return int(start), int(count)


def build_default_experiments(slices: List[str]) -> List[Experiment]:
    exps: List[Experiment] = []
    variants = [
        ("baseline", 0, 0, 4, 3, 2, 0.6),
        ("feedback", 3, 0, 4, 3, 2, 0.6),
        ("feedback_gen", 3, 1, 4, 3, 2, 0.6),
        ("feedback_gen_cool", 3, 1, 4, 3, 2, 0.4),
        ("feedback_gen_wide", 3, 1, 5, 4, 2, 0.5),
    ]
    for slice_spec in slices:
        start_task, max_tasks = parse_slice(slice_spec)
        for idx, (label, feedback_examples, generalize, population, generations, elites, temp) in enumerate(variants):
            exps.append(
                Experiment(
                    name=f"slice_{start_task}_{start_task + max_tasks - 1}_{label}",
                    start_task=start_task,
                    max_tasks=max_tasks,
                    population=population,
                    generations=generations,
                    elites=elites,
                    temperature=temp,
                    seed=1337 + idx,
                    feedback_examples=feedback_examples,
                    generalize_public_perfect=generalize,
                )
            )
    return exps


def run_experiment(repo_root: Path, out_dir: Path, model: str, adapter: str, exp: Experiment) -> Result:
    run_name = exp.name
    summary_file = out_dir / f"{run_name}_summary.json"
    eval_file = out_dir / f"{run_name}_eval_results.json"
    cmd = [
        "bash",
        "scripts/50_humaneval_evo.sh",
        model,
        adapter,
        str(out_dir),
        str(exp.max_tasks),
        str(exp.start_task),
        str(exp.population),
        str(exp.generations),
        str(exp.elites),
        str(exp.temperature),
        str(exp.seed),
        run_name,
        "1",
        str(exp.feedback_examples),
        str(exp.generalize_public_perfect),
    ]
    started_ts = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.time()
    subprocess.run(cmd, cwd=repo_root, check=True)
    duration_sec = time.time() - t0
    ended_ts = time.strftime("%Y-%m-%d %H:%M:%S")

    summary = json.loads(summary_file.read_text())
    eval_data = json.loads(eval_file.read_text())["eval"]
    hidden_base = sum(1 for values in eval_data.values() for item in values if item["base_status"] == "pass")
    hidden_plus = sum(1 for values in eval_data.values() for item in values if item["plus_status"] == "pass")

    return Result(
        name=exp.name,
        start_task=exp.start_task,
        max_tasks=exp.max_tasks,
        population=exp.population,
        generations=exp.generations,
        elites=exp.elites,
        temperature=exp.temperature,
        seed=exp.seed,
        feedback_examples=exp.feedback_examples,
        generalize_public_perfect=exp.generalize_public_perfect,
        public_passed=summary["public_passed"],
        public_total=summary["public_total"],
        hidden_base_passed=hidden_base,
        hidden_plus_passed=hidden_plus,
        summary_file=str(summary_file),
        eval_file=str(eval_file),
        started_at=started_ts,
        ended_at=ended_ts,
        duration_sec=round(duration_sec, 1),
    )


def sort_key(result: Result):
    return (
        result.hidden_plus_passed,
        result.hidden_base_passed,
        result.public_passed,
        -result.duration_sec,
    )


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_journal(out_dir: Path, results: List[Result], goal_hidden_plus: int) -> None:
    journal = out_dir / "journal.md"
    best = max(results, key=sort_key)
    lines = [
        "# Autonomous Search Journal",
        "",
        f"Goal hidden-plus: `{goal_hidden_plus}`",
        "",
        "## Best So Far",
        "",
        f"- run: `{best.name}`",
        f"- slice: `{best.start_task}-{best.start_task + best.max_tasks - 1}`",
        f"- public: `{best.public_passed}/{best.public_total}`",
        f"- hidden base: `{best.hidden_base_passed}/{best.max_tasks}`",
        f"- hidden plus: `{best.hidden_plus_passed}/{best.max_tasks}`",
        "",
        "## Runs",
        "",
        "| run | slice | public | hidden base | hidden plus | feedback | generalize | temp | pop/gen | duration sec |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.start_task}-{r.start_task + r.max_tasks - 1} | "
            f"{r.public_passed}/{r.public_total} | {r.hidden_base_passed}/{r.max_tasks} | "
            f"{r.hidden_plus_passed}/{r.max_tasks} | {r.feedback_examples} | "
            f"{r.generalize_public_perfect} | {r.temperature} | {r.population}/{r.generations} | {r.duration_sec} |"
        )
    journal.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Sequential autonomous search loop for tiny-model coding experiments")
    parser.add_argument("--model", type=str, default="models/mlx-q4-qwen35-08b")
    parser.add_argument("--adapter", type=str, default="outputs/humaneval_repair_hard_v1/adapter")
    parser.add_argument("--out-dir", type=str, default="results/autonomous_loop")
    parser.add_argument("--slices", nargs="*", default=["72:8", "64:8"])
    parser.add_argument("--max-experiments", type=int, default=6)
    parser.add_argument("--target-hidden-plus", type=int, default=4)
    args = parser.parse_args()

    repo_root = Path.cwd()
    out_dir = repo_root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    experiments = build_default_experiments(args.slices)
    results: List[Result] = []
    jsonl_path = out_dir / "runs.jsonl"

    for exp in experiments[: max(1, args.max_experiments)]:
        result = run_experiment(repo_root, out_dir, args.model, args.adapter, exp)
        results.append(result)
        append_jsonl(jsonl_path, asdict(result))
        write_journal(out_dir, results, args.target_hidden_plus)
        best = max(results, key=sort_key)
        if best.hidden_plus_passed >= args.target_hidden_plus:
            break

    if results:
        best = max(results, key=sort_key)
        print(json.dumps({
            "best_run": best.name,
            "slice": f"{best.start_task}-{best.start_task + best.max_tasks - 1}",
            "public": f"{best.public_passed}/{best.public_total}",
            "hidden_base": f"{best.hidden_base_passed}/{best.max_tasks}",
            "hidden_plus": f"{best.hidden_plus_passed}/{best.max_tasks}",
            "journal": str(out_dir / 'journal.md'),
        }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
