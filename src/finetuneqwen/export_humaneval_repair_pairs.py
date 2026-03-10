import argparse
import json
import os
from typing import Any, Dict, List

from evalplus.data import get_human_eval_plus


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_solutions(path: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["task_id"]] = row["solution"]
    return out


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_repair_prompt(task_prompt: str, bad_solution: str, passed: int, total: int) -> str:
    return (
        "Improve this HumanEval Python solution.\n"
        "Return only Python code.\n"
        "No markdown fences, no explanation, no tests.\n"
        "Fix correctness bugs and edge cases. You may rewrite the whole solution.\n\n"
        f"Task prompt:\n{task_prompt}\n\n"
        f"Previous solution:\n{bad_solution}\n\n"
        f"Public test score: {passed}/{total}\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Export HumanEval repair pairs from weaker and stronger runs")
    parser.add_argument("--base-summary-file", required=True)
    parser.add_argument("--base-samples-file", required=True)
    parser.add_argument("--improved-summary-file", required=True)
    parser.add_argument("--improved-samples-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--min-delta", type=int, default=1)
    parser.add_argument("--require-public-pass", action="store_true")
    args = parser.parse_args()

    problems = get_human_eval_plus()
    base_summary = load_json(args.base_summary_file)
    improved_summary = load_json(args.improved_summary_file)
    base_rows = {row["task_id"]: row for row in base_summary["results"]}
    improved_rows = {row["task_id"]: row for row in improved_summary["results"]}
    base_solutions = load_solutions(args.base_samples_file)
    improved_solutions = load_solutions(args.improved_samples_file)

    rows: List[Dict[str, Any]] = []
    for task_id, improved_row in sorted(improved_rows.items()):
        if task_id not in base_rows or task_id not in base_solutions or task_id not in improved_solutions:
            continue

        base_row = base_rows[task_id]
        delta = improved_row["public_passed"] - base_row["public_passed"]
        if delta < args.min_delta:
            continue
        if args.require_public_pass and improved_row["public_passed"] != improved_row["public_total"]:
            continue

        prompt = build_repair_prompt(
            task_prompt=problems[task_id]["prompt"],
            bad_solution=base_solutions[task_id],
            passed=base_row["public_passed"],
            total=base_row["public_total"],
        )
        rows.append(
            {
                "task_id": task_id,
                "prompt": prompt,
                "response": improved_solutions[task_id],
                "delta_public_passed": delta,
                "base_public_passed": base_row["public_passed"],
                "base_public_total": base_row["public_total"],
                "improved_public_passed": improved_row["public_passed"],
                "improved_public_total": improved_row["public_total"],
            }
        )

    if not rows:
        raise ValueError("No repair pairs exported")

    write_jsonl(args.output_file, rows)
    print(f"rows={len(rows)}")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    main()
