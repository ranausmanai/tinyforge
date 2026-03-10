import argparse
import json
import os
from typing import Any, Dict, List

from evalplus.data import get_human_eval_plus

def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def extract_completion(prompt: str, solution: str) -> str:
    if solution.startswith(prompt):
        return solution[len(prompt) :].lstrip("\n")
    return solution


def main():
    parser = argparse.ArgumentParser(
        description="Export selected HumanEval solutions into prompt/response training rows"
    )
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--samples-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument(
        "--filter-mode",
        choices=["hidden_plus_pass", "hidden_base_pass", "public_full_pass", "public_nonzero"],
        default="hidden_plus_pass",
    )
    args = parser.parse_args()

    summary = load_json(args.summary_file)
    eval_data = load_json(args.eval_file)

    samples_by_task: Dict[str, str] = {}
    with open(args.samples_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            samples_by_task[row["task_id"]] = row["solution"]

    summary_rows = {row["task_id"]: row for row in summary["results"]}
    selected = summary["selected_task_ids"]
    problems = get_human_eval_plus()
    exported: List[Dict[str, Any]] = []

    for task_id in selected:
        row = summary_rows[task_id]
        eval_row = eval_data["eval"][task_id][0]
        keep = False

        if args.filter_mode == "hidden_plus_pass":
            keep = eval_row["plus_status"] == "pass"
        elif args.filter_mode == "hidden_base_pass":
            keep = eval_row["base_status"] == "pass"
        elif args.filter_mode == "public_full_pass":
            keep = row["public_passed"] == row["public_total"]
        elif args.filter_mode == "public_nonzero":
            keep = row["public_passed"] > 0

        if not keep:
            continue

        solution = samples_by_task.get(task_id, "")
        if not solution:
            continue

        prompt_text = problems[task_id]["prompt"]
        completion = extract_completion(prompt_text, solution)
        if not completion.strip():
            completion = solution

        exported.append(
            {
                "task_id": task_id,
                "prompt": prompt_text,
                "response": completion,
                "filter_mode": args.filter_mode,
                "public_passed": row["public_passed"],
                "public_total": row["public_total"],
                "hidden_base_status": eval_row["base_status"],
                "hidden_plus_status": eval_row["plus_status"],
            }
        )

    if not exported:
        raise ValueError(f"No rows exported with filter {args.filter_mode}")

    write_jsonl(args.output_file, exported)
    print(f"rows={len(exported)}")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    main()
