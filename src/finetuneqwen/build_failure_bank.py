import argparse
import json
import os
from typing import Dict, List

from finetuneqwen.code_eval_utils import load_tasks


def main():
    parser = argparse.ArgumentParser(description="Build failure bank from eval results")
    parser.add_argument("--tasks-file", required=True)
    parser.add_argument("--eval-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--max-failures", type=int, default=0)
    args = parser.parse_args()

    tasks = load_tasks(args.tasks_file)
    task_map: Dict[str, Dict] = {t["id"]: t for t in tasks}

    with open(args.eval_file, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    failures: List[Dict] = []
    for row in eval_data.get("results", []):
        task_id = row.get("task_id")
        if task_id not in task_map:
            continue
        if row.get("passed", False):
            continue

        task = task_map[task_id]
        rec = {
            "id": task["id"],
            "entry_point": task["entry_point"],
            "prompt": task["prompt"],
            "tests": task["tests"],
            "base_error": row.get("error", ""),
            "base_passed_tests": row.get("passed_tests", 0),
            "base_total_tests": row.get("total_tests", len(task.get("tests", []))),
        }
        failures.append(rec)
        if args.max_failures > 0 and len(failures) >= args.max_failures:
            break

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        for item in failures:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"failures={len(failures)}")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    main()
