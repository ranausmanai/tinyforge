import argparse
import json
import os
from typing import Any, Dict, List

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, load_solutions
from evalplus.evaluate import check_correctness, get_groundtruth


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Evaluate only a selected HumanEval slice")
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--samples-file", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()

    os.environ.setdefault("EVALPLUS_MAX_MEMORY_BYTES", "-1")

    summary = load_json(args.summary_file)
    selected_ids = summary["selected_task_ids"]

    problems_all = get_human_eval_plus()
    problems = {task_id: problems_all[task_id] for task_id in selected_ids}
    expected = get_groundtruth(problems, get_human_eval_plus_hash(), set())

    selected_set = set(selected_ids)
    eval_results: Dict[str, List[Dict[str, Any]]] = {task_id: [] for task_id in selected_ids}

    for sample in load_solutions(args.samples_file):
        task_id = sample["task_id"]
        if task_id not in selected_set:
            continue

        solution = (
            sample["solution"]
            if "solution" in sample
            else problems[task_id]["prompt"] + sample["completion"]
        )

        result = check_correctness(
            dataset="humaneval",
            completion_id=0,
            problem=problems[task_id],
            solution=solution,
            expected_output=expected[task_id],
            base_only=False,
            fast_check=False,
            identifier=sample.get("_identifier", task_id),
        )

        eval_results[task_id].append(
            {
                "task_id": task_id,
                "solution": solution,
                "base_status": result["base"][0],
                "plus_status": result["plus"][0],
                "base_fail_tests": [],
                "plus_fail_tests": [],
            }
        )

    out = {
        "hash": get_human_eval_plus_hash(),
        "eval": eval_results,
    }
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    base_pass = sum(1 for task_id in selected_ids if eval_results[task_id][0]["base_status"] == "pass")
    plus_pass = sum(1 for task_id in selected_ids if eval_results[task_id][0]["plus_status"] == "pass")
    print(f"tasks={len(selected_ids)}")
    print(f"hidden_base={base_pass}/{len(selected_ids)}")
    print(f"hidden_plus={plus_pass}/{len(selected_ids)}")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    main()
