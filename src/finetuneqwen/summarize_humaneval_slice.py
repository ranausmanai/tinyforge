import argparse
import json


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Summarize selected HumanEval slice results")
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--eval-file", required=True)
    args = parser.parse_args()

    summary = load_json(args.summary_file)
    eval_data = load_json(args.eval_file)

    selected = summary["selected_task_ids"]
    base_pass = [task_id for task_id in selected if eval_data["eval"][task_id][0]["base_status"] == "pass"]
    plus_pass = [task_id for task_id in selected if eval_data["eval"][task_id][0]["plus_status"] == "pass"]

    print(f"tasks={len(selected)}")
    print(f"public={summary['public_passed']}/{summary['public_total']}")
    print(f"hidden_base={len(base_pass)}/{len(selected)}")
    print(f"hidden_plus={len(plus_pass)}/{len(selected)}")
    print(f"hidden_plus_ids={plus_pass}")


if __name__ == "__main__":
    main()
