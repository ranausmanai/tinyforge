import argparse
import json
import os


def load(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Quality gate for adapter promotion")
    parser.add_argument("--base-eval", required=True)
    parser.add_argument("--tuned-eval", required=True)
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--report-file", required=True)
    args = parser.parse_args()

    b = load(args.base_eval)
    t = load(args.tuned_eval)

    base_task = b["task_pass_rate"]
    tuned_task = t["task_pass_rate"]
    base_test = b["test_pass_rate"]
    tuned_test = t["test_pass_rate"]

    task_delta = tuned_task - base_task
    test_delta = tuned_test - base_test

    keep = (task_delta > 0) or (task_delta == 0 and test_delta > 0)

    report = {
        "base_eval": args.base_eval,
        "tuned_eval": args.tuned_eval,
        "adapter_path": args.adapter_path,
        "base_task_pass_rate": base_task,
        "tuned_task_pass_rate": tuned_task,
        "task_delta": task_delta,
        "base_test_pass_rate": base_test,
        "tuned_test_pass_rate": tuned_test,
        "test_delta": test_delta,
        "decision": "keep" if keep else "reject",
    }

    os.makedirs(os.path.dirname(args.report_file), exist_ok=True)
    with open(args.report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"decision={report['decision']}")
    print(f"task_delta={task_delta:+.3f}")
    print(f"test_delta={test_delta:+.3f}")
    print(f"report={args.report_file}")


if __name__ == "__main__":
    main()
