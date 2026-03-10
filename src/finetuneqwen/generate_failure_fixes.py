import argparse
import json
import os
import time
from typing import Any, Dict, List

from finetuneqwen.code_eval_utils import evaluate_code_on_task, extract_code, load_tasks


def load_jsonl(path: str, max_rows: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def make_teacher_prompt(task: Dict[str, Any]) -> str:
    tests_json = json.dumps(task["tests"], ensure_ascii=False)
    return (
        "Solve this Python coding task. Return only Python code.\n"
        f"Function name must be exactly: {task['entry_point']}\n\n"
        f"Task:\n{task['prompt']}\n\n"
        "Public tests (must pass all):\n"
        f"{tests_json}\n\n"
        "Output rules:\n"
        "- return only code\n"
        "- no markdown fences\n"
        "- no explanation text\n"
    )


def main():
    parser = argparse.ArgumentParser(description="Generate verified teacher fixes for failure bank")
    parser.add_argument("--failures-file", required=True)
    parser.add_argument("--output-train-file", required=True)
    parser.add_argument("--output-report-file", required=True)
    parser.add_argument("--teacher-model", default="qwen2.5-coder:14b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="none")
    parser.add_argument("--max-failures", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument("--timeout-sec", type=float, default=4.0)
    parser.add_argument("--sleep-sec", type=float, default=0.0)
    args = parser.parse_args()

    try:
        import openai
    except Exception as e:
        raise RuntimeError("openai package is required for teacher generation") from e

    failures = load_jsonl(args.failures_file, args.max_failures)
    if not failures:
        raise ValueError(f"No failures found in {args.failures_file}")

    client = openai.OpenAI(api_key=args.api_key, base_url=args.base_url)

    train_rows: List[Dict[str, str]] = []
    report_rows: List[Dict[str, Any]] = []

    for idx, task in enumerate(failures, start=1):
        prompt = make_teacher_prompt(task)
        fixed = False
        best_passed = 0
        best_total = len(task.get("tests", []))
        best_code = ""
        best_error = ""

        for attempt in range(1, args.max_attempts + 1):
            resp = client.chat.completions.create(
                model=args.teacher_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=600,
            )
            content = (resp.choices[0].message.content or "").strip()
            code = extract_code(content)

            passed, total, errors = evaluate_code_on_task(
                code=code,
                task=task,
                timeout_sec=args.timeout_sec,
            )

            if passed > best_passed:
                best_passed = passed
                best_total = total
                best_code = code
                best_error = "; ".join(errors[:2])

            if passed == total:
                train_rows.append(
                    {
                        "prompt": task["prompt"],
                        "response": code,
                        "source": "failure_teacher_fix",
                        "task_id": task["id"],
                    }
                )
                report_rows.append(
                    {
                        "task_id": task["id"],
                        "fixed": True,
                        "attempt": attempt,
                        "passed_tests": passed,
                        "total_tests": total,
                    }
                )
                fixed = True
                break

            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)

        if not fixed:
            report_rows.append(
                {
                    "task_id": task["id"],
                    "fixed": False,
                    "attempt": args.max_attempts,
                    "passed_tests": best_passed,
                    "total_tests": best_total,
                    "best_error": best_error,
                    "best_code_preview": best_code[:220].replace("\n", "\\n"),
                }
            )

        status = "FIXED" if fixed else "UNFIXED"
        print(f"[{idx}/{len(failures)}] {task['id']}: {status}")

    os.makedirs(os.path.dirname(args.output_train_file), exist_ok=True)
    with open(args.output_train_file, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fixed_n = sum(1 for r in report_rows if r.get("fixed"))
    report = {
        "teacher_model": args.teacher_model,
        "base_url": args.base_url,
        "total_failures": len(failures),
        "fixed": fixed_n,
        "fix_rate": fixed_n / max(1, len(failures)),
        "results": report_rows,
    }

    os.makedirs(os.path.dirname(args.output_report_file), exist_ok=True)
    with open(args.output_report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"fixed={fixed_n}/{len(failures)}")
    print(f"train_file={args.output_train_file}")
    print(f"report_file={args.output_report_file}")


if __name__ == "__main__":
    main()
