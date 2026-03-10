import argparse
import json
import os
from typing import Any, Dict, List


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Filter repair pairs by difficulty")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--min-delta", type=int, default=1)
    parser.add_argument("--max-base-passed", type=int, default=-1)
    args = parser.parse_args()

    rows = []
    for row in load_jsonl(args.input_file):
        if row.get("delta_public_passed", 0) < args.min_delta:
            continue
        if args.max_base_passed >= 0 and row.get("base_public_passed", 0) > args.max_base_passed:
            continue
        rows.append(row)

    if not rows:
        raise ValueError("No rows matched filter")

    write_jsonl(args.output_file, rows)
    print(f"rows={len(rows)}")
    print(f"saved={args.output_file}")


if __name__ == "__main__":
    main()
