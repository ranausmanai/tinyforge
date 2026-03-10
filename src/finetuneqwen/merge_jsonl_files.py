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


def write_jsonl(path: str, rows: List[Dict[str, Any]]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Merge multiple JSONL files by task_id")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    merged: Dict[str, Dict[str, Any]] = {}
    for path in args.inputs:
        for row in load_jsonl(path):
            key = row.get("task_id") or json.dumps(row, sort_keys=True)
            merged[key] = row

    rows = sorted(merged.values(), key=lambda row: row.get("task_id", ""))
    write_jsonl(args.output, rows)
    print(f"rows={len(rows)}")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
