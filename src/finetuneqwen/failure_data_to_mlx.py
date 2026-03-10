import argparse
import json
import os
import random
from typing import Dict, List


def load_rows(path: str) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Convert failure-fix dataset to MLX train/valid files")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = load_rows(args.input_file)
    if len(rows) < 2:
        raise ValueError(f"Need at least 2 rows in {args.input_file}, got {len(rows)}")

    rnd = random.Random(args.seed)
    rnd.shuffle(rows)

    val_n = max(1, int(len(rows) * args.val_size))
    valid = rows[:val_n]
    train = rows[val_n:]

    if not train:
        raise ValueError("Train split empty. Increase rows or reduce val_size")

    mlx_train = [{"prompt": r["prompt"], "completion": r["response"]} for r in train]
    mlx_valid = [{"prompt": r["prompt"], "completion": r["response"]} for r in valid]

    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), mlx_train)
    write_jsonl(os.path.join(args.out_dir, "valid.jsonl"), mlx_valid)

    print(f"train={len(mlx_train)} valid={len(mlx_valid)}")
    print(f"saved_dir={args.out_dir}")


if __name__ == "__main__":
    main()
