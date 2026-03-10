import argparse
import json
import os
import random
from typing import Dict, List


def load_jsonl(path: str) -> List[Dict]:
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
    parser = argparse.ArgumentParser(description="Mix failure-fix rows with rehearsal rows")
    parser.add_argument("--fixes-file", required=True)
    parser.add_argument("--rehearsal-file", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rehearsal-samples", type=int, default=30)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fixes = load_jsonl(args.fixes_file)
    rehearsal = load_jsonl(args.rehearsal_file)

    if len(fixes) < 2:
        raise ValueError("Need at least 2 fix rows")
    if not rehearsal:
        raise ValueError("Rehearsal file is empty")

    rnd = random.Random(args.seed)
    rnd.shuffle(rehearsal)
    rehearsal = rehearsal[: min(args.rehearsal_samples, len(rehearsal))]

    mix: List[Dict] = []
    for r in fixes:
        mix.append({"prompt": r["prompt"], "completion": r["response"], "source": "fix"})
    for r in rehearsal:
        if "response" in r:
            prompt = r["prompt"]
            completion = r["response"]
        elif "completion" in r:
            prompt = r["prompt"]
            completion = r["completion"]
        else:
            continue
        mix.append({"prompt": prompt, "completion": completion, "source": "rehearsal"})

    rnd.shuffle(mix)

    val_n = max(1, int(len(mix) * args.val_size))
    valid = mix[:val_n]
    train = mix[val_n:]

    if not train:
        raise ValueError("Train split empty")

    write_jsonl(os.path.join(args.out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(args.out_dir, "valid.jsonl"), valid)

    print(f"fix_rows={len(fixes)} rehearsal_rows={len(rehearsal)} total={len(mix)}")
    print(f"train={len(train)} valid={len(valid)}")
    print(f"saved_dir={args.out_dir}")


if __name__ == "__main__":
    main()
