import argparse
import json
import os
import random
from typing import Iterable, Tuple

from datasets import load_dataset

PROMPT_CANDIDATES = [
    "prompt",
    "instruction",
    "question",
    "problem",
    "input",
    "task",
]

RESPONSE_CANDIDATES = [
    "response",
    "output",
    "answer",
    "solution",
    "completion",
    "code",
]


def detect_columns(columns: Iterable[str]) -> Tuple[str, str]:
    cols = list(columns)
    prompt_col = next((c for c in PROMPT_CANDIDATES if c in cols), None)
    response_col = next((c for c in RESPONSE_CANDIDATES if c in cols), None)

    if prompt_col and response_col:
        return prompt_col, response_col

    if len(cols) >= 2:
        return cols[0], cols[1]

    raise ValueError(
        f"Could not detect prompt/response columns from dataset columns: {cols}"
    )


def load_records(args: argparse.Namespace):
    if args.input_jsonl:
        records = []
        with open(args.input_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))
        if not records:
            raise ValueError(f"No records found in {args.input_jsonl}")
        return records

    if not args.dataset_name:
        raise ValueError("Provide either --input-jsonl or --dataset-name")

    ds = load_dataset(args.dataset_name, split=args.split)
    return [row for row in ds]


def normalize_sample(prompt: str, response: str):
    prompt = str(prompt).strip()
    response = str(response).strip()
    if not prompt or not response:
        return None

    text = f"{prompt}\n{response}".lower()
    blocked_tokens = ["humaneval", "mbpp", "openai_humaneval"]
    if any(tok in text for tok in blocked_tokens):
        return None

    return {"prompt": prompt, "response": response}


def write_jsonl(path: str, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare SFT dataset for coding fine-tuning")
    parser.add_argument("--input-jsonl", type=str, default="")
    parser.add_argument("--dataset-name", type=str, default="")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--prompt-col", type=str, default="")
    parser.add_argument("--response-col", type=str, default="")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--val-size", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="data/processed")
    args = parser.parse_args()

    records = load_records(args)
    columns = list(records[0].keys())

    prompt_col = args.prompt_col or detect_columns(columns)[0]
    response_col = args.response_col or detect_columns(columns)[1]

    cleaned = []
    for r in records:
        if prompt_col not in r or response_col not in r:
            continue
        sample = normalize_sample(r[prompt_col], r[response_col])
        if sample is not None:
            cleaned.append(sample)

    if not cleaned:
        raise ValueError("No usable training samples found after cleaning")

    rnd = random.Random(args.seed)
    rnd.shuffle(cleaned)

    if args.max_samples > 0:
        cleaned = cleaned[: args.max_samples]

    val_n = max(1, int(len(cleaned) * args.val_size))
    train = cleaned[val_n:]
    val = cleaned[:val_n]

    if not train:
        raise ValueError("Train split became empty. Increase data or reduce --val-size")

    train_path = os.path.join(args.out_dir, "train.jsonl")
    val_path = os.path.join(args.out_dir, "val.jsonl")

    write_jsonl(train_path, train)
    write_jsonl(val_path, val)

    print(f"prompt_col={prompt_col} response_col={response_col}")
    print(f"wrote {len(train)} train samples -> {train_path}")
    print(f"wrote {len(val)} val samples -> {val_path}")


if __name__ == "__main__":
    main()
