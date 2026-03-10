import argparse
import json
import os
import random
from typing import Dict, Iterable, List, Tuple

from datasets import load_dataset

from finetuneqwen.prepare_data import detect_columns, normalize_sample


def write_jsonl(path: str, rows: Iterable[Dict]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def likely_python(prompt: str, response: str) -> bool:
    prompt_l = prompt.lower()
    response_l = response.lower()
    text = f"{prompt_l}\n{response_l}"

    # Exclude explicit non-Python requests.
    blocked = ["swift", "javascript", "typescript", "java", "c++", "kotlin", "rust"]
    if any(lang in prompt_l for lang in blocked):
        return False

    # Keep only Python-looking examples.
    if "python" in text:
        return True
    if "def " in response_l and ":" in response_l:
        return True
    return False


def stream_collect(
    dataset_name: str,
    split: str,
    max_samples: int,
    seed: int,
    prompt_col: str,
    response_col: str,
    require_python: bool,
) -> List[Dict[str, str]]:
    stream_ds = load_dataset(dataset_name, split=split, streaming=True)

    rows: List[Dict[str, str]] = []
    for row in stream_ds:
        if prompt_col not in row or response_col not in row:
            continue

        sample = normalize_sample(row[prompt_col], row[response_col])
        if sample is None:
            continue

        if require_python and not likely_python(sample["prompt"], sample["response"]):
            continue

        rows.append(sample)
        if len(rows) >= max_samples:
            break

    rnd = random.Random(seed)
    rnd.shuffle(rows)
    return rows


def infer_cols(dataset_name: str, split: str) -> Tuple[str, str]:
    tiny = load_dataset(dataset_name, split=split, streaming=True)
    first = next(iter(tiny))
    return detect_columns(first.keys())


def to_mlx_rows(rows: Iterable[Dict[str, str]]) -> List[Dict[str, str]]:
    return [{"prompt": r["prompt"], "completion": r["response"]} for r in rows]


def main():
    parser = argparse.ArgumentParser(description="Prepare fast pilot dataset for MLX LoRA")
    parser.add_argument("--dataset-name", type=str, default="ise-uiuc/Magicoder-OSS-Instruct-75K")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--val-size", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-col", type=str, default="")
    parser.add_argument("--response-col", type=str, default="")
    parser.add_argument("--require-python", action="store_true")
    parser.add_argument("--out-dir", type=str, default="data/pilot")
    args = parser.parse_args()

    prompt_col, response_col = (args.prompt_col, args.response_col)
    if not prompt_col or not response_col:
        prompt_col, response_col = infer_cols(args.dataset_name, args.split)

    rows = stream_collect(
        dataset_name=args.dataset_name,
        split=args.split,
        max_samples=args.max_samples,
        seed=args.seed,
        prompt_col=prompt_col,
        response_col=response_col,
        require_python=args.require_python,
    )

    if len(rows) < 200:
        raise ValueError(
            f"Too few rows collected ({len(rows)}). Increase --max-samples or relax filters."
        )

    val_n = max(1, int(len(rows) * args.val_size))
    val_rows = rows[:val_n]
    train_rows = rows[val_n:]

    proc_train = os.path.join(args.out_dir, "processed", "train.jsonl")
    proc_val = os.path.join(args.out_dir, "processed", "val.jsonl")
    mlx_train = os.path.join(args.out_dir, "mlx", "train.jsonl")
    mlx_valid = os.path.join(args.out_dir, "mlx", "valid.jsonl")

    write_jsonl(proc_train, train_rows)
    write_jsonl(proc_val, val_rows)
    write_jsonl(mlx_train, to_mlx_rows(train_rows))
    write_jsonl(mlx_valid, to_mlx_rows(val_rows))

    print(f"prompt_col={prompt_col} response_col={response_col}")
    print(f"train_samples={len(train_rows)} val_samples={len(val_rows)}")
    print(f"processed_train={proc_train}")
    print(f"mlx_train={mlx_train}")


if __name__ == "__main__":
    main()
