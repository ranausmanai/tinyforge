import argparse
import re


def main():
    parser = argparse.ArgumentParser(description="Extract quick metrics from MLX LoRA logs")
    parser.add_argument("--log-file", required=True)
    args = parser.parse_args()

    peak_mem = None
    final_train_loss = None
    final_val_loss = None

    train_re = re.compile(r"Iter\s+(\d+):\s+Train loss\s+([0-9.]+).+Peak mem\s+([0-9.]+)\s+GB")
    val_re = re.compile(r"Iter\s+(\d+):\s+Val loss\s+([0-9.]+)")

    with open(args.log_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            mt = train_re.search(line)
            if mt:
                final_train_loss = float(mt.group(2))
                peak_mem = float(mt.group(3))
            mv = val_re.search(line)
            if mv:
                final_val_loss = float(mv.group(2))

    print(f"log_file={args.log_file}")
    print(f"final_train_loss={final_train_loss}")
    print(f"final_val_loss={final_val_loss}")
    print(f"peak_mem_gb={peak_mem}")


if __name__ == "__main__":
    main()
