"""Download VitaminC and write fixed, seeded subsets to data/*.jsonl.

python prepare_data.py --train 60000 --val 5000 --seed 13
Test = the full VitaminC test split.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from grounding.data import stratified_sample, to_example, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=60000)
    ap.add_argument("--val", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    ds = load_dataset("tals/vitaminc")
    sizes = {"train": args.train, "val": args.val, "test": None}
    src = {"train": "train", "val": "validation", "test": "test"}
    summary = {"seed": args.seed, "source": "tals/vitaminc", "splits": {}}
    for split, n in sizes.items():
        rows = [to_example(r) for r in ds[src[split]]]
        if n is not None:
            rows = stratified_sample(rows, n, seed=args.seed, key="label3")
        path = Path(args.out) / f"{split}.jsonl"
        write_jsonl(path, rows)
        summary["splits"][split] = {
            "n": len(rows),
            "label3": dict(Counter(r["label3"] for r in rows)),
            "supported_rate": round(sum(r["label"] for r in rows) / len(rows), 4),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    Path(args.out, "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
