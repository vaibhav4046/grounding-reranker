"""Score whether a passage supports a claim.

python predict.py --claim "..." --passage "..."
python predict.py --jsonl pairs.jsonl     # lines of {"claim": ..., "passage": ...}
"""
import argparse
import json
import sys

import torch

from grounding.model import load_checkpoint, predict_proba


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="checkpoints/best")
    ap.add_argument("--claim")
    ap.add_argument("--passage")
    ap.add_argument("--jsonl", help="file with one {claim, passage} object per line")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.jsonl:
        with open(args.jsonl, encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        pairs = [(it["claim"], it["passage"]) for it in items]
    elif args.claim and args.passage:
        pairs = [(args.claim, args.passage)]
    else:
        ap.error("give --claim and --passage, or --jsonl")

    model, tok, meta = load_checkpoint(args.ckpt, args.device)
    probs = predict_proba(model, tok, pairs, meta["max_len"], args.device)
    for (claim, passage), p in zip(pairs, probs):
        verdict = "supported" if p >= args.threshold else "not_supported"
        json.dump({"claim": claim, "passage": passage, "p_supported": round(float(p), 4), "verdict": verdict},
                  sys.stdout, ensure_ascii=False)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
