"""Evaluate fine-tuned model vs zero-shot NLI vs lexical baseline on the test split.

python evaluate.py --ckpt checkpoints/best
Writes results/metrics.json and results/test_predictions.jsonl.
"""
import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from grounding.data import read_jsonl
from grounding.lexical import LexicalBaseline
from grounding.metrics import best_threshold, binary_metrics
from grounding.model import load_checkpoint, predict_proba

ZS_NAME = "cross-encoder/nli-deberta-v3-small"


@torch.no_grad()
def zero_shot_proba(model, tok, pairs, device, batch_size=64):
    ent = {v.lower(): int(k) for k, v in model.config.id2label.items()}["entailment"]
    out = []
    for i in range(0, len(pairs), batch_size):
        c, e = zip(*pairs[i : i + batch_size])
        # NLI order is (premise, hypothesis) = (evidence, claim); reversed order turns entailment into neutral
        enc = tok(list(e), list(c), truncation="longest_first", max_length=128, padding=True, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), -1)[:, ent].cpu())
    return torch.cat(out).numpy()


def time_per_pair(fn, pairs, warmup=10):
    for p in pairs[:warmup]:
        fn([p])
    ts = []
    for p in pairs[warmup:]:
        t = time.perf_counter()
        fn([p])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": round(statistics.median(ts), 2), "p95_ms": round(ts[int(0.95 * (len(ts) - 1))], 2), "n": len(ts)}


def throughput(fn, pairs):
    fn(pairs[:64])  # warmup
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t = time.perf_counter()
    fn(pairs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return round(len(pairs) / (time.perf_counter() - t), 1)


def breakdown(rows, probs, threshold):
    out = {}
    for key in ("label3", "revision_type"):
        for val in sorted({r[key] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r[key] == val]
            y = np.array([rows[i]["label"] for i in idx])
            pred = (probs[idx] >= threshold).astype(int)
            out[f"{key}={val}"] = {"n": len(idx), "accuracy": round(float((pred == y).mean()), 4)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--latency-gpu-n", type=int, default=300)
    ap.add_argument("--latency-cpu-n", type=int, default=100)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train = read_jsonl(Path(args.data) / "train.jsonl")
    val = read_jsonl(Path(args.data) / "val.jsonl")
    test = read_jsonl(Path(args.data) / "test.jsonl")
    pairs = lambda rows: [(r["claim"], r["evidence"]) for r in rows]
    y_val = np.array([r["label"] for r in val])
    y_test = np.array([r["label"] for r in test])
    results = {"n_test": len(test), "models": {}, "breakdown": {}, "latency": {}}

    # 1. fine-tuned cross-encoder
    model, tok, meta = load_checkpoint(args.ckpt, device)
    ft = lambda ps: predict_proba(model, tok, ps, meta["max_len"], device)
    t = time.perf_counter()
    p_ft = ft(pairs(test))
    results["models"]["finetuned"] = binary_metrics(y_test, p_ft)
    results["models"]["finetuned"]["eval_seconds"] = round(time.perf_counter() - t, 1)
    results["breakdown"]["finetuned"] = breakdown(test, p_ft, 0.5)

    # 2. zero-shot NLI cross-encoder (same backbone, trained on SNLI+MNLI only)
    zs = AutoModelForSequenceClassification.from_pretrained(ZS_NAME).to(device).eval()
    zs_tok = AutoTokenizer.from_pretrained(ZS_NAME)
    p_zs = zero_shot_proba(zs, zs_tok, pairs(test), device)
    results["models"]["zero_shot_nli"] = binary_metrics(y_test, p_zs)
    t_zs = best_threshold(y_val, zero_shot_proba(zs, zs_tok, pairs(val), device))
    results["models"]["zero_shot_nli_val_threshold"] = binary_metrics(y_test, p_zs, threshold=t_zs)
    results["breakdown"]["zero_shot_nli"] = breakdown(test, p_zs, 0.5)
    del zs
    torch.cuda.empty_cache()

    # 3. lexical overlap + logistic regression, fit on the same training subset
    lex = LexicalBaseline(seed=args.seed).fit(pairs(train), [r["label"] for r in train])
    p_lex = lex.predict_proba(pairs(test))
    results["models"]["lexical_lr"] = binary_metrics(y_test, p_lex)
    results["breakdown"]["lexical_lr"] = breakdown(test, p_lex, 0.5)

    # majority class for reference
    maj = float(y_test.mean() >= 0.5)
    results["models"]["majority_class"] = {"accuracy": float((y_test == maj).mean())}

    # latency of the fine-tuned model, one pair at a time (the per-citation check)
    rng = np.random.default_rng(args.seed)
    sample = [pairs(test)[i] for i in rng.choice(len(test), args.latency_gpu_n + 10, replace=False)]
    if device == "cuda":
        results["latency"]["gpu_fp16_batch1"] = time_per_pair(ft, sample)
        results["latency"]["gpu_fp16_pairs_per_s_batch64"] = throughput(ft, sample[:256] * 4)
        results["latency"]["gpu"] = torch.cuda.get_device_name(0)
    model_cpu = model.float().to("cpu")
    ft_cpu = lambda ps: predict_proba(model_cpu, tok, ps, meta["max_len"], "cpu", amp=False)
    results["latency"]["cpu_fp32_batch1"] = time_per_pair(ft_cpu, sample[: args.latency_cpu_n + 10])
    results["latency"]["cpu"] = f"{platform.processor()} ({torch.get_num_threads()} torch threads)"
    results["latency"]["lexical_batch1"] = time_per_pair(lex.predict_proba, sample[:110])
    results["torch"] = torch.__version__

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    with (out / "test_predictions.jsonl").open("w", encoding="utf-8") as f:
        for r, a, b, c in zip(test, p_ft, p_zs, p_lex):
            f.write(json.dumps({**r, "p_finetuned": round(float(a), 4), "p_zero_shot": round(float(b), 4),
                                "p_lexical": round(float(c), 4)}, ensure_ascii=False) + "\n")
    for name, m in results["models"].items():
        print(f"{name:30s} acc {m['accuracy']:.4f}" + (f"  f1 {m['f1']:.4f}  ece {m['ece']:.4f}" if "f1" in m else ""))
    print(json.dumps(results["latency"], indent=2))


if __name__ == "__main__":
    main()
