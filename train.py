"""Fine-tune a cross-encoder for claim/passage support. Plain PyTorch loop.

python train.py --seed 13
"""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from grounding.data import read_jsonl
from grounding.metrics import binary_metrics
from grounding.model import CrossEncoder, make_collate, save_checkpoint


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # deterministic algorithm choice where cheap; full determinism on CUDA is not guaranteed
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    probs, labels, loss_sum = [], [], 0.0
    lossf = torch.nn.BCEWithLogitsLoss(reduction="sum")
    for batch in loader:
        y = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(**batch)
        loss_sum += lossf(logits.float(), y).item()
        probs.append(torch.sigmoid(logits.float()).cpu())
        labels.append(y.cpu())
    model.train()
    p, y = torch.cat(probs).numpy(), torch.cat(labels).numpy().astype(int)
    m = binary_metrics(y, p)
    m["loss"] = loss_sum / len(y)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="microsoft/deberta-v3-small")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="checkpoints/best")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=400, help="optimizer steps")
    ap.add_argument("--patience", type=int, default=3, help="evals without val-loss improvement")
    ap.add_argument("--amp", choices=["fp16", "bf16", "off"], default="fp16")
    ap.add_argument("--limit-train", type=int, default=None, help="debug: use first N train rows")
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "off": None}[args.amp] if device == "cuda" else None

    train = read_jsonl(Path(args.data) / "train.jsonl")[: args.limit_train]
    val = read_jsonl(Path(args.data) / "val.jsonl")
    tok = AutoTokenizer.from_pretrained(args.backbone)
    collate = make_collate(tok, args.max_len)
    g = torch.Generator().manual_seed(args.seed)
    train_dl = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate, generator=g)
    val_dl = DataLoader(val, batch_size=64, shuffle=False, collate_fn=collate)

    model = CrossEncoder(args.backbone).to(device)
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    total_steps = math.ceil(len(train_dl) / args.grad_accum) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    lossf = torch.nn.BCEWithLogitsLoss()

    log = {"args": vars(args), "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
           "torch": torch.__version__, "total_steps": total_steps, "evals": []}
    out = Path(args.out)
    best_loss, bad_evals, step, stop = float("inf"), 0, 0, False
    t0 = time.time()
    model.train()
    for epoch in range(args.epochs):
        for i, batch in enumerate(train_dl):
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(**batch)
            loss = lossf(logits.float(), y) / args.grad_accum
            scaler.scale(loss).backward()
            if (i + 1) % args.grad_accum and i + 1 != len(train_dl):
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} loss {loss.item() * args.grad_accum:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if step % args.eval_every == 0 or step == total_steps:
                m = evaluate(model, val_dl, device, amp_dtype)
                m.update(step=step, epoch=epoch, elapsed_s=round(time.time() - t0, 1))
                log["evals"].append(m)
                improved = m["loss"] < best_loss
                print(f"  val loss {m['loss']:.4f} acc {m['accuracy']:.4f} f1 {m['f1']:.4f} ece {m['ece']:.4f}"
                      f"{'  *best*' if improved else ''}", flush=True)
                if improved:
                    best_loss, bad_evals = m["loss"], 0
                    save_checkpoint(model, out, args.max_len, {"seed": args.seed, "step": step})
                else:
                    bad_evals += 1
                    if bad_evals >= args.patience:
                        print(f"early stop at step {step}", flush=True)
                        stop = True
                        break
        if stop:
            break

    log["train_seconds"] = round(time.time() - t0, 1)
    log["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if device == "cuda" else None
    log["best_val_loss"] = best_loss
    out.mkdir(parents=True, exist_ok=True)
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    print(f"done in {log['train_seconds']}s, best val loss {best_loss:.4f}, peak mem {log['peak_gpu_mem_gb']} GB")


if __name__ == "__main__":
    main()
