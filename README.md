# grounding-reranker

[![tests](https://github.com/vaibhav4046/grounding-reranker/actions/workflows/tests.yml/badge.svg)](https://github.com/vaibhav4046/grounding-reranker/actions/workflows/tests.yml)

A small PyTorch cross-encoder that answers one question: **does this cited passage actually
support this claim?** A RAG system with claim-level citations needs this check after
retrieval, because a passage can be on-topic and still not back the sentence that cites it.

I fine-tuned `microsoft/deberta-v3-small` on a 60k-pair subset of
[VitaminC](https://github.com/TalSchuster/VitaminC) on a 6 GB laptop GPU. The training loop
is plain PyTorch. On the full 55,197-pair VitaminC test split it reaches **0.908 accuracy /
0.908 F1** and is well calibrated (**ECE 0.019**). The off-the-shelf NLI cross-encoder with
the same backbone gets 0.699 accuracy, and a lexical-overlap baseline gets 0.621.

## Problem

Input: `(claim, passage)`. Output: P(passage supports the claim).

VitaminC labels are mapped to binary:

- `SUPPORTS` → supported
- `REFUTES` → not supported
- `NOT ENOUGH INFO` → not supported

For a citation check, "contradicts" and "does not say" are the same failure.

VitaminC suits this task because it is contrastive. Many pairs differ from a supported pair by
one revised fact (a number, a date, a name). Those are exactly the near-miss citations a RAG
answer produces.

## Method

| | |
|---|---|
| Data | VitaminC (`tals/vitaminc`, CC BY-SA 3.0). Train: 60,000 rows stratified from 371k by 3-way label. Val: 5,000 from `validation`. Test: the full `test` split (55,197). Seed 13. Each split is 50% supported. Counts and file SHA-256s are in [`data/summary.json`](data/summary.json). |
| Model | `microsoft/deberta-v3-small` encoder (MIT) plus my own head: dropout and `Linear(768→1)` on `[CLS]`. Input is `[CLS] claim [SEP] passage [SEP]`, max 128 tokens, `longest_first` truncation. |
| Loss | `BCEWithLogitsLoss` on a single logit. |
| Training loop | Hand-written in [`train.py`](train.py) (no HF `Trainer`). AdamW (lr 3e-5, wd 0.01, no decay on bias/LayerNorm), linear warmup over 6% of steps then decay, fp16 autocast with `GradScaler`, gradient accumulation 2 (effective batch 32), grad-norm clip 1.0, seeded `random`/`numpy`/`torch`/`DataLoader` generator. |
| Early stopping | Evaluate on val every 400 optimiser steps and keep the checkpoint with the lowest val loss. Stop after 3 evals with no improvement. |
| Run | RTX 3050 Laptop 6 GB, shared with another process. Stopped early at step 2,800 of 3,750. Best checkpoint at step 1,600 (val loss 0.2565, val acc 0.904). 1,915 s wall time, 3.5 GB peak GPU memory. Full log: [`results/train_log.json`](results/train_log.json). |

## Results (VitaminC test, n = 55,197)

| Model | Accuracy | Precision | Recall | F1 | ECE ↓ |
|---|---|---|---|---|---|
| **Fine-tuned cross-encoder (this repo)** | **0.908** | **0.907** | **0.910** | **0.908** | **0.019** |
| Zero-shot NLI `cross-encoder/nli-deberta-v3-small`, P(entail) ≥ 0.5 | 0.699 | 0.821 | 0.511 | 0.630 | 0.269 |
| Same, threshold tuned on val (0.01) | 0.702 | 0.722 | 0.660 | 0.689 | 0.269 |
| Lexical features + logistic regression | 0.621 | 0.625 | 0.609 | 0.617 | 0.053 |
| Majority class | 0.501 | – | – | – | – |

Positive class = supported; threshold 0.5 unless stated. ECE uses 15 equal-width bins on P(supported). Raw numbers are in [`results/metrics.json`](results/metrics.json).

- **Zero-shot baseline.** It has the same backbone, trained on SNLI and MultiNLI only, and it is fed in NLI order: premise = passage, hypothesis = claim. It rejects well (0.88 accuracy on REFUTES) but misses half the true supports. Lowering its threshold all the way to 0.01, the edge of the search grid, still only reaches 0.70. The gap comes from domain and task, not from the threshold.
- **Lexical baseline.** It uses five features: content-word and bigram overlap, a number present in the claim but missing from the passage, a negation mismatch, and the length ratio. It shows how far word overlap alone gets you on this data: not far, because VitaminC's contrastive pairs share almost all their words.

Accuracy by original label (fine-tuned): SUPPORTS 0.910, REFUTES 0.913, NOT ENOUGH INFO 0.886.
It is similar on real Wikipedia revisions (0.907) and synthetic claims (0.909).

**Stricter thresholds.** If a false "supported" costs more than a false alarm, which is usual
for citations, raise the threshold. These figures come from the rounded probabilities in
`results/test_predictions.jsonl`. That file is gitignored and not committed, so this table is
not backed by a file in the repo; `python evaluate.py --ckpt checkpoints/best` with the v0.1.0
weights regenerates it:

| Threshold | Precision | Recall | Accuracy |
|---|---|---|---|
| 0.5 | 0.907 | 0.910 | 0.908 |
| 0.7 | 0.930 | 0.868 | 0.901 |
| 0.8 | 0.943 | 0.830 | 0.890 |
| 0.9 | 0.961 | 0.735 | 0.852 |

**Latency** of the fine-tuned model, one pair at a time (the per-citation case):

| Setting | Median | p95 |
|---|---|---|
| GPU fp16, batch 1 (RTX 3050 Laptop) | 13.3 ms | 22.8 ms |
| GPU fp16, batch 64 | 465 pairs/s | – |
| CPU fp32, batch 1 (Intel laptop CPU, 8 torch threads) | 63.4 ms | 82.9 ms |
| Lexical baseline, batch 1 | 0.17 ms | 0.35 ms |

The GPU was shared with another process during measurement, so treat these as upper bounds.

## Error analysis

Full write-up with example IDs: [`results/error_analysis.md`](results/error_analysis.md). In
a seeded sample of 30 of the 5,084 test errors:

- **Numeric comparisons (5).** "less than $975,000" vs "$979,603". The model matches the number's form but doesn't compare values. This is the most important weakness for citation checking.
- **Topical but not conclusive (5).** The passage is about the same entity but never pins the claim down ("the state has 24 cases": which state?).
- **List membership and counting (3).** A name 14th in a long list gets a score near 0.
- **Swapped role or category (4).** Sitcom vs film; Best Director vs Best Producer. These are mostly near 0.5.
- **Clear support missed (3).** A typo in the claim ("Charles Dicken 's") is enough to flip it.
- **Gold label looks wrong (6).** Examples: a Scream 3 claim labelled supported by a Scream 4 passage, and "Prague Castle lacks tourists" labelled supported. This is my judgement. I did not relabel anything, and all numbers use the original labels.

## Use it

```bash
python predict.py --claim "The film grossed over $500 million." \
                  --passage "It grossed $519.6 million worldwide."
# {"claim": ..., "p_supported": ..., "verdict": "supported"}

python predict.py --jsonl pairs.jsonl     # one {"claim": ..., "passage": ...} per line
python serve.py --port 8765               # HTTP sidecar for non-Python apps (localhost only)
#   POST /score {"pairs":[{"claim":..., "passage":...}]} -> {"scores":[...]}
```

Weights (fp16 `state_dict`, 283 MB) are attached to the
[v0.1.0 release](https://github.com/vaibhav4046/grounding-reranker/releases/tag/v0.1.0).
Put `model.pt` and `config.json` in `checkpoints/best/`. The tokenizer and architecture
config download from the Hugging Face Hub (`microsoft/deberta-v3-small`).

## Reproduce

Python 3.12, CUDA 12.6 wheels. Exact commands used:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

python prepare_data.py --train 60000 --val 5000 --seed 13   # writes data/*.jsonl, check SHA-256s vs data/summary.json
python train.py --seed 13                                   # ~32 min on an RTX 3050 Laptop
python evaluate.py --ckpt checkpoints/best                  # metrics.json + test_predictions.jsonl
pytest -q                                                   # data, metric and model smoke tests (also run in CI)
```

The run is seeded, but CUDA kernels and fp16 are not bit-deterministic, so a re-run will land
close to these numbers rather than on them exactly.

## Limitations

- **One dataset, one domain.** Wikipedia sentences only. I have not measured it on other domains (scientific, legal, enterprise documents), and expect it to be worse there.
- **Sentence-level.** It sees one passage of up to 128 tokens. Claims that need several passages, or context from the previous sentence (pronouns, "the state"), are out of reach.
- **Arithmetic.** Numeric comparisons are its weakest category (see the error analysis).
- **Binary.** It does not separate "contradicted" from "not mentioned".
- **One seed.** I trained a single run, so I have not measured run-to-run variance.
- **Labels.** VitaminC has some label noise in its synthetic claims, so the test numbers carry some noise too.

## Licence

Code: MIT ([`LICENSE`](LICENSE)). Released weights are derived from `microsoft/deberta-v3-small`
(MIT) fine-tuned on VitaminC (CC BY-SA 3.0, built from Wikipedia). To respect ShareAlike, the
weights are released under **CC BY-SA 3.0**.

Cite VitaminC: Schuster, Fisch & Barzilay, *Get Your Vitamin C! Robust Fact Verification with
Contrastive Evidence*, NAACL 2021.
