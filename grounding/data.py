"""Data helpers: label binarisation, stratified subsampling, jsonl I/O.

Kept free of torch so the tests (and CI) run with only numpy/pytest.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

# VitaminC labels -> binary "does the passage support the claim?"
# REFUTES and NOT ENOUGH INFO both mean the citation does not back the claim.
LABEL_MAP = {"SUPPORTS": 1, "REFUTES": 0, "NOT ENOUGH INFO": 0}


def binarize(label: str) -> int:
    try:
        return LABEL_MAP[label]
    except KeyError:
        raise ValueError(f"unknown label: {label!r}") from None


def stratified_sample(rows: list[dict], n: int, seed: int, key: str = "label") -> list[dict]:
    """Sample n rows keeping the per-class proportions of `key`.

    Deterministic for a given seed and input order. Returns all rows (shuffled)
    if n >= len(rows).
    """
    rng = random.Random(seed)
    if n >= len(rows):
        out = list(rows)
        rng.shuffle(out)
        return out
    groups: dict = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    keys = sorted(groups)
    # largest-remainder allocation so the sizes sum to exactly n
    exact = {k: n * len(groups[k]) / len(rows) for k in keys}
    alloc = {k: int(exact[k]) for k in keys}
    short = n - sum(alloc.values())
    for k in sorted(keys, key=lambda k: exact[k] - alloc[k], reverse=True)[:short]:
        alloc[k] += 1
    out = []
    for k in keys:
        out.extend(rng.sample(groups[k], alloc[k]))
    rng.shuffle(out)
    return out


def to_example(row: dict) -> dict:
    """Project a raw VitaminC row onto the fields we use."""
    return {
        "id": row["unique_id"],
        "claim": row["claim"].strip(),
        "evidence": row["evidence"].strip(),
        "label3": row["label"],
        "label": binarize(row["label"]),
        "revision_type": row.get("revision_type"),
    }


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
