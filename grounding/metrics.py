"""Binary classification metrics (numpy only)."""
from __future__ import annotations

import numpy as np


def _arrays(y_true, p):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(p, dtype=float)
    if y.shape != p.shape or y.ndim != 1:
        raise ValueError("y_true and probs must be 1-D and the same length")
    if y.size == 0:
        raise ValueError("empty input")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("y_true must be 0/1")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("probs must be in [0, 1]")
    return y, p


def expected_calibration_error(y_true, probs, n_bins: int = 15) -> float:
    """ECE of the positive-class probability, equal-width bins on [0, 1].

    Sum over bins of (bin size / N) * |mean(y) - mean(p)|. Bin i covers
    (lo, hi]; the first bin also includes 0.
    """
    y, p = _arrays(y_true, probs)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def binary_metrics(y_true, probs, threshold: float = 0.5) -> dict:
    """Accuracy, precision/recall/F1 for class 1 ("supported"), macro-F1, ECE."""
    y, p = _arrays(y_true, probs)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    def f1(tp_, fp_, fn_):
        prec = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        rec = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)

    prec, rec, f1_pos = f1(tp, fp, fn)
    _, _, f1_neg = f1(tn, fn, fp)
    return {
        "n": int(y.size),
        "accuracy": (tp + tn) / y.size,
        "precision": prec,
        "recall": rec,
        "f1": f1_pos,
        "macro_f1": (f1_pos + f1_neg) / 2,
        "ece": expected_calibration_error(y, p),
        "threshold": threshold,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def best_threshold(y_true, probs, grid=None) -> float:
    """Threshold maximising accuracy on a (validation) set."""
    y, p = _arrays(y_true, probs)
    grid = np.linspace(0.01, 0.99, 99) if grid is None else grid
    accs = [((p >= t).astype(int) == y).mean() for t in grid]
    return float(grid[int(np.argmax(accs))])
