"""Lexical baseline: a few overlap features + logistic regression.

Answers "how far does word overlap alone get you?" Fit on the training subset,
no neural model involved.
"""
from __future__ import annotations

import re

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
_NUM = re.compile(r"\d+(?:[.,]\d+)*")
NEGATIONS = {"not", "no", "never", "none", "nor", "n't", "without", "cannot", "neither"}
STOP = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "and", "or", "is", "was",
    "are", "were", "be", "been", "has", "had", "have", "it", "its", "as", "that", "this",
    "with", "from", "which", "who", "than", "s",
}


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower().replace("n't", " not"))


def features(claim: str, evidence: str) -> list[float]:
    c, e = tokens(claim), tokens(evidence)
    c_content = {t for t in c if t not in STOP}
    e_set = set(e)
    uni = len(c_content & e_set) / len(c_content) if c_content else 0.0
    c_bi = set(zip(c, c[1:]))
    bi = len(c_bi & set(zip(e, e[1:]))) / len(c_bi) if c_bi else 0.0
    c_nums, e_nums = set(_NUM.findall(claim)), set(_NUM.findall(evidence))
    num_missing = float(bool(c_nums - e_nums))  # claim states a number the passage lacks
    neg_mismatch = float(bool(NEGATIONS & set(c)) != bool(NEGATIONS & e_set))
    len_ratio = min(len(c) / max(len(e), 1), 3.0)
    return [uni, bi, num_missing, neg_mismatch, len_ratio]


def featurize(pairs) -> np.ndarray:
    return np.array([features(c, e) for c, e in pairs], dtype=float)


class LexicalBaseline:
    def __init__(self, seed: int = 0):
        from sklearn.linear_model import LogisticRegression

        self.clf = LogisticRegression(max_iter=1000, random_state=seed)

    def fit(self, pairs, labels):
        self.clf.fit(featurize(pairs), np.asarray(labels))
        return self

    def predict_proba(self, pairs) -> np.ndarray:
        return self.clf.predict_proba(featurize(pairs))[:, 1]
