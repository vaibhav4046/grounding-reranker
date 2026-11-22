from collections import Counter

import pytest

from grounding.data import binarize, read_jsonl, stratified_sample, to_example, write_jsonl
from grounding.lexical import features, tokens


def rows(n_a, n_b):
    return [{"id": i, "label": "A"} for i in range(n_a)] + [{"id": n_a + i, "label": "B"} for i in range(n_b)]


def test_binarize():
    assert binarize("SUPPORTS") == 1
    assert binarize("REFUTES") == 0
    assert binarize("NOT ENOUGH INFO") == 0
    with pytest.raises(ValueError):
        binarize("supports")


def test_stratified_keeps_proportions_and_size():
    s = stratified_sample(rows(700, 300), 100, seed=1)
    assert len(s) == 100
    assert Counter(r["label"] for r in s) == {"A": 70, "B": 30}
    assert len({r["id"] for r in s}) == 100  # no duplicates


def test_stratified_exact_size_with_remainders():
    s = stratified_sample(rows(5, 5) + [{"id": 99, "label": "C"}], 7, seed=0)
    assert len(s) == 7


def test_stratified_is_deterministic():
    data = rows(500, 500)
    a = [r["id"] for r in stratified_sample(data, 50, seed=3)]
    b = [r["id"] for r in stratified_sample(data, 50, seed=3)]
    c = [r["id"] for r in stratified_sample(data, 50, seed=4)]
    assert a == b and a != c


def test_stratified_n_larger_than_data_returns_all():
    assert len(stratified_sample(rows(3, 2), 10, seed=0)) == 5


def test_to_example_and_jsonl_roundtrip(tmp_path):
    raw = {"unique_id": "x1", "claim": " Paris is in France ", "evidence": "Paris is the capital of France.",
           "label": "SUPPORTS", "revision_type": "real", "page": "Paris"}
    ex = to_example(raw)
    assert ex["claim"] == "Paris is in France" and ex["label"] == 1 and ex["label3"] == "SUPPORTS"
    p = tmp_path / "d.jsonl"
    assert write_jsonl(p, [ex, ex]) == 2
    assert read_jsonl(p) == [ex, ex]


def test_lexical_features():
    assert tokens("It isn't 3.5 km") == ["it", "is", "not", "3.5", "km"]
    uni, bi, num_missing, neg_mismatch, _ = features("Revenue was 10 million", "Revenue was 12 million")
    assert num_missing == 1.0 and neg_mismatch == 0.0 and 0 < uni < 1
    assert features("He is not a doctor", "He is a doctor")[3] == 1.0
    assert features("Paris is in France", "Paris is in France")[:2] == [1.0, 1.0]
