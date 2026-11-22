import numpy as np
import pytest

from grounding.metrics import best_threshold, binary_metrics, expected_calibration_error


def test_perfect_predictions():
    m = binary_metrics([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
    assert m["accuracy"] == 1.0 and m["f1"] == 1.0 and m["macro_f1"] == 1.0
    assert m["confusion"] == {"tp": 2, "fp": 0, "fn": 0, "tn": 2}


def test_f1_hand_computed():
    # preds: 1,1,0,0 vs y: 1,0,1,0 -> tp1 fp1 fn1 tn1
    m = binary_metrics([1, 0, 1, 0], [0.7, 0.6, 0.4, 0.1])
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["accuracy"] == 0.5


def test_no_positive_predictions_gives_zero_f1_not_crash():
    m = binary_metrics([1, 1, 0], [0.1, 0.2, 0.3])
    assert m["f1"] == 0.0 and m["precision"] == 0.0


def test_threshold_is_inclusive():
    assert binary_metrics([1], [0.5])["accuracy"] == 1.0


def test_ece_zero_when_calibrated_per_bin():
    # bin around 0.25: 1 of 4 positive; bin around 0.75: 3 of 4 positive
    y = [1, 0, 0, 0, 1, 1, 1, 0]
    p = [0.25] * 4 + [0.75] * 4
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.0)


def test_ece_overconfident():
    # always says 0.9, right half the time -> ECE 0.4
    assert expected_calibration_error([1, 0, 1, 0], [0.9] * 4) == pytest.approx(0.4)


def test_ece_handles_endpoints():
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == pytest.approx(0.0)


@pytest.mark.parametrize("y,p", [([1, 2], [0.1, 0.2]), ([1], [1.5]), ([], []), ([1, 0], [0.5])])
def test_rejects_bad_input(y, p):
    with pytest.raises(ValueError):
        binary_metrics(y, p)


def test_best_threshold_separates():
    y = np.array([0, 0, 1, 1])
    t = best_threshold(y, [0.1, 0.3, 0.6, 0.9])
    assert 0.3 < t <= 0.6
