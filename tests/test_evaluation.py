import numpy as np
import pytest
from sklearn.metrics import auc, average_precision_score, precision_recall_curve

from fraudlens.evaluation import (
    confusion_counts,
    evaluate_scores,
    precision_recall_points,
    probability_metrics,
    ranking_metrics,
    threshold_metrics,
)

Y = np.array([0, 0, 1, 1])
S = np.array([0.1, 0.4, 0.35, 0.8])


def test_confusion_counts_orientation():
    # actual:    0 0 0 0 1 1 1
    # predicted: 0 0 0 1 1 0 0   -> tn=3, fp=1, fn=2, tp=1  (rows = actual, columns = predicted)
    y = [0, 0, 0, 0, 1, 1, 1]
    p = [0, 0, 0, 1, 1, 0, 0]
    assert confusion_counts(y, p) == {"tn": 3, "fp": 1, "fn": 2, "tp": 1}


def test_confusion_counts_when_a_class_is_never_predicted():
    assert confusion_counts([0, 1, 1], [0, 0, 0]) == {"tn": 1, "fp": 0, "fn": 2, "tp": 0}


def test_threshold_metrics_hand_computed():
    m = threshold_metrics(Y, S, 0.5)  # flags only the 0.8 score: tp=1 fp=0 fn=1 tn=2
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 0, 1, 2)
    assert m["precision"] == 1.0 and m["recall"] == 0.5
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx(0.75)
    assert m["n_flagged"] == 1


def test_threshold_is_inclusive():
    assert threshold_metrics([0, 1], [0.2, 0.5], 0.5)["tp"] == 1


def test_no_flagged_transaction_gives_zero_precision_not_an_error():
    m = threshold_metrics(Y, S, 0.99)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["n_flagged"] == 0


def test_average_precision_is_the_sklearn_definition_not_the_trapezoid():
    ap = ranking_metrics(Y, S)["average_precision"]
    assert ap == pytest.approx(average_precision_score(Y, S))
    p, r, _ = precision_recall_curve(Y, S)
    trapezoid = auc(r, p)
    assert ap == pytest.approx(0.8333, abs=1e-3)
    assert abs(ap - trapezoid) > 0.02  # they are genuinely different numbers


def test_ranking_metrics_are_undefined_for_one_class():
    out = ranking_metrics([0, 0, 0], [0.1, 0.2, 0.3])
    assert np.isnan(out["average_precision"]) and np.isnan(out["roc_auc"])


def test_perfect_ranking():
    m = ranking_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["average_precision"] == 1.0 and m["roc_auc"] == 1.0


def test_dummy_prior_scores_give_prevalence_and_chance():
    y = np.array([0] * 98 + [1] * 2)
    m = ranking_metrics(y, np.full(100, 0.02))
    assert m["average_precision"] == pytest.approx(0.02) and m["roc_auc"] == pytest.approx(0.5)


def test_probability_metrics_and_range_check():
    m = probability_metrics(Y, S)
    assert 0 < m["brier"] < 1 and m["log_loss"] > 0
    with pytest.raises(ValueError, match="within"):
        probability_metrics(Y, [0.1, 0.2, 1.5, 0.3])


def test_evaluate_scores_exposes_context_counts():
    m = evaluate_scores(Y, S, 0.5)
    assert m["n_obs"] == 4 and m["n_pos"] == 2 and m["prevalence"] == 0.5
    assert {"average_precision", "roc_auc", "precision", "recall", "f1", "balanced_accuracy", "brier", "log_loss",
            "tn", "fp", "fn", "tp"} <= set(m)


@pytest.mark.parametrize("bad", [[0.1, np.nan, 0.3, 0.4], [0.1, 0.2, 0.3]])
def test_invalid_scores_are_refused(bad):
    with pytest.raises(ValueError):
        evaluate_scores(Y, bad)


def test_empty_input_is_refused():
    with pytest.raises(ValueError):
        evaluate_scores([], [])


def test_precision_recall_points_shape():
    pts = precision_recall_points(Y, S)
    assert list(pts.columns) == ["precision", "recall", "threshold"]
    assert pts["recall"].iloc[-1] == 0.0 and np.isnan(pts["threshold"].iloc[-1])
