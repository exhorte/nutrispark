import numpy as np
import pandas as pd
import pytest

from fraudlens.costs import (
    CostParameterError,
    CostParams,
    best_threshold_by_cost,
    reference_scenarios,
    simulate_costs,
    total_cost,
)
from fraudlens.thresholds import (
    ThresholdSelectionError,
    candidate_curve,
    select_threshold,
    threshold_table,
)

# 10 transactions, 3 frauds; scores chosen so every threshold has an obvious answer.
Y = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
S = np.array([0.95, 0.80, 0.70, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05, 0.01])


# --- threshold table ---------------------------------------------------------------------
def test_threshold_table_hand_computed():
    t = threshold_table(Y, S, [0.5, 0.35, 0.9]).set_index("threshold")
    assert t.loc[0.5, ["tp", "fp", "fn", "tn"]].tolist() == [2, 1, 1, 6]
    assert t.loc[0.5, "precision"] == pytest.approx(2 / 3) and t.loc[0.5, "recall"] == pytest.approx(2 / 3)
    assert t.loc[0.35, ["tp", "fp"]].tolist() == [3, 1]
    assert t.loc[0.9, ["n_flagged", "tp"]].tolist() == [1, 1]


def test_lower_threshold_flags_more_and_never_lowers_recall():
    t = threshold_table(Y, S, [0.9, 0.5, 0.2, 0.05])  # listed from high to low threshold
    assert t["n_flagged"].is_monotonic_increasing and t["n_flagged"].is_unique
    assert t["recall"].is_monotonic_increasing


def test_candidate_curve_matches_brute_force():
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.1).astype(int)
    s = np.round(rng.random(300), 2)  # many ties on purpose
    curve = candidate_curve(y, s)
    for _, row in curve.iterrows():
        flagged = s >= row["threshold"]
        assert row["n_flagged"] == flagged.sum()
        assert row["tp"] == (flagged & (y == 1)).sum()
        assert row["fn"] == ((~flagged) & (y == 1)).sum()


def test_threshold_functions_refuse_bad_input():
    with pytest.raises(ThresholdSelectionError):
        threshold_table([0, 0, 0], [0.1, 0.2, 0.3])  # no positive
    with pytest.raises(ThresholdSelectionError):
        threshold_table(Y, S, [])
    with pytest.raises(ThresholdSelectionError):
        threshold_table(Y, np.append(S[:-1], np.nan))


# --- selection ---------------------------------------------------------------------------
def test_max_f1_picks_the_best_operating_point_with_ties_to_the_higher_threshold():
    choice = select_threshold(Y, S, "max_f1")
    # flagging the top 2 (>=0.8) gives f1 0.8; the top 4 (>=0.4) gives tp=3, fp=1 -> 0.857 (best)
    assert choice.threshold == 0.40
    assert choice.validation_metrics["f1"] == pytest.approx(6 / 7)


def test_target_recall_returns_highest_threshold_reaching_it():
    assert select_threshold(Y, S, "target_recall", target=0.60).threshold == 0.80
    assert select_threshold(Y, S, "target_recall", target=1.0).threshold == 0.40


def test_target_precision_returns_lowest_threshold_reaching_it():
    assert select_threshold(Y, S, "target_precision", target=1.0).threshold == 0.80
    with pytest.raises(ThresholdSelectionError, match="unreachable"):
        select_threshold(np.array([0, 1]), np.array([0.9, 0.1]), "target_precision", target=1.0)


def test_max_alerts_respects_review_capacity():
    c = select_threshold(Y, S, "max_alerts", max_alerts=3)
    assert c.validation_metrics["n_flagged"] <= 3 and c.threshold == 0.70
    with pytest.raises(ThresholdSelectionError):
        select_threshold(Y, S, "max_alerts", max_alerts=0)


def test_min_cost_selection_follows_the_cost_assumptions():
    cheap_fn = CostParams(cost_fn=1, cost_fp=100)  # false alarms are expensive -> flag little
    dear_fn = CostParams(cost_fn=100, cost_fp=1)  # misses are expensive -> flag a lot
    hi = select_threshold(Y, S, "min_cost", cost_params=cheap_fn).threshold
    lo = select_threshold(Y, S, "min_cost", cost_params=dear_fn).threshold
    assert hi > lo


def test_unknown_strategy_and_missing_params():
    with pytest.raises(ThresholdSelectionError, match="Unknown strategy"):
        select_threshold(Y, S, "magic")
    with pytest.raises(ThresholdSelectionError):
        select_threshold(Y, S, "target_recall")
    with pytest.raises(ThresholdSelectionError):
        select_threshold(Y, S, "min_cost")


# --- costs -------------------------------------------------------------------------------
def test_total_cost_formula():
    p = CostParams(cost_fn=500, cost_fp=20, review_cost=5)
    c = total_cost(tp=3, fp=10, fn=2, params=p)
    assert c["fn_cost_total"] == 1000 and c["fp_cost_total"] == 200 and c["review_cost_total"] == 65
    assert c["total_cost"] == 1265


def test_simulate_costs_matches_hand_computation():
    p = CostParams(cost_fn=100, cost_fp=10, review_cost=1)
    t = simulate_costs(Y, S, [0.5], p).iloc[0]
    # threshold 0.5 flags 3 (tp=2, fp=1), fn=1 -> 100 + 10 + 3
    assert (t["frauds_detected"], t["false_alarms"], t["frauds_missed"]) == (2, 1, 1)
    assert t["total_cost"] == 113


def test_review_capacity_leaves_overflow_unreviewed_and_frauds_missed():
    p = CostParams(cost_fn=100, cost_fp=10, review_cost=1, review_capacity=1)
    t = simulate_costs(Y, S, [0.35], p).iloc[0]
    assert t["n_flagged"] == 4 and t["n_reviewed"] == 1 and t["capacity_binding"]
    assert (t["frauds_detected"], t["frauds_missed"], t["false_alarms"]) == (1, 2, 0)  # only the top score is reviewed
    assert t["total_cost"] == 2 * 100 + 0 + 1


def test_amount_mode_charges_each_missed_fraud_its_amount():
    amounts = np.array([1000, 10, 5, 50, 5, 5, 5, 5, 5, 5])
    p = CostParams(cost_fn=1.0, cost_fp=0, fn_cost_mode="amount")
    t = simulate_costs(Y, S, [0.9], p, amounts=amounts).iloc[0]  # only the 1000 fraud is caught
    assert t["frauds_missed"] == 2 and t["fn_cost_total"] == 60
    with pytest.raises(CostParameterError, match="Amount"):
        simulate_costs(Y, S, [0.9], p)


def test_costs_depend_on_threshold_and_best_is_found():
    p = CostParams(cost_fn=100, cost_fp=10, review_cost=1)
    table = simulate_costs(Y, S, np.linspace(0.01, 0.99, 50), p)
    best = best_threshold_by_cost(table)
    assert best["total_cost"] == table["total_cost"].min()
    assert table["total_cost"].nunique() > 1


def test_reference_scenarios_bookends():
    p = CostParams(cost_fn=100, cost_fp=10, review_cost=1)
    ref = reference_scenarios(Y, p).set_index("scenario")
    assert ref.loc["flag nothing", "total_cost"] == 3 * 100
    assert ref.loc["review everything", "total_cost"] == 7 * 10 + 10 * 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cost_fn=-1, cost_fp=1),
        dict(cost_fn=1, cost_fp=float("nan")),
        dict(cost_fn=float("inf"), cost_fp=1),
        dict(cost_fn="10", cost_fp=1),
        dict(cost_fn=True, cost_fp=1),
        dict(cost_fn=1, cost_fp=1, review_capacity=0),
        dict(cost_fn=1, cost_fp=1, review_capacity=2.5),
        dict(cost_fn=1, cost_fp=1, fn_cost_mode="percent"),
    ],
)
def test_invalid_cost_parameters_are_refused(kwargs):
    with pytest.raises(CostParameterError):
        CostParams(**kwargs)


def test_simulate_costs_refuses_invalid_inputs():
    p = CostParams(cost_fn=1, cost_fp=1)
    with pytest.raises(CostParameterError):
        simulate_costs(Y, S[:-1], [0.5], p)
    with pytest.raises(CostParameterError):
        simulate_costs(Y, S, [], p)
    with pytest.raises(CostParameterError):
        simulate_costs(Y, S, [float("nan")], p)
    with pytest.raises(CostParameterError):
        total_cost(-1, 0, 0, p)
    assert isinstance(simulate_costs(Y, S, [0.5], p), pd.DataFrame)
