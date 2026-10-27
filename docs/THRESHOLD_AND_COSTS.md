# Thresholds and costs

Code: `fraudlens/thresholds.py`, `fraudlens/costs.py`. App pages: *Threshold Analysis*, *Cost Simulation*.

## 1. Score ≠ decision

The model produces a **score** per transaction. A **threshold** turns it into a decision: *flag if `score ≥ threshold`*. Changing the threshold changes every decision without changing a single score.

- The **precision-recall curve** describes the *ranking* across **all** thresholds. Average Precision summarises it.
- A **confusion matrix** describes **one** threshold. Two models with the same curve can have very different matrices at 0.5.
- 0.5 is a convention. With rebalancing (SMOTE, class weights) scores are shifted, so 0.5 can be far from sensible; without it, scores are often so low that nothing reaches 0.5.

| Lower threshold | Higher threshold |
| --- | --- |
| more transactions flagged | fewer flagged |
| more frauds caught (recall ↑) | more frauds missed (recall ↓) |
| more false alarms and review workload (precision ↓) | fewer false alarms (precision ↑) |

## 2. Choosing a threshold

A threshold is a tuning decision, so it must be chosen on **validation** data — out-of-fold predictions on the training part — never on the test set. The app only offers "Use as active threshold" when the data shown is the validation set [`test_threshold_selection_is_offered_on_validation_data_only`].

| Strategy | Rule (ties go to the higher threshold = fewer alerts) |
| --- | --- |
| `max_f1` | maximise F1 (the default recommendation) |
| `target_recall` | highest threshold with `recall ≥ target` — fewest alerts for that recall |
| `target_precision` | lowest threshold with `precision ≥ target` — most recall for that precision |
| `max_alerts` | lowest threshold keeping `n_flagged ≤ K` (review capacity) |
| `min_cost` | lowest simulated total cost for given cost parameters (§3) |

An unreachable target raises a clear error instead of returning something misleading. Every row of `threshold_analysis_validation_*.csv` and the *Threshold Analysis* table gives threshold, flagged count, TP, FP, TN, FN, precision, recall and F1.

## 3. Cost simulation

All costs are **hypothetical values you provide**, in **one arbitrary currency unit**, applied to the **batch** being analysed. FraudLens does not estimate the losses of any real institution from a public dataset.

```text
total estimated cost =   missed frauds   × cost of a missed fraud
                       + false alarms    × cost of a false alarm
                       + reviewed        × cost of reviewing one flagged transaction
```

- *missed frauds* (`FN`): frauds not caught, including those flagged but beyond the review capacity.
- *false alarms* (`FP`): legitimate transactions that were flagged **and reviewed** (customer friction or a blocked payment).
- *reviewed*: flagged transactions an analyst actually looks at: `min(flagged, capacity)`, i.e. `TP + FP`.

**Assumptions**

1. The false-alarm cost (impact on a customer) and the review cost (analyst time) are separate and both apply to a falsely flagged transaction.
2. **Review capacity K.** When more than K transactions are flagged, only the K highest-scoring are reviewed; the remaining flagged ones are not acted upon, so frauds among them count as missed. The simulation reports whether the capacity was binding.
3. **Missed-fraud cost mode.** `fixed`: each missed fraud costs the same amount. `amount`: each missed fraud costs its own `Amount` × a factor (1.0 = the full amount).
4. Costs must be finite and non-negative; the capacity must be a positive integer. Invalid inputs raise `CostParameterError` and are shown as errors in the app [`test_invalid_cost_parameters_are_refused`].

**Worked example** (the toy case in `tests/test_thresholds_costs.py`): 10 transactions, 3 frauds with scores 0.95, 0.80, 0.40; 7 legitimate with scores up to 0.70. Costs: missed fraud 100, false alarm 10, review 1. At threshold 0.5 the flagged ones are 0.95, 0.80, 0.70: TP = 2, FP = 1, FN = 1. Total = 1 × 100 + 1 × 10 + 3 × 1 = **113** [`test_simulate_costs_matches_hand_computation`]. With a capacity of 1, only the top score is reviewed: TP = 1, FN = 2, FP = 0, total = 2 × 100 + 0 + 1 = 201 [`test_review_capacity_leaves_overflow_unreviewed_and_frauds_missed`].

**Reference scenarios** (no model): *flag nothing* (every fraud is missed) and *review everything* (subject to capacity) bracket what a model must beat.

**How to read the result.** The cost-minimising threshold is a function of the numbers you typed in. Change the assumptions and it moves; that sensitivity is the point of the simulation. It is computed on the data shown, so it is only adoptable as the active threshold when computed on validation data.

## 4. What this does not do

- No calibration of costs to a real business, no uncertainty on the costs, no customer lifetime effects, no fraud-ring or chargeback dynamics.
- No claim that the lowest-cost threshold is "right" for any institution.
