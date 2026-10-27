# FraudLens — Methodology

This document describes exactly what `python -m fraudlens train` does and why. Every rule below is implemented in the `fraudlens/` package and exercised by tests (test names are given in brackets). It describes a **protocol**; it contains no experimental results. Results are produced by running the protocol and are written to `reports/`.

## 1. Principles

1. **Natural class balance everywhere it is measured.** Validation and test data are never resampled.
2. **Everything learned is learned from training data only**: scaling, SMOTE, model, calibrator, thresholds.
3. **The final test set is sealed.** It is used once, after the model, strategy and thresholds are fixed and written to disk.
4. **One lever at a time.** SMOTE, class weights and "nothing" are compared separately; stacking them is an explicit, separate experiment.
5. **Accuracy is not a headline metric.** With a fraud rate near 0.17 %, predicting "legitimate" for everything is ≈ 99.8 % accurate.
6. **Everything published is measured**, with the seed, the data fingerprint and the library versions recorded next to it.

## 2. Data handling

Code: `fraudlens/data.py`.

- **Schema.** Features `Time, V1…V28, Amount`; target `Class` (0 legitimate, 1 fraud). Columns are matched **by name**, never by position, and `Class` is never inferred to be "the last column" [`test_last_column_is_never_assumed_to_be_the_target`].
- **Labelled vs unlabelled files.** A file with `Class` can be used for training, validation and error analysis. A file without it can be scored and flagged only.
- **Validation before use.** Rejected with a message naming the problem: missing columns, non-numeric, `NaN`, infinite values, `Class` outside {0, 1}, empty file, semicolon-separated file, and columns FraudLens would overwrite on export. Extra columns are allowed, reported, and ignored by the model. Negative `Amount`/`Time` raise a warning. (The legacy app silently scored `NaN` rows as 0.0; see the audit.) [`test_nan_inf_and_non_numeric_are_rejected_not_scored_silently`]
- **Duplicates.** Exact duplicate rows are removed **before** splitting, so an identical transaction can never sit in both train and test. This is a cleaning step, not a learned transformation. The number removed is recorded in the data profile. (`DROP_DUPLICATES` in `config.py`.)
- **`Time`.** Seconds since the first transaction of a two-day window. It is kept as a feature (schema compatibility with the original project), but it is not stationary and a deployed model could not rely on it. Whether it helps is an open question the protocol does not answer; see §11.

## 3. Partitions

Code: `data.split_train_test`, `experiments.make_folds`.

| Partition | How | Used for |
| --- | --- | --- |
| Test (20 %) | `train_test_split(stratify=y, random_state=42)` | One final evaluation, after selection |
| Training (80 %) | the rest | everything else |
| CV folds (5, `smoke` profile: 3) | `StratifiedKFold(shuffle=True, random_state=42)` on the training part | model/strategy comparison; out-of-fold (OOF) scores = *validation* scores |

- Stratification keeps the natural fraud rate in every partition [`test_split_is_stratified_disjoint_and_keeps_natural_distribution`].
- The protocol **refuses** to run if a partition has fewer than 20 frauds or a validation fold fewer than 10 [`test_split_refuses_too_few_frauds`, `test_too_thin_validation_folds_are_refused`].
- Every candidate uses the **same folds** [`test_all_candidates_share_identical_folds`]. Splits are fingerprinted (hash of row labels) in the run metadata so two runs can be compared.

## 4. Pipelines and leakage prevention

Code: `fraudlens/pipelines.py`. Each candidate is an `imblearn.pipeline.Pipeline`:

```text
StandardScaler  →  [SMOTE]  →  model
```

- The scaler is fitted on the training portion of each fold only.
- `imblearn`'s pipeline applies samplers **only during `fit`**. At `predict`/`predict_proba` they are skipped, so validation, test and uploaded rows are never resampled. Tests prove it by spying on `SMOTE.fit_resample`: it is called once, with exactly the training rows, and never at inference [`test_smote_runs_in_fit_only_never_at_inference`, `test_cv_resamples_only_inside_training_folds`].
- SMOTE is **never** applied to the full dataset before splitting (the pitfall described in imbalanced-learn's *Common pitfalls*).

## 5. Baselines and strategies

| Model | `none` | `class_weight` | `smote` |
| --- | --- | --- | --- |
| Dummy (`strategy="prior"`) | ✓ | – | – |
| Logistic Regression | ✓ | `class_weight="balanced"` | ✓ |
| Random Forest | ✓ | `class_weight="balanced"` | ✓ |
| XGBoost | ✓ | `scale_pos_weight = n_neg / n_pos` of the rows passed to `fit` | ✓ |

- **Baselines**: Dummy (floor: AP ≈ prevalence, ROC-AUC 0.5), Logistic Regression and Random Forest without rebalancing (simple linear model, non-linear model).
- **SMOTE**: `SMOTE(sampling_strategy="auto", k_neighbors=5)` — the minority class is oversampled to parity with the majority **inside the training portion**. With a few hundred real frauds this creates many synthetic ones; whether that helps is something the comparison measures, it is not assumed.
- **SMOTE + weights** (`--include-combined`): an explicit extra experiment (labelled `combined`) that reproduces the legacy notebook's configuration. It is reported in the table but is **not a selection candidate** [`test_combined_experiment_is_reported_but_never_auto_selected`].
- **Hyper-parameters are fixed**, not tuned: Logistic Regression `C=1`, `max_iter=1000`; Random Forest 100 trees; XGBoost 200 trees, learning rate 0.05, depth 6, `hist`. No search means no search-related optimism; it also means the results describe these defaults, not each model's best case.
- Seeds: one `RANDOM_STATE` (42) feeds the split, the folds, SMOTE and every model.
- The `smoke` profile (25/40 trees, 3 folds) exists for tests and demos and is recorded in the metadata; **reference runs use `full`**.

## 6. Metrics

Code: `fraudlens/evaluation.py` [`tests/test_evaluation.py`].

- **Average Precision** = `sklearn.metrics.average_precision_score`. It is a step-wise sum over the precision-recall curve, **not** the trapezoidal area; the two differ [`test_average_precision_is_the_sklearn_definition_not_the_trapezoid`]. It is the primary metric because it concentrates on the rare class.
- **ROC-AUC**: threshold-free ranking quality. It can look flattering under heavy imbalance, which is why it is not the primary metric.
- **Threshold metrics** at a given threshold: precision, recall, F1, balanced accuracy, `tn, fp, fn, tp` (sklearn layout `[[tn, fp], [fn, tp]]`, rows = actual) [`test_confusion_counts_orientation`]. A transaction is flagged when `score >= threshold`.
- **Probability metrics**: Brier score and log loss, defined only for scores in [0, 1].
- Context is always carried: `n_obs`, `n_pos`, `prevalence`, and the number of frauds per fold.
- CV results report **mean and sample standard deviation (ddof = 1)** over folds, plus every per-fold value (`fold_metrics.csv`). Cross-validation results and test results live in different files and tables and are never mixed.

## 7. Selection

Code: `experiments.select_best`.

The selected candidate has the **highest mean CV Average Precision on the training part**. The Dummy and `combined` experiments are excluded from the candidates. The report also states the runner-up and whether the gap is within one standard deviation (a gap smaller than the fold-to-fold spread is not evidence of a real difference). The decision is written to `reports/selection.json` **before** the test set is evaluated, and can be re-derived from `model_comparison.csv` alone [`test_selection_is_locked_before_the_test_set_is_evaluated`].

## 8. Thresholds

Code: `fraudlens/thresholds.py`. Detailed in [THRESHOLD_AND_COSTS.md](THRESHOLD_AND_COSTS.md).

Thresholds are chosen on the **OOF validation scores** of the selected model — never on the test set [`test_thresholds_come_from_validation_scores_not_from_the_test_set`]. The run records: the conventional 0.5 (reference only), the F1-maximising threshold (the default recommendation), and the thresholds achieving 80 % and 90 % recall when reachable. Caveat: OOF scores come from five models trained on 80 % of the training part, while the deployed model is trained on 100 % of it; the scores are comparable but not identical.

## 9. Calibration

Code: `fraudlens/calibration.py` [`tests/test_calibration_errors_stability.py`].

A good ranking does not make a score a probability: SMOTE and class weights shift scores away from real fraud frequencies. The protocol measures this for the selected model:

- `CalibratedClassifierCV(estimator, method, cv=StratifiedKFold(3), ensemble=False)`: the calibrator is fitted on **out-of-fold predictions inside the training rows it receives**; the base estimator is then refitted on all of them. A model is never calibrated on its own training predictions.
- Whether calibration helps is judged by an **outer** CV (nested) on the training part: Brier score and log loss, raw vs calibrated, on the outer validation folds.
- `sigmoid` (Platt) is always studied. `isotonic` only with `--calibration sigmoid isotonic`, and only if each calibration fold holds at least 100 frauds; otherwise it is skipped and the reason is logged.
- **Decision rule**: the calibrated variant becomes the *active* score only if it lowers **both** Brier and log loss versus the raw score. Otherwise the raw score is kept and that conclusion is recorded (`model_metadata.json → calibration.decision`). The reliability curve uses bins holding about the same number of frauds so the high-score region stays readable.
- Thresholds are computed separately for each variant, from that variant's validation scores.

## 10. Stability

Code: `fraudlens/stability.py`.

- **Across folds**: mean, std, min, max and range of the primary metric per configuration (`stability_fold_dispersion.csv`), the per-fold frauds count, and error rates by `Amount` bins on validation data.
- **Across time (stress test)**: train on the earliest 80 % of the *training* rows by `Time`, evaluate on the latest 20 % (`temporal_holdout.json`). It runs inside the training partition so the test set stays sealed, and it is **never used for selection**.
- **What this does not show.** Shuffled folds mix early and late transactions, so fold stability says nothing about stability over time. The dataset spans two days; a temporal hold-out on such a window is a weak proxy for drift. FraudLens makes no claim of temporal robustness.

## 11. Final test evaluation

After step 7 the selected model (raw, and calibrated if trained) and the three reference baselines are refitted on the **full training part** and scored **once** on the test part (`test_results.csv`): at the conventional 0.5 and at the validation-chosen threshold. Only the selected model and the baselines are evaluated — not every candidate — so the test set cannot silently act as a second selection round.

**Statistical caveat.** A single hold-out with on the order of a hundred frauds gives wide uncertainty: a recall of 0.77 on 95 frauds has a 95 % binomial interval of roughly ±8 percentage points. Differences of a few points between models are not meaningful.

## 12. Reproducibility

- Seeds are explicit; folds and splits are fingerprinted; the metadata (`model/model_metadata.json`, copy in `reports/experiment_metadata.json`) records data source and SHA-256, row counts, protocol, selected configuration, thresholds, the SHA-256 of every model file and the versions of Python, NumPy, pandas, scikit-learn, imbalanced-learn, XGBoost and joblib.
- Two runs with the same seed and data produce identical CV tables on the same machine [`test_a_second_run_with_the_same_seed_gives_identical_cv_results`]. Bit-for-bit equality across operating systems, CPU architectures or library versions is **not** guaranteed.
- The model loader checks file hash and library versions and refuses a mismatch (`fraudlens/persistence.py`) [`test_tampered_model_file_is_refused`, `test_library_version_mismatch_is_refused_unless_explicitly_allowed`]. A saved model reproduces the in-memory model's predictions to floating-point precision [`test_saved_model_reproduces_the_predictions_of_the_in_memory_model`].

## 13. Known limitations of the protocol

- Fixed hyper-parameters; no tuning.
- One train/test split (no repeated nested CV over the whole pipeline): the test estimate has high variance.
- `Time` is used as a raw feature; its usefulness and its risk are not studied.
- OOF vs final-model mismatch for thresholds (see §8).
- Calibration and thresholds are measured on the same dataset the model was fit on; they do not transfer to other populations.
- The public dataset is historical, anonymised (PCA), covers two days and one geography; V1–V28 carry no business meaning. Nothing here supports claims about modern fraud, merchant categories or customer segments.
- Tests run on synthetic data and verify **behaviour** (no leakage, correct formulas, reproducibility); they say nothing about performance on real transactions.

## 14. Commands

```bash
python -m fraudlens train                       # reference protocol on data/raw/creditcard.csv (profile 'full')
python -m fraudlens train --synthetic           # demo on random data -> build/synthetic (profile 'smoke')
python -m fraudlens train --include-combined    # also run the explicit SMOTE + class-weights experiment
python -m fraudlens train --calibration sigmoid isotonic
python -m fraudlens profile path/to/file.csv
python -m fraudlens score in.csv --out out.csv [--threshold 0.3]
python -m pytest
```

## References

- imbalanced-learn, *Common pitfalls and recommended practices*: <https://imbalanced-learn.org/stable/common_pitfalls.html>
- imbalanced-learn, `imblearn.pipeline.Pipeline`: <https://imbalanced-learn.org/stable/references/generated/imblearn.pipeline.Pipeline.html>
- scikit-learn, *Metrics and scoring*: <https://scikit-learn.org/stable/modules/model_evaluation.html>
- scikit-learn, *Probability calibration*: <https://scikit-learn.org/stable/modules/calibration.html>
- scikit-learn, *Tuning the decision threshold*: <https://scikit-learn.org/stable/modules/classification_threshold.html>
