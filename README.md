# FraudLens

### Explainable Fraud Detection & Risk Analysis

**Detect suspicious transactions. Understand the trade-offs.**

FraudLens is a reproducible machine-learning project and Streamlit app for credit-card fraud detection under extreme class imbalance. Its point is **how models are evaluated**, not a headline score: leak-free comparison of imbalance strategies, threshold and cost analysis, probability calibration, error analysis, and validated CSV scoring.

> **Educational project.** It is not a validated fraud-detection system and must not be used for real banking decisions. Results on the real dataset are in [Results](#9-results), with their uncertainty (95 test frauds).

## 1. The problem

In the public dataset about 1 transaction in 580 is fraudulent. A model that labels everything "legitimate" is ≈ 99.8 % accurate and useless. Useful work needs rare-event metrics, a decision threshold chosen for a stated trade-off, probabilities one can trust (or knows not to), and an evaluation that cannot leak.

## 2. What it does

| Capability | Where |
| --- | --- |
| Validate a CSV (schema, types, NaN/Inf, labelled vs unlabelled) and refuse bad files with a precise message | `fraudlens/data.py` |
| Compare Dummy / Logistic Regression / Random Forest / XGBoost × *no rebalancing* / *class weights* / *SMOTE* on shared folds | `pipelines.py`, `experiments.py` |
| Rare-event metrics, per-fold results, PR curves | `evaluation.py`, `reports/` |
| Threshold analysis; thresholds chosen on validation data only | `thresholds.py` |
| Hypothetical cost simulation (missed fraud, false alarm, review cost, review capacity) | `costs.py` |
| Calibration study (nested CV, Brier, log loss, reliability curve) | `calibration.py` |
| Stability across folds and a temporal stress test | `stability.py` |
| False-positive / false-negative analysis with filters | `errors.py` |
| Scoring and CSV export with model, version, threshold and score type | `scoring.py` |
| Integrity-checked model files (SHA-256, library versions) | `persistence.py` |
| 10-section Streamlit app | `app/` |

## 3. Architecture

```text
.
├── fraudlens/            # all computation (no Streamlit)
│   ├── config.py         # schema, seeds, protocol, hyper-parameters, paths
│   ├── data.py  pipelines.py  experiments.py  evaluation.py
│   ├── thresholds.py  costs.py  calibration.py  stability.py  errors.py
│   ├── scoring.py  persistence.py  plots.py  appdata.py
│   ├── runner.py         # the end-to-end protocol
│   └── cli.py            # python -m fraudlens {train,profile,score}
├── app/                  # Streamlit UI: app.py (shell) + views.py (10 sections)
├── tests/                # 152 tests on synthetic data
├── docs/                 # INITIAL_AUDIT, METHODOLOGY, DATA_CARD, MODEL_CARD, THRESHOLD_AND_COSTS
├── reports/              # written by `train` (aggregate results; per-row predictions are git-ignored)
├── model/                # written by `train` (+ the legacy artifact, unused)
├── notebook/             # legacy exploration notebook (kept for provenance; has a warning banner)
└── data/raw/             # put creditcard.csv here (git-ignored)
```

Sections of the app: Dashboard · Data Explorer · Model Comparison · Fraud Risk Scoring · Threshold Analysis · Error Analysis · Probability Calibration · Cost Simulation · Export · About / Model Card.

## 4. Stack

Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, matplotlib, Streamlit, pytest. No database, no authentication, no paid service. Tested with Python 3.14.5, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, Streamlit 1.66.1. Other versions are untested; a saved model refuses to load under a different scikit-learn / imbalanced-learn / XGBoost minor version.

## 5. Data

The public *Credit Card Fraud Detection* dataset (Worldline & ULB; anonymised European card transactions, two days; columns `Time`, `V1`–`V28`, `Amount`, `Class`). `V1`–`V28` are PCA components with no known meaning.

The file is **not included** and not redistributed. Its licence could not be verified automatically. Where to get it, how to verify it, and the open licence question: [`docs/DATA_CARD.md`](docs/DATA_CARD.md). Place it at `data/raw/creditcard.csv`.

## 6. Methodology (short)

- Stratified 80/20 train/test; **test sealed** until model, strategy and thresholds are fixed and saved.
- Stratified K-fold on the training part, same folds for every candidate; SMOTE lives **inside** an `imblearn` pipeline, so it only ever touches training rows (tests spy on it to prove this).
- Strategies compared one at a time; SMOTE + class weights only as an explicit extra experiment, never auto-selected.
- Selection by mean CV **Average Precision** (not the trapezoidal "PR-AUC"); thresholds and calibration from validation (out-of-fold) data.
- Seeds, data hash, library versions and model hashes recorded with every run.

Details and every rule's test: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md). Thresholds and costs: [`docs/THRESHOLD_AND_COSTS.md`](docs/THRESHOLD_AND_COSTS.md).

## 7. Models compared

Dummy (prior) · Logistic Regression · Random Forest · XGBoost, each with *no rebalancing*, *class weights* (`class_weight="balanced"`, or `scale_pos_weight` for XGBoost) and *SMOTE*; the Dummy only unrebalanced. Hyper-parameters are fixed defaults (no tuning), listed in `fraudlens/config.py`.

## 8. Install

```bash
python -m venv .venv
# Windows PowerShell:  .\.venv\Scripts\Activate.ps1      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt          # add requirements-dev.txt for pytest and the legacy notebook
```

## 9. Results

One run of `python -m fraudlens train` (profile `full`, seed 42) on 2026-10-27, on the OpenML copy of the dataset (`creditcard.csv`, SHA-256 `990eca3c…e587`, see the [data card](docs/DATA_CARD.md)). It took 29.9 minutes on a laptop (Intel Core i7-8650U, 8 logical cores). Every number below is copied from `reports/` (`model_comparison.csv`, `test_results.csv`, `selection.json`, `threshold_recommendations.json`, `calibration_summary.csv`, `temporal_holdout.json`, `error_rates_by_amount_validation.csv`); the only figures computed here are marked *derived*. No number from the legacy notebook or from the reference repositories is reused.

**Data used.** 284,807 rows, 1,081 exact duplicates removed → 283,726 rows with **473 frauds** (0.167 %). Stratified split: **train 226,980 rows (378 frauds)**, **sealed test 56,746 rows (95 frauds)**.

### Cross-validation (training part, 5 shared stratified folds, 75–76 frauds per validation fold)

Average Precision is `sklearn.metrics.average_precision_score`; ± is the standard deviation over the 5 folds. Precision, recall and F1 are fold means **at the fixed threshold 0.5**.

| Model | Strategy | Average Precision | ROC-AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy (prior) | none | 0.0017 ± 0.0000 | 0.500 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | none | 0.753 ± 0.036 | 0.978 | 0.863 | 0.606 | 0.710 |
| Logistic Regression | class weights | 0.738 ± 0.029 | 0.981 | 0.061 | 0.918 | 0.113 |
| Logistic Regression | SMOTE | 0.743 ± 0.031 | 0.981 | 0.055 | 0.907 | 0.104 |
| Random Forest | none | 0.834 ± 0.035 | 0.939 | 0.940 | 0.778 | 0.849 |
| Random Forest | class weights | 0.835 ± 0.031 | 0.959 | 0.921 | 0.791 | 0.850 |
| Random Forest | SMOTE | 0.842 ± 0.032 | 0.974 | 0.893 | 0.823 | 0.855 |
| **XGBoost** | **none (selected)** | **0.844 ± 0.028** | 0.980 | 0.939 | 0.794 | 0.859 |
| XGBoost | class weights | 0.836 ± 0.029 | 0.978 | 0.830 | 0.823 | 0.825 |
| XGBoost | SMOTE | 0.826 ± 0.038 | 0.977 | 0.458 | 0.846 | 0.593 |

What the table supports, and what it does not:

- **The selection is close to a tie.** XGBoost without rebalancing has the highest mean AP (0.844); the runner-up, Random Forest + SMOTE, is at 0.842. The gap (0.0016) is less than a tenth of the fold-to-fold spread (≈ 0.03), so "XGBoost was selected" does not mean "XGBoost is better than Random Forest". The six tree-based configurations all fall between 0.826 and 0.844.
- **Logistic Regression is lower** on AP (0.74–0.75, about 0.09 below the tree models on average), although its ROC-AUC looks excellent (0.98) and is even higher than the Random Forest's (0.939). ROC-AUC is insensitive to the many false positives that extreme imbalance produces, so it ranks these models differently from AP; this is why AP is the primary metric.
- **Rebalancing did not change AP in a way the folds can resolve** (within each model, strategies differ by at most 0.018, below one fold SD). It **did** change what happens at the default 0.5 threshold: Logistic Regression with class weights or SMOTE flags thousands of legitimate transactions (precision 0.06 and 0.05; 5,458 and 5,948 false positives summed over the folds) for a recall of 0.92 and 0.91, and XGBoost + SMOTE drops from precision 0.94 to 0.46. Rebalancing shifts the scores, so 0.5 means something different for each strategy; a threshold has to be chosen per model on validation data, never copied from another model.

### Final test (sealed; evaluated once; 95 frauds)

The strategy and model were fixed from the cross-validation above, and `selection.json` was written before the test set was touched. Threshold 0.5:

| Model | Average Precision | ROC-AUC | Precision | Recall | F1 | TP | FP | FN | TN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **XGBoost, none (selected)** | **0.812** | 0.977 | 0.973 | 0.747 | 0.845 | 71 | 2 | 24 | 56,649 |
| Random Forest, none (baseline) | 0.788 | 0.924 | 0.972 | 0.726 | 0.831 | 69 | 2 | 26 | 56,649 |
| Logistic Regression, none (baseline) | 0.692 | 0.956 | 0.846 | 0.579 | 0.688 | 55 | 10 | 40 | 56,641 |
| Dummy (prior) | 0.0017 | 0.500 | 0.000 | 0.000 | 0.000 | 0 | 0 | 95 | 56,651 |

For the selected model, Brier score 0.00043, log loss 0.0031 (Dummy: 0.00167 and 0.0124). With the validation-chosen threshold 0.387 instead of 0.5: precision 0.959, recall 0.747, F1 0.840 (71 TP, 3 FP, 24 FN); the test set did not reward the tuned threshold.

**How much to trust these numbers.** With 95 frauds, a 95 % Wilson interval *(derived from the counts above, not in `reports/`)* is **0.65–0.82 for the selected model's recall** and 0.90–0.99 for its precision; the Random Forest baseline's recall interval is 0.63–0.81. The test set therefore cannot separate XGBoost from Random Forest: their AP difference (0.812 vs 0.788, i.e. 0.024) is smaller than the fold-to-fold spread in cross-validation (≈ 0.03), and the recall intervals overlap almost entirely. Both score higher than Logistic Regression here (AP 0.692, recall 0.579), in line with the cross-validation, although the recall intervals of Logistic Regression and XGBoost touch (0.48–0.67 against 0.65–0.82); all three are far above the Dummy. The selected model's test AP (0.812) is below its cross-validation mean (0.844) and inside the range of its individual folds (0.799–0.871).

### Threshold on validation data (out-of-fold scores, 378 frauds)

| Rule | Threshold | Precision | Recall | False positives | Missed frauds |
| --- | --- | --- | --- | --- | --- |
| Maximum F1 (default in the app) | 0.387 | 0.933 | 0.810 | 22 | 72 |
| Highest threshold with recall ≥ 80 % | 0.435 | 0.932 | 0.802 | 22 | 75 |
| Highest threshold with recall ≥ 90 % | 0.00042 | 0.057 | 0.902 | 5,664 | 37 |

Going from the maximum-F1 point to 90 % recall catches 35 more frauds (341 instead of 306) at the price of 5,642 more false alarms, about 160 false alarms per additional fraud *(derived)*. Whether that is worth it is a cost question, which the Cost Simulation page lets you explore with **hypothetical** costs; no cost result is claimed here.

### Calibration (nested cross-validation)

| Scores | Brier | Log loss | Mean predicted | Observed fraud rate |
| --- | --- | --- | --- | --- |
| Raw | 0.000391 | 0.00268 | 0.00147 | 0.00167 |
| Sigmoid-calibrated | 0.000425 | 0.00314 | 0.00167 | 0.00167 |

The sigmoid calibrator made both Brier score and log loss worse, so it is **not** used and the raw scores are kept (the rule: a calibrated variant is activated only if it improves both). Isotonic calibration was **not studied in this run**: the default command compares sigmoid only (`--calibration sigmoid isotonic` adds isotonic, which the protocol allows only with at least 100 frauds per calibration fold; this training part has 378 frauds, i.e. 126 per inner fold, so it would be allowed but borderline in the nested folds). I did not run it, so no claim is made about it. On the test set the raw scores average 0.00137 against an observed rate of 0.00167, i.e. **18 % below** *(derived)*. The reliability curve (`reports/figures/calibration_validation.png`) lies above the diagonal for low scores, where observed fraud is more frequent than predicted. Read `fraud_risk_score` as a **ranking score**, not as a trustworthy probability.

### Stability and errors

- **Folds:** the selected model's AP ranges from 0.799 to 0.871 across the 5 folds (`stability_fold_dispersion.csv`).
- **Temporal stress test** (inside the training part: fit on the earliest 80 % by `Time`, evaluate on the latest 20 %, 64 frauds): AP 0.812, recall 0.734, precision 0.979 at 0.5. One split and 64 frauds: no sign of a collapse, but not evidence of stability under drift.
- **Errors by amount** (validation, threshold 0.387; recall by amount band, number of frauds in brackets): ≤ 3.58: 0.85 (156); 3.58–13.27: 0.71 (42); 13.27–37.12: 0.60 (25); 37.12–100: 0.91 (56); > 100: 0.78 (99). With 25–156 frauds per band, the differences between neighbouring bands are not established.

### Limits of these results

One dataset, 473 frauds, two days, anonymised features; one run with one seed (42) and one split; fixed hyper-parameters (no tuning); `Time` used as a raw feature; I did not repeat the run with other seeds, so sensitivity to the split is not measured. These results show that the protocol works and how models and thresholds behave on this dataset; they are not evidence about any real fraud-detection setting.

Everything is reproducible with `python -m fraudlens train` and the figures are in `reports/figures/`.

## 10. Train

```bash
python -m fraudlens train                    # real data: data/raw/creditcard.csv, reference ('full') protocol
python -m fraudlens train --include-combined # also the explicit SMOTE + class weights experiment
python -m fraudlens train --calibration sigmoid isotonic
python -m fraudlens train --synthetic        # demo on random data -> build/synthetic (NOT real fraud data)
```

The `full` profile trains 10 configurations × 5 folds (50 fits) plus the calibration study and the final fits. Measured on the real dataset (283,726 rows after de-duplication; Python 3.14.5; Intel Core i7-8650U laptop, 8 logical cores; sigmoid calibration only): **29.9 minutes**, of which the Random Forest fits take most (summed over folds: 364 s without rebalancing, 143 s with class weights, 669 s with SMOTE; XGBoost 45–74 s; `fit_seconds_total` in `reports/model_comparison.csv`). Adding `--include-combined` or isotonic calibration will take longer; that was not measured.

## 11. Run the app

```bash
streamlit run app/app.py
```

Without a trained model the app explains how to create one. With `--synthetic` artifacts it shows a permanent "synthetic demo" warning. Uploads are processed in memory only; do not upload real cardholder data. A CSV from the command line: `python -m fraudlens score in.csv --out scored.csv`.

## 12. Tests

```bash
python -m pytest            # 152 tests, about 2 minutes on the development machine (the app tests run the real Streamlit script)
python -m pytest -m "not slow"   # fast unit tests only
```

The last full run reported 152 passed and 6 warnings; the one I inspected is a third-party deprecation (pandas `inplace` inside Streamlit's chart code), not raised by FraudLens code. The tests check behaviour, never fraud performance, and none touches `data/raw/` or the trained model in `model/`.

## 13. Limitations

Educational scope; historical, anonymised, two-day, single-region data with ≈ 473 frauds after de-duplication; wide uncertainty on a ~100-fraud test set; fixed hyper-parameters; `Time` used as a raw feature; random folds say nothing about drift; costs are hypothetical; scores are not probabilities unless calibration says so; no monitoring or fairness analysis. Full list: [`docs/METHODOLOGY.md` §13](docs/METHODOLOGY.md) and [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md).

An independent audit of the repository as inherited, with the problems found (inverted confusion-matrix labels, stacked SMOTE + class weights, silent `NaN` scoring, missing licence file, …): [`docs/INITIAL_AUDIT.md`](docs/INITIAL_AUDIT.md).

## 14. Licence and attributions

- **Code:** MIT, see [`LICENSE`](LICENSE). FraudLens is derived from [ArianJr/credit-card-fraud-detection](https://github.com/ArianJr/credit-card-fraud-detection) (MIT, © 2026 Arian), whose notice is retained. Inherited: the project idea and layout, the legacy notebook (kept, with a warning banner) and the original sample file. The package, the protocol, the app and the tests are new.
- **Comparative reference:** [yaochongchow/credit-card-fraud-detection](https://github.com/yaochongchow/credit-card-fraud-detection) was consulted for the idea of comparing class weights and SMOTE. It declares **no licence**, so **no code or result was taken from it**.
- **Data:** not covered by the MIT licence; not redistributed; terms to verify (see the data card). Cite: A. Dal Pozzolo, O. Caelen, R. A. Johnson, G. Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI 2015.
- **Open items** (the GitHub repository is already public): rights to the 20 dataset rows in `app/sample.csv` (also in the git history), the verified licence of the dataset, and the third-party legacy pickle `model/fraud_pipeline.joblib`. See the data card §7 and audit items R4–R9.
- Methodology references: imbalanced-learn *Common pitfalls* and `Pipeline`; scikit-learn model evaluation, calibration and decision-threshold documentation (links in `docs/METHODOLOGY.md`).
