# FraudLens — Model card

> **Educational project.** FraudLens is a demonstration of rigorous evaluation on a rare-event classification problem. It is **not** a validated fraud-detection system and must not be used to make decisions about real transactions or customers.

## Model details

- **What "the model" is.** FraudLens does not ship a fixed model. `python -m fraudlens train` compares Dummy, Logistic Regression, Random Forest and XGBoost, each with no rebalancing, class weights and SMOTE (`docs/METHODOLOGY.md`), selects one by cross-validated Average Precision on the training part, and saves it with its metadata. The *selected model, its version and its hash are shown in the app's "About" section and in `model/model_metadata.json`*.
- **Framework.** scikit-learn pipelines (`imblearn.pipeline.Pipeline`: `StandardScaler → [SMOTE] → estimator`), optional `CalibratedClassifierCV` wrapper.
- **Output.** A score in [0, 1] per transaction (`fraud_risk_score`). `score_type` says whether it is a `raw_model_score` or a `calibrated_probability`. A decision (`flagged`) is `score ≥ threshold`; the threshold is a separate, user-adjustable parameter.
- **Version.** `model_version = <training date>-<first 10 hex of the model file's SHA-256>`.
- **Licence.** Code: MIT (see `LICENSE`; the original project's copyright notice is retained). Data: not covered, see `docs/DATA_CARD.md`.

## Intended use

- Learning and demonstrating: imbalance strategies (none / class weights / SMOTE) compared without leakage, threshold analysis, hypothetical cost simulation, probability calibration, error analysis.
- Scoring CSV files that follow the schema `Time, V1…V28, Amount` to explore how a model ranks transactions.

## Out of scope

- Any real banking, payment or customer decision. Any claim that a transaction **is** fraudulent. Any use on data with a different schema or population than the public dataset (a matching column list does not make the data comparable).
- Uploading real cardholder data to the demo app.

## Training and evaluation data

The public *Credit Card Fraud Detection* dataset (see `docs/DATA_CARD.md`): two days of anonymised European card transactions, ≈ 0.17 % frauds, `V1`–`V28` PCA-transformed. Training uses 80 % (stratified); 20 % is held out and used once. Duplicates are removed before splitting.

## Evaluation

- **Primary metric:** Average Precision (cross-validated on the training part for selection; once on the test part for the final report). Also ROC-AUC, precision, recall, F1, balanced accuracy, confusion counts, Brier score, log loss, with the number of frauds always shown.
- **Results (one run on the real dataset, 2026-10-27, seed 42).** Selected by cross-validated AP: **XGBoost without rebalancing** (mean CV AP 0.844 ± 0.028 over 5 folds; the runner-up, Random Forest + SMOTE, is at 0.842, so the choice is practically a tie). On the sealed test set (56,746 transactions, **95 frauds**) at threshold 0.5: AP 0.812, ROC-AUC 0.977, precision 0.973, recall 0.747 (71 caught, 24 missed), 2 false alarms. The Dummy baseline has AP 0.0017; the unrebalanced Random Forest and Logistic Regression baselines have AP 0.788 and 0.692. The 95 % Wilson interval of the recall is 0.65–0.82. All tables, with their source files, are in the README's results section; the numbers are in `reports/model_comparison.csv`, `reports/test_results.csv` and the app's *Model Comparison* page. Results from `--synthetic` runs describe random data and are labelled `synthetic` everywhere (`model_metadata.json`, the app banner, the export notice).
- **Version of the saved model.** `2026-10-27-253dec52a3` (`model/model_metadata.json`; scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, Python 3.14.5). The model files are git-ignored (`model/pipeline_*.joblib`); regenerate them with `python -m fraudlens train`.
- **Calibration.** The sigmoid calibrator worsened Brier score and log loss in nested CV, so the raw scores are kept; on the test set the average raw score (0.00137) is 18 % below the observed fraud rate (0.00167). Isotonic calibration was not studied in this run. Treat `fraud_risk_score` as a ranking score, not a probability.

## Probabilities and thresholds

- A score is **not** automatically a probability. SMOTE and class weights shift scores away from true fraud frequencies; the protocol measures this with nested-CV Brier score and log loss and uses the calibrated variant only if it improves both (`docs/METHODOLOGY.md`, §9). Even then, calibration holds for data like the training data, not for other populations.
- The default threshold shown is the F1-maximising one on **validation** data, not 0.5 and not tuned on the test set. A different threshold trades missed fraud against false alarms and review workload (`docs/THRESHOLD_AND_COSTS.md`). Costs entered in the app are **hypothetical**.

## Limitations

- **Data.** Historical, two days, anonymised, one region, very few frauds (≈ 473 after de-duplication). `V1`–`V28` have no business meaning, so FraudLens makes **no** explanation in terms of merchants, countries or customers.
- **Statistics.** A hold-out of ~100 frauds yields wide intervals (a recall near 0.77 is uncertain by about ±8 points). Fixed hyper-parameters, no tuning. One split.
- **Time.** `Time` is a raw feature; random folds say nothing about stability over time; the temporal stress test is a weak proxy for drift.
- **Operations.** No monitoring, no drift detection, no latency or fairness analysis, no adversarial-robustness study.

## Ethical considerations

- A false positive blocks or burdens a legitimate customer; a false negative lets a loss through. Both are modelled only through user-supplied hypothetical costs.
- A flag is a model output awaiting human review, not an accusation.
- No personal data is intended to be processed. The app handles uploads in memory only and keeps no copy; do not upload real cardholder data.
- The dataset is anonymised but its individual rows are still third-party data: see the licence notes.

## Security note

Model files are Python pickles: **loading one can execute code**. FraudLens verifies the SHA-256 and library versions recorded at training time before loading, which detects accidental or casual substitution but does not make an untrusted pickle safe. Only load files you trained yourself.

## Reproducing

```bash
pip install -r requirements.txt
python -m fraudlens train       # with data/raw/creditcard.csv in place
python -m pytest
streamlit run app/app.py
```
