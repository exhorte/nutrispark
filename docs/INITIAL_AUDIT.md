# FraudLens — Initial audit

Audit date: 2026-10-27 · Scope: the repository as found in `04_code/` (commit `824a17a`, branch `main`).

**Reading guide.** Every statement is tagged:

- **[Confirmed]** — observed directly (file content, command output, stored notebook output, or a probe I ran in this session).
- **[Hypothesis]** — plausible but not verified; the missing evidence is stated.
- **[Not verifiable]** — cannot be checked because `creditcard.csv` is not available locally (see §4).

Nothing below is a performance claim about FraudLens: no model was re-trained or re-evaluated during the audit.

---

## 1. Current architecture

```text
04_code/
├── .gitignore                 # generic Python template (venv/ ignored; data files are NOT)
├── README.md                  # rewritten, honest status table (no scores published)
├── requirements.txt           # numpy, pandas, matplotlib, seaborn, scikit-learn, imbalanced-learn, xgboost, jupyter (lower bounds only)
├── app/
│   ├── app.py                 # 34-line Streamlit uploader/scorer
│   ├── requirements.txt       # streamlit, pandas, scikit-learn, imbalanced-learn, joblib (unpinned)
│   └── sample.csv             # 20 rows (15 legit / 5 fraud) taken from the Kaggle dataset
├── data/DATASET.md            # dataset description + 2 download links
├── model/fraud_pipeline.joblib  # 15.4 MB, tracked in git
└── notebook/credit_card_fraud_detection.ipynb   # 53 cells, outputs stored
```

- Git: 2 commits, author `ExhorteMboumba`, single remote `origin → github.com/exhorte/FraudLens`. There is **no** `upstream` remote; provenance (fork of `ArianJr/credit-card-fraud-detection`) is only visible in the file layout. Working tree was clean.
- No `LICENSE`, no `tests/`, no `.github/workflows/`, no `pyproject.toml`, no lock file, no API.
- A local virtual environment (`venv/`, git-ignored) exists: Python 3.14.5, pandas 3.1.0, NumPy 2.5.4, scikit-learn 1.9.1, imbalanced-learn 0.14.2, XGBoost 3.4.1. Streamlit and pytest were **not** installed (I installed them: Streamlit 1.66.1, pytest 9.1.1).
- The notebook was executed on a different interpreter (kernel `conda-base-py`, Python 3.13.5) than the project venv.

## 2. Existing functionality

| Component | What it does |
| --- | --- |
| Notebook | Loads `creditcard.csv`, EDA, drops exact duplicates, 80/20 stratified split (seed 42), 3-fold stratified CV on the training part with `average_precision`, three imblearn pipelines (StandardScaler → SMOTE → LogReg / RandomForest / XGBoost), picks the best CV model, evaluates it once on the test split, saves the pipeline, writes `sample.csv`. |
| App | Loads the pickled pipeline, threshold slider (0–1, default 0.5), CSV upload, drops `Class` if present, shows probabilities sorted, flags `proba >= threshold`, CSV download. |
| Artifact | imblearn `Pipeline(StandardScaler, SMOTE, RandomForestClassifier)`, 30 input features. |

## 3. Verified functionality

Verified in this session:

1. **[Confirmed]** The artifact can be unpickled. I loaded it through a *restricted* unpickler (allow-list: `sklearn`, `imblearn`, `numpy`, `scipy`, `joblib.numpy_pickle`) because it is a third-party pickle; no other global was requested. Content: `StandardScaler → SMOTE(k=5, seed 42) → RandomForest(100 trees, class_weight='balanced')`, 30 named features (`Time, V1…V28, Amount`).
2. **[Confirmed]** The artifact was produced with **scikit-learn 1.6.1** and the installed version is **1.9.1**: loading emits 104 `InconsistentVersionWarning`. Predictions still run, but sklearn does not guarantee correctness across versions.
3. **[Confirmed]** On the 20-row `sample.csv` the artifact scores the 5 frauds at ≥ 0.99 and the 15 legitimate rows at ≤ 0.01. This is **not** an evaluation: the sample is drawn from the same dataset the model was trained on, so some rows may have been seen in training [Hypothesis — cannot be checked without the full dataset].
4. **[Confirmed]** Behaviour of the current app logic (probes on the artifact):

   | Input | Result |
   | --- | --- |
   | missing columns | raw sklearn `ValueError` traceback |
   | extra column (e.g. an earlier `fraud_probability`) | raw `ValueError` traceback |
   | same columns, different order | raw `ValueError` traceback |
   | non-numeric value | raw `ValueError` traceback |
   | header only (0 rows) | raw `ValueError` traceback |
   | **`NaN` in `Amount`** | **accepted silently; returns a probability of 0.0** |
   | file without `Class` header but 30 columns | accepted |

5. **[Confirmed]** The stored notebook outputs show CV Average Precision (3 folds): LR+SMOTE 0.7521, RF+SMOTE 0.8274, XGB+SMOTE 0.7661, and test ROC-AUC 0.9694 / Average Precision 0.8115 for RF+SMOTE. These are the *stored* outputs of the notebook; I could not reproduce them (no data). They are **not** reused as FraudLens results.

## 4. Data availability

**[Confirmed]** `creditcard.csv` is not present anywhere I could search (project tree, Desktop, Documents, Downloads, `.kaggle`). Consequences:

- Nothing that needs the real data can be re-run in this session: no re-training, no reproduction of the notebook numbers, no real-data validation of the artifact.
- All code is developed and tested on small **synthetic** frames that follow the same schema. Synthetic runs are labelled as such in every artifact they produce and must never be reported as fraud-detection performance.
- The exact procedure to obtain the file is in `docs/DATA_CARD.md`.

## 5. Problems found

### Methodology and correctness

| # | Finding | Status |
| --- | --- | --- |
| M1 | **Confusion-matrix labels are inverted** in notebook cell 42: `cm[0,0]` is printed as `TP`, `cm[0,1]` as `FN`, `cm[1,0]` as `FP`, `cm[1,1]` as `TN`. In sklearn's layout `cm[0,0]=TN, cm[0,1]=FP, cm[1,0]=FN, cm[1,1]=TP`. The printed "TP 56644 / FN 7 / FP 22 / TN 73" is therefore really **TN 56644 / FP 7 / FN 22 / TP 73**, consistent with the report's recall 0.77 = 73/95. | Confirmed |
| M2 | **SMOTE and class weighting are stacked** in every notebook pipeline (`SMOTE` + `class_weight='balanced'` for LR and RF; `SMOTE` + `scale_pos_weight` for XGBoost). The effect of each intervention cannot be separated. | Confirmed |
| M3 | **No baseline.** There is no `DummyClassifier` and no model trained on the natural distribution, so "SMOTE helps" is untestable. | Confirmed |
| M4 | `average_precision_score` is reported under the name "PR-AUC". Average Precision is a step-wise summary of the PR curve, not the trapezoidal area. | Confirmed |
| M5 | Plot title "Confusion Matrix (**Tuned Threshold**)" but no threshold is ever tuned (`predict()` uses 0.5). | Confirmed |
| M6 | The decision threshold is never studied; the app defaults to 0.5. No cost analysis. | Confirmed |
| M7 | `warnings.filterwarnings('ignore')` is set globally in the notebook and hides diagnostics such as XGBoost's *unused parameter* warning. | Confirmed |
| M8 | `use_label_encoder=False` is passed to `XGBClassifier`; XGBoost 3.4.1 reports it as an unused parameter. | Confirmed (probe) |
| M9 | Only 3 CV folds on ≈ 378 training frauds (≈ 126 per fold) and `np.std` (population) over 3 values: the dispersion estimate is very coarse. | Confirmed |
| M10 | No held-out validation data for thresholds or calibration; no calibration analysis; probabilities of a SMOTE+weighted forest are presented as "fraud probability" in the app. | Confirmed |
| M11 | `Time` (seconds since the first transaction of a 2-day window) is used as a raw feature. It cannot generalise to new data and may encode dataset artefacts. | Hypothesis |
| M12 | Duplicates (1,081) are dropped *before* the split. This is acceptable (it prevents identical rows landing in both partitions) but it silently changes the class counts: from the stored outputs the split covers 283,726 rows, i.e. ≈ 473 frauds instead of 492. The README and `DATASET.md` quote the raw numbers. | Confirmed (counts derived from stored outputs) |
| M13 | The model selection itself is sound: candidates are ranked by CV on the training part, and the test part is used once afterwards. No test-set peeking was found. | Confirmed (positive) |
| M14 | SMOTE, scaling and the model are inside one `imblearn.pipeline.Pipeline`, so resampling happens only inside training folds. No leakage through scaling or resampling was found. | Confirmed (positive) |

### Application

| # | Finding | Status |
| --- | --- | --- |
| A1 | No schema validation: missing, extra and re-ordered columns crash with raw tracebacks (probed). | Confirmed |
| A2 | `NaN` values are accepted and produce a score of 0.0 — an invalid row looks like a very safe transaction. | Confirmed (probe) |
| A3 | `Class` is dropped silently, with no distinction between a labelled and an unlabelled file. | Confirmed |
| A4 | Model path is relative to the working directory (`model/fraud_pipeline.joblib`); running from `app/` fails. | Confirmed |
| A5 | The exported CSV carries no model name, version, score type or threshold. | Confirmed |
| A6 | The pickle is loaded at import without any integrity or version check. | Confirmed |
| A7 | `app/requirements.txt` is unpinned; the artifact needs scikit-learn 1.6.x semantics. | Confirmed |

### Repository hygiene, provenance and licensing

| # | Finding | Status |
| --- | --- | --- |
| R1 | **`LICENSE` is missing.** The upstream project (`ArianJr/credit-card-fraud-detection`) ships an MIT licence, "Copyright (c) 2026 Arian"; MIT requires that notice to stay with copies of the code. (I read upstream's `LICENSE` from a zip you had downloaded.) | Confirmed |
| R2 | `.gitignore` does **not** exclude `creditcard.csv` (`git check-ignore` returns nothing). A 144 MB dataset file could be committed by accident. | Confirmed |
| R3 | `data/DATASET.md` points to a personal Google Drive copy of the dataset: unknown owner and integrity, and no licence statement. | Confirmed |
| R4 | The Kaggle licence of the dataset could not be read automatically (the page needs JavaScript). I believe it is the *Database Contents License (DbCL) v1.0*, but this is **not verified**; it must be checked on the Kaggle page before anything derived from the data is redistributed. | Hypothesis |
| R5 | `app/sample.csv` redistributes 20 real rows of the dataset. Given R4, this is an unresolved rights question. | Confirmed (rows) / Hypothesis (rights) |
| R9 | **The GitHub repository `exhorte/FraudLens` is already public** (GitHub API, unauthenticated, checked 2026-10-27: `private: false`, not a fork, 0 stars, 0 forks). The API lists `app/sample.csv` (the 20 dataset rows) and `model/fraud_pipeline.joblib` (the 15.4 MB third-party pickle) in it; the local `origin/main` equalled `HEAD` at the last fetch, so the history also holds `data/DATASET.md` with the Google Drive link. Nothing was changed on the remote. | Confirmed |
| R6 | The comparative reference repository `yaochongchow/credit-card-fraud-detection` has **no licence** (GitHub API: `license: null`). Without a licence no code may be copied; it can only inform ideas. FraudLens copies nothing from it. | Confirmed |
| R7 | A 15.4 MB binary model is tracked in git and cannot be reproduced from the repository (no seed record, no environment record, no data hash). | Confirmed |
| R8 | The OpenML mirror of the dataset (id 1597, name `creditcard`) declares the licence "Public"; this is an alternative, account-free source. It had not been downloaded at audit time (it was later, see the addendum). | Confirmed (metadata only) |

## 6. State of the tests

**[Confirmed]** None. There is no test file, no test configuration and no CI workflow. The notebook is the only "check", and it cannot run without the data.

## 7. What to keep

- The overall idea and workflow (EDA → pipelines → CV → one-shot test evaluation).
- `imblearn.pipeline.Pipeline` with scaler and sampler inside the model (M14).
- The stratified 80/20 split with seed 42 and the removal of exact duplicates before splitting (documented, now an explicit option).
- Logistic Regression, Random Forest and XGBoost as model families; the XGBoost hyper-parameters (200 trees, learning rate 0.05).
- The Streamlit upload → score → download flow and the adjustable threshold.
- The notebook itself, as a historical exploration (it receives a banner pointing to the issues above rather than being rewritten).
- The honest tone of the existing README.

## 8. What to fix

1. Restore the licence notice (R1) and protect against committing data (R2).
2. Replace the stacked SMOTE + weighting with an explicit strategy matrix: *none*, *class weights*, *SMOTE* (M2, M3).
3. Add `DummyClassifier`, unweighted LR and unweighted RF as baselines (M3).
4. Report **Average Precision** under its real name (M4) and the confusion matrix with correct labels (M1).
5. Separate score from decision: threshold analysis chosen on validation data, never on the test set (M5, M6, M10).
6. Validate CSV schemas and values before scoring; reject NaN/Inf/non-numeric; distinguish labelled from unlabelled files (A1–A3).
7. Make artifacts self-describing and checkable: metadata JSON, library versions, SHA-256, explicit failure on a version mismatch (A4–A7, R7).
8. Stop hiding warnings (M7); drop `use_label_encoder` (M8).
9. Replace the Google Drive link with documented, verifiable sources (R3) and flag the unresolved licence question (R4, R5).

## 9. What to create

- A `fraudlens/` package with one module per responsibility (data, pipelines, evaluation, experiments, thresholds, costs, calibration, errors, scoring, persistence).
- A CLI to run the full experiment protocol reproducibly (seeded, shared folds) and write `reports/*`.
- A multi-section Streamlit app (Dashboard, Data Explorer, Model Comparison, Fraud Risk Scoring, Threshold Analysis, Error Analysis, Probability Calibration, Cost Simulation, Export, About / Model Card).
- A test suite on synthetic data (unit + end-to-end), including save/load equivalence and "no resampling at inference".
- `docs/METHODOLOGY.md`, `DATA_CARD.md`, `MODEL_CARD.md`, `THRESHOLD_AND_COSTS.md`, and a README that reports only measured results.

## 10. Prioritised execution plan

| Phase | Work | Blocked by missing data? |
| --- | --- | --- |
| 1 | This audit | No |
| 2 | Package skeleton, config, data validation, pipelines, baselines, licence, `.gitignore` | No |
| 3 | Strategy comparison (shared folds, OOF predictions) | Real numbers need the data; code and tests do not |
| 4 | Metrics, PR curves, reproducible reports with metadata | Same |
| 5 | Threshold analysis and cost simulation | No (pure functions on scores) |
| 6 | Calibration, stability, temporal hold-out | Same as 3 |
| 7 | Error analysis, scoring and CSV export | No |
| 8 | Streamlit integration | No (demo with clearly-labelled synthetic artifacts) |
| 9 | Tests and documentation | No |
| 10 | Final verification and report | Real-data results remain pending |

The single external blocker is the dataset file. Everything else proceeds in parallel and is exercised on synthetic data until the real file is placed under `data/raw/`.

---

## Addendum — after obtaining the data (2026-10-27)

The audit above is kept as written. Later the same day the owner authorised downloading the OpenML copy of the dataset (R8; `creditcard.arff`, 150,829,308 bytes), which was converted to `data/raw/creditcard.csv` and trained on. What this settles:

- **M12 confirmed by measurement:** 284,807 rows − 1,081 exact duplicates = 283,726 rows, **473 frauds** (derived from the notebook's stored outputs; now measured). The README and `DATASET.md` of the original project quoted the raw counts (492).
- **M9 consistent:** the training part holds 378 frauds (the notebook's 3 folds ≈ 126 each); the test part holds 95, as in the notebook's stored split.
- **Not reproduced on purpose:** the notebook's stored scores (item 5 of §3). FraudLens uses a different protocol (5 folds, strategies compared one at a time, no stacked SMOTE + weights), so its numbers are not comparable one-to-one and the notebook's are still not reused.
- **Still open** (not data-dependent): R4/R5/R9 (licence of the dataset, the 20 rows in `app/sample.csv`, the public repository) and R7 (the third-party pickle). Real-data results: README §9.
