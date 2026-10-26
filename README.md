# FraudLens

### Explainable Fraud Detection & Risk Analysis

**Detect suspicious transactions. Understand the trade-offs.**

FraudLens is a Python machine-learning project for exploring credit-card fraud detection under extreme class imbalance. It combines a Jupyter notebook for model experimentation with a small Streamlit app that scores uploaded transaction CSV files.

The project is being developed as an educational and portfolio demonstration. Its current model and dataset are **not validated for real-world banking decisions or production use**.

---

## Why FraudLens?

Fraud detection is not an accuracy contest. In a highly imbalanced dataset, a model can appear accurate while missing nearly every fraudulent transaction. A useful evaluation must consider the rare positive class, the trade-off between false alarms and missed fraud, and whether predicted probabilities can be trusted.

FraudLens is designed to make those trade-offs visible and to grow into a reproducible, well-documented fraud-risk analysis application.

## Current project status

The repository currently contains an experimental notebook, a serialized model pipeline, a basic Streamlit scoring interface, and a small sample CSV. The broader evaluation and application capabilities below are **planned**, not claims about features already implemented.

| Capability | Status |
| --- | --- |
| Notebook-based exploration and model training | Available |
| Logistic Regression, Random Forest, and XGBoost experiments | Available in the notebook |
| Stratified train/test split and stratified cross-validation | Present in the notebook |
| SMOTE in training pipelines | Present in the notebook |
| Saved prediction pipeline | Included at `model/fraud_pipeline.joblib` |
| Streamlit CSV scoring, adjustable threshold, and CSV download | Available |
| Input-schema validation and detailed error analysis | Planned |
| Independent comparison of resampling strategies and class weighting | Planned |
| Threshold and cost analysis, probability calibration, and stability reports | Planned |
| Automated tests and a production deployment | Not currently included |

The notebook currently combines techniques in some pipelines—for example, SMOTE and class weighting—so its experiments should not be interpreted as a clean, controlled comparison of those strategies. No benchmark scores are published here: results should be regenerated in the intended environment before being reported.

## What is included

```text
.
├── app/
│   ├── app.py                 # Streamlit transaction-scoring interface
│   ├── requirements.txt       # App dependencies
│   └── sample.csv             # Small example input
├── data/
│   └── DATASET.md             # Dataset description and download information
├── model/
│   └── fraud_pipeline.joblib  # Serialized fitted pipeline
├── notebook/
│   └── credit_card_fraud_detection.ipynb
├── requirements.txt           # Notebook and modeling dependencies
└── README.md
```

The full `creditcard.csv` dataset is not included. The small `app/sample.csv` file is intended to demonstrate the input format; it is not a substitute for the complete dataset or an independent performance test set.

## Dataset

The project is based on the public **Credit Card Fraud Detection** dataset of European card transactions over two days. Its documented version contains 284,807 transactions and 492 fraud cases (about 0.172%). The expected columns are:

- `Time`: elapsed seconds between transactions in the source dataset;
- `V1`–`V28`: anonymized, PCA-transformed features with no directly interpretable business meaning;
- `Amount`: transaction amount;
- `Class`: target label (`0` = legitimate, `1` = fraud).

The original dataset is not tracked in this repository. Obtain it from the [Kaggle dataset page](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), review and comply with its current terms, then place `creditcard.csv` in the project root for the notebook workflow. Dataset details and an alternative download reference are in [`data/DATASET.md`](data/DATASET.md).

Do not assume that this historical, anonymized dataset represents current card activity, all geographies, customer groups, or modern fraud patterns. In particular, `V1`–`V28` cannot support explanations framed as merchant categories, countries, or other unavailable business attributes.

## Quick start

### 1. Create an environment and install dependencies

From the project root, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The root requirements include the notebook and modeling stack, including Jupyter, scikit-learn, imbalanced-learn, and XGBoost. To install only the app dependencies in an existing environment, use:

```powershell
pip install -r app\requirements.txt
```

### 2. Run the Streamlit app

Run this command from the project root so the relative model path resolves:

```powershell
python -m streamlit run app\app.py
```

Upload a CSV containing the model's expected transaction features. The current app drops a `Class` column if it is present, calculates fraud probabilities, flags rows at the selected threshold (default `0.50`), sorts by probability, and provides a scored CSV download.

**Input compatibility matters:** the current app does not perform comprehensive schema or data-quality validation. Use the same feature names and compatible values as the training data. Do not treat a successful upload as proof that arbitrary CSV data was interpreted correctly.

### 3. Open the notebook

With the full dataset available at the project root:

```powershell
jupyter lab notebook\credit_card_fraud_detection.ipynb
```

The notebook reads `creditcard.csv` using a relative path. Keep the notebook server's working directory at the project root, or update the path deliberately before running it.

## Current modeling workflow

The notebook currently:

1. Loads `creditcard.csv` and separates `Class` from the features.
2. Creates an 80/20 stratified train/test split with `random_state=42`.
3. Uses three-fold stratified cross-validation on the training partition and records Average Precision for the listed pipelines.
4. Defines Logistic Regression, Random Forest, and XGBoost pipelines that include scaling and SMOTE. The Logistic Regression and Random Forest pipelines also use class weighting; the XGBoost pipeline uses `scale_pos_weight`.
5. Selects a pipeline from the cross-validation results, evaluates it on the held-out test partition, and saves the selected pipeline as `fraud_pipeline.joblib`.

This is a useful starting point, not a complete experimental protocol. In particular, experiments that combine SMOTE with class weighting do not isolate the effect of either intervention. The project roadmap prioritizes controlled comparisons, fold-level reporting, explicit threshold selection on validation data, probability calibration, and stronger input checks before drawing broader conclusions.

## Evaluation principles

The next stages of FraudLens are guided by the following principles:

- **Keep the natural class distribution in validation and test data.** Resampling belongs only inside the training folds.
- **Compare against meaningful baselines.** Include a dummy classifier and unresampled models before claiming an improvement.
- **Do not optimize on the final test set.** Select models, hyperparameters, and decision thresholds using training and validation data; reserve the test set for final evaluation.
- **Use rare-event metrics.** Report Average Precision, precision, recall, F1, ROC-AUC, and confusion-matrix counts; do not rely on accuracy alone.
- **Separate ranking from probability quality.** Average Precision measures ranking performance; calibration requires separate analysis, such as reliability curves and Brier score.
- **Make operating trade-offs explicit.** A lower threshold can catch more fraud while increasing false alerts and review workload.
- **Report reproducible evidence.** Show the split strategy, seeds, fold-level results, positive-class counts, and the exact experiment behind every published score.

## Roadmap

The intended evolution is from a small demonstration into a transparent fraud-risk analysis workbench:

1. **Audit and strengthen the foundation** — verify data provenance, feature schemas, artifact compatibility, notebook/application consistency, and current limitations.
2. **Build controlled baselines and experiments** — compare DummyClassifier, Logistic Regression, and Random Forest with no resampling, compatible class weighting, and SMOTE in training-only pipelines; include XGBoost where justified.
3. **Improve evaluation and reporting** — save experiment metadata and fold-level results; report Average Precision, ROC-AUC, precision/recall, confusion matrices, and uncertainty across folds.
4. **Analyze decisions and probabilities** — add validation-based threshold analysis, false-positive/false-negative review, hypothetical cost scenarios, and probability calibration.
5. **Grow the Streamlit experience** — add data exploration, model comparison, threshold and error analysis, calibration views, and a model card, alongside robust CSV validation and exports.
6. **Verify and document** — add focused tests, reproducibility instructions, data and license notes, and screenshots only after the corresponding behavior exists.

## Limitations and responsible use

- **Educational prototype:** this software is not a certified fraud-control system, financial recommendation, or production decision service.
- **Human review is essential:** a flagged transaction is a model output, not proof of fraud. Decisions can affect legitimate customers.
- **Dataset limitations:** the source data is historical, narrow in duration, highly anonymized, and not guaranteed to reflect present-day behavior.
- **No business-level explanations:** PCA-transformed `V1`–`V28` features do not reveal the underlying customer or merchant behavior.
- **Thresholds encode trade-offs:** they should be selected for a clearly stated validation scenario, not copied as universal defaults.
- **Costs are assumptions:** any future cost simulation would use user-supplied hypothetical costs, not estimates of actual bank losses.
- **Serialized model trust:** `joblib` artifacts use Python object deserialization. Load only artifacts from a trusted source, and keep the library versions compatible with those used to train the model.
- **Privacy:** do not upload real cardholder or other sensitive transaction data to this demonstration app.
- **Licensing:** verify the dataset terms, original project attribution, and third-party component licenses before redistribution or public deployment.

## Dependencies

The main stack is Python, pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost, Jupyter, and Streamlit. See [`requirements.txt`](requirements.txt) and [`app/requirements.txt`](app/requirements.txt) for the dependency declarations.

The saved model was produced by a particular software environment. The repository does not currently pin a complete lockfile or record model-training metadata, so loading the artifact with different library versions may fail or behave differently. Recreate and verify the training environment before relying on its predictions.

## Contributing

Contributions that improve reproducibility, correctness, testing, documentation, or the clarity of the trade-offs are especially welcome. Before adding a model or metric, make sure its evaluation respects the data split and the natural class distribution of validation and test data.

---

FraudLens is an educational project. Use it to study the problem and its trade-offs—not to make unreviewed decisions about real transactions.
