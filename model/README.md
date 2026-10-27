# `model/`

| File | Origin | Status |
| --- | --- | --- |
| `fraud_pipeline.joblib` | Legacy artifact, trained in the original notebook (scikit-learn 1.6.1, Python 3.13.5). | **Not used** by the app. Kept for provenance. Its pipeline is `StandardScaler → SMOTE → RandomForest(class_weight='balanced')`; loading it under another scikit-learn version raises `InconsistentVersionWarning`. It is a pickle from a third party: do not `joblib.load` it without inspecting it (see `docs/INITIAL_AUDIT.md`, section 3). |
| `pipeline_raw.joblib`, `pipeline_calibrated.joblib` | Written by `python -m fraudlens train`. | Git-ignored (generated; large). |
| `model_metadata.json` | Written by `python -m fraudlens train`. | Records versions, seed, data hash, selected model, thresholds and the SHA-256 of each model file. The app refuses a model file whose hash or library versions do not match. |

A model file is a pickle: **loading it can execute code**. Only load files you generated yourself.
