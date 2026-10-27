# FraudLens — Data card

**Status of this card:** written when the dataset file was not available, then updated on 2026-10-27 after the OpenML copy was downloaded and profiled (`python -m fraudlens profile` and `reports/data_profile.json`). Numbers marked *(measured)* come from that run; numbers marked *(legacy output)* come from the original notebook's stored output and were not re-measured. Where something could not be checked, the card says so.

## 1. Identification

| | |
| --- | --- |
| Name | *Credit Card Fraud Detection* (a.k.a. `creditcard.csv`, OpenML `creditcard`) |
| Producers | Worldline and the Machine Learning Group of Université Libre de Bruxelles (ULB) |
| Distribution | Kaggle `mlg-ulb/creditcardfraud`; mirrored on OpenML (data id 1597, file `creditcard.arff`) |
| Content | Anonymised credit-card transactions by European cardholders over two consecutive days |
| Citation | Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson, Gianluca Bontempi. *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE Symposium Series on Computational Intelligence (SSCI), 2015. |

## 2. Schema

| Column | Meaning |
| --- | --- |
| `Time` | Seconds elapsed since the first transaction in the dataset (0 … 172,792 *(measured)*, ≈ 48 h) |
| `V1` … `V28` | Principal components of an undisclosed original feature set. **Anonymised; no business meaning is known and none is invented here.** |
| `Amount` | Transaction amount (currency not stated) |
| `Class` | Target: 0 = legitimate, 1 = fraud |

FraudLens checks this schema on every file (`fraudlens/data.py`); it does not assume that any CSV it is given follows it.

## 3. Size and balance

*(measured on the OpenML copy, 2026-10-27; `reports/data_profile.json`)*

- 284,807 rows × 31 columns; 492 frauds (0.173 %) and 284,315 legitimate transactions.
- No missing values; 1,081 exact duplicate rows.
- After removing exact duplicates before splitting (the FraudLens default, as in the original notebook): **283,726 rows, 473 frauds (0.167 %)**. Stratified 80/20 split with seed 42: train 226,980 rows (378 frauds), test 56,746 rows (95 frauds).
- `Amount` (de-duplicated): mean 88.47, standard deviation 250.40, minimum 0, maximum 25,691.16; strongly right-skewed. Median amount: 9.82 for frauds, 22.00 for legitimate transactions.
- `Time`: 0 … 172,792 seconds (≈ 48 h).

## 4. Known characteristics and limits

- **Extreme imbalance** (≈ 1 fraud per 580 transactions): accuracy is meaningless; see `docs/METHODOLOGY.md`.
- **Few frauds** (473 after de-duplication): metrics on a 95-fraud test set are noisy (for the selected model's recall of 71/95 = 0.747 the 95 % Wilson interval is 0.65–0.82).
- **Historical, narrow and anonymised**: two days, European cardholders, an unspecified year. It does not represent today's fraud patterns, other geographies, merchant categories or customer segments.
- **PCA features**: `V1`–`V28` cannot be explained in business terms. The PCA was applied by the producers before release, presumably on the whole dataset (this is not documented), so any evaluation inherits a small, unmeasurable interaction between the transformation and the rows later used as a test set.
- **`Time`** is relative to the dataset start and not stationary.
- **Label delay unknown**: the dataset does not say when each fraud was confirmed.

## 5. Licence and terms

| Item | Status |
| --- | --- |
| Kaggle page | The licence could **not** be read automatically (the page needs JavaScript). I believe the dataset is offered under the *Database Contents License (DbCL) v1.0*, but this is **unverified**. **Action: read the "License" and "Citation requests" on the Kaggle page before publishing anything derived from the data.** |
| OpenML copy | OpenML's metadata (read 2026-10-27) declares the licence **"Public"**. |
| Code licence | The MIT licence of this repository covers the *code only*, not the data. |

Because the terms were not fully verified, FraudLens **does not redistribute the data** and `.gitignore` excludes `data/raw/`, `creditcard*.csv` and `*.arff`.

## 6. How to obtain the data

Place the file at **`data/raw/creditcard.csv`** (comma-separated, with the header `Time,V1,…,V28,Amount,Class`).

**Option A — Kaggle (manual, requires an account and acceptance of the dataset terms):** download `creditcardfraud.zip` from <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>, unzip it and move `creditcard.csv` to `data/raw/`.

**Option B — OpenML (no account):** the ARFF file is at <https://openml.org/data/v1/download/1673544/creditcard.arff> (data id 1597; 150,829,308 bytes). Download it into a folder of its own, then convert it with the project script (run from the repository root; the script refuses to overwrite an existing CSV):

```bash
python -I scripts/openml_arff_to_csv.py <folder>/creditcard.arff data/raw/creditcard.csv
```

This route was **run on 2026-10-27** for the results in the README. The files I obtained that way have these SHA-256 digests (compare yours; a difference means a different file, not necessarily a wrong one):

| File | Bytes | SHA-256 |
| --- | --- | --- |
| `creditcard.arff` (OpenML) | 150,829,308 | `fdaf12730dc1fc426f318b71349f24f5c5fd00aa1152940be7e7509ae3d89d2a` |
| `data/raw/creditcard.csv` (converted) | 151,255,191 | `990eca3c0935d0dcc0161daf301a71ffad18b16d63f4bd336e0518d638f9e587` |

The numbers are copied as text by the converter, so the values are the ones published on OpenML; I did not compare them with the Kaggle file (not available here), so "same data as Kaggle" is an assumption supported only by identical row, fraud and duplicate counts.

**Verify the file** before training:

```bash
python -m fraudlens profile data/raw/creditcard.csv
```

Expected for the original file: 284,807 rows, 31 columns, 492 frauds, no missing values, 1,081 duplicate rows. Anything else means a different or altered file: stop and investigate. The training run records the file's SHA-256 in `model/model_metadata.json`.

The earlier `data/DATASET.md` pointed to a personal Google Drive copy; it was removed because its owner and integrity cannot be verified.

## 7. Files in this repository derived from the dataset

- `app/sample.csv` — 20 real rows (15 legitimate, 5 fraud) copied from the dataset by the original project. Redistributing dataset rows depends on the unverified licence above. **The repository is already public** (checked 2026-10-27), so these rows are already visible, including in the git history. Options for the owner to decide: keep them if the licence turns out to allow it; or remove the file now (the app already offers a synthetic example file) and, if the licence forbids it, also purge the history — history rewriting and force-pushing were **not** done and need the owner's explicit decision. FraudLens itself does not use this file.
- `reports/predictions/` — per-transaction scores for validation and test rows. Git-ignored by design for the same reason; only aggregate reports (`*.csv`/`*.json` summaries and figures) are meant to be committed.
