# Water Quality Prediction and Analysis

An educational machine learning project that predicts whether a water sample is
**potable** (safe to drink) or **non-potable** from nine physical and chemical
water-quality measurements.

The project covers the full workflow: data inspection, missing-value analysis,
leakage-safe preprocessing, training and comparison of three classifiers,
feature-importance analysis, a sample prediction, and saving the best model as a
complete scikit-learn pipeline. It was completed for the **VOIS AICTE Major
Project** programme.

> **Disclaimer:** This is an educational project. Model predictions are **not** a
> substitute for official laboratory water testing or regulatory assessment.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Dataset](#3-dataset)
4. [Missing-Value Analysis](#4-missing-value-analysis)
5. [Why the Imputer Is Fitted on Training Data Only](#5-why-the-imputer-is-fitted-on-training-data-only)
6. [Preprocessing and Train-Test Split](#6-preprocessing-and-train-test-split)
7. [Models](#7-models)
8. [Model Comparison Results](#8-model-comparison-results)
9. [Feature Importance](#9-feature-importance)
10. [Sample Prediction](#10-sample-prediction)
11. [Technologies and Libraries](#11-technologies-and-libraries)
12. [Installation](#12-installation)
13. [Running the Notebook](#13-running-the-notebook)
14. [Repository Structure](#14-repository-structure)
15. [Limitations and Disclaimer](#15-limitations-and-disclaimer)

---

## 1. Project Overview

Access to clean drinking water is a basic public-health requirement, but raw
water-quality measurements are difficult to interpret directly. This project
builds a reproducible classification workflow that learns from historical
measurements and estimates a potability label for new samples.

The repository contains the final executed notebook, the original dataset, the
saved best model, the model comparison results, and slide-ready charts.

## 2. Problem Statement

Given nine numerical water-quality parameters, predict the binary `Potability`
target:

- `1` — potable (safe for drinking)
- `0` — non-potable (not safe for drinking)

The dataset contains missing values and a moderate class imbalance, so the
project focuses on leakage-safe imputation, stratified evaluation, and honest
model comparison rather than maximising a single headline score.

## 3. Dataset

**Source filename:** `water_potability.csv.xlsx`

| Property | Value |
|---|---|
| Rows | 3,276 |
| Columns | 10 (9 input features + 1 target) |
| Duplicate rows | 0 |
| Potable samples (`1`) | 1,278 (39.01%) |
| Non-potable samples (`0`) | 1,998 (60.99%) |

### Input features

| Feature | Description |
|---|---|
| `ph` | pH value, indicating acidity or alkalinity |
| `Hardness` | Mineral content of the water |
| `Solids` | Total dissolved solids |
| `Chloramines` | Chloramine disinfectant level |
| `Sulfate` | Sulfate concentration |
| `Conductivity` | Electrical conductivity |
| `Organic_carbon` | Organic carbon content |
| `Trihalomethanes` | Disinfection by-product concentration |
| `Turbidity` | Clarity / cloudiness of the water |

**Target:** `Potability` (`1` = potable, `0` = non-potable).

## 4. Missing-Value Analysis

Three features contain missing values; all other columns are complete.

| Feature | Missing values | Share of dataset |
|---|---:|---:|
| `ph` | 491 | 14.99% |
| `Sulfate` | 781 | 23.84% |
| `Trihalomethanes` | 162 | 4.95% |
| **Total missing cells** | **1,434** | — |

![Missing values by feature](missing_values_bar_chart.png)

Missing values are filled with **median imputation**
(`SimpleImputer(strategy="median")`). The median is robust to extreme values and
is suitable for these skewed numerical measurements.

## 5. Why the Imputer Is Fitted on Training Data Only

The imputer is fitted with `fit_transform(X_train)` and then applied to the test
set with `transform(X_test)`. This means the median values are learned **only
from the training data**.

Fitting the imputer on the full dataset would leak test-set information into
training: the medians would already reflect the distribution of the data used for
evaluation. That leakage can make test performance look better than it really is.
Keeping imputation and scaling inside the model pipeline guarantees that the test
set remains untouched until prediction time.

This project uses the following preprocessing pipeline:

```python
Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
```

## 6. Preprocessing and Train-Test Split

- **Features:** the nine water-quality columns.
- **Target:** `Potability`.
- **Split:** stratified 80:20 train-test split with `random_state=42`.
- **Training set:** 2,620 samples (1,598 non-potable, 1,022 potable).
- **Test set:** 656 samples (400 non-potable, 256 potable).
- **Scaling:** `StandardScaler` standardises each feature to zero mean and unit
  variance.

Each model is a single scikit-learn `Pipeline` containing the preprocessing steps
and the classifier, so raw measurements can be passed directly to `predict()`.

## 7. Models

| Model | Configuration |
|---|---|
| Logistic Regression | `random_state=42`, `max_iter=1000` |
| Decision Tree | `random_state=42` |
| Random Forest | `random_state=42`, `n_estimators=100` |

All models are trained on the same raw training data and evaluated on the same
held-out test set.

## 8. Model Comparison Results

Metrics are **weighted averages** on the 656-sample test set, taken from
`model_comparison.csv`.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.6631** | **0.6584** | **0.6631** | **0.6271** |
| Decision Tree | 0.5960 | 0.5919 | 0.5960 | 0.5937 |
| Logistic Regression | 0.6098 | 0.3718 | 0.6098 | 0.4619 |

**Random Forest achieved the best weighted F1-score (0.6271) and accuracy
(0.6631).**

### Confusion matrices (test set)

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 400 | 0 | 256 | 0 |
| Decision Tree | 275 | 125 | 140 | 116 |
| Random Forest | 357 | 43 | 178 | 78 |

Class `1` (potable) is treated as the positive class. Logistic Regression
predicted every test sample as non-potable, so its accuracy equals the
non-potable share of the test set. Random Forest gives the best overall balance,
but still misses many potable samples (potable recall is 78 / 256 ≈ 30.5%).

![Random Forest confusion matrix](ppt_assets/03_confusion_matrix_random_forest.png)

## 9. Feature Importance

Random Forest feature importance measures how much each feature contributes to
reducing impurity across the ensemble. Higher values indicate greater influence
on the model, not proof of causation.

| Feature | Importance |
|---|---:|
| `ph` | 0.1295 |
| `Sulfate` | 0.1283 |
| `Hardness` | 0.1215 |
| `Chloramines` | 0.1156 |
| `Solids` | 0.1123 |
| `Turbidity` | 0.1002 |
| `Conductivity` | 0.0998 |
| `Organic_carbon` | 0.0967 |
| `Trihalomethanes` | 0.0961 |

![Random Forest feature importance](ppt_assets/05_random_forest_feature_importance.png)

## 10. Sample Prediction

The first sample in the held-out test set was passed through the saved Random
Forest pipeline:

| Field | Result |
|---|---|
| Actual class | **Potable (1)** |
| Predicted class | **Non-potable (0)** |
| Predicted probability of potable | **26.0%** |
| Result | Prediction differs from the actual label |

This sample has missing `ph` and `Sulfate` values, which are median-imputed inside
the pipeline before prediction. The mismatch is a useful reminder that a single
prediction is not evidence of water safety.

## 11. Technologies and Libraries

- **Python 3.13.7**
- **pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **scikit-learn** — pipelines, imputation, scaling, models and metrics
- **matplotlib** and **seaborn** — visualisation
- **openpyxl** — reading the Excel dataset
- **joblib** — saving and loading the trained pipeline
- **Jupyter Notebook / ipykernel** — interactive notebook execution

## 12. Installation

Clone the repository and install the pinned dependencies:

```bash
git clone https://github.com/Vaishnavi090307/VOIS-Water-Quality-Prediction.git
cd VOIS-Water-Quality-Prediction
```

Windows:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 13. Running the Notebook

1. Start Jupyter from the repository root:

   ```bash
   jupyter notebook
   ```

2. Open `Water_Quality_Prediction.ipynb`.
3. Run all cells from top to bottom.

The notebook reads the dataset with a relative path, so it must be run from the
repository root. Re-running the modelling cells recreates
`best_water_quality_model.pkl` and `model_comparison.csv`.

## 14. Repository Structure

```text
VOIS-Water-Quality-Prediction/
├── Water_Quality_Prediction.ipynb      # final executed notebook
├── water_potability.csv.xlsx           # original dataset (unchanged)
├── best_water_quality_model.pkl        # saved Random Forest pipeline
├── model_comparison.csv                # actual test-set metrics
├── missing_values_bar_chart.png        # missing-value chart
├── ppt_assets/                         # slide-ready charts and screenshots
│   ├── README.txt
│   ├── 01_confusion_matrix_logistic_regression.png
│   ├── ...
│   └── 12_screenshot_sample_prediction.png
├── docs/
│   └── PROJECT_REPORT.md               # concise technical report
├── README.md
├── requirements.txt
└── .gitignore
```

## 15. Limitations and Disclaimer

- The dataset is relatively small (3,276 rows) and imbalanced (1,278 potable vs
  1,998 non-potable).
- Random Forest has the best F1-score, but potable recall is only about 30.5%:
  many potable samples are predicted as non-potable.
- Logistic Regression is degenerate on this feature set: it predicts only the
  majority class on the test set.
- Median imputation can hide natural variability, especially for `Sulfate`,
  which is missing in 23.84% of rows.
- Results come from a single stratified train-test split; no cross-validation or
  extensive hyperparameter tuning was performed.
- Feature importance indicates association within this model, not causation.
- The data may not represent water conditions in every region or treatment system.
- **This model is an educational demonstration. It must not be used as a
  substitute for certified laboratory water testing, regulatory monitoring, or
  professional public-health decisions.**

---

### Presentation Assets

The `ppt_assets/` folder contains confusion matrices, the feature-importance
chart, a sample-prediction card, the model-comparison table, and screenshots of
the executed notebook. See `ppt_assets/README.txt` for the contents and sources.
