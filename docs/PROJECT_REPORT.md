# Water Quality Prediction and Analysis — Project Report

- **Programme:** VOIS AICTE Major Project
- **Project type:** Educational machine learning classification project
- **Notebook:** `Water_Quality_Prediction.ipynb`
- **Dataset:** `water_potability.csv.xlsx`

---

## 1. Objective

Build and evaluate a machine learning workflow that predicts the binary
`Potability` label of a water sample from nine physical and chemical
measurements, while demonstrating leakage-safe preprocessing and honest
model comparison.

## 2. Dataset

| Property | Value |
|---|---|
| Samples | 3,276 |
| Input features | 9 |
| Target | `Potability` (1 = potable, 0 = non-potable) |
| Potable samples | 1,278 (39.01%) |
| Non-potable samples | 1,998 (60.99%) |
| Duplicate rows | 0 |

**Input features:** `ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`,
`Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`.

### Missing values

| Feature | Missing | Share |
|---|---:|---:|
| `ph` | 491 | 14.99% |
| `Sulfate` | 781 | 23.84% |
| `Trihalomethanes` | 162 | 4.95% |
| **Total** | **1,434** | — |

The remaining six input features are complete.

## 3. Preprocessing

1. Separate the nine features (`X`) from `Potability` (`y`).
2. Perform a stratified 80:20 train-test split with `random_state=42`.
   - Training: 2,620 samples (1,598 non-potable, 1,022 potable)
   - Test: 656 samples (400 non-potable, 256 potable)
3. Build a preprocessing pipeline:

   ```python
   Pipeline([
       ("imputer", SimpleImputer(strategy="median")),
       ("scaler", StandardScaler()),
   ])
   ```

4. Fit the imputer and scaler on `X_train` only, then transform `X_test`.
5. Embed the preprocessing pipeline inside each model pipeline so that raw
   measurements can be passed directly to `predict()`.

Median imputation is used because the measurements are numerical and can contain
outliers. Fitting only on training data prevents test-set statistics from leaking
into the learned preprocessing parameters.

## 4. Models

| Model | Main settings |
|---|---|
| Logistic Regression | `random_state=42`, `max_iter=1000` |
| Decision Tree | `random_state=42` |
| Random Forest | `random_state=42`, `n_estimators=100` |

## 5. Results

Metrics are weighted averages on the 656-sample test set.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| **Random Forest** | **0.6631** | **0.6584** | **0.6631** | **0.6271** |
| Decision Tree | 0.5960 | 0.5919 | 0.5960 | 0.5937 |
| Logistic Regression | 0.6098 | 0.3718 | 0.6098 | 0.4619 |

### Confusion matrices

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 400 | 0 | 256 | 0 |
| Decision Tree | 275 | 125 | 140 | 116 |
| Random Forest | 357 | 43 | 178 | 78 |

The positive class is potable water (`1`).

Key observations:

- Random Forest is the best model by weighted F1-score (0.6271) and accuracy
  (0.6631).
- Logistic Regression predicts only the majority (non-potable) class on this
  test set, so its accuracy equals the non-potable share.
- Random Forest correctly identifies 357 of 400 non-potable samples but only 78
  of 256 potable samples. The potable-class recall is therefore about 30.5%.
- The results show that overall accuracy alone can hide poor minority-class
  performance on an imbalanced dataset.

![Random Forest confusion matrix](../ppt_assets/03_confusion_matrix_random_forest.png)

## 6. Feature Importance

Random Forest feature importances (mean decrease in impurity):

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

`ph`, `Sulfate` and `Hardness` are the most influential features in this fitted
model. Importance reflects association within the model and does not establish
causation.

![Random Forest feature importance](../ppt_assets/05_random_forest_feature_importance.png)

## 7. Sample Prediction

The first sample in the test set:

| Field | Result |
|---|---|
| Actual class | Potable (1) |
| Predicted class | Non-potable (0) |
| Predicted probability of potable | 26.0% |
| Outcome | Mismatch |

The sample has missing `ph` and `Sulfate` values, which are imputed with training
medians inside the pipeline before prediction. The mismatch illustrates the
model's limited recall for potable samples and the importance of laboratory
validation.

## 8. Saved Artifacts

| Artifact | Purpose |
|---|---|
| `best_water_quality_model.pkl` | Complete Random Forest pipeline (imputer + scaler + classifier) |
| `model_comparison.csv` | Actual test-set metrics for all three models |
| `missing_values_bar_chart.png` | Missing-value analysis chart |
| `ppt_assets/` | Confusion matrices, feature importance, comparison table, prediction card and notebook screenshots |

## 9. Reproducibility

1. Install the dependencies from `requirements.txt`.
2. Run the notebook from the repository root so the relative dataset path
   resolves correctly.
3. Run all cells. The split and model random states are fixed at `42`.

## 10. Limitations and Disclaimer

- Single train-test split; no cross-validation or extensive hyperparameter
  search.
- Class imbalance and low potable-class recall limit practical usefulness.
- Median imputation may obscure natural variability in the affected features.
- The dataset is relatively small and may not represent all water sources.
- Feature importance is model-specific and not causal.
- **This project is for education only. Predictions are not a substitute for
  certified laboratory water testing or official public-health assessment.**
