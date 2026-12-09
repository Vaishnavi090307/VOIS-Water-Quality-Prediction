PPT ASSETS - VOIS Water Quality Prediction
===========================================
Generated from the corrected, executed notebook:
Water_Quality_Prediction.ipynb
Date: 2026-12-09

1. CONFUSION MATRICES (test set, n = 656)
-----------------------------------------
01_confusion_matrix_logistic_regression.png
02_confusion_matrix_decision_tree.png
03_confusion_matrix_random_forest.png
04_confusion_matrices_all_models.png   (combined slide panel)

Counts are exactly those displayed by the executed notebook (cell 27),
and were cross-checked against model_comparison.csv. Axes: Actual class
vs Predicted class; classes: Non-potable / Potable. Cell labels show
the count and row percentage.

2. RANDOM FOREST FEATURE IMPORTANCE
-----------------------------------
05_random_forest_feature_importance.png

All nine features from best_water_quality_model.pkl (the persisted
Random Forest pipeline). Values match the table printed in cell 29.

3. SAMPLE PREDICTION
--------------------
07_sample_prediction.png
12_screenshot_sample_prediction.png

The first test-set sample (executed cell 31):
  Actual class          Potable (1)
  Predicted class       Non-potable (0)
  P(Potable)            26.0%  (cell 33)
  Result                Prediction differs from the actual label
ph and Sulfate are missing in this sample and are median-imputed
inside the pipeline before prediction.

4. MODEL COMPARISON TABLE
-------------------------
06_model_comparison_table.png

Accuracy, Precision, Recall and F1-score for all three models, taken
from model_comparison.csv (weighted averages, 656 test samples).

5. NOTEBOOK SCREENSHOTS (2x scale)
----------------------------------
08_screenshot_missing_value_handling.png   cells 9 and 22
09_screenshot_model_training.png           cell 24
10_screenshot_model_evaluation.png         cell 26
11_screenshot_feature_importance.png       cell 29
12_screenshot_sample_prediction.png        cell 31

Rendered from an nbconvert HTML export of the actual executed notebook.
Code and stdout outputs are unchanged; stderr warning banners are hidden
for readability. In screenshot 11 the inline duplicate chart is omitted;
the clean version is 05_random_forest_feature_importance.png.

INTEGRITY
---------
No model was retrained or modified during asset generation.
best_water_quality_model.pkl and model_comparison.csv are unchanged.
The original dataset water_potability.csv.xlsx is unchanged.
