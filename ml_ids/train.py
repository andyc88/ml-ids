"""Phase 4: train the Random Forest on CICIDS2017.

TODO (Saturday):
  1. Load the MachineLearningCSV files from data/ with pandas.
  2. Clean: strip column-name spaces, replace inf with NaN, drop NaN rows,
     drop duplicates.
  3. Keep only features.FEATURES; label = 0 if "BENIGN" else 1.
  4. 80/20 stratified train/test split.
  5. Fit RandomForestClassifier.
  6. Print precision, recall, confusion matrix, feature importances.
  7. Save with joblib to models/model.joblib.
"""
