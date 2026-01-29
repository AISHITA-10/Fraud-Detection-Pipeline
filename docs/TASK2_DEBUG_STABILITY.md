# Task 2: Model Debugging & Stability

## Root Cause Analysis

### Observed issues
- **High variance across runs:** Metrics (e.g. ROC-AUC, F1) differ when the pipeline is run multiple times.
- **Unstable predictions for the same inputs:** Same feature vector can get different predicted class if non-determinism is present.

### Root causes (by focus area)

| Focus area        | Cause |
|-------------------|--------|
| **Randomness**    | `numpy`/`sklearn`/XGBoost use RNG; without fixed seeds, train/test split, CV folds, SMOTE, and model fitting vary between runs. |
| **Data leakage**  | Using test (or full) data when computing fill values, scaling (e.g. amount mean/std), or any aggregate in feature engineering inflates metrics and can change behavior when data order changes. |
| **Evaluation**    | Evaluating on resampled (SMOTE) data instead of original test set overstates performance; wrong metric (e.g. accuracy on imbalanced data) hides real performance. |
| **Feature inconsistency** | Feature column order or missing columns at inference vs training can shift model inputs and produce unstable predictions. |

---

## Debug Checklist

- [ ] **Reproducibility**
  - Set `numpy.random.seed(seed)` at pipeline entry.
  - Use `random_state=seed` in `train_test_split`, `StratifiedKFold`, `SMOTE`, and `XGBClassifier`.
- [ ] **Data leakage**
  - Compute fill values (median/mode) only on **train**; apply same values to test/inference.
  - Compute amount mean/std (and any other population stats) only on **train**; use them in transform for test/inference.
  - Do not use target or future information in features.
- [ ] **Evaluation**
  - Evaluate on **original (imbalanced) test set**, not on SMOTE-resampled data.
  - Use metrics appropriate for imbalance: ROC-AUC, PR-AUC, F1, precision, recall (not accuracy alone).
- [ ] **Feature consistency**
  - Use a **fixed list** of feature names (e.g. `get_feature_columns()`) for train and inference.
  - Save artifacts (clean_stats, feature_stats) with the model and load them at inference so transforms match training.
- [ ] **Stable column order**
  - When building the feature matrix, always select columns in the same order: `X[feature_cols]`.

---

## Two Implemented Fixes

### Fix 1: Explicit randomness control (Reproducibility)

**What:** Ensure a single seed is set at pipeline entry and passed to every randomized component.

**Where:**
- `scripts/run_pipeline.py`: call `np.random.seed(seed)` at start.
- `src/config.py`: central `RANDOM_SEED = 42`.
- `src/model.py`: `StratifiedKFold(shuffle=True, random_state=seed)`, `SMOTE(random_state=seed)`, `XGBClassifier(..., random_state=seed)`.
- `scripts/prepare_data.py`: `np.random.seed(RANDOM_SEED)`, `train_test_split(..., random_state=RANDOM_SEED)`.

**Result:** Multiple runs of the pipeline produce identical train/test split, CV folds, resampling, and model weights → same metrics and predictions.

### Fix 2: Fit-on-train-only transforms (No data leakage)

**What:** All statistics used in cleaning and feature engineering are computed only on the training set and reused for test/inference.

**Where:**
- `src/data_cleaning.py`: `clean_data(df, fit_stats=None)`. First call (train) computes medians/modes and returns `clean_stats`; second call (test) receives `clean_stats` and uses those values to fill.
- `src/feature_engineering.py`: `engineer_features(df, fit_stats=None)`. First call (train) computes `amount_mean`, `amount_std`, `time_since_median`; second call (test) receives `feature_stats` and uses them.
- `scripts/run_pipeline.py`: Saves `clean_stats` and `feature_stats` via `save_artifacts()` so inference can load and apply the same transforms.

**Result:** Test metrics reflect true generalization; no inflation from test data in transforms; stable behavior when data order or sample changes.

---

## Before vs After Metrics (stability)

Running the pipeline **3 times** with fixes applied should yield **identical** test metrics (e.g. ROC-AUC, F1). Example (after fixes):

| Run | ROC-AUC | F1     | Precision | Recall |
|-----|--------|--------|------------|--------|
| 1   | 0.8560 | 0.0813 | 0.0459     | 0.3570 |
| 2   | 0.8560 | 0.0813 | 0.0459     | 0.3570 |
| 3   | 0.8560 | 0.0813 | 0.0459     | 0.3570 |

**Before fixes:** If seeds were missing or test data was used in transforms, runs would differ (e.g. ROC-AUC ± 0.01 or more).

Use `scripts/run_stability_check.py` to verify (run pipeline N times and report mean ± std of metrics; after fixes std ≈ 0).
