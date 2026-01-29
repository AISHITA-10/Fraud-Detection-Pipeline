"""
End-to-end pipeline: validate -> clean -> engineer -> train -> evaluate -> persist.
Reproducible (seeds), no data leakage (fit on train, transform on test).
"""
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import RANDOM_SEED, TRAIN_PATH, TEST_PATH
from src.data_validation import validate_data
from src.data_cleaning import clean_data
from src.feature_engineering import engineer_features, get_feature_columns
from src.model import train_model, evaluate_model, print_evaluation
from src.persistence import save_model, save_artifacts


def run_pipeline(train_path: str = None, test_path: str = None, seed: int = RANDOM_SEED):
    np.random.seed(seed)
    train_path = train_path or TRAIN_PATH
    test_path = test_path or TEST_PATH

    print("Loading data...")
    import pandas as pd
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    ok, report = validate_data(train_df)
    if not ok:
        raise RuntimeError(f"Validation failed: {report}")
    for w in report.get("warnings", []):
        print(f"Warning: {w}")

    ok, report = validate_data(test_df)
    if not ok:
        raise RuntimeError(f"Test validation failed: {report}")

    # Clean: fit on train, transform on test
    train_df, clean_stats = clean_data(train_df, fit_stats=None)
    test_df, _ = clean_data(test_df, fit_stats=clean_stats)

    # Engineer: fit on train, transform on test (no leakage)
    train_df, feature_stats = engineer_features(train_df, fit_stats=None)
    test_df, _ = engineer_features(test_df, fit_stats=feature_stats)

    # Align columns (test might have missing categories)
    feat_cols = get_feature_columns()
    for c in feat_cols:
        if c not in test_df.columns:
            test_df[c] = 0
    X_train = train_df[feat_cols]
    y_train = train_df["is_fraud"]
    X_test = test_df[feat_cols]
    y_test = test_df["is_fraud"]

    print("Training model...")
    model, cv_metrics = train_model(X_train, y_train, seed=seed)
    print("Cross-validation metrics:")
    for k, (mean, std) in cv_metrics.items():
        print(f"  {k}: {mean:.4f} ± {std:.4f}")

    metrics = evaluate_model(model, X_test, y_test)
    print_evaluation(metrics)

    save_model(model)
    save_artifacts(clean_stats, feature_stats)
    print("Model and artifacts saved.")
    return model, metrics, cv_metrics


if __name__ == "__main__":
    run_pipeline()
