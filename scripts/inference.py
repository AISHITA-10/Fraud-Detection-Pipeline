"""
Load saved model and artifacts; run inference on new data.
Ensures same cleaning and feature engineering as training (no leakage).
"""
import os
import sys
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_cleaning import clean_data
from src.feature_engineering import engineer_features, get_feature_columns
from src.persistence import load_model, load_artifacts


def predict(csv_path: str, model_path: str = None, artifacts_path: str = None):
    """Load model and artifacts, clean and engineer features, return predictions and probabilities."""
    model = load_model(model_path)
    clean_stats, feature_stats = load_artifacts(artifacts_path)

    df = pd.read_csv(csv_path)
    df, _ = clean_data(df, fit_stats=clean_stats)
    df, _ = engineer_features(df, fit_stats=feature_stats)

    feat_cols = get_feature_columns()
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0
    X = df[feat_cols]

    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]
    return preds, probs


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJECT_ROOT, "data", "test.csv")
    preds, probs = predict(path)
    print("Predictions (first 20):", preds[:20])
    print("Probabilities (first 20):", probs[:20])
