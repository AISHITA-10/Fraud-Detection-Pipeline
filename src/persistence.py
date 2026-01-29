"""
Model and artifact persistence (save/load).
Saves model + cleaning/feature stats for reproducible inference.
"""
import os
import joblib

from .config import MODEL_DIR, ARTIFACTS_DIR, RANDOM_SEED


def ensure_dirs():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)


def save_model(model, path: str = None):
    path = path or os.path.join(MODEL_DIR, "fraud_model.pkl")
    ensure_dirs()
    joblib.dump(model, path)
    return path


def load_model(path: str = None):
    path = path or os.path.join(MODEL_DIR, "fraud_model.pkl")
    return joblib.load(path)


def save_artifacts(clean_stats: dict, feature_stats: dict, path: str = None):
    path = path or os.path.join(ARTIFACTS_DIR, "pipeline_artifacts.pkl")
    ensure_dirs()
    joblib.dump({"clean_stats": clean_stats, "feature_stats": feature_stats}, path)
    return path


def load_artifacts(path: str = None):
    path = path or os.path.join(ARTIFACTS_DIR, "pipeline_artifacts.pkl")
    data = joblib.load(path)
    return data["clean_stats"], data["feature_stats"]
