"""
Model training, cross-validation, and evaluation.
Model choice: XGBoost (gradient boosting) — good for tabular, handles imbalance,
interpretable, no AutoML / black-box end-to-end.
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

from .config import RANDOM_SEED, N_FOLDS, XGB_PARAMS
from .feature_engineering import get_feature_columns


def _ensure_feature_matrix(X, feature_cols=None):
    """Ensure X has only feature columns in correct order."""
    if feature_cols is None:
        feature_cols = get_feature_columns()
    if hasattr(X, "columns"):
        missing = [c for c in feature_cols if c not in X.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        return X[feature_cols].copy()
    return X


def train_model(
    X_train,
    y_train,
    seed: int = RANDOM_SEED,
    use_smote: bool = True,
    feature_cols: list = None,
) -> tuple:
    """
    Train XGBoost with optional SMOTE. Returns (fitted_model, cv_metrics_dict).
    """
    X = _ensure_feature_matrix(X_train, feature_cols)
    y = np.asarray(y_train).ravel()

    if use_smote:
        smote = SMOTE(random_state=seed, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X, y)
    else:
        X_res, y_res = X, y

    model = XGBClassifier(**XGB_PARAMS)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "precision": "precision", "recall": "recall"}
    cv_results = cross_validate(
        model, X_res, y_res, cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
    )

    model.fit(X_res, y_res)
    cv_metrics = {k: (np.mean(v), np.std(v)) for k, v in cv_results.items() if k.startswith("test_")}
    return model, cv_metrics


def evaluate_model(model, X_test, y_test, feature_cols: list = None) -> dict:
    """Compute test metrics. Returns dict of metrics."""
    X = _ensure_feature_matrix(X_test, feature_cols)
    y = np.asarray(y_test).ravel()
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    metrics = {
        "roc_auc": roc_auc_score(y, probs),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y, preds),
    }
    return metrics


def print_evaluation(metrics: dict):
    """Pretty-print evaluation metrics."""
    print("--- Test metrics ---")
    for k, v in metrics.items():
        if k == "confusion_matrix":
            print("Confusion matrix:\n", v)
        else:
            print(f"  {k}: {v:.4f}")


def find_best_threshold(
    model,
    X_val,
    y_val,
    metric: str = "f1",
    feature_cols: list = None,
) -> float:
    """
    Find threshold that maximizes given metric on validation set.
    Returns optimal threshold in [0, 1].
    """
    X = _ensure_feature_matrix(X_val, feature_cols)
    y = np.asarray(y_val).ravel()
    probs = model.predict_proba(X)[:, 1]

    best_thresh = 0.5
    best_score = 0.0
    for thresh in np.linspace(0.05, 0.95, 91):
        preds = (probs >= thresh).astype(int)
        if metric == "f1":
            score = f1_score(y, preds, zero_division=0)
        elif metric == "recall":
            score = recall_score(y, preds, zero_division=0)
        elif metric == "precision":
            score = precision_score(y, preds, zero_division=0)
        else:
            score = f1_score(y, preds, zero_division=0)
        if score > best_score:
            best_score = score
            best_thresh = thresh
    return best_thresh


def evaluate_model_with_threshold(
    model,
    X_test,
    y_test,
    threshold: float = 0.5,
    feature_cols: list = None,
) -> dict:
    """Compute test metrics using a custom decision threshold."""
    X = _ensure_feature_matrix(X_test, feature_cols)
    y = np.asarray(y_test).ravel()
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    metrics = {
        "roc_auc": roc_auc_score(y, probs),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y, preds),
        "threshold": threshold,
    }
    return metrics
