"""
Feature engineering: time-based, amount-based, and aggregated features.
All transforms that need population stats are fit on train and applied with transform
to avoid data leakage.
"""
import pandas as pd
import numpy as np
from typing import Optional

from .config import RANDOM_SEED


def _hash_string(x) -> int:
    """Deterministic hash for categorical IDs (reproducible across runs)."""
    import hashlib
    if pd.isna(x):
        return 0
    s = str(x).encode("utf-8")
    return int(hashlib.sha256(s).hexdigest(), 16) % (10**8)


def engineer_features(
    df: pd.DataFrame,
    fit_stats: Optional[dict] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Create minimum 4+ meaningful features. If fit_stats is None, compute from df (train);
    else use provided stats (test/inference). Returns (df_with_features, stats).
    """
    df = df.copy()
    stats = {} if fit_stats is None else fit_stats

    # --- 1. Time-based features (no leakage) ---
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    # --- 2. Amount z-score (use train mean/std to avoid leakage) ---
    if fit_stats is None:
        stats["amount_mean"] = df["amount"].mean()
        stats["amount_std"] = df["amount"].std() or 1e-6
    df["amount_z"] = (df["amount"] - stats["amount_mean"]) / (stats["amount_std"] + 1e-6)

    # --- 3. Sender velocity (time since last tx) - per-sender stats from train only ---
    if "time_since_last_transaction" in df.columns:
        if fit_stats is None:
            stats["time_since_median"] = df["time_since_last_transaction"].median()
        df["time_since_filled"] = df["time_since_last_transaction"].fillna(
            stats.get("time_since_median", df["time_since_last_transaction"].median())
        )
    else:
        df["time_since_filled"] = 0.0

    # --- 4. Use existing scores if present, else placeholders ---
    for col in ["spending_deviation_score", "velocity_score", "geo_anomaly_score"]:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    # --- 5. Categorical hashing (deterministic, no fit) ---
    for col in ["sender_account", "receiver_account", "ip_address", "device_hash"]:
        if col in df.columns:
            df[col] = df[col].astype(str).apply(_hash_string)

    # --- 6. Transaction type / payment_channel one-hot or hash ---
    if "transaction_type" in df.columns:
        df["transaction_type_hash"] = df["transaction_type"].astype(str).apply(_hash_string)
    else:
        df["transaction_type_hash"] = 0
    if "payment_channel" in df.columns:
        df["payment_channel_hash"] = df["payment_channel"].astype(str).apply(_hash_string)
    else:
        df["payment_channel_hash"] = 0

    return df, stats


def get_feature_columns() -> list:
    """Column names used as model features (excludes target and raw identifiers)."""
    return [
        "hour", "day_of_week", "month", "is_weekend",
        "amount", "amount_z",
        "time_since_filled", "spending_deviation_score", "velocity_score", "geo_anomaly_score",
        "sender_account", "receiver_account", "ip_address", "device_hash",
        "transaction_type_hash", "payment_channel_hash",
    ]
