"""
Data cleaning: handle missing values and invalid types.
No scaling or encoding here (handled in feature engineering with fit/transform).
"""
import pandas as pd
import numpy as np

from .config import RANDOM_SEED


def clean_data(df: pd.DataFrame, fit_stats: dict = None) -> tuple[pd.DataFrame, dict]:
    """
    Clean missing values. If fit_stats is None, compute from df (training);
    otherwise use provided stats (inference) to avoid data leakage.
    Returns (cleaned_df, stats_used_for_filling).
    """
    df = df.copy()
    stats = {} if fit_stats is None else fit_stats

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            if fit_stats is None:
                stats[col] = {"fill": df[col].median()}
            df[col] = df[col].fillna(stats.get(col, {}).get("fill", df[col].median()))

    for col in df.select_dtypes(include=["object", "bool"]).columns:
        if col == "is_fraud":
            continue  # do not fill target with mode
        if df[col].isnull().any():
            if fit_stats is None:
                mode_val = df[col].mode()
                stats[col] = {"fill": mode_val.iloc[0] if len(mode_val) else None}
            fill_val = stats.get(col, {}).get("fill")
            if fill_val is not None:
                df[col] = df[col].fillna(fill_val)

    # Bool target: ensure 0/1 for sklearn
    if "is_fraud" in df.columns:
        df["is_fraud"] = df["is_fraud"].astype(int)

    return df, stats
