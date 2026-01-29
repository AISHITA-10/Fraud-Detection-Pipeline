"""
Data validation for the fraud detection pipeline.
Validates schema and basic invariants before cleaning/engineering.
"""
import pandas as pd
from typing import Tuple

from .config import REQUIRED_COLUMNS


def validate_schema(df: pd.DataFrame) -> bool:
    """Check that all required columns exist."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return True


def validate_target(df: pd.DataFrame) -> bool:
    """Check target column exists and is binary."""
    if "is_fraud" not in df.columns:
        raise ValueError("Target column 'is_fraud' is required")
    unique = df["is_fraud"].dropna().unique()
    if len(unique) > 2:
        raise ValueError(f"Target must be binary, got values: {unique}")
    return True


def validate_data(df: pd.DataFrame) -> Tuple[bool, dict]:
    """
    Run all validations. Returns (success, report_dict).
    """
    report = {"warnings": [], "errors": []}
    try:
        validate_schema(df)
        validate_target(df)
    except ValueError as e:
        report["errors"].append(str(e))
        return False, report

    if df.isnull().sum().sum() > 0:
        null_counts = df.isnull().sum()
        null_cols = null_counts[null_counts > 0].to_dict()
        report["warnings"].append(f"Missing values in columns: {null_cols}")

    if df.empty:
        report["errors"].append("DataFrame is empty")

    return len(report["errors"]) == 0, report
