"""
Prepare train/test split from raw dataset.
Uses stratified split and optional sampling for reproducibility.
"""
import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import (
    RAW_DATA_PATH,
    DATA_DIR,
    TRAIN_PATH,
    TEST_PATH,
    TEST_SIZE,
    RANDOM_SEED,
    SAMPLE_SIZE,
)


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print(f"Reading raw data from {RAW_DATA_PATH}...")
    if SAMPLE_SIZE:
        # Read more rows then take random sample for fast iteration (stratified split below)
        df_full = pd.read_csv(RAW_DATA_PATH, nrows=min(SAMPLE_SIZE * 3, 600_000))
        df_full = df_full.sample(n=min(SAMPLE_SIZE, len(df_full)), random_state=RANDOM_SEED)
        print(f"Using sample of size {len(df_full)}")
    else:
        df_full = pd.read_csv(RAW_DATA_PATH)
        print(f"Full dataset size: {len(df_full)}")

    # Stratified split
    train_df, test_df = train_test_split(
        df_full,
        test_size=TEST_SIZE,
        stratify=df_full["is_fraud"],
        random_state=RANDOM_SEED,
    )
    train_df.to_csv(TRAIN_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)
    print(f"Train: {len(train_df)} -> {TRAIN_PATH}")
    print(f"Test:  {len(test_df)} -> {TEST_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
