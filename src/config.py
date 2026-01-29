"""
Configuration and constants for the fraud detection pipeline.
Ensures reproducibility via fixed random seeds.
"""
import os

# Reproducibility
RANDOM_SEED = 42

# Paths (relative to project root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "financial_fraud_detection_dataset.csv")
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

# For large dataset: sample size for fast iteration (None = use full data)
SAMPLE_SIZE = 200_000  # Set to None for full 5M rows

# Expected schema (subset we use after validation)
REQUIRED_COLUMNS = [
    "timestamp",
    "amount",
    "sender_account",
    "receiver_account",
    "is_fraud",
]
OPTIONAL_FEATURE_COLUMNS = [
    "transaction_type",
    "merchant_category",
    "location",
    "device_used",
    "time_since_last_transaction",
    "spending_deviation_score",
    "velocity_score",
    "geo_anomaly_score",
    "payment_channel",
    "ip_address",
    "device_hash",
]

# Cross-validation
N_FOLDS = 5
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.1  # of train

# Model defaults (XGBoost)
XGB_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "eval_metric": "auc",
}
