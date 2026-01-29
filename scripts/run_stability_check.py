"""
Run pipeline N times and report metric mean ± std.
After stability fixes, std should be (near) zero.
"""
import os
import sys
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.config import RANDOM_SEED, TRAIN_PATH, TEST_PATH
from scripts.run_pipeline import run_pipeline


def main(n_runs: int = 3):
    metrics_list = []
    for i in range(n_runs):
        print(f"--- Run {i + 1}/{n_runs} ---")
        _, metrics, _ = run_pipeline(seed=RANDOM_SEED)  # same seed every time
        metrics_list.append({k: v for k, v in metrics.items() if k != "confusion_matrix"})

    print("\n=== Stability summary (same seed) ===")
    for key in metrics_list[0]:
        vals = [m[key] for m in metrics_list]
        print(f"  {key}: mean = {np.mean(vals):.4f}, std = {np.std(vals):.6f}")
    if np.std([m["roc_auc"] for m in metrics_list]) < 1e-5:
        print("  -> Runs are reproducible (std ≈ 0).")


if __name__ == "__main__":
    main(n_runs=3)
