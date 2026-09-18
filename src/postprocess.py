"""
Final post-processing of the ensembled predictions and submission-file
creation.
"""
import os

import numpy as np
import pandas as pd

import config

# Bounds observed in the training price distribution; predictions outside
# this range are almost certainly ensembling artifacts.
PRICE_LOWER_BOUND = 2000
PRICE_UPPER_BOUND = 2954083


def clip_predictions(predictions: np.ndarray, lower=PRICE_LOWER_BOUND, upper=PRICE_UPPER_BOUND) -> np.ndarray:
    return np.clip(predictions, lower, upper)


def write_submission(
    sample_sub: pd.DataFrame,
    predictions: np.ndarray,
    output_dir: str = config.OUTPUT_DIR,
    filename: str = "submission.csv",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    sample_sub = sample_sub.copy()
    sample_sub["price"] = predictions
    out_path = os.path.join(output_dir, filename)
    sample_sub.to_csv(out_path, index=None)
    return out_path


def save_oof_and_test_predictions(
    oof_df: pd.DataFrame,
    test_df: pd.DataFrame,
    version: int = config.VERSION,
    output_dir: str = config.OUTPUT_DIR,
):
    """Persist the per-model out-of-fold / test prediction columns, so the
    ensembling step can be re-run without retraining every base model."""
    os.makedirs(output_dir, exist_ok=True)
    oof_path = os.path.join(output_dir, f"oof_v{version}.csv")
    test_path = os.path.join(output_dir, f"test_v{version}.csv")
    oof_df.to_csv(oof_path, index=False)
    test_df.to_csv(test_path, index=False)
    return oof_path, test_path
