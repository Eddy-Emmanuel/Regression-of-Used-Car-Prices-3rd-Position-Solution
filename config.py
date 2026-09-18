"""
Central configuration for the Used Car Price Regression solution.

All run-level constants live here so that every module (and `main.py`)
shares a single source of truth.
"""
import os

# ---------------------------------------------------------------------------
# Reproducibility / run parameters
# ---------------------------------------------------------------------------
SEED = 42
VERSION = 7
N_FOLDS = 20
N_BAGS = 5
TESTRUN = False  # set True to run on a 20% sample for fast iteration

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Kaggle competition data. Override these (e.g. via environment variables)
# if you are running outside of Kaggle.
DATA_DIR = os.environ.get("DATA_DIR", "/kaggle/input/playground-series-s4e9")
ORIGINAL_DATA_DIR = os.environ.get(
    "ORIGINAL_DATA_DIR", "/kaggle/input/used-car-price-prediction-dataset"
)

TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH = os.path.join(DATA_DIR, "test.csv")
SAMPLE_SUB_PATH = os.path.join(DATA_DIR, "sample_submission.csv")
ORIGINAL_PATH = os.path.join(ORIGINAL_DATA_DIR, "used_cars.csv")

OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "output")

# ---------------------------------------------------------------------------
# Feature groups (base, pre-feature-engineering)
# ---------------------------------------------------------------------------
BASE_CAT_COLS = [
    "brand",
    "model",
    "fuel_type",
    "engine",
    "transmission",
    "ext_col",
    "int_col",
    "accident",
]
BASE_NUM_COLS = ["model_year", "milage"]
