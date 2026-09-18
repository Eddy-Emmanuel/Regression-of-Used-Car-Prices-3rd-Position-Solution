"""
Linear SVR pipeline: target-encode categoricals, standardize, then fit a
LinearSVR. Target encoding (rather than raw categories) is required here
since LinearSVR needs purely numeric input.
"""
from category_encoders import TargetEncoder
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

SVR_FEATURE_COLS = [
    "milage",
    "model_year",
    "model",
    "brand",
    "engine",
    "transmission",
    "ext_col",
    "fuel_type",
    "accident",
    "int_col",
    "clean_title",
    "mileage",
    "horsepower",
]

SVR_TARGET_ENCODE_COLS = [
    "accident",
    "brand",
    "model_year",
    "fuel_type",
    "model",
    "engine",
    "transmission",
    "ext_col",
    "int_col",
    "clean_title",
    "mileage",
    "horsepower",
]


def get_svr_params(seed: int = 42):
    return {
        "C": 1000,
        "epsilon": 0.2,
        "max_iter": 5000,
        "tol": 0.0005,
        "random_state": seed,
    }


def build_svr_pipeline(seed: int = 42):
    return make_pipeline(
        TargetEncoder(cols=SVR_TARGET_ENCODE_COLS, smoothing=10, min_samples_leaf=2),
        StandardScaler().set_output(transform="pandas"),
        LinearSVR(**get_svr_params(seed)),
    )
