"""
CatBoost classifier used to flag likely high-price outliers. Its
out-of-fold probability (`price_is_low`) is later fed back in as a
feature for the second-stage LightGBM model (see `models/lgbm_model.py`).
"""
from catboost import CatBoostClassifier


def get_catboost_params(cat_cols):
    return {
        "early_stopping_rounds": 25,
        "use_best_model": True,
        "verbose": False,
        "cat_features": cat_cols,
        "min_data_in_leaf": 16,
        "learning_rate": 0.03355311405703999,
        "random_strength": 11.663619399375248,
        "l2_leaf_reg": 17.703146378123996,
        "max_depth": 10,
        "subsample": 0.9479174100256215,
        "border_count": 130,
        "task_type": "GPU",
        "devices": "0",
        "bootstrap_type": "Bernoulli",
    }


def build_catboost_model(cat_cols):
    return CatBoostClassifier(**get_catboost_params(cat_cols))
