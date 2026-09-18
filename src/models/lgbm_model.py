"""
LightGBM regressors. Two variants are used in the final ensemble:

- `LGB_PARAMS1`: a tuned model, trained both on raw features ("LGBM1")
  and again with the CatBoost outlier probability stacked in ("LGBM1_st").
- `LGB_PARAMS5`: an untuned, wide-bin model trained on label-encoded
  features (also stacked, "LGBM5_st").
"""
from lightgbm import LGBMRegressor

# Untuned baseline, trained on label-encoded categorical features.
LGB_PARAMS5 = {
    "verbose": -1,
    "early_stopping_rounds": 25,
    "loss_function": "RMSE",
    "n_estimators": 2000,
    "max_bin": 30000,
}

# Tuned params, adapted from
# https://www.kaggle.com/code/noodl35/best-single-model-lgbm-no-blend
LGB_PARAMS1 = {
    "verbose": -1,
    "early_stopping_rounds": 25,
    "loss_function": "RMSE",
    "n_estimators": 2000,
    "num_leaves": 426,
    "learning_rate": 0.011353178352988012,
    "subsample": 0.5772552201954328,
    "colsample_bytree": 0.9164865430101521,
    "reg_alpha": 1.48699088003429e-06,
    "reg_lambda": 0.41539458543414265,
    "min_data_in_leaf": 73,
    "feature_fraction": 0.751673655170548,
    "bagging_fraction": 0.5120415391590843,
    "bagging_freq": 2,
    "min_child_weight": 0.017236362383443497,
    "cat_smooth": 54.81317407769262,
}


def build_lgbm_model(params: dict) -> LGBMRegressor:
    return LGBMRegressor(**params)
