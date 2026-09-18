"""
End-to-end training pipeline for the Used Car Price Regression solution.

Mirrors the flow of the original notebook:

    load data -> feature engineering
      -> CatBoost outlier classifier ("is this price a high-price outlier?")
      -> SVR (target-encoded)
      -> LightGBM (raw features)
      -> LightGBM (+ CatBoost outlier probability as a feature)
      -> LightGBM (label-encoded, wide bins)
      -> Neural net (categorical embeddings)
      -> Ridge stacking ensemble
      -> post-processing + submission.csv

Run with `python main.py`. Requires the Kaggle competition data to be
available at the paths configured in `config.py` (override via the
`DATA_DIR` / `ORIGINAL_DATA_DIR` / `OUTPUT_DIR` environment variables).
"""
import config
from src.data_loader import load_raw_data
from src.feature_engineering import (
    bin_price,
    engineer_all,
    label_encoding,
    one_hot_encoding,
    relabel_unseen,
    standardize_all,
)
from src.cross_validation import crossvalidate
from src.models.catboost_model import build_catboost_model
from src.models.svr_model import SVR_FEATURE_COLS, build_svr_pipeline
from src.models.lgbm_model import LGB_PARAMS1, LGB_PARAMS5, build_lgbm_model
from src.models.nn_model import build_model as build_nn_model, get_lr_callback
from src.ensemble import run_ridge_ensemble, plot_model_weights, plot_score_comparison
from src.postprocess import clip_predictions, save_oof_and_test_predictions, write_submission


def run_catboost_outlier_model(data_train, data_original, data_test, cat_cols, n_bags, n_folds):
    data_concat = bin_price(__import__("pandas").concat([data_train, data_original]))
    data_train_bin = data_concat[: len(data_train)]
    data_original_bin = data_concat[len(data_train) :]

    model = build_catboost_model(cat_cols)
    test_pred_cat, oof_cat, score_cat = crossvalidate(
        "CAT",
        model,
        data_train_bin,
        data_test,
        cat_cols=cat_cols,
        data_original=data_original_bin,
        n_bags=n_bags,
        n_splits=n_folds,
    )
    return test_pred_cat, oof_cat, score_cat


def run_svr_model(data_train, data_test, n_bags, n_folds):
    model = build_svr_pipeline(seed=config.SEED)
    return crossvalidate(
        "SVR",
        model,
        data_train[SVR_FEATURE_COLS + ["price"]],
        data_test[SVR_FEATURE_COLS],
        n_bags=n_bags,
        n_splits=n_folds,
    )


def run_lgbm1(data_train, data_original, data_test, n_bags, n_folds):
    model = build_lgbm_model(LGB_PARAMS1)
    return crossvalidate(
        "LGBM", model, data_train, data_test, data_original=data_original, n_bags=n_bags, n_splits=n_folds
    )


def run_lgbm1_stacked(data_train, data_original, data_test, oof_cat, test_pred_cat, n_bags, n_folds):
    data_train2 = data_train.copy()
    data_test2 = data_test.copy()
    data_original2 = data_original.copy()

    data_train2["price_is_low"] = oof_cat
    data_test2["price_is_low"] = test_pred_cat
    data_original2["price_is_low"] = -1

    model = build_lgbm_model(LGB_PARAMS1)
    test_pred, oof, score = crossvalidate(
        "LGBM", model, data_train2, data_test2, data_original=data_original2, n_bags=n_bags, n_splits=n_folds
    )
    return test_pred, oof, score, data_train2, data_test2, data_original2


def run_lgbm5_stacked(data_train2, data_original2, data_test2, df_train, df_original, cat_cols, n_bags, n_folds):
    import pandas as pd

    data_concat, cat_size, cat_emb = label_encoding(
        pd.concat([data_train2, data_original2, data_test2]), threshold=5, cat_cols=cat_cols
    )
    data_train3 = data_concat[: len(df_train)]
    data_original3 = data_concat[len(df_train) : len(df_train) + len(df_original)]
    data_test3 = data_concat[len(df_train) + len(df_original) :]

    model = build_lgbm_model(LGB_PARAMS5)
    return crossvalidate(
        "LGBM", model, data_train3, data_test3, data_original=data_original3, n_bags=n_bags, n_splits=n_folds
    )


def run_nn_model(data_train, data_test, cat_cols, num_cols, df_train, n_bags, n_folds, epochs=3):
    import pandas as pd

    feat_cols = data_test.columns.to_list()
    data_concat = standardize_all(pd.concat([data_train[feat_cols], data_test]), num_cols)
    data_train2 = data_concat[: len(data_train)].copy()
    data_train2["price"] = data_train["price"]
    data_test2 = data_concat[len(data_train) :].copy()

    cat_cols2 = ["fuel_type", "accident"]
    data_train2, data_test2, cat_cols = one_hot_encoding(data_train2, data_test2, cat_cols2, list(cat_cols))

    feat_cols = data_test2.columns.to_list()
    data_concat, cat_size, cat_emb = label_encoding(
        pd.concat([data_train2[feat_cols], data_test2]), threshold=20, cat_cols=cat_cols
    )
    data_train2 = data_concat[: len(data_train2)].copy()
    data_train2["price"] = data_train["price"]
    data_test2 = data_concat[len(data_train2) :].copy()

    data_test2 = relabel_unseen(data_train2, data_test2, cat_cols)

    data_train2 = data_train2.drop(columns=["horsepower", "displacement"])
    data_test2 = data_test2.drop(columns=["horsepower", "displacement"])
    num_cols = ["milage"]

    lr_callback = get_lr_callback(epochs)

    def build_model_fn():
        return build_nn_model(cat_cols, num_cols, cat_size, cat_emb)

    return crossvalidate(
        "NN",
        None,
        data_train2,
        data_test2,
        cat_cols=cat_cols,
        num_cols=num_cols,
        build_model_fn=build_model_fn,
        lr_callback=lr_callback,
        epochs=epochs,
        n_bags=n_bags,
        n_splits=n_folds,
    )


def main():
    n_bags, n_folds = config.N_BAGS, config.N_FOLDS

    # 1. Load + feature engineer -------------------------------------------------
    df_train, df_original, df_test, sample_sub, oof_df, test_df = load_raw_data()
    data_train, data_original, data_test, cat_cols, num_cols = engineer_all(df_train, df_original, df_test)

    # 2. CatBoost outlier classifier ---------------------------------------------
    test_pred_cat, oof_cat, score_cat = run_catboost_outlier_model(
        data_train, data_original, data_test, cat_cols, n_bags, n_folds
    )

    # 3. SVR -----------------------------------------------------------------------
    test_pred_svr, oof_svr, score_svr = run_svr_model(data_train, data_test, n_bags, n_folds)

    # 4. LightGBM (raw) -------------------------------------------------------------
    test_pred_lgb1, oof_lgb1, score_lgb1 = run_lgbm1(data_train, data_original, data_test, n_bags, n_folds)

    # 5. LightGBM (+ CatBoost outlier probability) ----------------------------------
    (
        test_pred_lgb1_st,
        oof_lgb1_st,
        score_lgb1_st,
        data_train2,
        data_test2,
        data_original2,
    ) = run_lgbm1_stacked(data_train, data_original, data_test, oof_cat, test_pred_cat, n_bags, n_folds)

    # 6. LightGBM (label-encoded, wide bins) -----------------------------------------
    test_pred_lgb5_st, oof_lgb5_st, score_lgb5_st = run_lgbm5_stacked(
        data_train2, data_original2, data_test2, df_train, df_original, cat_cols, n_bags, n_folds
    )

    # 7. Neural net -------------------------------------------------------------------
    test_pred_nn, oof_nn, score_nn = run_nn_model(
        data_train, data_test, cat_cols, num_cols, df_train, n_bags, n_folds
    )

    # 8. Collect predictions -----------------------------------------------------------
    oof_df["pred_svr"] = oof_svr
    oof_df["pred_lgb1"] = oof_lgb1
    oof_df["pred_lgb1_st"] = oof_lgb1_st
    oof_df["pred_lgb5_st"] = oof_lgb5_st
    oof_df["pred_nn"] = oof_nn

    test_df["pred_svr"] = test_pred_svr
    test_df["pred_lgb1"] = test_pred_lgb1
    test_df["pred_lgb1_st"] = test_pred_lgb1_st
    test_df["pred_lgb5_st"] = test_pred_lgb5_st
    test_df["pred_nn"] = test_pred_nn

    save_oof_and_test_predictions(oof_df, test_df)

    # 9. Ridge stacking ensemble --------------------------------------------------------
    oof_ensemble_input = oof_df.drop(columns="id").copy()
    oof_ensemble_input["price"] = df_train["price"].values
    test_ensemble_input = test_df.drop(columns="id").copy()

    test_pred_ensemble, oof_ensemble, score_ensemble, weights_ensemble = run_ridge_ensemble(
        oof_ensemble_input, test_ensemble_input, n_bags=5, n_folds=n_folds
    )

    plot_model_weights(weights_ensemble, test_ensemble_input.columns.to_list())

    # 10. Evaluation ---------------------------------------------------------------------
    scores = {
        "SVR": score_svr,
        "LGBM1": score_lgb1,
        "LGBM1_st": score_lgb1_st,
        "LGBM5_st": score_lgb5_st,
        "NN": score_nn,
        "Ensemble": score_ensemble,
    }
    plot_score_comparison(scores)

    # 11. Post-processing + submission ----------------------------------------------------
    test_pred_ensemble = clip_predictions(test_pred_ensemble)
    out_path = write_submission(sample_sub, test_pred_ensemble)
    print(f"Submission written to {out_path}")


if __name__ == "__main__":
    main()
