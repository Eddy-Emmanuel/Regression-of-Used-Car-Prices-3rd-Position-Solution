"""
Shared cross-validation + bagging routine.

The original notebook implemented one big `crossvalidate` function that
branched on a `label` string and reached out to notebook-level globals
(`model`, `cat_cols`, `data_original`, `build_model`, ...). Here the same
logic is preserved, but every piece of state it needs is passed in
explicitly so the function can be called independently for each model
from `main.py` (or tests) without hidden coupling.

Supported `label` values: "CAT", "SVR", "LGBM", "NN", "Ridge" (the Ridge
label is used for the final stacking/ensembling step).
"""
import datetime
import random

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.feature_engineering import target_encoding

import config


def crossvalidate(
    label: str,
    model,
    data: pd.DataFrame,
    test_data: pd.DataFrame,
    cat_cols=None,
    num_cols=None,
    data_original: pd.DataFrame = None,
    build_model_fn=None,
    lr_callback=None,
    epochs: int = 3,
    nn_batch_size: int = 64,
    nn_predict_batch_size: int = 512,
    n_bags: int = config.N_BAGS,
    n_splits: int = config.N_FOLDS,
    seed: int = config.SEED,
):
    """Run a stratified-by-target k-fold cross validation with bagging.

    Parameters
    ----------
    label
        One of "CAT", "SVR", "LGBM", "NN", "Ridge". Controls model-specific
        branching (e.g. whether the supplementary `data_original` rows are
        appended to the training fold, whether target encoding is applied,
        etc.) exactly as in the original notebook.
    model
        A scikit-learn-compatible estimator (unused when label == "NN",
        where `build_model_fn` is used instead).
    data
        Training data, including the `price` column.
    test_data
        Test data (no `price` column).
    cat_cols, num_cols
        Required for label == "NN" (which needs to slice categorical vs.
        numerical inputs) and for label == "CAT" (target encoding).
    data_original
        Supplementary dataset appended to each training fold for "CAT" and
        "LGBM" (each appended twice, mirroring the original notebook).
    build_model_fn
        Callable `() -> keras.Model` used only when label == "NN".
    lr_callback, epochs, nn_batch_size, nn_predict_batch_size
        NN-only training configuration.
    n_bags, n_splits, seed
        Bagging / CV configuration.

    Returns
    -------
    test_pred, oof, scores
        (plus `weights` as a 4th element when label == "Ridge")
    """
    start_time = datetime.datetime.now()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    scores = []
    weights = []
    test_pred = np.zeros(len(test_data))
    oof = np.zeros(len(data))
    X_test = test_data
    y = data["price"].astype(float)

    for fold, (train_index, valid_index) in enumerate(cv.split(data, y.astype(str))):
        X_train, X_valid = data.iloc[train_index], data.drop(columns="price").iloc[valid_index]
        y_train, y_valid = y.iloc[train_index], y.iloc[valid_index]

        X_test_temp = X_test

        if label == "CAT":
            X_train = pd.concat([X_train, data_original, data_original], axis=0)
            y_train = pd.concat([y_train, data_original["price"], data_original["price"]], axis=0)
            X_train, X_valid, X_test_temp = target_encoding(X_train, X_valid, X_test, cat_cols)
        if label == "LGBM":
            X_train = pd.concat([X_train, data_original, data_original], axis=0)
            y_train = pd.concat([y_train, data_original["price"], data_original["price"]], axis=0)

        X_train = X_train.drop(columns=["price"])

        # To get variation across bags, we shuffle column order and vary
        # the model's random seed.
        for i in range(n_bags):
            cols_temp = X_train.columns.to_list()
            random.Random(i).shuffle(cols_temp)
            X_train = X_train[cols_temp]
            X_test_temp = X_test_temp[cols_temp]
            X_valid = X_valid[cols_temp]

            if label == "CAT":
                m = clone(model)
                m.set_params(random_state=i + seed)
                m.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
            elif label == "SVR":
                m = clone(model)
                m.named_steps["linearsvr"].random_state = i + seed
                m.fit(X_train, y_train)
            elif label == "LGBM":
                m = clone(model)
                m.set_params(random_state=i + seed)
                m.fit(X_train, y_train, eval_set=[(X_valid, y_valid)])
            elif label == "NN":
                import tensorflow as tf
                import tensorflow.keras.backend as K

                X_train_cats = X_train[cat_cols].values
                X_train_nums = X_train[num_cols].values
                X_valid_cats = X_valid[cat_cols].values
                X_valid_nums = X_valid[num_cols].values
                X_test_cats = X_test_temp[cat_cols].values
                X_test_nums = X_test_temp[num_cols].values

                K.clear_session()
                m = build_model_fn()
                m.compile(
                    optimizer=tf.keras.optimizers.Adam(0.001),
                    loss="mean_squared_error",
                    metrics=[tf.keras.metrics.RootMeanSquaredError()],
                )
                m.fit(
                    [X_train_cats, X_train_nums],
                    y_train,
                    validation_data=([X_valid_cats, X_valid_nums], y_valid),
                    callbacks=[lr_callback] if lr_callback else None,
                    batch_size=nn_batch_size,
                    epochs=epochs,
                    verbose=2,
                )
            else:
                m = clone(model)
                m.set_params(random_state=i + seed)
                m.fit(X_train, y_train)
                weights.append(m.coef_)

            if label == "NN":
                y_pred = m.predict([X_valid_cats, X_valid_nums], verbose=1, batch_size=nn_predict_batch_size).flatten()
                pred = m.predict([X_test_cats, X_test_nums], verbose=1, batch_size=nn_predict_batch_size).flatten()
            elif label == "CAT":
                y_pred = m.predict_proba(X_valid)[:, 1]
                pred = m.predict_proba(X_test_temp)[:, 1]
            else:
                y_pred = m.predict(X_valid)
                pred = m.predict(X_test_temp)

            oof[valid_index] += y_pred / n_bags
            test_pred += pred / cv.get_n_splits() / n_bags

        if label == "CAT":
            score = roc_auc_score(y_valid, oof[valid_index])
        else:
            score = np.sqrt(mean_squared_error(y_valid, oof[valid_index]))
        scores.append(score)

    elapsed_time = datetime.datetime.now() - start_time
    if label == "CAT":
        print(
            f"#ROC-AUC score: {np.array(scores)}, mean: {np.array(scores).mean():.7f} "
            f"(+- {np.array(scores).std():.7f})"
        )
        print(
            f"#Oof score: {roc_auc_score(y, oof):.7f} "
            f"({int(np.round(elapsed_time.total_seconds() / 60))} min)"
        )
    else:
        print(
            f"#RMSE: {np.array(scores)}, mean: {np.array(scores).mean():.7f} "
            f"(+- {np.array(scores).std():.7f})"
        )
        print(
            f"#Oof score: {np.sqrt(mean_squared_error(y, oof)):.7f} "
            f"({int(np.round(elapsed_time.total_seconds() / 60))} min)"
        )

    if label == "Ridge":
        return test_pred, oof, scores, weights
    return test_pred, oof, scores
