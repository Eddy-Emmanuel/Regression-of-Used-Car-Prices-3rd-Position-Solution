"""
Feature engineering and the various encoding schemes used by the different
models in the ensemble (target encoding for CatBoost, one-hot + label
encoding for the neural net, plain categoricals for LightGBM/CatBoost).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

import config

BASE_CAT_COLS = config.BASE_CAT_COLS


def feat_eng(data: pd.DataFrame) -> pd.DataFrame:
    """Core feature engineering shared by every model:

    - fills missing categoricals with an explicit "no_entry" category
    - binarizes `clean_title`
    - buckets `milage` into `mileage` (//100)
    - extracts horsepower / displacement out of the free-text `engine` column
    """
    df = data.copy()
    for feature in ["fuel_type", "accident", "clean_title"]:
        df[feature] = df[feature].fillna("no_entry")
    df["clean_title"] = np.where(df["clean_title"] == "Yes", 1, 0).astype("int16")
    df["fuel_type"] = df["fuel_type"].replace({"–": "not supported"})
    df["mileage"] = df["milage"] // 100
    for feature in BASE_CAT_COLS:
        df[feature] = df[feature].astype("category")

    df["horsepower"] = df["engine"].str.extract(r"(\d+\.?\d*)HP").astype("float").fillna(-1)
    df["displacement"] = (
        df["engine"].str.extract(r"(\d+(\.\d+)?)L")[0].astype(float).fillna(-1)
    )
    return df


def engineer_all(df_train: pd.DataFrame, df_original: pd.DataFrame, df_test: pd.DataFrame):
    """Apply `feat_eng` consistently across train / original / test by
    concatenating, transforming once, then splitting back out.

    Returns
    -------
    data_train, data_original, data_test, cat_cols, num_cols
    """
    feat_cols = df_test.columns.to_list()
    data_concat = feat_eng(pd.concat([df_train[feat_cols], df_original[feat_cols], df_test]))

    data_train = data_concat[: len(df_train)].copy()
    data_train["price"] = df_train["price"]

    data_original = data_concat[len(df_train) : len(df_train) + len(df_original)].copy()
    data_original["price"] = df_original["price"]

    data_test = data_concat[len(df_train) + len(df_original) :].copy()

    cat_cols = BASE_CAT_COLS + ["model_year", "mileage"]
    num_cols = ["milage", "horsepower", "displacement"]

    return data_train, data_original, data_test, cat_cols, num_cols


def bin_price(data: pd.DataFrame) -> pd.DataFrame:
    """Turn `price` into a binary "is this an outlier (high price)?" label
    using the classic IQR rule, for the CatBoost outlier classifier."""
    df = data.copy()
    q1 = np.percentile(df["price"], 25)
    q3 = np.percentile(df["price"], 75)
    iqr = q3 - q1
    upper_bound = q3 + 1.5 * iqr
    df["price"] = (df["price"] < upper_bound).astype(int)
    return df


def target_encoding(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    df_test: pd.DataFrame,
    cat_cols,
    new_cols=("mean", "std", "median"),
    smoothing_param: float = 0.0001,
):
    """
    Associates mean, median and standard deviation of prices with
    categories for each categorical feature. `smoothing_param` shrinks
    rare categories towards the global statistic to prevent overfitting.
    """
    X_train_target = X_train.copy()
    X_valid_target = X_valid.copy()
    df_test_target = df_test.copy()

    def add_new_feature(name, feature):
        agg = X_train.groupby(feature)["price"].agg(["count", "mean", "median", "std"])
        counts = agg["count"]
        if name == "mean":
            target_value = X_train["price"].mean()
            target_fun = agg["mean"]
        elif name == "median":
            target_value = X_train["price"].median()
            target_fun = agg["median"]
        elif name == "std":
            target_value = X_train["price"].std()
            target_fun = agg["std"]
        else:
            raise ValueError(f"target function '{name}' not implemented")
        price_per_category = (counts * target_fun + smoothing_param * target_value) / (
            counts + smoothing_param
        )
        return price_per_category, target_value

    for feature in cat_cols:
        for name in new_cols:
            feature_name = f"{feature}_{name}_price"
            price_per_category, target_value = add_new_feature(name, feature)
            X_train_target[feature_name] = (
                X_train_target[feature].map(price_per_category).astype(float).fillna(target_value).astype(int)
            )
            X_valid_target[feature_name] = (
                X_valid_target[feature].map(price_per_category).astype(float).fillna(target_value).astype(int)
            )
            df_test_target[feature_name] = (
                df_test_target[feature].map(price_per_category).astype(float).fillna(target_value).astype(int)
            )
    return X_train_target, X_valid_target, df_test_target


def label_encoding(data: pd.DataFrame, threshold: int, cat_cols):
    """Label-encode categorical columns for the neural net, mapping rare
    categories (count < threshold) to 0 and reserving embedding sizes.

    Returns
    -------
    train, CAT_SIZE, CAT_EMB
        `CAT_SIZE[i]` / `CAT_EMB[i]` are the vocabulary size and embedding
        dimension to use for `cat_cols[i]` in the NN.
    """
    train = data.copy()
    le = LabelEncoder()

    cat_size = []
    cat_emb = []
    rare = []

    print("LABEL ENCODING:")
    for c in cat_cols:
        train[c] = le.fit_transform(train[c])
        train[c] -= train[c].min()
        vc = train[c].value_counts()

        rare.append(vc.loc[vc < threshold].index.values)
        n = train[c].nunique()
        mn = train[c].min()
        mx = train[c].max()
        r = len(rare[-1])
        print(f"{c}: nunique={n}, min={mn}, max={mx}, rare_ct={r}")

        cat_size.append(mx + 1 + 1)  # +1 for the reserved "rare" bucket
        cat_emb.append(int(np.ceil(np.sqrt(mx + 1 + 1))))
        train[c] += 1
        train.loc[train[c].isin(rare[-1]), c] = 0

    return train, cat_size, cat_emb


def one_hot_encoding(df_train: pd.DataFrame, df_test: pd.DataFrame, cat_cols, cat_cols_old):
    """One-hot encode `cat_cols` and swap them into `cat_cols_old` in place
    of the original column names."""
    encoder = OneHotEncoder(sparse_output=False, dtype=np.int32, handle_unknown="ignore")
    encoder.fit(df_train[cat_cols])

    new_cat_cols = [f"onehot_{i}" for i in range(len(encoder.get_feature_names_out()))]

    df_train = df_train.copy()
    df_test = df_test.copy()

    df_train[new_cat_cols] = encoder.transform(df_train[cat_cols])
    df_train[new_cat_cols] = df_train[new_cat_cols].astype("int32")
    df_train = df_train.drop(columns=cat_cols)

    df_test[new_cat_cols] = encoder.transform(df_test[cat_cols])
    df_test[new_cat_cols] = df_test[new_cat_cols].astype("int32")
    df_test = df_test.drop(columns=cat_cols)

    cat_cols_old = [c for c in cat_cols_old if c not in cat_cols]
    cat_cols_old = cat_cols_old + new_cat_cols

    return df_train, df_test, cat_cols_old


def relabel_unseen(data_train: pd.DataFrame, data_test: pd.DataFrame, cat_cols):
    """After label encoding, relabel any test-set category codes that were
    never seen in train as 0 (the "rare/unseen" bucket)."""
    train = data_train.copy()
    test = data_test.copy()
    for c in cat_cols:
        a = train[c].unique()
        b = test[c].unique()
        unseen = np.setdiff1d(b, a)
        print(f"{c}: Test has label encodes = {unseen} which are not in train.")
        if len(unseen) > 0:
            print(f" => {len(test.loc[test[c].isin(unseen)])} rows")
        test.loc[test[c].isin(unseen), c] = 0
    return test


def standardize_all(data: pd.DataFrame, num_cols):
    """Standardize numerical columns to zero mean / unit variance (for the
    neural net input branch)."""
    train = data.copy()
    print("STANDARDIZING: ", end="")
    for c in num_cols:
        print(c, ", ", end="")
        m = train[c].mean()
        s = train[c].std()
        train[c] = (train[c] - m) / s
        train[c] = train[c].fillna(m)
    return train
