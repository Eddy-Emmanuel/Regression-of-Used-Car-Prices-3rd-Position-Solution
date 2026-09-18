"""
Loading and light cleaning of the raw competition + supplementary datasets.
"""
import re

import pandas as pd

import config


def _clean_original_numeric_columns(df_original: pd.DataFrame) -> pd.DataFrame:
    """The supplementary ``used_cars.csv`` dataset stores ``milage`` and
    ``price`` as free-text strings (e.g. "$10,000", "50,000 mi."). This
    strips everything but the digits and casts to int.
    """
    df_original = df_original.copy()
    df_original[["milage", "price"]] = df_original[["milage", "price"]].map(
        lambda x: int("".join(re.findall(r"\d+", x)))
    )
    return df_original


def load_raw_data(testrun: bool = config.TESTRUN, seed: int = config.SEED):
    """Load the train/test/original/sample-submission csv files.

    Returns
    -------
    df_train, df_original, df_test, sample_sub, oof_df, test_df
        ``oof_df`` / ``test_df`` are single-column (``id``) frames used
        later as scaffolding onto which out-of-fold / test predictions
        from each model are attached.
    """
    df_train = pd.read_csv(config.TRAIN_PATH, index_col=0)
    df_original = pd.read_csv(config.ORIGINAL_PATH)
    df_test = pd.read_csv(config.TEST_PATH, index_col=0)
    sample_sub = pd.read_csv(config.SAMPLE_SUB_PATH)

    df_original = _clean_original_numeric_columns(df_original)

    # Scaffolding frames for oof / test predictions.
    oof_df = pd.read_csv(config.TRAIN_PATH)[["id"]]
    test_df = pd.read_csv(config.TEST_PATH)[["id"]]

    if testrun:
        df_train = df_train.sample(frac=0.2, random_state=seed)
        df_original = df_original.sample(frac=0.2, random_state=seed)
        oof_df = oof_df.sample(frac=0.2, random_state=seed)

    return df_train, df_original, df_test, sample_sub, oof_df, test_df
