"""
Exploratory data analysis helpers: category summaries and standard plots.

These are pulled out of the notebook mostly unchanged, but functions now
take the dataframe they operate on as an explicit argument instead of
reaching for a notebook-level global, so they can be reused on train,
test, or the supplementary dataset.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def describe_dataset(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    print("Number of entries in training data:", len(df_train))
    print("Number of entries in test data:", len(df_test))
    print("Number of columns in training data:", len(df_train.columns))
    print("Number of columns in test data:", len(df_test.columns))
    print("Columns in training data:", df_train.columns)


def count_duplicates(df_train: pd.DataFrame, df_test: pd.DataFrame) -> None:
    feature_cols = df_test.columns.to_list()
    print(
        "Number of duplicates in train data:",
        len(df_train[df_train[feature_cols].duplicated()]),
        "\n",
    )
    print(
        "Number of duplicates in test data:",
        len(df_test[df_test.duplicated()]),
        "\n",
    )


def feature_value_count_stats(df_train: pd.DataFrame) -> pd.DataFrame:
    """Count/mean/min/max of each feature's value_counts (a quick way to
    spot high vs. low cardinality columns)."""
    feat_stat = {}
    for feature in df_train.columns:
        feat_stat[feature] = np.round(df_train[feature].value_counts().describe())[
            ["count", "mean", "min", "max"]
        ].astype(int)
    feat_stat_df = pd.DataFrame(feat_stat)
    return feat_stat_df.T.sort_values(by=["count"])


def find_unseen_test_categories(df_train: pd.DataFrame, df_test: pd.DataFrame, cols) -> None:
    """For each column, report categories present in test but not train."""
    for c in cols:
        a = df_train[c].astype("str").unique()
        b = df_test[c].astype("str").unique()
        unseen = np.setdiff1d(b, a)
        print(f"{c}: Test has categories {unseen} which are not in train.")
        if len(unseen) > 0:
            print(f" => {len(df_test.loc[df_test[c].astype(str).isin(unseen)])} rows")


def display_categories(df: pd.DataFrame, feature: str, sort_feature: str = "median price") -> pd.DataFrame:
    """
    Displays the full list of categories of a categorical feature together
    with count, mean price and median price for each category.
    """
    mean_price_per_category = (
        np.round(df.groupby(feature)["price"].mean())
        .reset_index()
        .rename(columns={"price": "mean price"})
    )
    median_price_per_category = (
        df.groupby(feature)["price"].median().reset_index().rename(columns={"price": "median price"})
    )
    category_counts = pd.DataFrame(df[feature].value_counts())
    merger = pd.merge(mean_price_per_category, category_counts, on=feature)
    merger = pd.merge(median_price_per_category, merger, on=feature).sort_values(by=sort_feature)
    print(merger.to_string(index=False))
    return merger


def plot_target_distribution(df_train: pd.DataFrame) -> None:
    ax = sns.kdeplot(df_train["price"], color="orange", fill=True, log_scale=True)
    ax.set(xlabel="log price")


def plot_category_boxplot(df: pd.DataFrame, feature: str, figsize=(20, 10)) -> None:
    """Boxplot of price by category, ordered by median price (log x-scale)."""
    sns.set(rc={"figure.figsize": figsize})
    order = df.groupby(feature)["price"].median().sort_values().index
    sns.boxplot(y=df[feature], x=df["price"], palette="Set2", order=order)
    plt.xscale("log")


def label_point(x, y, val, ax) -> None:
    """Annotate scatter points whose x-value exceeds 150,000 with `val`."""
    a = pd.concat({"x": x, "y": y, "val": val}, axis=1)
    for _, point in a.iterrows():
        if point["x"] > 150000:
            ax.text(point["x"] + 0.02, point["y"], str(point["val"]))


def plot_mean_vs_median_scatter(merger: pd.DataFrame, feature: str, figsize=(20, 17)) -> None:
    """Scatter of mean vs. median price per category, with the categories
    that have unusually high mean price labelled."""
    sns.set(rc={"figure.figsize": figsize})
    sns.scatterplot(x=merger["mean price"], y=merger["median price"], color="grey", s=100)
    label_point(merger["mean price"], merger["median price"], merger[feature], plt.gca())
    plt.show()


def plot_numerical_histograms(df_train: pd.DataFrame, df_test: pd.DataFrame, num_cols) -> None:
    sns.set(rc={"figure.figsize": (20, 5)})
    df_train[num_cols].hist(color="grey")
    plt.suptitle("Train Data", y=1.02)
    df_test[num_cols].hist(color="orange")
    plt.suptitle("Test Data", y=1.02)
    plt.show()


def set_boxplot_color(x: pd.Series, rare_threshold: int = 500):
    """Highlight bins with more than `rare_threshold` occurrences in orange."""
    colors = []
    for b in x.value_counts().index:
        count = x.value_counts()[b]
        colors.append("orange" if count > rare_threshold else "grey")
    return colors


def plot_milage_boxplot(df_train: pd.DataFrame) -> None:
    sns.set(rc={"figure.figsize": (20, 5)})
    milage_bucket = (df_train.milage // 10_000) * 10_000
    colors = set_boxplot_color(milage_bucket)
    sns.boxplot(x=milage_bucket, y=df_train["price"], palette=colors)
    plt.ylim((0, 100_000))
    plt.xticks(rotation=45)
    plt.show()


def plot_model_year_boxplot(df_train: pd.DataFrame) -> None:
    colors = set_boxplot_color(df_train["model_year"])
    sns.set(rc={"figure.figsize": (20, 5)})
    sns.boxplot(x=df_train["model_year"], y=df_train["price"], palette=colors)
    plt.ylim((0, 100_000))
    plt.xticks(rotation=45)
    plt.show()
