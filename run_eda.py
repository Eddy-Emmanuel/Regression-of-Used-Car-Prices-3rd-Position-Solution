"""
Standalone EDA report, mirroring the exploratory section of the original
notebook. Run with `python run_eda.py`.
"""
import config
from src.data_loader import load_raw_data
from src import eda


def main():
    df_train, df_original, df_test, sample_sub, oof_df, test_df = load_raw_data()

    eda.describe_dataset(df_train, df_test)
    df_train.info()
    eda.count_duplicates(df_train, df_test)
    print(eda.feature_value_count_stats(df_train))

    eda.plot_target_distribution(df_train)
    eda.find_unseen_test_categories(df_train, df_test, config.BASE_CAT_COLS + ["model_year", "milage"])

    for feature in config.BASE_CAT_COLS:
        merger = eda.display_categories(df_train, feature)
        if feature in ("int_col", "ext_col", "engine", "model"):
            eda.plot_mean_vs_median_scatter(merger, feature)
        else:
            eda.plot_category_boxplot(df_train, feature)

    eda.plot_numerical_histograms(df_train, df_test, config.BASE_NUM_COLS)
    eda.plot_milage_boxplot(df_train)
    eda.plot_model_year_boxplot(df_train)


if __name__ == "__main__":
    main()
