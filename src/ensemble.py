"""
Final stacking layer: a non-negative Ridge regression over each base
model's out-of-fold predictions, plus the plots used to inspect model
weights and compare fold-level RMSE across models.
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import Ridge

from src.cross_validation import crossvalidate

import config


def get_ridge_params(seed: int = config.SEED):
    return {
        "alpha": 1.0,
        "fit_intercept": False,
        "max_iter": 200,
        "tol": 0.0001,
        "solver": "lbfgs",
        "positive": True,
        "random_state": seed,
    }


def run_ridge_ensemble(oof_df: pd.DataFrame, test_df: pd.DataFrame, n_bags: int = 5, n_folds: int = config.N_FOLDS):
    """Stack base-model predictions (in `oof_df`/`test_df`, both must
    include a `price` column on `oof_df`) with a positive-weights Ridge.

    Returns
    -------
    test_pred_ensemble, oof_ensemble, score_ensemble, weights_ensemble
    """
    model = Ridge(**get_ridge_params())
    return crossvalidate(
        "Ridge", model, oof_df, test_df, n_bags=n_bags, n_splits=n_folds
    )


def plot_model_weights(weights_ensemble, model_names):
    import numpy as np

    mean_weights = np.mean(np.stack(weights_ensemble), axis=0)

    plt.figure(figsize=(5, 5))
    plt.pie(
        mean_weights,
        labels=model_names,
        autopct="%1.1f%%",
        startangle=90,
        colors=["#d3d3d3", "grey", "#545454", "#a3a3a3", "#bdbdbd"],
    )
    plt.title("Model Weights Distribution")
    plt.show()


def plot_score_comparison(scores_dict: dict):
    """`scores_dict` maps model name -> list of per-fold RMSE scores."""
    scores = pd.DataFrame(scores_dict)
    mean_scores = scores.mean().sort_values(ascending=False)
    order = mean_scores.index.tolist()

    min_score, max_score = mean_scores.min(), mean_scores.max()
    padding = (max_score - min_score) * 0.1
    lower_limit, upper_limit = min_score - padding, max_score + padding

    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    sns.boxplot(data=scores, order=order, ax=axs[0], orient="h")
    axs[0].set_title("Fold RMSE")
    axs[0].set_xlabel("")
    axs[0].set_ylabel("")

    barplot = sns.barplot(x=mean_scores.values, y=mean_scores.index, ax=axs[1])
    axs[1].set_title("Average RMSE")
    axs[1].set_xlabel("")
    axs[1].set_xlim(left=lower_limit, right=upper_limit)
    axs[1].set_ylabel("")

    for i, score in enumerate(mean_scores.values):
        barplot.text(score, i, round(score, 4), va="center")

    plt.tight_layout()
    plt.show()


def plot_test_prediction_distributions(test_df: pd.DataFrame):
    sns.set(rc={"figure.figsize": (8, 4)})
    sns.set_style("white")
    order = test_df.mean().sort_values(ascending=False).index.tolist()
    sns.boxplot(data=test_df, order=order)
    plt.tight_layout()
    plt.show()
