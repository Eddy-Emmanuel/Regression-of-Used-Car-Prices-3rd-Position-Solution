# Regression of Used Car Prices — 3rd Position Solution

3rd place solution for the Kaggle Playground Series S4E9 "Regression of
Used Car Prices" competition. Predicts used car sale price from listing
attributes (brand, model, mileage, engine, etc.), using a bagged
cross-validated ensemble of CatBoost, LightGBM, LinearSVR, and a small
neural network, stacked with a non-negative Ridge regression.

The original single notebook (`notebooks/solution.ipynb`) has been
refactored into a small Python package (`src/`) so each stage of the
pipeline can be run, tested, and reused independently.

## Approach

1. **Feature engineering** (`src/feature_engineering.py`): fills missing
   categoricals, binarizes `clean_title`, buckets `milage`, and extracts
   `horsepower` / `displacement` out of the free-text `engine` column.
2. **CatBoost outlier classifier**: an IQR-based binary "high price
   outlier" label is predicted out-of-fold and fed forward as a feature
   to the LightGBM models.
3. **Base models**, each cross-validated (20-fold, stratified by target)
   and bagged (5 bags per fold), with a supplementary open dataset of
   used car listings blended into each training fold where noted:
   - `SVR`: target-encoded features → LinearSVR
   - `LGBM1`: LightGBM on raw features, tuned params
   - `LGBM1_st`: same, plus the CatBoost outlier probability as a feature
   - `LGBM5_st`: LightGBM on label-encoded features, wide bins
   - `NN`: categorical-embedding + numerical MLP (Keras)
4. **Stacking**: a non-negative Ridge regression over every base model's
   out-of-fold predictions produces the final ensemble.
5. **Post-processing**: clip the ensemble output to the observed training
   price range before writing `submission.csv`.

## Project layout

```
config.py                    # paths, seeds, run parameters
main.py                      # end-to-end training pipeline
run_eda.py                   # standalone EDA report
src/
  data_loader.py             # load + lightly clean raw csvs
  eda.py                     # EDA plots / summaries
  feature_engineering.py     # feat_eng, target/label/one-hot encoding, etc.
  cross_validation.py        # shared bagged k-fold CV driver
  ensemble.py                # Ridge stacking + evaluation plots
  postprocess.py             # clipping + submission writer
  models/
    catboost_model.py
    svr_model.py
    lgbm_model.py
    nn_model.py
notebooks/
  solution.ipynb             # original exploratory notebook (kept for reference)
```

## Setup

```bash
pip install -r requirements.txt
```

The pipeline expects the Kaggle competition data locally. By default it
looks in the same paths as on Kaggle; override with environment
variables if running elsewhere:

```bash
export DATA_DIR=/path/to/playground-series-s4e9
export ORIGINAL_DATA_DIR=/path/to/used-car-price-prediction-dataset
export OUTPUT_DIR=./output
```

## Usage

```bash
# Exploratory data analysis
python run_eda.py

# Full training + ensembling pipeline -> output/submission.csv
python main.py
```

Each stage in `main.py` is also usable on its own — e.g. `src.models.lgbm_model.build_lgbm_model`
and `src.cross_validation.crossvalidate` can be imported directly to
experiment with a single model.

## Version history

(as tracked in the original notebook)

- v1: CatBoost
- v2–3: LinearSVR
- v4: Ensembling
- v5: Adding LGBM
- v6: Adding NN
- v7: CatBoost switched to a classifier (outlier flag), two LGBM variants,
  supplementary original dataset blended in
