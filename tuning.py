"""Hyperparameter tuning with nested cross validation.

Run: python tuning.py

Outer loop (5 folds): each fold is held out and never used for tuning.
Inner loop (3 folds): GridSearchCV picks the best settings using only the other folds.
So every reported score is on students the tuning never saw, and the settings are
chosen again for each outer fold.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold

from data import DATA_PATH, FEATURES, RESULTS, TARGET, load_data
from model import RANDOM_STATE, regression_models

OUTER_FOLDS = 5
INNER_FOLDS = 3

# Small grids, so the whole run takes a few minutes on a laptop
GRIDS = {
    "Ridge regression": {"ridge__alpha": [1.0, 10.0, 100.0, 1000.0, 10000.0]},
    "Random forest": {
        "randomforestregressor__min_samples_leaf": [3, 5, 10, 20],
        "randomforestregressor__max_depth": [2, 4, 8, None],
    },
    "Gradient boosting": {
        "gradientboostingregressor__learning_rate": [0.01, 0.05, 0.1],
        "gradientboostingregressor__max_depth": [1, 2, 3],
        "gradientboostingregressor__n_estimators": [100, 200, 400],
    },
}


def tune_one(name, X, y):
    """Nested CV for one model. Returns per-fold results and the settings chosen each time."""
    outer = KFold(OUTER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    inner = KFold(INNER_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    folds = []
    for train_idx, test_idx in outer.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        search = GridSearchCV(
            regression_models()[name], GRIDS[name], cv=inner, scoring="neg_root_mean_squared_error"
        )
        search.fit(X_tr, y_tr)
        pred = search.predict(X_te)
        folds.append(
            {
                "r2": r2_score(y_te, pred),
                "rmse": root_mean_squared_error(y_te, pred),
                "settings": {k.split("__", 1)[1]: v for k, v in search.best_params_.items()},
            }
        )
    return folds


def run(data_path=DATA_PATH, results_dir=RESULTS):
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]

    rows = []
    chosen = []
    for name in GRIDS:
        folds = tune_one(name, X, y)
        r2 = np.array([f["r2"] for f in folds])
        rmse = np.array([f["rmse"] for f in folds])
        rows.append(
            {
                "model": name,
                "nested_r2_mean": r2.mean(),
                "nested_r2_sd": r2.std(ddof=1),
                "nested_rmse_mean": rmse.mean(),
                "nested_rmse_sd": rmse.std(ddof=1),
            }
        )
        for i, f in enumerate(folds, start=1):
            chosen.append({"model": name, "outer_fold": i, "settings": str(f["settings"])})

    table = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "tuning_nested_cv.csv", index=False)
    pd.DataFrame(chosen).to_csv(results_dir / "tuning_chosen_settings.csv", index=False)

    print("Nested cross validation (outer 5 folds, inner 3 folds):")
    print(table.round(3).to_string(index=False))
    print("\nSettings chosen in each outer fold:")
    print(pd.DataFrame(chosen).to_string(index=False))
    return table


if __name__ == "__main__":
    run()
