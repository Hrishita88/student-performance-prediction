"""Compare the models, pick the best one, find the key indicators and save the model.

Run: python train.py
"""

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split

from data import (
    DATA_PATH,
    FEATURES,
    IMAGES,
    MODEL_PATH,
    PASS_LABEL,
    PASS_MARK,
    RESULTS,
    TARGET,
    load_data,
)
from model import RANDOM_STATE, classifier, regression_models

TEST_SIZE = 0.2
CV_FOLDS = 5


def run(
    data_path=DATA_PATH,
    model_path=MODEL_PATH,
    results_dir=RESULTS,
    images_dir=IMAGES,
):
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    passed = df[PASS_LABEL]

    X_train, X_test, y_train, y_test, p_train, p_test = train_test_split(
        X, y, passed, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=passed
    )

    # 1. Compare the regression models with 5-fold cross validation on the training part,
    #    then check each one on the test part that was never used for choosing.
    cv = KFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }
    fitted = {}
    rows = []
    for name, model in regression_models().items():
        cvs = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        rows.append(
            {
                "model": name,
                "cv_r2": cvs["test_r2"].mean(),
                "cv_rmse": -cvs["test_rmse"].mean(),
                "cv_mae": -cvs["test_mae"].mean(),
                "test_r2": r2_score(y_test, pred),
                "test_rmse": root_mean_squared_error(y_test, pred),
                "test_mae": mean_absolute_error(y_test, pred),
            }
        )
    comparison = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    best_name = comparison.loc[0, "model"]

    # 2. Pass / fail classifier, which gives a probability.
    skf = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    clf_cv = cross_validate(
        classifier(), X_train, p_train, cv=skf, scoring=["roc_auc", "accuracy"]
    )
    clf = classifier().fit(X_train, p_train)
    proba = clf.predict_proba(X_test)[:, 1]
    classification = {
        "pass_mark": PASS_MARK,
        "cv_roc_auc": clf_cv["test_roc_auc"].mean(),
        "cv_accuracy": clf_cv["test_accuracy"].mean(),
        "test_roc_auc": roc_auc_score(p_test, proba),
        "test_accuracy": accuracy_score(p_test, proba >= 0.5),
    }

    # 3. Key indicators: how much the test R2 drops when one input is shuffled.
    importance_raw = permutation_importance(
        fitted[best_name],
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="r2",
    )
    importance = pd.DataFrame(
        {
            "feature": FEATURES,
            "r2_drop": importance_raw.importances_mean,
            "std": importance_raw.importances_std,
        }
    ).sort_values("r2_drop", ascending=False).reset_index(drop=True)

    # 4. Refit the best regressor and the classifier on all the data and save them.
    final_regressor = regression_models()[best_name].fit(X, y)
    final_classifier = classifier().fit(X, passed)
    joblib.dump(
        {
            "regressor": final_regressor,
            "classifier": final_classifier,
            "regressor_name": best_name,
            "features": FEATURES,
            "pass_mark": PASS_MARK,
        },
        model_path,
    )

    # 5. Save the tables and charts.
    results_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)
    importance.to_csv(results_dir / "feature_importance.csv", index=False)
    pd.Series(classification).to_csv(results_dir / "classification.csv", header=["value"])
    _plot_comparison(comparison, best_name, images_dir / "model_comparison.png")
    _plot_importance(importance, images_dir / "feature_importance.png")

    print(f"Rows used: {len(df)}")
    print("\nRegression models (sorted by cross validated RMSE):")
    print(comparison.round(3).to_string(index=False))
    print(f"\nBest model: {best_name}")
    print("\nPass / fail classifier:")
    for key, value in classification.items():
        print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")
    print("\nKey indicators (drop in test R2 when shuffled):")
    print(importance.round(4).to_string(index=False))
    print(f"\nSaved model to {model_path}")
    return comparison


def _plot_comparison(comparison, best_name, path):
    ordered = comparison.sort_values("cv_rmse", ascending=False)
    colors = ["#DD8452" if m == best_name else "#4C72B0" for m in ordered["model"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(ordered["model"], ordered["cv_rmse"], color=colors)
    ax.set_xlabel("Cross validated RMSE (points, lower is better)")
    ax.set_title("Model comparison (best model in orange)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_importance(importance, path):
    ordered = importance.sort_values("r2_drop")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(ordered["feature"], ordered["r2_drop"], xerr=ordered["std"], color="#55A868")
    ax.set_xlabel("Drop in test R2 when shuffled")
    ax.set_title("Key indicators of the average score")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    run()
