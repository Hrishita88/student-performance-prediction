"""Check whether the model's errors differ between groups of students.

Run: python fairness.py

It uses the same train/test split as train.py, so every number is on students
the model did not learn from.
"""

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from data import CATEGORICAL, DATA_PATH, FEATURES, MODEL_PATH, PASS_LABEL, PASS_MARK, RESULTS, TARGET, load_data
from model import RANDOM_STATE, regression_models
from train import TEST_SIZE


def group_audit(X_test, y_test, predictions, pass_mark=PASS_MARK):
    """One row per group of each background factor, with error and pass-rate figures."""
    frame = X_test.copy()
    frame["actual"] = list(y_test)
    frame["predicted"] = list(predictions)

    rows = []
    for factor in CATEGORICAL:
        for group, part in frame.groupby(factor):
            rows.append(
                {
                    "factor": factor,
                    "group": group,
                    "students": len(part),
                    "actual_mean": part["actual"].mean(),
                    "predicted_mean": part["predicted"].mean(),
                    "mean_error": (part["predicted"] - part["actual"]).mean(),
                    "mae": mean_absolute_error(part["actual"], part["predicted"]),
                    "actual_pass_rate": (part["actual"] >= pass_mark).mean(),
                    "predicted_pass_rate": (part["predicted"] >= pass_mark).mean(),
                }
            )
    return pd.DataFrame(rows)


def run(data_path=DATA_PATH, model_path=MODEL_PATH, results_dir=RESULTS):
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test, _, _ = train_test_split(
        X, y, df[PASS_LABEL], test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[PASS_LABEL]
    )

    # Refit the same kind of model that train.py saved, on the training part only.
    name = joblib.load(model_path)["regressor_name"]
    model = regression_models()[name].fit(X_train, y_train)
    audit = group_audit(X_test, y_test, model.predict(X_test))

    results_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(results_dir / "fairness_by_group.csv", index=False)

    print(f"Model: {name}, test students: {len(X_test)}")
    print(audit.round(2).to_string(index=False))
    print("\nGap between the best- and worst-served group, per factor:")
    for factor, part in audit.groupby("factor", sort=False):
        print(
            f"  {factor}: MAE {part['mae'].min():.2f} to {part['mae'].max():.2f}, "
            f"mean error {part['mean_error'].min():+.2f} to {part['mean_error'].max():+.2f}"
        )
    return audit


if __name__ == "__main__":
    run()
