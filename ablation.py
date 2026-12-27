"""Ablation: how much does the model rely on race/ethnicity and gender?

Run: python ablation.py

It trains the saved regressor type twice on the same split: once with all five inputs,
and once without race/ethnicity and gender. The gap in accuracy shows how much those
two inputs contribute.
"""

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

from data import CATEGORICAL, DATA_PATH, FEATURES, MODEL_PATH, PASS_LABEL, RESULTS, TARGET, load_data
from model import RANDOM_STATE, regression_models
from train import TEST_SIZE

SENSITIVE = ["gender", "race/ethnicity"]


def score(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "test_r2": r2_score(y_test, pred),
        "test_rmse": root_mean_squared_error(y_test, pred),
        "test_mae": mean_absolute_error(y_test, pred),
    }


def run(data_path=DATA_PATH, model_path=MODEL_PATH, results_dir=RESULTS):
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[PASS_LABEL]
    )

    name = joblib.load(model_path)["regressor_name"]
    without = [c for c in CATEGORICAL if c not in SENSITIVE]

    rows = []
    for label, columns in [("All five inputs", CATEGORICAL), ("Without gender and race/ethnicity", without)]:
        model = regression_models(columns)[name]
        rows.append({"inputs": label, **score(model, X_train, y_train, X_test, y_test)})

    table = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "ablation.csv", index=False)

    print(f"Model: {name}, test students: {len(X_test)}")
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run()
