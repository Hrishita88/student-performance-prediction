"""Bootstrap confidence intervals for the main test-set numbers.

Run: python uncertainty.py

A single test score is one number from 200 students. Bootstrapping resamples those
200 students with replacement many times, which shows how much the score could move
if a different sample of students had been used.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from data import DATA_PATH, FEATURES, MODEL_PATH, PASS_LABEL, PASS_MARK, RESULTS, TARGET, load_data
from model import RANDOM_STATE, classifier, regression_models
from train import TEST_SIZE

N_BOOT = 1000
CONFIDENCE = 0.95


def run(data_path=DATA_PATH, model_path=MODEL_PATH, results_dir=RESULTS):
    df = load_data(data_path)
    X = df[FEATURES]
    y = df[TARGET]
    passed = df[PASS_LABEL]
    X_train, X_test, y_train, y_test, p_train, p_test = train_test_split(
        X, y, passed, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=passed
    )

    name = joblib.load(model_path)["regressor_name"]
    regressor = regression_models()[name].fit(X_train, y_train)
    clf = classifier().fit(X_train, p_train)

    pred = regressor.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()
    p_test_arr = p_test.to_numpy()

    rng = np.random.default_rng(RANDOM_STATE)
    samples = {"regression R2": [], "regression MAE": [], "classifier ROC AUC": [], "classifier accuracy": []}
    n = len(y_test_arr)
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        if len(np.unique(p_test_arr[idx])) < 2:
            continue  # ROC AUC needs both outcomes in the resample
        samples["regression R2"].append(r2_score(y_test_arr[idx], pred[idx]))
        samples["regression MAE"].append(mean_absolute_error(y_test_arr[idx], pred[idx]))
        samples["classifier ROC AUC"].append(roc_auc_score(p_test_arr[idx], proba[idx]))
        samples["classifier accuracy"].append(accuracy_score(p_test_arr[idx], proba[idx] >= 0.5))

    low_q = (1 - CONFIDENCE) / 2 * 100
    high_q = (1 + CONFIDENCE) / 2 * 100
    rows = []
    estimates = {
        "regression R2": r2_score(y_test_arr, pred),
        "regression MAE": mean_absolute_error(y_test_arr, pred),
        "classifier ROC AUC": roc_auc_score(p_test_arr, proba),
        "classifier accuracy": accuracy_score(p_test_arr, proba >= 0.5),
    }
    for metric, values in samples.items():
        rows.append(
            {
                "metric": metric,
                "estimate": estimates[metric],
                "ci_low": np.percentile(values, low_q),
                "ci_high": np.percentile(values, high_q),
                "bootstrap_samples": len(values),
            }
        )

    table = pd.DataFrame(rows)
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "confidence_intervals.csv", index=False)

    print(f"Model: {name}, test students: {n}, bootstrap samples: {N_BOOT}, pass mark: {PASS_MARK}")
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    run()
