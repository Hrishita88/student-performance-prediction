"""Predict the average score and the chance of passing for one student.

Run: python predict.py --gender female --race "group B" --parent "bachelor's degree" --lunch standard --prep completed
"""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data import FEATURES, MODEL_PATH, OPTIONS


def load_model(path=MODEL_PATH):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python train.py` first.")
    return joblib.load(path)


def validate_student(student: dict) -> pd.DataFrame:
    missing = [col for col in FEATURES if col not in student]
    if missing:
        raise ValueError(f"Missing inputs: {missing}")
    for col in FEATURES:
        if student[col] not in OPTIONS[col]:
            choices = ", ".join(OPTIONS[col])
            raise ValueError(f"'{student[col]}' is not a valid {col}. Choose one of: {choices}")
    return pd.DataFrame([{col: student[col] for col in FEATURES}])


def predict_student(student: dict, bundle=None) -> dict:
    bundle = bundle or load_model()
    X = validate_student(student)
    average = float(bundle["regressor"].predict(X)[0])
    average = min(max(average, 0.0), 100.0)
    chance = float(bundle["classifier"].predict_proba(X)[0, 1])
    return {
        "predicted_average": average,
        "pass_probability": chance,
        "pass_mark": bundle["pass_mark"],
    }


def main():
    parser = argparse.ArgumentParser(description="Predict a student's average score.")
    parser.add_argument("--gender", required=True, choices=OPTIONS["gender"])
    parser.add_argument("--race", required=True, choices=OPTIONS["race/ethnicity"])
    parser.add_argument("--parent", required=True, choices=OPTIONS["parental level of education"])
    parser.add_argument("--lunch", required=True, choices=OPTIONS["lunch"])
    parser.add_argument("--prep", required=True, choices=OPTIONS["test preparation course"])
    args = parser.parse_args()

    student = {
        "gender": args.gender,
        "race/ethnicity": args.race,
        "parental level of education": args.parent,
        "lunch": args.lunch,
        "test preparation course": args.prep,
    }
    result = predict_student(student)
    print(f"Predicted average score: {result['predicted_average']:.1f}")
    print(f"Chance of passing (average >= {result['pass_mark']}): {result['pass_probability']:.0%}")


if __name__ == "__main__":
    main()
