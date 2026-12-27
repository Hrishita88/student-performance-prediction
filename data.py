"""Loading and checking the student performance data (Kaggle "Students Performance in Exams")."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "StudentsPerformance.csv"
MODEL_PATH = ROOT / "model.joblib"
IMAGES = ROOT / "images"
RESULTS = ROOT / "results"

CATEGORICAL = [
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
]
SCORES = ["math score", "reading score", "writing score"]

# The models use only the student's background. The subject scores are not inputs,
# because the target is made from them (using them would give the model the answer).
FEATURES = CATEGORICAL
TARGET = "average score"
PASS_LABEL = "passed"
PASS_MARK = 60

# The values used in the dataset. The app and predict.py only accept these.
OPTIONS = {
    "gender": ["female", "male"],
    "race/ethnicity": ["group A", "group B", "group C", "group D", "group E"],
    "parental level of education": [
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree",
    ],
    "lunch": ["free/reduced", "standard"],
    "test preparation course": ["none", "completed"],
}


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Check the columns, remove rows with missing values and add the target columns."""
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower()

    required = CATEGORICAL + SCORES
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[required].copy()
    for col in SCORES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna().reset_index(drop=True)

    for col in SCORES:
        if not df[col].between(0, 100).all():
            raise ValueError(f"'{col}' has values outside 0-100")

    df[TARGET] = df[SCORES].mean(axis=1)
    df[PASS_LABEL] = (df[TARGET] >= PASS_MARK).astype(int)
    return df


def load_data(path=DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download StudentsPerformance.csv from Kaggle "
            "and put it in the data folder."
        )
    return clean_data(pd.read_csv(path))
