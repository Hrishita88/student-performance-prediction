import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import CATEGORICAL, OPTIONS, SCORES  # noqa: E402
from train import run  # noqa: E402


def make_students(n=300, seed=0):
    """Small made-up dataset with the same columns as the Kaggle file."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({col: rng.choice(OPTIONS[col], size=n) for col in CATEGORICAL})
    base = (
        60
        + 8 * (df["test preparation course"] == "completed")
        + 5 * (df["lunch"] == "standard")
    )
    for col in SCORES:
        df[col] = np.clip(base + rng.normal(0, 10, n), 0, 100).round()
    return df


@pytest.fixture
def students():
    return make_students()


@pytest.fixture
def students_csv(tmp_path):
    path = tmp_path / "StudentsPerformance.csv"
    make_students().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory):
    """Runs the whole training pipeline once on made-up data and returns the saved model path."""
    base = tmp_path_factory.mktemp("trained")
    data_path = base / "StudentsPerformance.csv"
    make_students().to_csv(data_path, index=False)
    model_path = base / "model.joblib"
    run(
        data_path=data_path,
        model_path=model_path,
        results_dir=base / "results",
        images_dir=base / "images",
    )
    return model_path
