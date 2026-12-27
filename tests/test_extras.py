import pytest

import tuning
from ablation import run as run_ablation
from model import regression_models
from uncertainty import run as run_uncertainty


def test_baseline_is_one_of_the_compared_models():
    assert "Baseline (predict the average)" in regression_models()


def test_ablation_compares_with_and_without_sensitive_inputs(students_csv, trained_model, tmp_path):
    table = run_ablation(data_path=students_csv, model_path=trained_model, results_dir=tmp_path)
    assert len(table) == 2
    assert (tmp_path / "ablation.csv").exists()
    assert table["test_mae"].between(0, 100).all()


def test_bootstrap_intervals_are_ordered(students_csv, trained_model, tmp_path):
    table = run_uncertainty(data_path=students_csv, model_path=trained_model, results_dir=tmp_path)
    assert (tmp_path / "confidence_intervals.csv").exists()
    assert (table["ci_low"] <= table["ci_high"]).all()
    assert (table["bootstrap_samples"] > 0).all()


def test_nested_tuning_runs_with_a_tiny_grid(students, monkeypatch):
    monkeypatch.setattr(tuning, "GRIDS", {"Ridge regression": {"ridge__alpha": [1.0, 10.0]}})
    monkeypatch.setattr(tuning, "OUTER_FOLDS", 2)
    from data import FEATURES, TARGET, clean_data

    df = clean_data(students)
    folds = tuning.tune_one("Ridge regression", df[FEATURES], df[TARGET])
    assert len(folds) == 2
    assert all("alpha" in f["settings"] for f in folds)
