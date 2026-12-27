import numpy as np

from conftest import make_students
from data import CATEGORICAL, FEATURES, TARGET, clean_data
from fairness import group_audit, run


def test_group_audit_has_one_row_per_group_and_counts_every_student():
    df = clean_data(make_students(n=200))
    X, y = df[FEATURES], df[TARGET]
    audit = group_audit(X, y, y)  # perfect predictions

    for factor in CATEGORICAL:
        part = audit[audit["factor"] == factor]
        assert part["students"].sum() == len(df), factor
        assert set(part["group"]) == set(df[factor]), factor


def test_perfect_predictions_have_no_error_or_pass_rate_gap():
    df = clean_data(make_students(n=200))
    audit = group_audit(df[FEATURES], df[TARGET], df[TARGET])
    assert np.allclose(audit["mae"], 0)
    assert np.allclose(audit["mean_error"], 0)
    assert np.allclose(audit["actual_pass_rate"], audit["predicted_pass_rate"])


def test_mean_error_is_predicted_minus_actual():
    df = clean_data(make_students(n=200))
    audit = group_audit(df[FEATURES], df[TARGET], df[TARGET] + 5)
    assert np.allclose(audit["mean_error"], 5)


def test_run_writes_fairness_table(students_csv, trained_model, tmp_path):
    audit = run(data_path=students_csv, model_path=trained_model, results_dir=tmp_path)
    assert (tmp_path / "fairness_by_group.csv").exists()
    assert set(audit["factor"]) == set(CATEGORICAL)
