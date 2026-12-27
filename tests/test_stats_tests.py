import numpy as np

from conftest import make_students
from data import CATEGORICAL, TARGET, clean_data
from stats_tests import analyse_factor, run


def test_factor_gives_p_value_and_effect_size_between_0_and_1(students):
    df = clean_data(students)
    row = analyse_factor(df, "lunch")
    assert 0 <= row["p_value"] <= 1
    assert 0 <= row["eta_squared"] <= 1
    assert row["groups"] == 2
    assert 0 <= row["welch_t_p_value"] <= 1


def test_strong_difference_is_detected():
    # Test preparation is built into the made-up data with a large effect
    df = clean_data(make_students(n=600))
    row = analyse_factor(df, "test preparation course")
    assert row["p_value"] < 0.001


def test_identical_groups_show_no_difference():
    df = clean_data(make_students(n=300))
    df[TARGET] = 70.0  # every student has the same average
    row = analyse_factor(df, "gender")
    assert row["eta_squared"] == 0.0


def test_t_test_only_for_two_group_factors(students):
    df = clean_data(students)
    row = analyse_factor(df, "race/ethnicity")
    assert row["groups"] == 5
    assert np.isnan(row["welch_t_p_value"])


def test_run_writes_one_row_per_factor(students_csv, tmp_path):
    table = run(data_path=students_csv, results_dir=tmp_path)
    assert (tmp_path / "group_tests.csv").exists()
    assert set(table["factor"]) == set(CATEGORICAL)
    assert table["significant_after_correction"].dtype == bool
