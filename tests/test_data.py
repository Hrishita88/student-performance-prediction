import numpy as np
import pytest

from conftest import make_students
from data import PASS_LABEL, PASS_MARK, SCORES, TARGET, clean_data, load_data


def test_clean_data_adds_average_and_pass_label(students):
    df = clean_data(students)
    expected = students[SCORES].mean(axis=1).reset_index(drop=True)
    assert np.allclose(df[TARGET], expected)
    assert set(df[PASS_LABEL].unique()) <= {0, 1}
    assert ((df[TARGET] >= PASS_MARK).astype(int) == df[PASS_LABEL]).all()


def test_clean_data_drops_rows_with_missing_values(students):
    students.loc[0, "math score"] = np.nan
    df = clean_data(students)
    assert len(df) == len(students) - 1


def test_clean_data_rejects_scores_out_of_range(students):
    students.loc[0, "math score"] = 150
    with pytest.raises(ValueError, match="0-100"):
        clean_data(students)


def test_clean_data_rejects_missing_columns(students):
    with pytest.raises(ValueError, match="Missing columns"):
        clean_data(students.drop(columns=["lunch"]))


def test_load_data_reads_csv(tmp_path):
    path = tmp_path / "StudentsPerformance.csv"
    make_students(n=50).to_csv(path, index=False)
    assert len(load_data(path)) == 50


def test_load_data_gives_clear_error_when_file_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Download"):
        load_data(tmp_path / "nope.csv")
