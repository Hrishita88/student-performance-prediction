import pytest

from data import OPTIONS
from predict import load_model, predict_student, validate_student


def valid_student():
    return {col: values[0] for col, values in OPTIONS.items()}


def test_prediction_is_in_range(trained_model):
    result = predict_student(valid_student(), load_model(trained_model))
    assert 0 <= result["predicted_average"] <= 100
    assert 0 <= result["pass_probability"] <= 1


def test_invalid_option_is_rejected():
    student = valid_student()
    student["lunch"] = "gold plated"
    with pytest.raises(ValueError, match="not a valid lunch"):
        validate_student(student)


def test_missing_input_is_rejected():
    student = valid_student()
    del student["gender"]
    with pytest.raises(ValueError, match="Missing inputs"):
        validate_student(student)


def test_missing_model_file_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        load_model(tmp_path / "model.joblib")
