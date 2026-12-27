import numpy as np

from conftest import make_students
from data import CATEGORICAL, FEATURES, PASS_LABEL, SCORES, TARGET, clean_data
from model import classifier, make_preprocessor, regression_models


def test_subject_scores_are_not_model_inputs():
    # Using the subject scores would leak the answer, because the target is built from them.
    assert not set(SCORES) & set(FEATURES)
    assert TARGET not in FEATURES


def test_every_regression_model_fits_and_predicts(students):
    df = clean_data(students)
    X, y = df[FEATURES], df[TARGET]
    for name, model in regression_models().items():
        model.fit(X, y)
        pred = model.predict(X)
        assert len(pred) == len(X), name
        assert np.isfinite(pred).all(), name


def test_classifier_gives_probabilities(students):
    df = clean_data(students)
    clf = classifier().fit(df[FEATURES], df[PASS_LABEL])
    proba = clf.predict_proba(df[FEATURES])[:, 1]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_unknown_category_does_not_crash(students):
    df = clean_data(students)
    pre = make_preprocessor().fit(df[CATEGORICAL])
    new_row = df[CATEGORICAL].head(1).copy()
    new_row["lunch"] = "something new"
    assert pre.transform(new_row).shape[0] == 1
