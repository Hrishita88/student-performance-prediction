"""Streamlit web app: type in a student's background and see the predicted score.

Run: streamlit run app.py
Needs model.joblib, so run train.py first.
"""

import streamlit as st

from data import OPTIONS, PASS_MARK
from predict import load_model, predict_student


@st.cache_resource
def get_model():
    return load_model()


st.set_page_config(page_title="Student Performance Predictor")
st.title("Student Performance Predictor")
st.write(
    "Predicts a student's average score from their background. "
    "The result is an estimate based on group patterns in the data, not a judgement of one student."
)

try:
    bundle = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", OPTIONS["gender"])
    race = st.selectbox("Race / ethnicity", OPTIONS["race/ethnicity"])
    parent = st.selectbox("Parental level of education", OPTIONS["parental level of education"])
with col2:
    lunch = st.selectbox("Lunch", OPTIONS["lunch"])
    prep = st.selectbox("Test preparation course", OPTIONS["test preparation course"])

if st.button("Predict", type="primary"):
    result = predict_student(
        {
            "gender": gender,
            "race/ethnicity": race,
            "parental level of education": parent,
            "lunch": lunch,
            "test preparation course": prep,
        },
        bundle,
    )
    st.metric("Predicted average score", f"{result['predicted_average']:.1f}")
    st.metric(f"Chance of passing (average >= {PASS_MARK})", f"{result['pass_probability']:.0%}")
    st.caption(f"Model: {bundle['regressor_name']}")
