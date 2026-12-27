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


st.set_page_config(page_title="Student Performance Predictor", page_icon="📚", layout="centered")

st.title("📚 Student Performance Predictor")
st.caption(
    "Estimates a student's average exam score and chance of passing "
    "from their background."
)

try:
    bundle = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.container(border=True):
    st.subheader("Student background")
    with st.form("student_form", border=False):
        col1, col2 = st.columns(2)
        with col1:
            gender = st.selectbox("Gender", OPTIONS["gender"])
            race = st.selectbox("Race / ethnicity", OPTIONS["race/ethnicity"])
            parent = st.selectbox(
                "Parental level of education", OPTIONS["parental level of education"]
            )
        with col2:
            lunch = st.selectbox("Lunch", OPTIONS["lunch"])
            prep = st.selectbox("Test preparation course", OPTIONS["test preparation course"])
        submitted = st.form_submit_button("Predict score", type="primary")

if submitted:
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
    average = result["predicted_average"]
    chance = result["pass_probability"]

    st.subheader("Prediction")
    m1, m2 = st.columns(2)
    with m1.container(border=True):
        st.metric("Predicted average score", f"{average:.1f} / 100")
    with m2.container(border=True):
        st.metric(f"Chance of passing (average ≥ {PASS_MARK})", f"{chance:.0%}")

    st.progress(chance, text=f"Pass likelihood: {chance:.0%}")
    if chance >= 0.5:
        st.success("This background is more often linked with passing.")
    else:
        st.warning(
            "This background is less often linked with passing. "
            "In the data, lunch type and test preparation have the strongest links to score."
        )

with st.expander("How this works"):
    st.markdown(
        f"""
- The model was trained on 1,000 students. It predicts the average of their math, reading and writing scores.
- A student passes at an average of {PASS_MARK} or more.
- The saved model is **{bundle['regressor_name']}**. Background factors explain only about a fifth of the variation in scores, so treat results as rough estimates.
- Predictions describe patterns across groups. They are not a judgement of any one student.
"""
    )

st.caption(
    "Source code: github.com/Hrishita88/student-performance-prediction · "
    "Built by Hrishita Babaria"
)
