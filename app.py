"""Streamlit web app: type in a student's background and see the predicted score.

Run: streamlit run app.py
Needs model.joblib, so run train.py first.
"""

import altair as alt
import pandas as pd
import streamlit as st

from data import CATEGORICAL, OPTIONS, PASS_MARK
from predict import load_model, predict_student

# Warm neutral palette
PALETTE = ["#E6DCCF", "#BBC4C2", "#B99383", "#806555", "#5F4A42"]

STYLE = """
<style>
.stApp { background-color: #D4C8BD; }
h1, h2, h3 { font-family: Georgia, 'Times New Roman', serif; color: #1F1A17; }
h1 { font-weight: 700; font-size: 2.6rem; }
label p { color: #6B5A4E; font-weight: 600; }
.palette { display: flex; justify-content: center; margin: 1rem 0 2.5rem 0; }
.palette span {
  width: 90px; height: 90px; border-radius: 50%;
  margin-left: -18px; box-shadow: 0 6px 18px rgba(60, 40, 30, 0.15);
}
.palette span:first-child { margin-left: 0; }
.subtitle { text-align: center; color: #3D322C; font-size: 1.1rem; margin-top: -0.5rem; }
.st-key-form_card, .st-key-metric_avg, .st-key-metric_chance {
  background: #FDFCFB; border-radius: 22px !important; border-color: transparent !important;
  box-shadow: 0 10px 30px rgba(60, 40, 30, 0.12);
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
  border-radius: 12px; border-color: #CFC6BE; background: #FFFFFF;
}
[data-testid="stFormSubmitButton"] button {
  background: #806555; color: #FFFFFF; border: none; border-radius: 999px;
  padding: 0.55rem 1.8rem; font-weight: 600;
  box-shadow: 0 6px 14px rgba(93, 70, 60, 0.3);
}
[data-testid="stFormSubmitButton"] button:hover { background: #5F4A42; color: #FFFFFF; }
[data-testid="stMetricValue"] { font-family: Georgia, 'Times New Roman', serif; color: #3D322C; }
</style>
"""


@st.cache_resource
def get_model():
    return load_model()


st.set_page_config(page_title="Student Performance Predictor", page_icon="📚", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)

palette_html = "".join(f'<span style="background:{color}"></span>' for color in PALETTE)
st.markdown(f'<div class="palette">{palette_html}</div>', unsafe_allow_html=True)

st.markdown("<h1 style='text-align:center'>Student Performance Predictor</h1>", unsafe_allow_html=True)
st.markdown(
    "<p class='subtitle'>Estimate a student's average exam score and chance of passing "
    "from their background.</p>",
    unsafe_allow_html=True,
)

try:
    bundle = get_model()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.container(border=True, key="form_card"):
    st.subheader("Student background")
    st.caption("Choose the options that describe the student, then predict.")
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

# Remember the last submitted student, so the what-if panel still works after it changes
if submitted:
    st.session_state["student"] = {
        "gender": gender,
        "race/ethnicity": race,
        "parental level of education": parent,
        "lunch": lunch,
        "test preparation course": prep,
    }

if "student" in st.session_state:
    student = st.session_state["student"]
    result = predict_student(student, bundle)
    average = result["predicted_average"]
    chance = result["pass_probability"]

    st.subheader("Prediction")
    m1, m2 = st.columns(2)
    with m1.container(border=True, key="metric_avg"):
        st.metric("Predicted average score", f"{average:.1f} / 100")
    with m2.container(border=True, key="metric_chance"):
        st.metric(f"Chance of passing (average ≥ {PASS_MARK})", f"{chance:.0%}")

    st.progress(chance, text=f"Pass likelihood: {chance:.0%}")
    if chance >= 0.5:
        st.success("This background is more often linked with passing.")
    else:
        st.warning(
            "This background is less often linked with passing. "
            "In the data, lunch type and test preparation have the strongest links to score."
        )

    st.subheader("What if one thing changed?")
    st.caption("Keeps the other answers the same and changes one factor. This shows associations in the data, not guaranteed effects.")
    factor = st.selectbox("Factor to change", CATEGORICAL, key="whatif_factor")

    scenarios = pd.DataFrame(
        [
            {
                "option": option,
                "predicted average": predict_student({**student, factor: option}, bundle)[
                    "predicted_average"
                ],
            }
            for option in OPTIONS[factor]
        ]
    )
    current = student[factor]
    current_average = scenarios.loc[scenarios["option"] == current, "predicted average"].iloc[0]
    best = scenarios.loc[scenarios["predicted average"].idxmax()]

    scenario_chart = (
        alt.Chart(scenarios)
        .mark_bar(color="#806555")
        .encode(
            x=alt.X("predicted average:Q", scale=alt.Scale(domain=[0, 100]), title="Predicted average score"),
            y=alt.Y("option:N", sort=None, title=None),
            tooltip=["option", alt.Tooltip("predicted average:Q", format=".1f")],
        )
        .properties(height=max(60, 45 * len(scenarios)))
    )
    st.altair_chart(scenario_chart)
    if best["option"] == current:
        st.write(f"**{current}** already gives the highest predicted average for this student.")
    else:
        change = best["predicted average"] - current_average
        st.write(
            f"Choosing **{best['option']}** instead of **{current}** would change the predicted "
            f"average by {change:+.1f} points."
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
