from streamlit.testing.v1 import AppTest

from conftest import ROOT


def test_app_predicts_and_what_if_panel_works():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception

    at.button[0].click().run()  # Predict score
    assert not at.exception
    assert [m.label for m in at.metric][0] == "Predicted average score"

    what_if = next(s for s in at.selectbox if s.key == "whatif_factor")
    what_if.set_value("lunch").run()
    assert not at.exception
    assert next(s for s in at.selectbox if s.key == "whatif_factor").value == "lunch"
