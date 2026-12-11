from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_app_imports_src_when_launched_outside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "Bengaluru house price predictor"


def test_prediction_form_shows_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
    assert not app.exception
    app.form_submit_button[0].click().run(timeout=30)
    assert not app.exception
    assert not app.error
    price_metric = next(metric for metric in app.metric if metric.label == "Estimated price")
    assert price_metric.value.startswith("₹")
