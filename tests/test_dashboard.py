from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_dashboard_runs_selected_simulation():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60)
    app.run()
    assert not app.exception
    algorithms = app.sidebar.multiselect[0]
    assert algorithms.options == ["LRU", "LFU", "ML", "SIEVE", "S3-FIFO"]
    app.sidebar.slider[1].set_value(600)
    app.sidebar.slider[2].set_value(20)
    app.sidebar.button[0].click().run()
    assert not app.exception
    assert len(app.metric) == 15
    assert any("Results" in item.value for item in app.subheader)
    assert len(app.dataframe) == 3
    raw = app.session_state["result"][0]
    assert set(raw.policy) == set(algorithms.options)
    for name in ("SIEVE", "S3-FIFO"):
        rows = raw[raw.policy == name]
        assert len(rows) == 3
        assert rows.requests.eq(180).all()
