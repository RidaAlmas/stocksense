"""Smoke test: the dashboard runs end to end without errors on offline data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")


def test_dashboard_runs(tmp_path, monkeypatch):
    from stocksense import data

    rng = np.random.default_rng(1)
    n = 600
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close,
                       "Volume": rng.integers(1000, 5000, n).astype(float)},
                      index=pd.bdate_range("2022-01-03", periods=n))
    monkeypatch.setattr(data, "load_prices", lambda t, **k: df)
    monkeypatch.setattr("stocksense.data.load_prices", lambda t, **k: df)

    at = st_testing.AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
