import numpy as np
import pandas as pd
import pytest

from stocksense.evaluate import directional_accuracy
from stocksense.features import build_features
from stocksense.models import arima_forecast, xgboost_forecast


def fake_prices(n=400, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({
        "Open": close, "High": close * 1.01, "Low": close * 0.99,
        "Close": close, "Volume": rng.integers(1_000, 5_000, n).astype(float),
    }, index=idx)


def test_features_have_no_lookahead():
    df = fake_prices()
    a = build_features(df)
    df2 = df.copy()
    df2.iloc[-20:, :] = df2.iloc[-20:, :] * 3  # change only the last 20 days
    b = build_features(df2)
    pd.testing.assert_frame_equal(a.iloc[:-20], b.iloc[:-20])


@pytest.mark.parametrize("fn", ["arima", "xgb"])
def test_forecast_covers_test_period(fn):
    df = fake_prices()
    true, pred = arima_forecast(df["Close"]) if fn == "arima" else xgboost_forecast(df)
    assert len(true) == len(pred) == 80
    assert (true.index == pred.index).all()
    assert pred.notna().all()


def test_xgboost_ignores_future_data():
    df = fake_prices()
    _, pred_a = xgboost_forecast(df)
    df2 = df.copy()
    df2.iloc[-1, df2.columns.get_loc("Close")] *= 5  # change only the final day
    _, pred_b = xgboost_forecast(df2)
    # every prediction except the last day's own features must be unaffected
    pd.testing.assert_series_equal(pred_a.iloc[:-1], pred_b.iloc[:-1])


def test_directional_accuracy():
    assert directional_accuracy([2, 3], [2, 3], [1, 2]) == 100.0
    assert np.isnan(directional_accuracy([2, 3], [1, 2], [1, 2]))
