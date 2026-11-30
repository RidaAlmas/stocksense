import numpy as np
import pandas as pd
import pytest

from stocksense.backtest import backtest, buy_and_hold, summarize


def series(values):
    return pd.Series(values, index=pd.bdate_range("2024-01-01", periods=len(values)), dtype=float)


def test_always_flat_earns_nothing():
    close = series([100, 101, 102, 103, 104])
    pred = close.shift(1).iloc[1:]  # predicts "no change" -> never trades
    strat, signal = backtest(close, pred)
    assert signal.sum() == 0
    assert (strat == 0).all()


def test_perfect_foresight_captures_up_days_only():
    close = series([100, 110, 99, 108.9, 98.01])
    pred = close.iloc[1:]  # cheats: predicts the true next close
    strat, signal = backtest(close, pred, cost=0.0)
    assert list(signal) == [1, 0, 1, 0]
    assert strat.iloc[0] == pytest.approx(0.10)
    assert strat.iloc[1] == 0


def test_costs_are_charged_on_entry_and_exit():
    close = series([100, 100, 100, 100])
    pred = series([100, 101, 99, 99]).iloc[1:]  # up, down, down vs previous close of 100
    strat, signal = backtest(close, pred, cost=0.01)
    assert list(signal) == [1, 0, 0]
    assert strat.iloc[0] == pytest.approx(-0.01)  # entry cost
    assert strat.iloc[1] == pytest.approx(-0.01)  # exit cost
    assert strat.iloc[2] == 0


def test_buy_and_hold_matches_price_change():
    close = series([100, 105, 110, 120])
    r = buy_and_hold(close, close.index[1:], cost=0.0)
    assert summarize(r)["Return (%)"] == pytest.approx(20.0)


def test_summarize_drawdown():
    r = series([0.10, -0.20, 0.05])
    s = summarize(r)
    assert s["Max drawdown (%)"] == pytest.approx(-20.0)
    assert not np.isnan(s["Sharpe"])
