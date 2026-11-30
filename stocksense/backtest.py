"""Turn forecasts into simple trades and measure how they would have performed.

Rules (deliberately simple, long-only):
- Each day, if the model predicts tomorrow's close above today's close
  (by more than `threshold`), hold the stock for that day. Otherwise stay in cash.
- The signal for day t uses only data up to day t-1, so there is no lookahead.
- Every time the position changes (enter or exit) a transaction cost is charged.
"""
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def backtest(close: pd.Series, pred: pd.Series, cost: float = 0.001, threshold: float = 0.0):
    """Return (daily strategy returns, daily 0/1 signal) over pred's dates."""
    prev = close.shift(1).loc[pred.index]
    daily_ret = close.loc[pred.index] / prev - 1
    signal = (pred > prev * (1 + threshold)).astype(int)

    changes = signal.diff().abs()
    changes.iloc[0] = signal.iloc[0]  # entering on day one counts as a trade
    strat = signal * daily_ret - changes * cost
    return strat, signal


def buy_and_hold(close: pd.Series, index: pd.Index, cost: float = 0.001) -> pd.Series:
    """Benchmark: buy on the first day and hold to the end (one entry cost)."""
    prev = close.shift(1).loc[index]
    ret = close.loc[index] / prev - 1
    ret.iloc[0] -= cost
    return ret


def summarize(daily_returns: pd.Series) -> dict:
    equity = (1 + daily_returns).cumprod()
    total = equity.iloc[-1] - 1
    years = len(daily_returns) / TRADING_DAYS
    std = daily_returns.std()
    drawdown = equity / equity.cummax() - 1
    return {
        "Return (%)": total * 100,
        "Annual (%)": ((1 + total) ** (1 / years) - 1) * 100 if years > 0 else np.nan,
        "Sharpe": daily_returns.mean() / std * np.sqrt(TRADING_DAYS) if std > 0 else np.nan,
        "Max drawdown (%)": drawdown.min() * 100,
    }
