"""Run every forecaster on one stock and score them on identical dates."""
import pandas as pd

from .backtest import backtest, buy_and_hold, summarize
from .baseline import moving_average_forecast, naive_forecast
from .evaluate import align, directional_accuracy, evaluate
from .models import arima_forecast, xgboost_forecast

NAIVE = "Naive (yesterday)"


def forecast_all(df: pd.DataFrame) -> dict:
    close = df["Close"]
    return {
        NAIVE: naive_forecast(close),
        "Moving avg (5d)": moving_average_forecast(close, window=5),
        "ARIMA(1,1,1)": arima_forecast(close),
        "XGBoost": xgboost_forecast(df),
    }


def compare(df: pd.DataFrame):
    """Return (forecasts, common_dates, accuracy_table, share_of_up_days)."""
    close = df["Close"]
    forecasts = forecast_all(df)

    common = None
    for true, pred in forecasts.values():
        idx = align(true, pred)[0].index
        common = idx if common is None else common.intersection(idx)

    prev = close.shift(1).loc[common]
    rows = {}
    for name, (true, pred) in forecasts.items():
        t, p = true.loc[common], pred.loc[common]
        row = evaluate(t, p)
        row["Direction (%)"] = directional_accuracy(t, p, prev)
        rows[name] = row

    up_share = float((close.loc[common] > prev).mean() * 100)
    return forecasts, common, pd.DataFrame(rows).T, up_share


def study_ticker(df: pd.DataFrame, cost: float = 0.001) -> pd.DataFrame:
    """Accuracy plus backtest results for every model on one stock."""
    close = df["Close"]
    forecasts, common, table, _ = compare(df)
    naive_mape = table.loc[NAIVE, "MAPE (%)"]
    nan = {"Return (%)": float("nan"), "Annual (%)": float("nan"),
           "Sharpe": float("nan"), "Max drawdown (%)": float("nan")}

    rows = []
    for name, acc in table.iterrows():
        row = {"Model": name,
               "MAPE (%)": acc["MAPE (%)"],
               "MAPE vs naive": acc["MAPE (%)"] / naive_mape,
               "Direction (%)": acc["Direction (%)"]}
        if name == NAIVE:  # never predicts a move, so there is nothing to trade
            row.update(nan)
        else:
            strat, _ = backtest(close, forecasts[name][1].loc[common], cost=cost)
            row.update(summarize(strat))
        rows.append(row)

    bh = summarize(buy_and_hold(close, common, cost=cost))
    rows.append({"Model": "Buy & hold", "MAPE (%)": float("nan"),
                 "MAPE vs naive": float("nan"), "Direction (%)": float("nan"), **bh})
    return pd.DataFrame(rows)
