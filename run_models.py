"""Compare baselines, ARIMA and XGBoost on one ticker.

Usage:
    python run_models.py RELIANCE.NS
"""
import argparse
import warnings

import pandas as pd

from stocksense.baseline import moving_average_forecast, naive_forecast
from stocksense.data import load_prices
from stocksense.evaluate import align, directional_accuracy, evaluate
from stocksense.models import arima_forecast, xgboost_forecast


warnings.filterwarnings("ignore", module="statsmodels")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker")
    args = parser.parse_args()

    df = load_prices(args.ticker)
    close = df["Close"]
    print(f"{args.ticker}: {len(close)} trading days, "
          f"{close.index[0].date()} to {close.index[-1].date()}\n")

    forecasts = {
        "Naive (yesterday)": naive_forecast(close),
        "Moving avg (5d)": moving_average_forecast(close, window=5),
        "ARIMA(1,1,1)": arima_forecast(close),
        "XGBoost": xgboost_forecast(df),
    }

    # Score every model on exactly the same dates.
    common = None
    for true, pred in forecasts.values():
        idx = align(true, pred)[0].index
        common = idx if common is None else common.intersection(idx)

    prev = close.shift(1).loc[common]
    results = {}
    for name, (true, pred) in forecasts.items():
        t, p = true.loc[common], pred.loc[common]
        row = evaluate(t, p)
        row["Direction (%)"] = directional_accuracy(t, p, prev)
        results[name] = row

    print(f"Test period: {common[0].date()} to {common[-1].date()} ({len(common)} days)\n")
    print(pd.DataFrame(results).T.round(3))

    up_share = float((close.loc[common] > prev).mean() * 100)
    print(f"\nFor reference: price rose on {up_share:.1f}% of test days, "
          "so 'always predict up' would score that on direction.")


if __name__ == "__main__":
    main()
