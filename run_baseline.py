"""Run baseline models on a ticker and print error metrics.

Usage:
    python run_baseline.py AAPL
    python run_baseline.py RELIANCE.NS
"""
import argparse

import pandas as pd

from stocksense.baseline import moving_average_forecast, naive_forecast
from stocksense.data import load_prices
from stocksense.evaluate import align, evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker")
    args = parser.parse_args()

    close = load_prices(args.ticker)["Close"]
    print(f"{args.ticker}: {len(close)} trading days, "
          f"{close.index[0].date()} to {close.index[-1].date()}\n")

    results = {}
    for name, (true, pred) in {
        "Naive (yesterday)": naive_forecast(close),
        "Moving avg (5d)": moving_average_forecast(close, window=5),
    }.items():
        results[name] = evaluate(*align(true, pred))

    print(pd.DataFrame(results).T.round(3))


if __name__ == "__main__":
    main()
