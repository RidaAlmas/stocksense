"""Run all models plus a backtest across several stocks and summarise.

Usage:
    python run_study.py
    python run_study.py --tickers RELIANCE.NS TCS.NS AAPL
Results are saved to results/study.csv
"""
import argparse
import warnings
from pathlib import Path

import pandas as pd

from stocksense.compare import NAIVE, study_ticker
from stocksense.data import load_prices

warnings.filterwarnings("ignore", module="statsmodels")

DEFAULT_TICKERS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
                   "ICICIBANK.NS", "AAPL", "MSFT", "GOOGL"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS)
    parser.add_argument("--cost", type=float, default=0.001,
                        help="transaction cost per trade (0.001 = 0.1%%)")
    args = parser.parse_args()

    frames = []
    for ticker in args.tickers:
        try:
            res = study_ticker(load_prices(ticker), cost=args.cost)
        except Exception as exc:  # keep going if one ticker fails
            print(f"Skipping {ticker}: {exc}")
            continue
        res.insert(0, "Ticker", ticker)
        frames.append(res)
        print(f"Done: {ticker}")

    if not frames:
        raise SystemExit("No tickers completed.")

    study = pd.concat(frames, ignore_index=True)
    Path("results").mkdir(exist_ok=True)
    study.to_csv("results/study.csv", index=False)

    n = study["Ticker"].nunique()
    print(f"\n=== Average across {n} stocks (test period = last 20% of each) ===\n")
    grouped = study.groupby("Model", sort=False)
    summary = grouped[["MAPE vs naive", "Direction (%)", "Return (%)",
                       "Sharpe", "Max drawdown (%)"]].mean()
    summary["Beat naive on"] = grouped["MAPE vs naive"].apply(lambda s: int((s < 0.99).sum()))
    summary.loc[NAIVE, "Beat naive on"] = float("nan")
    summary.loc["Buy & hold", "Beat naive on"] = float("nan")
    print(summary.round(3).to_string())
    print("\nMAPE vs naive: below 1.0 means more accurate than 'tomorrow = today'.")
    print("Beat naive on: number of stocks where the model's MAPE was at least 1% lower.")
    print("Returns are for the test period, after transaction costs.")
    print("Full per-stock table saved to results/study.csv")


if __name__ == "__main__":
    main()
