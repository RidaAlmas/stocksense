"""Compare baselines, ARIMA and XGBoost on one ticker.

Usage:
    python run_models.py RELIANCE.NS
"""
import argparse
import warnings

import pandas as pd

from stocksense.compare import compare
from stocksense.data import load_prices

warnings.filterwarnings("ignore", module="statsmodels")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticker")
    args = parser.parse_args()

    df = load_prices(args.ticker)
    close = df["Close"]
    print(f"{args.ticker}: {len(close)} trading days, "
          f"{close.index[0].date()} to {close.index[-1].date()}\n")

    _, common, table, up_share = compare(df)
    print(f"Test period: {common[0].date()} to {common[-1].date()} ({len(common)} days)\n")
    print(table.round(3))
    print(f"\nFor reference: price rose on {up_share:.1f}% of test days, "
          "so 'always predict up' would score that on direction.")


if __name__ == "__main__":
    main()
