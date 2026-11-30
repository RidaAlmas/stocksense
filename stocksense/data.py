"""Download and cache historical stock prices."""
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("data_cache")


def load_prices(ticker: str, start: str = "2018-01-01", end: str | None = None,
                use_cache: bool = True) -> pd.DataFrame:
    """Return daily OHLCV data for a ticker (e.g. 'AAPL' or 'RELIANCE.NS').

    Results are cached to data_cache/ so repeated runs don't hit Yahoo again.
    Delete the cache file to force a fresh download.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{ticker.replace('.', '_')}.csv"

    if use_cache and path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)

    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'")

    # Newer yfinance versions return MultiIndex columns; flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.to_csv(path)
    return df
