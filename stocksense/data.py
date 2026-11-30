"""Download and cache historical stock prices."""
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path("data_cache")


def load_prices(ticker: str, start: str = "2018-01-01", end: str | None = None,
                use_cache: bool = True, max_age_hours: float = 24) -> pd.DataFrame:
    """Return daily OHLCV data for a ticker (e.g. 'AAPL' or 'RELIANCE.NS').

    Results are cached in data_cache/ and re-downloaded once older than
    `max_age_hours`. If a fresh download fails, an older cached copy is used.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{ticker.replace('.', '_')}.csv"

    cached = path.exists()
    if use_cache and cached:
        age_hours = (time.time() - path.stat().st_mtime) / 3600
        if age_hours < max_age_hours:
            return pd.read_csv(path, index_col=0, parse_dates=True)

    try:
        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    except Exception:
        df = pd.DataFrame()

    if df.empty:
        if use_cache and cached:  # fall back to the stale copy rather than failing
            return pd.read_csv(path, index_col=0, parse_dates=True)
        raise ValueError(f"No data found for ticker '{ticker}'")

    # Newer yfinance versions return MultiIndex columns; flatten them.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.to_csv(path)
    return df
