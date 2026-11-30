"""Technical indicators used as model inputs."""
import numpy as np
import pandas as pd


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index (0-100). High = recent gains dominate."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def macd_hist(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """MACD histogram: momentum as the gap between MACD line and its signal line."""
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    return line - line.ewm(span=signal, adjust=False).mean()


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features from OHLCV data.

    Every feature on row t uses data up to and including day t only.
    Models must shift these by one day before predicting day t+1.
    """
    close, volume = df["Close"], df["Volume"]
    f = pd.DataFrame(index=df.index)

    f["ret_1"] = close.pct_change()
    f["ret_5"] = close.pct_change(5)
    f["ret_10"] = close.pct_change(10)
    f["sma10_gap"] = close / close.rolling(10).mean() - 1
    f["sma50_gap"] = close / close.rolling(50).mean() - 1
    f["rsi_14"] = rsi(close)
    f["macd_hist"] = macd_hist(close) / close  # scale-free
    ma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    f["bollinger_pos"] = (close - ma20) / (2 * sd20)
    f["volatility_10"] = f["ret_1"].rolling(10).std()
    f["volume_ratio"] = volume / volume.rolling(20).mean() - 1

    return f.replace([np.inf, -np.inf], np.nan)
