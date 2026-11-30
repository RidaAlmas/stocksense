"""Simple baselines. Any real model must beat these to be worth anything."""
import pandas as pd

from .evaluate import split_index


def naive_forecast(close: pd.Series, test_size: float = 0.2):
    """Predict that tomorrow's close equals today's close."""
    split = split_index(len(close), test_size)
    return close.iloc[split:], close.shift(1).iloc[split:]


def moving_average_forecast(close: pd.Series, window: int = 5, test_size: float = 0.2):
    """Predict tomorrow's close as the average of the last `window` closes."""
    split = split_index(len(close), test_size)
    pred = close.rolling(window).mean().shift(1)
    return close.iloc[split:], pred.iloc[split:]
