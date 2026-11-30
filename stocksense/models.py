"""ARIMA and XGBoost forecasters.

Both predict the next day's close, using only information available the day before,
and return (true, predicted) for the same chronological test period as the baselines.
"""
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from .evaluate import split_index
from .features import build_features


def arima_forecast(close: pd.Series, order=(1, 1, 1), test_size: float = 0.2):
    """Fit ARIMA on the training period only, then make one-step-ahead
    predictions across the test period with the parameters kept fixed."""
    split = split_index(len(close), test_size)
    y = close.reset_index(drop=True)

    fitted = ARIMA(y.iloc[:split], order=order).fit()
    full = ARIMA(y, order=order).filter(fitted.params)
    pred = full.predict(start=split, end=len(y) - 1)

    pred.index = close.index[split:]
    return close.iloc[split:], pred


def xgboost_forecast(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Predict tomorrow's return from yesterday's indicators, then convert to a price.

    Features are shifted one day so a prediction for day t only sees data up to t-1.
    The model is trained on the first (1 - test_size) of the data and never sees the test period.
    """
    close = df["Close"]
    split = split_index(len(df), test_size)

    X = build_features(df).shift(1)
    y = close.pct_change().rename("target")
    data = pd.concat([X, y], axis=1)

    train = data.iloc[:split].dropna()
    test = data.iloc[split:]

    model = XGBRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=seed,
    )
    model.fit(train.drop(columns="target"), train["target"])

    pred_ret = pd.Series(model.predict(test.drop(columns="target")), index=test.index)
    pred_price = close.shift(1).iloc[split:] * (1 + pred_ret)
    return close.iloc[split:], pred_price
