"""Metrics and time-aware train/test splitting."""
import numpy as np
import pandas as pd


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred) -> float:
    """Mean absolute percentage error, in percent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def evaluate(y_true, y_pred) -> dict:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE (%)": mape(y_true, y_pred),
    }


def split_index(n: int, test_size: float = 0.2) -> int:
    """Index where the test set starts. Splits by time, never shuffled."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    return int(n * (1 - test_size))


def align(true: pd.Series, pred: pd.Series):
    """Drop rows where either series is NaN so metrics compare like with like."""
    both = pd.concat([true, pred], axis=1).dropna()
    return both.iloc[:, 0], both.iloc[:, 1]


def directional_accuracy(y_true, y_pred, y_prev) -> float:
    """Share of days where the predicted direction (up/down vs yesterday) was right.

    Returns NaN if the model never predicts a move (e.g. the naive baseline).
    """
    y_true, y_pred, y_prev = (np.asarray(a) for a in (y_true, y_pred, y_prev))
    pred_move = np.sign(y_pred - y_prev)
    if not pred_move.any():
        return float("nan")
    return float(np.mean(pred_move == np.sign(y_true - y_prev)) * 100)
