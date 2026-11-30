import numpy as np
import pandas as pd
import pytest

from stocksense.baseline import moving_average_forecast, naive_forecast
from stocksense.evaluate import evaluate, mape, rmse, split_index


def test_perfect_prediction_has_zero_error():
    y = [10, 11, 12]
    assert rmse(y, y) == 0
    assert mape(y, y) == 0


def test_rmse_known_value():
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_split_is_chronological():
    assert split_index(100, 0.2) == 80
    with pytest.raises(ValueError):
        split_index(100, 1.5)


def test_naive_uses_previous_day():
    close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    true, pred = naive_forecast(close, test_size=0.4)
    assert list(true) == [4.0, 5.0]
    assert list(pred) == [3.0, 4.0]


def test_moving_average_has_no_lookahead():
    close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    true, pred = moving_average_forecast(close, window=2, test_size=0.5)
    # prediction for day index 3 uses days 1 and 2 only -> (2+3)/2
    assert pred.iloc[0] == pytest.approx(2.5)
    assert true.iloc[0] == 4.0


def test_evaluate_returns_all_metrics():
    out = evaluate([1, 2, 3], [1, 2, 4])
    assert set(out) == {"RMSE", "MAE", "MAPE (%)"}
