import os
import time

import pandas as pd
import pytest

from stocksense import data


def fake_download_frame():
    idx = pd.bdate_range("2024-01-01", periods=5)
    return pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 2.0, "Volume": 10.0}, index=idx)


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    return tmp_path


def write_cache(cache, ticker, age_hours):
    path = cache / f"{ticker}.csv"
    fake_download_frame().assign(Close=1.0).to_csv(path)
    old = time.time() - age_hours * 3600
    os.utime(path, (old, old))


def test_fresh_cache_is_used_without_download(cache, monkeypatch):
    write_cache(cache, "AAA", age_hours=1)
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: pytest.fail("should not download"))
    assert (data.load_prices("AAA")["Close"] == 1.0).all()


def test_stale_cache_triggers_download(cache, monkeypatch):
    write_cache(cache, "AAA", age_hours=48)
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: fake_download_frame())
    assert (data.load_prices("AAA")["Close"] == 2.0).all()


def test_stale_cache_used_if_download_fails(cache, monkeypatch):
    write_cache(cache, "AAA", age_hours=48)

    def boom(*a, **k):
        raise RuntimeError("network down")

    monkeypatch.setattr(data.yf, "download", boom)
    assert (data.load_prices("AAA")["Close"] == 1.0).all()


def test_unknown_ticker_raises(cache, monkeypatch):
    monkeypatch.setattr(data.yf, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(ValueError):
        data.load_prices("NOPE")
