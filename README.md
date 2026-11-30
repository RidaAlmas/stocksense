# StockSense

A stock forecasting project for NSE and NASDAQ tickers, built step by step:
data loading, baseline models, ML models, news sentiment, backtesting, and a dashboard.

> Status: data loading, baselines, ARIMA, XGBoost, multi-stock study and backtest. Not financial advice.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_baseline.py AAPL
python run_baseline.py RELIANCE.NS   # baselines only
python run_models.py RELIANCE.NS     # baselines + ARIMA + XGBoost
python run_study.py                  # many stocks + backtest, saves results/study.csv
python -m pytest
```
