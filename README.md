# StockSense

A stock forecasting project for NSE and NASDAQ tickers, built step by step:
data loading, baseline models, ML models, news sentiment, backtesting, and a dashboard.

> Status: Phase 1 (data loader, baselines, evaluation). Not financial advice.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_baseline.py AAPL
python run_baseline.py RELIANCE.NS
pytest
```
