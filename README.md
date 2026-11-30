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
## Results

Tested on 8 stocks (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, AAPL, MSFT, GOOGL)
using daily data from 2018. Each model is trained on the first 80% of a stock's
history and scored on the last 20% (about 440 trading days). Indicators use only
past data, and tests check that no future information leaks in.

| Model | MAPE vs naive* | Direction | Avg return** | Sharpe |
|---|---|---|---|---|
| Moving average (5d) | 1.567 | 48.8% | -13.7% | -0.38 |
| ARIMA(1,1,1) | 1.004 | 49.2% | -19.9% | -0.70 |
| XGBoost (technical indicators) | 1.085 | 50.1% | -6.7% | -0.15 |
| Buy & hold | n/a | n/a | +13.8% | 0.31 |

\* Below 1.0 would mean more accurate than predicting "tomorrow = today".

\** Long-only strategy after 0.1% transaction cost per trade.

**Findings:** none of the models beat the "tomorrow = today" baseline on any
stock, direction accuracy was about 50%, and every trading strategy trailed
buy-and-hold. Daily prices of large liquid stocks are very close to a random
walk, and standard indicators add little on their own.

**Limitations:** one test window, 8 large-cap stocks, no significance testing,
simple long-only rules and a flat cost assumption. Not financial advice.

## Dashboard

Run locally with `python -m streamlit run app.py`.

![Price and indicators](docs/dashboard-price.png)
![Model comparison](docs/dashboard-models.png)
![Backtest](docs/dashboard-backtest.png)

**Live demo:** https://stocksense-rida.streamlit.app

*(Free hosting: if the app has been idle, click "Yes, get this app back up!" and wait about a minute.)*
