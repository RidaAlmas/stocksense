"""StockSense dashboard.   Run with:  streamlit run app.py"""
import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from stocksense.backtest import backtest, buy_and_hold, summarize
from stocksense.compare import NAIVE, compare
from stocksense.data import load_prices
from stocksense.features import macd_hist, rsi

warnings.filterwarnings("ignore", module="statsmodels")
st.set_page_config(page_title="StockSense", page_icon="📈", layout="wide")

PRESETS = ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
           "AAPL", "MSFT", "GOOGL", "Custom..."]
RANGES = {"6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260, "All": None}


@st.cache_data(ttl=3600, show_spinner="Downloading prices...")
def get_prices(ticker: str) -> pd.DataFrame:
    return load_prices(ticker)


@st.cache_data(ttl=3600, show_spinner="Fitting models (10-30 seconds)...")
def get_comparison(ticker: str):
    return compare(get_prices(ticker))


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📈 StockSense")
choice = st.sidebar.selectbox("Stock", PRESETS)
ticker = choice
if choice == "Custom...":
    ticker = st.sidebar.text_input("Ticker symbol", "NVDA",
                                   help="Yahoo Finance symbols. NSE stocks end in .NS, e.g. WIPRO.NS")
ticker = ticker.strip().upper() if choice == "Custom..." else ticker
cost_pct = st.sidebar.slider("Transaction cost per trade (%)", 0.0, 0.5, 0.1, 0.05)
st.sidebar.caption("Educational project. Not financial advice.")

st.title(f"StockSense: {ticker}")

try:
    df = get_prices(ticker)
except Exception as exc:
    st.error(f"Could not load data for '{ticker}': {exc}")
    st.stop()

close = df["Close"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{close.iloc[-1]:,.2f}", f"{close.pct_change().iloc[-1] * 100:+.2f}%")
c2.metric("Data from", str(close.index[0].date()))
c3.metric("Data to", str(close.index[-1].date()))
c4.metric("Trading days", f"{len(close):,}")

tab_price, tab_models, tab_bt, tab_study = st.tabs(
    ["Price & indicators", "Model comparison", "Backtest", "8-stock study"])

# ---------------------------------------------------------- price tab
with tab_price:
    span = st.selectbox("Range", list(RANGES), index=1)
    n = RANGES[span]
    ma20, sd20 = close.rolling(20).mean(), close.rolling(20).std()
    ind = pd.DataFrame({
        "Close": close, "SMA 20": ma20, "SMA 50": close.rolling(50).mean(),
        "Upper band": ma20 + 2 * sd20, "Lower band": ma20 - 2 * sd20,
        "RSI": rsi(close), "MACD hist": macd_hist(close),
    })
    ind = ind.iloc[-n:] if n else ind

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["Upper band"], line=dict(width=0), showlegend=False,
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["Lower band"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(120,120,200,0.15)", name="Bollinger band",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["Close"], name="Close"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["SMA 20"], name="SMA 20", line=dict(dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["SMA 50"], name="SMA 50", line=dict(dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI (14)"), row=2, col=1)
    fig.add_hline(y=70, line_dash="dot", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", row=2, col=1)
    fig.add_trace(go.Bar(x=ind.index, y=ind["MACD hist"], name="MACD histogram"), row=3, col=1)
    fig.update_layout(height=700, margin=dict(t=20, b=20), legend=dict(orientation="h"))
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="RSI", row=2, col=1)
    fig.update_yaxes(title_text="MACD", row=3, col=1)
    st.plotly_chart(fig, width="stretch")

# ------------------------------------------------- models + backtest
with st.spinner("Fitting models..."):
    forecasts, common, table, up_share = get_comparison(ticker)

with tab_models:
    st.subheader("How accurately does each model predict tomorrow's close?")
    st.caption(f"Scored on the same {len(common)} unseen days "
               f"({common[0].date()} to {common[-1].date()}). "
               "Models are trained only on earlier data.")

    shown = table.copy()
    shown["MAPE vs naive"] = shown["MAPE (%)"] / shown.loc[NAIVE, "MAPE (%)"]
    st.dataframe(shown.round(3), width="stretch")

    others = shown.drop(index=NAIVE)
    best = others["MAPE vs naive"].idxmin()
    ratio = others.loc[best, "MAPE vs naive"]
    if ratio < 0.99:
        st.success(f"{best} was {(1 - ratio) * 100:.1f}% more accurate than 'tomorrow = today' on this stock.")
    else:
        st.info("No model clearly beats the naive baseline ('tomorrow = today') on this stock. "
                "That is the usual outcome: daily prices are very close to a random walk.")
    st.caption(f"Direction accuracy is how often the predicted up/down move was right. "
               f"Price rose on {up_share:.1f}% of these days, so ~50% is no better than guessing.")

    window = st.slider("Days to plot", 30, len(common), min(120, len(common)))
    fig = go.Figure()
    actual = forecasts[NAIVE][0].loc[common].iloc[-window:]
    fig.add_trace(go.Scatter(x=actual.index, y=actual, name="Actual", line=dict(width=3)))
    for name in ["ARIMA(1,1,1)", "XGBoost"]:
        pred = forecasts[name][1].loc[common].iloc[-window:]
        fig.add_trace(go.Scatter(x=pred.index, y=pred, name=name, line=dict(dash="dot")))
    fig.update_layout(height=450, margin=dict(t=20), legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

with tab_bt:
    st.subheader("What if you traded on the predictions?")
    st.caption("Long-only: hold the stock on days the model predicts a rise, otherwise stay in cash. "
               f"Transaction cost {cost_pct:.2f}% per trade. Signals only use past data.")
    cost = cost_pct / 100

    curves, rows = {}, {}
    for name in ["Moving avg (5d)", "ARIMA(1,1,1)", "XGBoost"]:
        strat, signal = backtest(close, forecasts[name][1].loc[common], cost=cost)
        curves[name] = (1 + strat).cumprod()
        trades = int(signal.diff().abs().iloc[1:].sum() + signal.iloc[0])
        rows[name] = {**summarize(strat), "Trades": trades}
    bh = buy_and_hold(close, common, cost=cost)
    curves["Buy & hold"] = (1 + bh).cumprod()
    rows["Buy & hold"] = {**summarize(bh), "Trades": 1}

    fig = go.Figure()
    for name, curve in curves.items():
        fig.add_trace(go.Scatter(x=curve.index, y=curve, name=name,
                                 line=dict(width=3 if name == "Buy & hold" else 2)))
    fig.update_layout(height=450, margin=dict(t=20), yaxis_title="Growth of 1 unit invested",
                      legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(rows).T.round(2), width="stretch")
    st.caption("Past performance in one test window says little about the future.")

# ---------------------------------------------------------- study tab
with tab_study:
    path = Path("results/study.csv")
    if path.exists():
        study = pd.read_csv(path)
        st.subheader("Same analysis across 8 stocks")
        grouped = study.groupby("Model", sort=False)
        avg = grouped[["MAPE vs naive", "Direction (%)", "Return (%)", "Sharpe",
                       "Max drawdown (%)"]].mean()
        st.dataframe(avg.round(3), width="stretch")
        with st.expander("Per-stock results"):
            st.dataframe(study.round(3), width="stretch", hide_index=True)
        st.caption("Generated by run_study.py. MAPE vs naive below 1.0 = more accurate than 'tomorrow = today'.")
    else:
        st.info("Run `python run_study.py` to generate results/study.csv.")

st.divider()
st.caption("StockSense is an educational project. Nothing here is financial advice.")
