"""
app.py
------
PROJECT 6: Stock Price Prediction with LSTM

STREAMLIT APPLICATION ONLY. Loads the already-trained LSTM + scaler and
the saved test-period predictions from disk. No training or live market
data access here -- see the disclaimer in the app itself for why.

Run:
    streamlit run app.py
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from data_utils import load_data, LOOKBACK

st.set_page_config(page_title="AAPL Stock Price Predictor", page_icon="📈", layout="centered")

PREDICTIONS_PATH = "models/test_predictions.csv"
METRICS_PATH = "metrics.json"


@st.cache_data
def load_predictions() -> pd.DataFrame:
    if not os.path.exists(PREDICTIONS_PATH):
        st.error(f"{PREDICTIONS_PATH} not found. Run `python train.py` first.")
        st.stop()
    df = pd.read_csv(PREDICTIONS_PATH)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


@st.cache_data
def load_price_history() -> pd.DataFrame:
    df = load_data()
    df["Date"] = df["Date"].dt.date
    return df


@st.cache_resource
def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


predictions_df = load_predictions()
price_df = load_price_history()
metrics = load_metrics()

st.title("📈 AAPL Stock Price Predictor")
st.warning(
    "**Educational project, not financial advice.** The core finding here "
    "is that beating a naive \"tomorrow = today\" baseline is genuinely "
    "hard — see the metrics below. Nothing in this app should inform real "
    "trading or investment decisions."
)
st.write(
    "Compares three approaches to predicting AAPL's next-day closing "
    "price: a naive persistence baseline, linear regression on a 60-day "
    "price window, and an LSTM trained on daily **returns** (not raw "
    "price — see README for why that distinction mattered)."
)

if metrics:
    st.subheader("Test-period performance (600 trading days, 2022–2024)")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Naive MAE", f"${metrics['naive_baseline']['mae']:.2f}")
        st.caption("Directional accuracy not meaningful here — always predicts 'no change.'")
    with col2:
        st.metric(
            "Linear Regression MAE", f"${metrics['linear_regression']['mae']:.2f}",
            f"{metrics['linear_regression']['directional_accuracy']:.1%} directional accuracy",
        )
    with col3:
        st.metric(
            "LSTM MAE", f"${metrics['lstm']['mae']:.2f}",
            f"{metrics['lstm']['directional_accuracy']:.1%} directional accuracy",
        )
    st.caption(
        "Notice how close all three MAE values are — that's the honest "
        "finding of this project, not a rounding coincidence. The LSTM's "
        "real edge shows up in directional accuracy, not price error."
    )

st.divider()
st.subheader("Explore a specific day in the test period")

min_date, max_date = predictions_df["date"].min(), predictions_df["date"].max()
default_date = predictions_df["date"].iloc[len(predictions_df) // 2]
picked_date = st.date_input("Pick a date", value=default_date, min_value=min_date, max_value=max_date)

# Snap to the nearest actual trading day -- picked_date may land on a
# weekend or market holiday, which won't exist in the predictions data.
diffs = (predictions_df["date"] - picked_date).abs()
nearest_idx = diffs.idxmin()
selected_date = predictions_df["date"].iloc[nearest_idx]
if selected_date != picked_date:
    st.caption(f"{picked_date} wasn't a trading day — showing the nearest one, {selected_date}.")

row = predictions_df.iloc[nearest_idx]

col_a, col_b, col_c = st.columns(3)
col_a.metric("Actual close", f"${row['actual']:.2f}")
col_b.metric("Naive predicted", f"${row['naive']:.2f}", f"{row['naive'] - row['actual']:+.2f}")
col_c.metric("LSTM predicted", f"${row['lstm']:.2f}", f"{row['lstm'] - row['actual']:+.2f}")

# 60-day lookback window leading up to the selected date
price_dates = price_df["Date"].tolist()
if selected_date in price_dates:
    idx = price_dates.index(selected_date)
    window = price_df.iloc[max(0, idx - LOOKBACK): idx + 1]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(window["Date"], window["Close"], color="steelblue", label="Actual price (lookback window)")
    ax.scatter([selected_date], [row["actual"]], color="black", zorder=5, s=60, label="Actual (target day)")
    ax.scatter([selected_date], [row["lstm"]], color="seagreen", marker="x", s=100, zorder=5, label="LSTM predicted")
    ax.scatter([selected_date], [row["naive"]], color="darkorange", marker="x", s=100, zorder=5, label="Naive predicted")
    ax.set_ylabel("Close Price ($)")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    st.pyplot(fig)
    st.caption(
        f"The model's input for this prediction was the {LOOKBACK} days shown above "
        f"(as returns, not raw price) — it never saw {selected_date} or anything after it."
    )

st.divider()
st.caption(
    "Model: LSTM trained on daily returns, reconstructed to price for "
    "comparison. Trained on AAPL data, 2013–2024. This tool shows "
    "historical backtested predictions only — it has no access to live "
    "market data and cannot predict genuinely future, unseen dates."
)
