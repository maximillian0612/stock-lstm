"""
train.py
--------
PROJECT 6: Stock Price Prediction with LSTM

TRAINING / EVALUATION SCRIPT ONLY. No Streamlit code lives here.

Compares THREE approaches to next-day closing price prediction on AAPL:

  Model A -- Naive persistence baseline (predict tomorrow = today), on raw price
  Model B -- Linear Regression on the 60-day raw-price lookback window
  Model C -- LSTM on the 60-day RETURNS lookback window (not raw price --
             see "Why returns, not price" below), reconstructed to price
             for a fair final comparison against A and B

CRITICAL METHODOLOGY NOTE #1, different from every earlier project:
Train/test splits here are CHRONOLOGICAL, never random. Shuffling time
series data before splitting would let information from the future leak
into training -- the same category of bug as fitting a StandardScaler on
the full dataset before splitting, just in a new form.

CRITICAL METHODOLOGY NOTE #2 -- why the LSTM predicts RETURNS, not price:
An earlier version of this script had the LSTM predict raw price directly,
using the same lookback-window approach as the linear baseline. It lost to
the naive baseline on every metric (MAE $5.37 vs $2.01) -- worse than just
guessing "no change." The instinct was "the model is overfitting" (30,651
params on 2,339 sequences) -- but a much smaller, heavily-regularized
version (16 units, dropout 0.3) did WORSE still (MAE $33), ruling that out.
The actual issue: raw stock price is non-stationary and highly
autocorrelated (today's price IS approximately tomorrow's price), so a
model trained to minimize error on raw price learns to mimic persistence
without adding anything -- and any deviation from that mimicry, driven by
noise the model mistakes for signal, actively hurts it. Predicting
RETURNS (day-to-day % change) instead sidesteps this: returns are close
to stationary, so the model has to learn something instead of just
copying the input. Reconstructing price from predicted returns lets all
three models be compared on the same final metric.

Outputs:
    models/lstm_model.keras
    models/scaler.joblib
    metrics.json
    screenshots/*.png

Run:
    python train.py
    python train.py --lookback 90 --epochs 40
"""

import argparse
import json
import locale
import sys
from datetime import datetime
from pathlib import Path

# Same Windows-encoding fix applied proactively since Project 5.
if sys.platform == "win32":
    locale.getpreferredencoding = lambda do_setlocale=True: "utf-8"
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

from data_utils import load_data

MODELS_DIR = Path("models")
SCREENSHOTS_DIR = Path("screenshots")
METRICS_PATH = Path("metrics.json")
LSTM_MODEL_PATH = MODELS_DIR / "lstm_model.keras"
SCALER_PATH = MODELS_DIR / "scaler.joblib"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train stock price prediction models.")
    parser.add_argument("--lookback", type=int, default=60, help="Days of history used to predict the next day.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def inspect_data(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATA INSPECTION")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    print(f"\nClose price stats:\n{df['Close'].describe()}")


def plot_price_history(df: pd.DataFrame, split_date) -> None:
    plt.figure(figsize=(11, 5))
    plt.plot(df["Date"], df["Close"], color="steelblue", linewidth=1)
    plt.axvline(split_date, color="red", linestyle="--", label="Train / test split")
    plt.xlabel("Date")
    plt.ylabel("Close Price ($)")
    plt.title(f"AAPL Close Price, {df['Date'].min().date()} to {df['Date'].max().date()}")
    plt.legend()
    path = SCREENSHOTS_DIR / "price_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def create_sequences(values: np.ndarray, lookback: int):
    """values: 1D scaled array. Returns X (n, lookback), y (n,)."""
    X, y = [], []
    for i in range(lookback, len(values)):
        X.append(values[i - lookback:i])
        y.append(values[i])
    return np.array(X), np.array(y)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray) -> dict:
    """
    y_prev: the actual price one day before each prediction target --
    needed for directional accuracy (did the model call up/down correctly
    relative to the last KNOWN price, not relative to itself).
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    true_direction = np.sign(y_true - y_prev)
    pred_direction = np.sign(y_pred - y_prev)
    directional_acc = np.mean(true_direction == pred_direction)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "mape": float(mape),
        "directional_accuracy": float(directional_acc),
    }


def plot_predictions(dates, y_true, predictions_dict: dict, title_suffix: str = "") -> None:
    plt.figure(figsize=(12, 5.5))
    plt.plot(dates, y_true, label="Actual", color="black", linewidth=1.5)
    for name, y_pred in predictions_dict.items():
        plt.plot(dates, y_pred, label=name, alpha=0.8, linewidth=1.2)
    plt.xlabel("Date")
    plt.ylabel("Close Price ($)")
    plt.title(f"Predicted vs Actual -- Test Period{title_suffix}")
    plt.legend()
    fname = "predictions_full_test.png" if not title_suffix else "predictions_zoomed.png"
    path = SCREENSHOTS_DIR / fname
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def plot_lstm_training_history(history) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss (MSE, scaled space)")
    plt.title("LSTM Training History")
    plt.legend()
    path = SCREENSHOTS_DIR / "lstm_training_history.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved {path}")


def build_lstm_model(lookback: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(lookback, 1)),
        tf.keras.layers.LSTM(50, return_sequences=True),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(50),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.random_state)
    MODELS_DIR.mkdir(exist_ok=True)
    SCREENSHOTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    inspect_data(df)

    close_all = df["Close"].values
    lookback = args.lookback

    # split_idx = index of the FIRST test TARGET (not a train/test array
    # boundary) -- all three models are held to predicting exactly
    # close_all[split_idx:], so their metrics are directly comparable.
    split_idx = int(len(df) * (1 - args.test_fraction))
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)
    split_date = test_df["Date"].iloc[0]
    print(f"\nTrain period: {train_df['Date'].min().date()} to {train_df['Date'].max().date()} ({len(train_df)} days)")
    print(f"Test period:  {test_df['Date'].min().date()} to {test_df['Date'].max().date()} ({len(test_df)} days)")
    plot_price_history(df, split_date)

    y_test_actual = test_df["Close"].values  # the ONE target set every model is scored against
    close_prev_test = close_all[split_idx - 1: len(close_all) - 1]  # actual price one day before each target
    assert len(close_prev_test) == len(y_test_actual)

    results = {}
    predictions_for_plot = {}

    # ---------------- Model A: Naive persistence baseline ----------------
    print("\n" + "=" * 60)
    print("MODEL A: Naive Baseline (tomorrow = today)")
    print("=" * 60)
    naive_pred = close_prev_test.copy()
    naive_metrics = evaluate_regression(y_test_actual, naive_pred, close_prev_test)
    results["naive_baseline"] = naive_metrics
    predictions_for_plot["Naive"] = naive_pred
    for k, v in naive_metrics.items():
        print(f"  {k}: {v:.4f}")

    # ---------------- Model B: Linear Regression on raw-price window ----------------
    print("\n" + "=" * 60)
    print("MODEL B: Linear Regression (60-day raw-price window)")
    print("=" * 60)
    price_scaler = MinMaxScaler()
    train_price_scaled = price_scaler.fit_transform(train_df["Close"].values.reshape(-1, 1)).flatten()
    # Test sequence inputs need the tail of TRAINING prices as context for
    # the first few windows -- this is correct, not leakage: a model
    # deployed on split_date would legitimately have access to all prices
    # up through the day before, which includes what's "training" data
    # from this script's perspective.
    test_price_scaled = price_scaler.transform(test_df["Close"].values.reshape(-1, 1)).flatten()
    combined_price_scaled = np.concatenate([train_price_scaled[-lookback:], test_price_scaled])

    X_train_price, y_train_price = create_sequences(train_price_scaled, lookback)
    X_test_price, y_test_price_scaled = create_sequences(combined_price_scaled, lookback)
    assert len(X_test_price) == len(y_test_actual), (
        f"Linear model test set ({len(X_test_price)}) doesn't match target set "
        f"({len(y_test_actual)}) -- indexing bug, stop and fix before trusting any metric."
    )

    linreg = LinearRegression()
    linreg.fit(X_train_price, y_train_price)
    linreg_pred_scaled = linreg.predict(X_test_price)
    linreg_pred = price_scaler.inverse_transform(linreg_pred_scaled.reshape(-1, 1)).flatten()
    linreg_metrics = evaluate_regression(y_test_actual, linreg_pred, close_prev_test)
    results["linear_regression"] = linreg_metrics
    predictions_for_plot["Linear Regression"] = linreg_pred
    for k, v in linreg_metrics.items():
        print(f"  {k}: {v:.4f}")

    # ---------------- Model C: LSTM on RETURNS (see module docstring for why) ----------------
    print("\n" + "=" * 60)
    print("MODEL C: LSTM (trained on returns, reconstructed to price)")
    print("=" * 60)
    returns_all = np.diff(close_all) / close_all[:-1]  # returns_all[j] = return ending at close_all[j+1]
    returns_train = returns_all[:split_idx - 1]         # returns ending before close_all[split_idx]
    returns_test = returns_all[split_idx - 1:]           # returns ending AT close_all[split_idx] onward
    assert len(returns_test) == len(y_test_actual)

    returns_scaler = MinMaxScaler(feature_range=(-1, 1))
    train_returns_scaled = returns_scaler.fit_transform(returns_train.reshape(-1, 1)).flatten()
    test_returns_scaled = returns_scaler.transform(returns_test.reshape(-1, 1)).flatten()
    joblib.dump(returns_scaler, SCALER_PATH)
    print(f"Saved {SCALER_PATH}")

    X_train_ret, y_train_ret = create_sequences(train_returns_scaled, lookback)
    combined_returns_scaled = np.concatenate([train_returns_scaled[-lookback:], test_returns_scaled])
    X_test_ret, y_test_ret_scaled = create_sequences(combined_returns_scaled, lookback)
    assert len(X_test_ret) == len(y_test_actual), (
        f"LSTM test set ({len(X_test_ret)}) doesn't match target set "
        f"({len(y_test_actual)}) -- indexing bug, stop and fix before trusting any metric."
    )

    X_train_lstm = X_train_ret.reshape(*X_train_ret.shape, 1)
    X_test_lstm = X_test_ret.reshape(*X_test_ret.shape, 1)

    lstm_model = build_lstm_model(lookback)
    lstm_model.summary()

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
    history = lstm_model.fit(
        X_train_lstm, y_train_ret, validation_split=0.1, epochs=args.epochs,
        batch_size=32, callbacks=[early_stop], verbose=2,
    )
    plot_lstm_training_history(history)

    lstm_pred_return_scaled = lstm_model.predict(X_test_lstm, verbose=0).flatten()
    lstm_pred_return = returns_scaler.inverse_transform(lstm_pred_return_scaled.reshape(-1, 1)).flatten()
    lstm_pred = close_prev_test * (1 + lstm_pred_return)  # reconstruct price from predicted return

    # Self-check: reconstructing the ACTUAL return (not predicted) must
    # exactly recover the actual test prices, or the index alignment
    # logic above has a bug.
    sanity_actual = close_prev_test * (1 + returns_test)
    assert np.allclose(sanity_actual, y_test_actual, rtol=1e-9), (
        "Return-to-price reconstruction doesn't recover actual test prices -- "
        "index alignment bug between returns and price arrays."
    )

    lstm_metrics = evaluate_regression(y_test_actual, lstm_pred, close_prev_test)
    results["lstm"] = lstm_metrics
    predictions_for_plot["LSTM"] = lstm_pred
    for k, v in lstm_metrics.items():
        print(f"  {k}: {v:.4f}")

    lstm_model.save(LSTM_MODEL_PATH)
    print(f"Saved {LSTM_MODEL_PATH}")

    # ---------------- Comparison ----------------
    print("\n" + "=" * 60)
    print("MODEL COMPARISON (test set, all three predicting the SAME targets)")
    print("=" * 60)
    print(f"{'Metric':22s} {'Naive':>12s} {'LinearReg':>12s} {'LSTM':>12s}")
    for k in naive_metrics:
        print(f"{k:22s} {naive_metrics[k]:>12.4f} {linreg_metrics[k]:>12.4f} {lstm_metrics[k]:>12.4f}")

    test_dates = test_df["Date"].values
    plot_predictions(test_dates, y_test_actual, predictions_for_plot)
    zoom = slice(-60, None)
    plot_predictions(
        test_dates[zoom], y_test_actual[zoom],
        {k: v[zoom] for k, v in predictions_for_plot.items()},
        title_suffix=" (last 60 days, zoomed)",
    )

    # Saved so app.py can show historical test-period predictions without
    # re-running the whole training pipeline.
    predictions_df = pd.DataFrame({
        "date": pd.to_datetime(test_dates).date,
        "actual": y_test_actual,
        "naive": predictions_for_plot["Naive"],
        "linear_regression": predictions_for_plot["Linear Regression"],
        "lstm": predictions_for_plot["LSTM"],
    })
    predictions_df.to_csv(MODELS_DIR / "test_predictions.csv", index=False)
    print(f"Saved {MODELS_DIR / 'test_predictions.csv'}")

    metrics_out = {
        **results,
        "lookback": lookback,
        "n_train_sequences": int(len(X_train_ret)),
        "n_test_sequences": int(len(X_test_ret)),
        "train_start": str(train_df["Date"].min().date()),
        "train_end": str(train_df["Date"].max().date()),
        "test_start": str(test_df["Date"].min().date()),
        "test_end": str(test_df["Date"].max().date()),
        "epochs_trained": len(history.history["loss"]),
        "random_state": args.random_state,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"\nSaved {METRICS_PATH}")
    print("\nDone. Run 'streamlit run app.py' next.")


if __name__ == "__main__":
    main()
