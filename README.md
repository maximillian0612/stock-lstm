# 📈 Stock Price Prediction with LSTM

Predicts AAPL's next-day closing price, comparing a naive persistence
baseline, linear regression, and an LSTM — built around a real
investigation into *why* the obvious LSTM approach failed, and what
fixed it.

> **This is an educational project, not financial advice.** The core,
> honest finding is that beating a naive "tomorrow = today" baseline is
> genuinely hard. Nothing here should inform real trading decisions.

## Overview

| | |
|---|---|
| **Task** | Time series regression (next-day closing price) |
| **Models compared** | Naive persistence, Linear Regression, LSTM |
| **Dataset** | AAPL daily OHLCV, 2013–2024 (2,999 trading days) |
| **Result** | LSTM **ties** naive on price error, **leads** on direction |

| Metric | Naive | Linear Regression | LSTM |
|---|---|---|---|
| MAE | $2.0125 | $2.1318 | **$2.0067** |
| RMSE | $2.7221 | $2.8244 | 2.7223 |
| MAPE | 1.158% | 1.230% | **1.156%** |
| Directional accuracy | n/a* | 50.67% | **53.50%** |

*Naive always predicts "no change," so it has no directional signal by
construction — not a real 0%, just not a meaningful number to compare.

## The investigation (the actual point of this project)

The first version of this project had the LSTM predict raw closing price
directly, using the same 60-day lookback window as the linear baseline —
the standard approach in nearly every stock-prediction tutorial. It lost
badly:

| Metric | Naive | Raw-price LSTM |
|---|---|---|
| MAE | $2.0125 | $5.3711 |
| RMSE | $2.7221 | $6.7215 |
| Directional accuracy | n/a | 46.17% (worse than a coin flip) |

**Hypothesis 1: overfitting.** 30,651 parameters on 2,339 training
sequences seemed like a lot of capacity for a small dataset. Tested a
much smaller, heavily-regularized version (16 units, dropout 0.3,
recurrent dropout 0.2). Result: **dramatically worse** (MAE $33.03) —
ruling this out, not confirming it.

**Hypothesis 2: wrong target.** Raw stock price is non-stationary and
extremely autocorrelated — today's price *is* approximately tomorrow's
price. A model minimizing error on raw price learns to mimic persistence,
and any deviation from that mimicry (driven by noise it mistakes for
signal) actively hurts it. The standard fix in quantitative finance:
predict **returns** (day-to-day % change) instead, which are close to
stationary, then reconstruct price from the predicted return. Tested this
— it ties the naive baseline on price error and posts the best directional
accuracy of anything tried (53.50%).

This is the actual headline result of the project: **not** "I built an
LSTM that beats the market," but a real, principled investigation that
arrived at the textbook-correct approach through testing competing
hypotheses rather than by looking it up first — and an honest report of
what still doesn't work (beating naive on absolute price error, which
theory says shouldn't be expected).

## Why chronological splitting matters (new vs. every earlier project)

Every previous project in this portfolio used a **random** train/test
split. For time series, that's a real bug: training on day 500 and
testing on day 300 lets information from the future leak backward. The
split here is strictly chronological — train on 2013–2022, test only on
2022–2024, the period after training ends. The `MinMaxScaler` is fit on
training data only, same no-leakage principle as every earlier project,
just applied to a time-ordered split instead of a random one.

## Architecture

```
Daily returns (60-day lookback window)
        ↓
MinMaxScaler (fit on TRAINING returns only, range [-1, 1])
        ↓
LSTM(50, return_sequences=True) → Dropout(0.2)
        ↓
LSTM(50) → Dropout(0.2)
        ↓
Dense(1)  -- predicted next-day RETURN
        ↓
Reconstruct price: predicted_price = last_actual_price × (1 + predicted_return)
```

30,651 trainable parameters. Training converges almost immediately (see
below) — consistent with returns being close to genuine noise, which is
what market efficiency would predict.

## Results

**Full test period — all three predictions visually hug the actual
price:**

![Full test predictions](screenshots/predictions_full_test.png)

**Zoomed to the last 60 days — the "lag by about a day" pattern becomes
visible:**

![Zoomed predictions](screenshots/predictions_zoomed.png)

This is the single most important chart in the project. All three models
*look* impressively accurate — and that visual impression is exactly what
makes bad stock-prediction tutorials convincing. The closeness is mostly
autocorrelation, not forecasting skill: notice all three lines are
essentially shifted copies of the black actual line, one day behind.

**LSTM training history — note the near-flat curve:**

![LSTM training history](screenshots/lstm_training_history.png)

Loss barely moves from epoch 1, and EarlyStopping (patience=5) correctly
cuts training short at epoch 7. If daily returns had strong learnable
structure, more training would keep helping. It doesn't, because they
mostly don't.

## Known Limitations

- **This does not and cannot predict genuinely future prices.** The app
  shows historical backtested predictions only, using data through
  November 2024 — it has no live market data access.
- **A 3.4 percentage-point directional edge (53.5% vs ~50%) is modest**
  and measured on a single ~2.5-year test period. It should not be read
  as "the model has found alpha" — a proper evaluation would test across
  multiple time periods and assets before drawing that conclusion.
- **One stock, one time period.** AAPL's 2013–2024 trend was strongly
  upward; results might differ in a genuinely sideways or declining
  market.
- **Transaction costs, slippage, and taxes are entirely ignored** — a
  53.5% directional accuracy is very far from a profitable trading
  strategy once real-world friction is included.

## Project Structure

```
stock-lstm/
├── data_utils.py                # Shared data loading (train.py + app.py both import this)
├── train.py                     # Trains + compares all three models
├── app.py                       # Streamlit app: metrics + interactive historical lookback
├── data/
│   └── aapl_raw.csv              # Cached automatically on first train.py run
├── models/
│   ├── lstm_model.keras
│   ├── scaler.joblib              # Returns scaler -- needed to un-scale LSTM predictions
│   └── test_predictions.csv       # Saved test-period predictions, used by app.py
├── metrics.json
├── requirements.txt
├── README.md
├── notebooks/
│   └── exploration.ipynb         # Not built yet
└── screenshots/
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train all three models (downloads + caches AAPL data on first run;
#    full run takes roughly 1-2 minutes on CPU)
python train.py

# 3. Launch the app
streamlit run app.py
```

Optional flags for `train.py`: `--lookback`, `--epochs`, `--test-fraction`,
`--random-state`.

**Common issues:**
- `models/test_predictions.csv not found` when launching the app → run
  `python train.py` first, and run `streamlit run app.py` from inside the
  `stock-lstm/` folder.
- First `train.py` run needs internet access to fetch `data/aapl_raw.csv`;
  every run after uses the local cache.

## Tech Stack

Python · TensorFlow/Keras · scikit-learn · pandas · NumPy · Matplotlib ·
Streamlit · joblib

## Key Engineering Decisions

- **Chronological, never random, train/test splitting** — see above.
- **Predicting returns, not raw price**, for the LSTM specifically — the
  central finding of the investigation, not an assumption made upfront.
- **An explicit alignment self-check in the code**: reconstructing actual
  price from actual (not predicted) returns is asserted to exactly match
  the real test-period prices before any model is trusted. This exists
  because returns-based and price-based sequences are offset by one day
  relative to each other, and it's easy to introduce a silent off-by-one
  bug that would invalidate every metric without throwing an error. This
  assertion is what actually caught that risk during development, not
  just a defensive habit added after the fact.
- **A naive baseline reported first-class**, not as an afterthought —
  the entire value of this project's headline claim depends on having a
  credible baseline to be honest against.
- **Shared `data_utils.py`** so `app.py`'s interactive lookback chart uses
  the exact same data `train.py` trained on, not a second, potentially
  divergent copy.

---

*Part of a 7-project AI/ML portfolio building toward AI/ML Engineer
internship readiness. Project 1: MNIST (dense neural network). Project 2:
Iris (multiclass logistic regression). Project 3: House Price Prediction
(regression, Ridge/Lasso). Project 4: IMDb Sentiment Analysis (TF-IDF vs.
neural embeddings). Project 5: Dog vs Cat CNN (custom CNN vs. transfer
learning).*
