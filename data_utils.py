"""
data_utils.py
-------------
Shared data loading, imported by BOTH train.py and app.py -- same
single-source-of-truth pattern as features.py, text_preprocessing.py, and
image_utils.py in earlier projects. app.py needs the same price history
train.py used (for its interactive lookback chart), not just the trained
model, so this prevents the two from silently using different data.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/aapl_raw.csv")
DATA_URL = (
    "https://raw.githubusercontent.com/FarhanAli97/"
    "Apple-AAPL-Stock-Data-1980-to-December-2024/main/"
    "Apple%20%28AAPL%29%20From%201980%20To%20Dec-2024.csv"
)
START_DATE = "2013-01-01"  # last ~12 years -- recent, consistent volatility regime
LOOKBACK = 60


def load_data() -> pd.DataFrame:
    """Loads from local cache if present, else downloads and caches it."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
        DATA_PATH.parent.mkdir(exist_ok=True)
        df.to_csv(DATA_PATH, index=False)

    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df = df[df["Date"] >= START_DATE].reset_index(drop=True)
    return df
