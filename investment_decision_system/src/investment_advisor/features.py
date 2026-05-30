from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    relative_strength = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + relative_strength))


def calculate_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Create technical indicators used by ML models."""

    frame = candles.copy().sort_values("DateTime").reset_index(drop=True)
    frame["Lag1"] = frame["Close"].shift(1)
    frame["Lag2"] = frame["Close"].shift(2)
    frame["MA5"] = frame["Close"].rolling(window=5).mean()
    frame["MA20"] = frame["Close"].rolling(window=20).mean()
    frame["Return"] = frame["Close"].pct_change()
    frame["Volatility"] = frame["Return"].rolling(window=20).std()

    frame["RSI"] = calculate_rsi(frame["Close"], period=14)

    ema12 = frame["Close"].ewm(span=12, adjust=False).mean()
    ema26 = frame["Close"].ewm(span=26, adjust=False).mean()
    frame["MACD"] = ema12 - ema26
    frame["MACDSignal"] = frame["MACD"].ewm(span=9, adjust=False).mean()

    bb_middle = frame["Close"].rolling(window=20).mean()
    bb_std = frame["Close"].rolling(window=20).std()
    frame["BBMiddle"] = bb_middle
    frame["BBUpper"] = bb_middle + 2 * bb_std
    frame["BBLower"] = bb_middle - 2 * bb_std

    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna().reset_index(drop=True)


def add_target(feature_frame: pd.DataFrame) -> pd.DataFrame:
    """Add next-period return as target variable."""

    frame = feature_frame.copy()
    frame["Target"] = frame["Return"].shift(-1)
    return frame.dropna().reset_index(drop=True)
