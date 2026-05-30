from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_advisor.features import add_target, calculate_features


def test_features_and_target_are_created():
    dates = pd.date_range("2025-01-01", periods=80, freq="D")
    close = np.linspace(100, 130, len(dates)) + np.sin(np.arange(len(dates)))
    candles = pd.DataFrame(
        {
            "DateTime": dates,
            "Open": close - 0.3,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.linspace(1000, 2000, len(dates)),
            "Value": np.linspace(100000, 200000, len(dates)),
        }
    )

    features = calculate_features(candles)
    training = add_target(features)

    assert "RSI" in features.columns
    assert "MACD" in features.columns
    assert "BBUpper" in features.columns
    assert "Target" in training.columns
    assert training["Target"].isna().sum() == 0
