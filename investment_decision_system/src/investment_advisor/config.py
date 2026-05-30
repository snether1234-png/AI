from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
KAGGLE_DATA_DIR = DATA_DIR / "kaggle"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_TICKERS = ["SBER", "GAZP", "LKOH", "ROSN", "YDEX", "YNDX"]

INTERVALS = {
    "1 час": {"moex_interval": 60, "resample_rule": None},
    "4 часа": {"moex_interval": 60, "resample_rule": "4h"},
    "1 день": {"moex_interval": 24, "resample_rule": None},
}

DATA_SOURCES = ["Kaggle + MOEX", "MOEX ISS", "Kaggle/local only"]

MIN_ANALYSIS_DAYS = 180
MAX_ANALYSIS_DAYS = 5 * 365
DEFAULT_ANALYSIS_DAYS = MAX_ANALYSIS_DAYS
MAX_INTRADAY_MOEX_DAYS = 365

FEATURE_COLUMNS = [
    "Close",
    "Volume",
    "Lag1",
    "Lag2",
    "MA5",
    "MA20",
    "Return",
    "Volatility",
    "RSI",
    "MACD",
    "MACDSignal",
    "BBUpper",
    "BBLower",
]

DEFAULT_BUY_THRESHOLD = 0.02
DEFAULT_SELL_THRESHOLD = -0.02
DEFAULT_RISK_THRESHOLD = 0.04
