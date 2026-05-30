from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from .config import RESULTS_DIR


def append_prediction_log(record: dict[str, Any], path: Path | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = path or RESULTS_DIR / "forecast_log.csv"

    normalized = record.copy()
    if isinstance(normalized.get("metrics"), dict):
        normalized["metrics"] = json.dumps(normalized["metrics"], ensure_ascii=False)
    if isinstance(normalized.get("reasons"), list):
        normalized["reasons"] = " | ".join(normalized["reasons"])

    frame = pd.DataFrame([normalized])
    header = not log_path.exists()
    frame.to_csv(log_path, mode="a", header=header, index=False)
    return log_path


def read_prediction_log(path: Path | None = None) -> pd.DataFrame:
    log_path = path or RESULTS_DIR / "forecast_log.csv"
    if not log_path.exists():
        return pd.DataFrame()
    return pd.read_csv(log_path)
