from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd

from .config import (
    DEFAULT_BUY_THRESHOLD,
    DEFAULT_RISK_THRESHOLD,
    DEFAULT_SELL_THRESHOLD,
    DEFAULT_ANALYSIS_DAYS,
    FEATURE_COLUMNS,
)
from .data_loader import load_market_candles
from .expert_system import Recommendation, make_recommendation
from .features import add_target, calculate_features
from .models import ModelResult, train_lstm, train_random_forest
from .risk import RiskResult, forecast_garch_volatility
from .storage import append_prediction_log


@dataclass
class AnalysisResult:
    ticker: str
    interval_label: str
    candles: pd.DataFrame
    features: pd.DataFrame
    training_frame: pd.DataFrame
    model_results: dict[str, ModelResult]
    selected_model: str
    risk: RiskResult
    recommendation: Recommendation
    log_path: str
    model_errors: list[str]
    data_source: str


def _models_to_train(model_mode: str) -> list[str]:
    if model_mode == "Сравнение":
        return ["Random Forest", "LSTM"]
    return [model_mode]


def _select_model(model_results: dict[str, ModelResult], preferred: str) -> str:
    if preferred in model_results:
        return preferred
    return min(model_results, key=lambda name: model_results[name].metrics.get("RMSE", float("inf")))


def run_analysis(
    ticker: str,
    interval_label: str,
    days: int = DEFAULT_ANALYSIS_DAYS,
    model_mode: str = "Random Forest",
    lstm_epochs: int = 30,
    lstm_window: int = 20,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    sell_threshold: float = DEFAULT_SELL_THRESHOLD,
    risk_threshold: float = DEFAULT_RISK_THRESHOLD,
    force_reload: bool = False,
    data_source: str = "Kaggle + MOEX",
) -> AnalysisResult:
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=days)

    candles = load_market_candles(
        ticker=ticker,
        interval_label=interval_label,
        start_date=start_date,
        end_date=end_date,
        data_source=data_source,
        force_reload=force_reload,
    )
    actual_data_source = candles.attrs.get("source", data_source)
    feature_frame = calculate_features(candles)
    training_frame = add_target(feature_frame)

    if len(training_frame) < max(70, lstm_window + 35):
        raise ValueError(
            "Not enough prepared observations for model training. "
            "Increase the analysis period or choose an intraday interval."
        )

    model_results: dict[str, ModelResult] = {}
    model_errors: list[str] = []

    for model_name in _models_to_train(model_mode):
        try:
            if model_name == "Random Forest":
                result = train_random_forest(training_frame, feature_frame, FEATURE_COLUMNS)
            elif model_name == "LSTM":
                result = train_lstm(
                    training_frame,
                    feature_frame,
                    FEATURE_COLUMNS,
                    window=lstm_window,
                    epochs=lstm_epochs,
                )
            else:
                raise ValueError(f"Unknown model: {model_name}")
            model_results[result.name] = result
        except Exception as exc:
            model_errors.append(f"{model_name}: {exc}")

    if not model_results:
        raise RuntimeError("No model was trained successfully. " + " ".join(model_errors))

    selected_model = _select_model(model_results, preferred=model_mode)
    selected_result = model_results[selected_model]

    risk = forecast_garch_volatility(feature_frame["Return"])
    recommendation = make_recommendation(
        predicted_return=selected_result.prediction,
        volatility=risk.volatility,
        buy_threshold=buy_threshold,
        sell_threshold=sell_threshold,
        risk_threshold=risk_threshold,
    )

    log_path = append_prediction_log(
        {
            "created_at": dt.datetime.now().isoformat(timespec="seconds"),
            "ticker": ticker.upper(),
            "interval": interval_label,
            "days": days,
            "model": selected_model,
            "predicted_return": selected_result.prediction,
            "volatility": risk.volatility,
            "risk_method": risk.method,
            "data_source": actual_data_source,
            "recommendation": recommendation.action,
            "risk_level": recommendation.risk_level,
            "confidence": recommendation.confidence,
            "metrics": selected_result.metrics,
            "reasons": recommendation.reasons,
        }
    )

    return AnalysisResult(
        ticker=ticker.upper(),
        interval_label=interval_label,
        candles=candles,
        features=feature_frame,
        training_frame=training_frame,
        model_results=model_results,
        selected_model=selected_model,
        risk=risk,
        recommendation=recommendation,
        log_path=str(log_path),
        model_errors=model_errors,
        data_source=actual_data_source,
    )
