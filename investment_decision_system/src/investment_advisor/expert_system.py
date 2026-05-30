from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Recommendation:
    action: str
    risk_level: str
    confidence: float
    reasons: list[str]
    predicted_return: float
    volatility: float


def classify_risk(volatility: float, risk_threshold: float) -> str:
    if volatility > risk_threshold:
        return "high"
    if volatility > risk_threshold * 0.65:
        return "medium"
    return "low"


def make_recommendation(
    predicted_return: float,
    volatility: float,
    buy_threshold: float = 0.02,
    sell_threshold: float = -0.02,
    risk_threshold: float = 0.04,
) -> Recommendation:
    risk_level = classify_risk(volatility, risk_threshold)
    reasons: list[str] = []

    if volatility > risk_threshold:
        action = "HOLD"
        reasons.append("Volatility is above the accepted risk threshold.")
    elif predicted_return > buy_threshold:
        action = "BUY"
        reasons.append("Predicted return is above the buy threshold.")
        reasons.append("Risk level is acceptable for opening a long position.")
    elif predicted_return < sell_threshold:
        action = "SELL"
        reasons.append("Predicted return is below the sell threshold.")
        reasons.append("Risk level does not block the sell signal.")
    else:
        action = "HOLD"
        reasons.append("Predicted return is inside the neutral corridor.")

    signal_strength = min(abs(predicted_return) / max(abs(buy_threshold), abs(sell_threshold), 1e-9), 2.0)
    risk_penalty = min(volatility / max(risk_threshold, 1e-9), 1.5)
    confidence = 0.45 + signal_strength * 0.22 - risk_penalty * 0.12
    confidence = max(0.05, min(0.95, confidence))

    return Recommendation(
        action=action,
        risk_level=risk_level,
        confidence=confidence,
        reasons=reasons,
        predicted_return=predicted_return,
        volatility=volatility,
    )
