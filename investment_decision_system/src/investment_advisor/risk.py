from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RiskResult:
    volatility: float
    method: str
    details: str


def forecast_garch_volatility(returns: pd.Series) -> RiskResult:
    """Forecast next-period volatility with GARCH(1,1), falling back to rolling std."""

    clean_returns = pd.Series(returns).dropna().astype(float)
    clean_returns = clean_returns.replace([np.inf, -np.inf], np.nan).dropna()

    if len(clean_returns) < 40:
        volatility = float(clean_returns.tail(20).std())
        return RiskResult(
            volatility=volatility,
            method="Rolling volatility",
            details="Not enough observations for stable GARCH estimation.",
        )

    try:
        from arch import arch_model

        returns_pct = clean_returns * 100
        model = arch_model(returns_pct, mean="Zero", vol="GARCH", p=1, q=1, rescale=False)
        fitted = model.fit(disp="off")
        forecast = fitted.forecast(horizon=1)
        variance = float(forecast.variance.iloc[-1, 0])
        volatility = float(np.sqrt(max(variance, 0.0)) / 100)
        return RiskResult(
            volatility=volatility,
            method="GARCH(1,1)",
            details="Next-period conditional volatility forecast.",
        )
    except Exception as exc:  # pragma: no cover - depends on optional optimizer stack
        volatility = float(clean_returns.tail(20).std())
        return RiskResult(
            volatility=volatility,
            method="Rolling volatility",
            details=f"GARCH fallback was used: {exc}",
        )
