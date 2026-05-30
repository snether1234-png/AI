from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_advisor.expert_system import make_recommendation


def test_buy_signal_with_low_risk():
    recommendation = make_recommendation(predicted_return=0.031, volatility=0.012)
    assert recommendation.action == "BUY"
    assert recommendation.risk_level == "low"


def test_high_risk_overrides_to_hold():
    recommendation = make_recommendation(predicted_return=0.08, volatility=0.09)
    assert recommendation.action == "HOLD"
    assert recommendation.risk_level == "high"


def test_sell_signal():
    recommendation = make_recommendation(predicted_return=-0.031, volatility=0.012)
    assert recommendation.action == "SELL"
