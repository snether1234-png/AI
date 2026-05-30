from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from investment_advisor.config import (  # noqa: E402
    DATA_SOURCES,
    DEFAULT_ANALYSIS_DAYS,
    DEFAULT_BUY_THRESHOLD,
    DEFAULT_RISK_THRESHOLD,
    DEFAULT_SELL_THRESHOLD,
    DEFAULT_TICKERS,
    INTERVALS,
    MAX_ANALYSIS_DAYS,
    MIN_ANALYSIS_DAYS,
)
from investment_advisor.pipeline import AnalysisResult, run_analysis  # noqa: E402
from investment_advisor.storage import read_prediction_log  # noqa: E402


def format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def action_color(action: str) -> str:
    return {"BUY": "#0f9d58", "HOLD": "#f4b400", "SELL": "#db4437"}.get(action, "#64748b")


def price_chart(result: AnalysisResult) -> go.Figure:
    features = result.features
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=features["DateTime"],
            y=features["Close"],
            mode="lines",
            name="Close",
            line=dict(color="#2563eb", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=features["DateTime"],
            y=features["MA20"],
            mode="lines",
            name="MA20",
            line=dict(color="#f97316", width=1.5),
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Дата",
        yaxis_title="Цена",
        legend_orientation="h",
    )
    return fig


def prediction_chart(result: AnalysisResult) -> go.Figure:
    model_result = result.model_results[result.selected_model]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=model_result.y_test.index,
            y=model_result.y_test * 100,
            mode="lines",
            name="Факт",
            line=dict(color="#111827", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=model_result.y_pred.index,
            y=model_result.y_pred * 100,
            mode="lines",
            name="Прогноз",
            line=dict(color="#dc2626", width=2),
        )
    )
    fig.update_layout(
        height=430,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="Дата",
        yaxis_title="Доходность, %",
        legend_orientation="h",
    )
    return fig


def metrics_table(result: AnalysisResult) -> pd.DataFrame:
    rows = []
    for name, model_result in result.model_results.items():
        row = {"Модель": name, "Прогноз доходности": format_percent(model_result.prediction)}
        row.update(model_result.metrics)
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in ["MAE", "RMSE", "Direction Accuracy", "R2"]:
        if column in frame:
            frame[column] = frame[column].map(lambda value: round(value, 4))
    if "MAPE" in frame:
        frame["MAPE"] = frame["MAPE"].map(lambda value: round(value, 2))
    return frame


st.set_page_config(page_title="Investment Decision System", layout="wide")

st.title("Система поддержки инвестиционных решений")
st.caption("MOEX ISS API, LSTM, Random Forest, GARCH и экспертные правила BUY/HOLD/SELL")

with st.sidebar:
    st.header("Параметры")
    ticker_choice = st.selectbox("Тикер", DEFAULT_TICKERS, index=0)
    manual_ticker = st.text_input("Другой тикер", value="")
    ticker = manual_ticker.strip().upper() or ticker_choice

    interval_label = st.selectbox("Интервал", list(INTERVALS.keys()), index=2)
    data_source = st.selectbox("Источник данных", DATA_SOURCES, index=0)
    days = st.slider(
        "Период анализа, дней",
        min_value=MIN_ANALYSIS_DAYS,
        max_value=MAX_ANALYSIS_DAYS,
        value=DEFAULT_ANALYSIS_DAYS,
        step=30,
    )
    model_mode = st.selectbox("Модель", ["Random Forest", "LSTM", "Сравнение"], index=0)

    lstm_epochs = st.slider("Эпохи LSTM", min_value=5, max_value=50, value=30, step=5)
    lstm_window = st.slider("Окно LSTM", min_value=10, max_value=40, value=20, step=5)

    buy_threshold = st.slider("Порог BUY, %", min_value=0.5, max_value=8.0, value=2.0, step=0.5) / 100
    sell_threshold = -st.slider("Порог SELL, %", min_value=0.5, max_value=8.0, value=2.0, step=0.5) / 100
    risk_threshold = st.slider(
        "Допустимая волатильность, %",
        min_value=0.5,
        max_value=12.0,
        value=DEFAULT_RISK_THRESHOLD * 100,
        step=0.5,
    ) / 100
    force_reload = st.checkbox("Обновить данные из MOEX", value=False)

    run_button = st.button("Рассчитать", type="primary", use_container_width=True)

if run_button:
    with st.spinner("Загрузка данных, обучение моделей и расчет рекомендации..."):
        try:
            st.session_state["analysis_result"] = run_analysis(
                ticker=ticker,
                interval_label=interval_label,
                days=days,
                model_mode=model_mode,
                lstm_epochs=lstm_epochs,
                lstm_window=lstm_window,
                buy_threshold=buy_threshold or DEFAULT_BUY_THRESHOLD,
                sell_threshold=sell_threshold or DEFAULT_SELL_THRESHOLD,
                risk_threshold=risk_threshold,
                force_reload=force_reload,
                data_source=data_source,
            )
            st.session_state["analysis_error"] = None
        except Exception as exc:
            st.session_state["analysis_error"] = str(exc)

error = st.session_state.get("analysis_error")
if error:
    st.error(error)

result: AnalysisResult | None = st.session_state.get("analysis_result")
if result:
    recommendation = result.recommendation
    selected_model_result = result.model_results[result.selected_model]

    st.markdown(
        f"""
        <div style="border-left: 8px solid {action_color(recommendation.action)};
                    padding: 12px 18px; background: #f8fafc; border-radius: 6px;">
            <div style="font-size: 14px; color: #64748b;">Рекомендация</div>
            <div style="font-size: 34px; font-weight: 700; color: {action_color(recommendation.action)};">
                {recommendation.action}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Тикер", result.ticker)
    col2.metric("Модель", result.selected_model)
    col3.metric("Прогноз доходности", format_percent(selected_model_result.prediction))
    col4.metric("Волатильность", format_percent(result.risk.volatility), result.risk.method)

    col5, col6, col7 = st.columns(3)
    col5.metric("Риск", recommendation.risk_level)
    col6.metric("Уверенность", format_percent(recommendation.confidence))
    col7.metric("Наблюдений", len(result.training_frame))
    st.caption(f"Источник данных: {result.data_source}")

    if result.model_errors:
        st.warning("Некоторые модели не были обучены: " + "; ".join(result.model_errors))

    st.write("Причины решения:")
    for reason in recommendation.reasons:
        st.write(f"- {reason}")

    tabs = st.tabs(["Цена", "Прогноз", "Метрики", "Признаки", "Журнал"])
    with tabs[0]:
        st.plotly_chart(price_chart(result), use_container_width=True)
        st.dataframe(result.candles.tail(20), use_container_width=True)

    with tabs[1]:
        st.plotly_chart(prediction_chart(result), use_container_width=True)

    with tabs[2]:
        st.dataframe(metrics_table(result), use_container_width=True, hide_index=True)
        rf_result = result.model_results.get("Random Forest")
        if rf_result and rf_result.feature_importance is not None:
            st.subheader("Важность признаков Random Forest")
            st.dataframe(rf_result.feature_importance, use_container_width=True, hide_index=True)

    with tabs[3]:
        columns = [
            "DateTime",
            "Close",
            "Volume",
            "Return",
            "Volatility",
            "RSI",
            "MACD",
            "BBUpper",
            "BBLower",
        ]
        st.dataframe(result.features[columns].tail(30), use_container_width=True)

    with tabs[4]:
        log_frame = read_prediction_log()
        if log_frame.empty:
            st.info("Журнал пока пуст.")
        else:
            st.dataframe(log_frame.tail(50).iloc[::-1], use_container_width=True, hide_index=True)
else:
    st.info("Выберите параметры и запустите расчет.")
