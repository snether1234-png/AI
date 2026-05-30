from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from investment_advisor import data_loader


def test_load_local_kaggle_style_csv(monkeypatch, tmp_path):
    kaggle_dir = tmp_path / "kaggle"
    kaggle_dir.mkdir()
    csv_path = kaggle_dir / "prices.csv"
    pd.DataFrame(
        {
            "SECID": ["SBER", "SBER", "GAZP"],
            "TRADEDATE": ["2026-03-01", "2026-03-02", "2026-03-01"],
            "OPEN": [300.0, 301.0, 170.0],
            "HIGH": [305.0, 306.0, 171.0],
            "LOW": [299.0, 300.0, 169.0],
            "CLOSE": [304.0, 302.0, 170.5],
            "VOLUME": [1000, 1200, 900],
        }
    ).to_csv(csv_path, index=False)

    monkeypatch.setattr(data_loader, "KAGGLE_DATA_DIR", kaggle_dir)

    candles = data_loader.load_local_candles(
        ticker="SBER",
        interval_label="1 день",
        start_date="2026-03-01",
        end_date="2026-03-31",
    )

    assert len(candles) == 2
    assert candles["Close"].tolist() == [304.0, 302.0]
    assert candles["DataSource"].unique().tolist() == ["Kaggle/local"]


def test_hybrid_loader_adds_only_missing_tail(monkeypatch, tmp_path):
    kaggle_dir = tmp_path / "kaggle"
    kaggle_dir.mkdir()
    pd.DataFrame(
        {
            "SECID": ["SBER", "SBER"],
            "TRADEDATE": ["2026-03-01", "2026-03-02"],
            "OPEN": [300.0, 301.0],
            "HIGH": [305.0, 306.0],
            "LOW": [299.0, 300.0],
            "CLOSE": [304.0, 302.0],
            "VOLUME": [1000, 1200],
        }
    ).to_csv(kaggle_dir / "prices.csv", index=False)

    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)
    monkeypatch.setattr(data_loader, "KAGGLE_DATA_DIR", kaggle_dir)

    requested = {}

    def fake_fetch_moex_candles(ticker, interval_label, start_date, end_date, **kwargs):
        requested["start_date"] = str(start_date)
        return pd.DataFrame(
            {
                "DateTime": pd.to_datetime(["2026-03-03"]),
                "Open": [303.0],
                "High": [307.0],
                "Low": [302.0],
                "Close": [306.0],
                "Volume": [1300],
                "Value": [0.0],
            }
        )

    monkeypatch.setattr(data_loader, "fetch_moex_candles", fake_fetch_moex_candles)

    candles = data_loader.load_market_candles(
        ticker="SBER",
        interval_label="1 день",
        start_date="2026-03-01",
        end_date="2026-03-03",
        data_source="Kaggle + MOEX",
    )

    assert requested["start_date"] == "2026-03-03"
    assert len(candles) == 3
    assert candles.attrs["source"] == "Kaggle/local + MOEX ISS"


def test_long_intraday_moex_request_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(data_loader, "DATA_DIR", tmp_path)

    try:
        data_loader.load_market_candles(
            ticker="SBER",
            interval_label="1 час",
            start_date="2021-01-01",
            end_date="2026-01-01",
            data_source="MOEX ISS",
        )
    except data_loader.DataLoadingError as exc:
        assert "интрадей-датасет Kaggle" in str(exc)
    else:
        raise AssertionError("Expected long intraday MOEX request to be rejected.")
