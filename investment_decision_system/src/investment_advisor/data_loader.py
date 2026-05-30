from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import DATA_DIR, INTERVALS, KAGGLE_DATA_DIR, MAX_INTRADAY_MOEX_DAYS


class DataLoadingError(RuntimeError):
    """Raised when market data cannot be loaded from MOEX ISS."""


REQUEST_HEADERS = {
    "Accept": "application/json",
    "Connection": "close",
    "User-Agent": "investment-decision-system/1.0",
}

SUPPORTED_LOCAL_SUFFIXES = {".csv", ".parquet", ".pq"}

TICKER_COLUMNS = ["ticker", "secid", "symbol", "security", "asset", "instrument"]
DATETIME_COLUMNS = ["datetime", "date", "tradedate", "begin", "time", "timestamp"]
OPEN_COLUMNS = ["open", "openprice", "price_open"]
HIGH_COLUMNS = ["high", "highprice", "price_high"]
LOW_COLUMNS = ["low", "lowprice", "price_low"]
CLOSE_COLUMNS = ["close", "closeprice", "legalcloseprice", "last", "price_close", "price"]
VOLUME_COLUMNS = ["volume", "vol", "qty", "quantity"]
VALUE_COLUMNS = ["value", "turnover"]


def _block_to_frame(block: dict[str, Any]) -> pd.DataFrame:
    columns = block.get("columns", [])
    data = block.get("data", [])
    return pd.DataFrame(data, columns=columns)


def _date_to_string(value: dt.date | str) -> str:
    if isinstance(value, str):
        return value
    return value.isoformat()


def _date_to_date(value: dt.date | str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(value)


def _cache_path(ticker: str, interval_label: str, start: str, end: str) -> Path:
    safe_interval = interval_label.replace(" ", "_")
    return DATA_DIR / f"{ticker}_{safe_interval}_{start}_{end}.csv"


def _combined_cache_path(ticker: str, interval_label: str, start: str, end: str) -> Path:
    safe_interval = interval_label.replace(" ", "_")
    return DATA_DIR / f"{ticker}_{safe_interval}_{start}_{end}_hybrid.csv"


def _read_cache(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["DateTime"])


def _fallback_cache(ticker: str, interval_label: str, start_date: dt.date, end_date: dt.date) -> pd.DataFrame | None:
    safe_interval = interval_label.replace(" ", "_")
    candidates = sorted(
        DATA_DIR.glob(f"{ticker}_{safe_interval}_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )

    for candidate in candidates:
        try:
            cached = _read_cache(candidate)
        except Exception:
            continue

        if cached.empty or "DateTime" not in cached.columns:
            continue

        cached["DateTime"] = pd.to_datetime(cached["DateTime"], errors="coerce")
        cached = cached.dropna(subset=["DateTime"])
        mask = cached["DateTime"].dt.date.between(start_date, end_date)
        filtered = cached.loc[mask].copy()

        if len(filtered) >= 70:
            return filtered.reset_index(drop=True)

        if len(cached) >= 70:
            return cached.reset_index(drop=True)

    return None


def _find_column(columns: list[str], candidates: list[str]) -> str | None:
    normalized = {column.lower().replace(" ", "").replace("_", ""): column for column in columns}
    for candidate in candidates:
        match = normalized.get(candidate.lower().replace(" ", "").replace("_", ""))
        if match:
            return match
    return None


def _ticker_from_filename(path: Path, ticker: str) -> bool:
    name = path.stem.upper()
    return ticker in name.split("_") or ticker in name.split("-") or name == ticker


def _local_files() -> list[Path]:
    if not KAGGLE_DATA_DIR.exists():
        return []
    return [
        path
        for path in KAGGLE_DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_LOCAL_SUFFIXES
    ]


def _read_local_file(path: Path, ticker: str) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        header = pd.read_csv(path, nrows=0)
        columns = list(header.columns)
        ticker_column = _find_column(columns, TICKER_COLUMNS)
        datetime_column = _find_column(columns, DATETIME_COLUMNS)
        open_column = _find_column(columns, OPEN_COLUMNS)
        high_column = _find_column(columns, HIGH_COLUMNS)
        low_column = _find_column(columns, LOW_COLUMNS)
        close_column = _find_column(columns, CLOSE_COLUMNS)
        volume_column = _find_column(columns, VOLUME_COLUMNS)
        value_column = _find_column(columns, VALUE_COLUMNS)

        if not all([datetime_column, open_column, high_column, low_column, close_column, volume_column]):
            return pd.DataFrame()

        usecols = [
            column
            for column in [
                ticker_column,
                datetime_column,
                open_column,
                high_column,
                low_column,
                close_column,
                volume_column,
                value_column,
            ]
            if column is not None
        ]
        frame = pd.read_csv(path, usecols=usecols)
    else:
        frame = pd.read_parquet(path)
        columns = list(frame.columns)
        ticker_column = _find_column(columns, TICKER_COLUMNS)
        datetime_column = _find_column(columns, DATETIME_COLUMNS)
        open_column = _find_column(columns, OPEN_COLUMNS)
        high_column = _find_column(columns, HIGH_COLUMNS)
        low_column = _find_column(columns, LOW_COLUMNS)
        close_column = _find_column(columns, CLOSE_COLUMNS)
        volume_column = _find_column(columns, VOLUME_COLUMNS)
        value_column = _find_column(columns, VALUE_COLUMNS)

    if ticker_column:
        frame = frame[frame[ticker_column].astype(str).str.upper() == ticker.upper()]
    elif not _ticker_from_filename(path, ticker):
        return pd.DataFrame()

    if frame.empty:
        return frame

    rename_map = {
        datetime_column: "DateTime",
        open_column: "Open",
        high_column: "High",
        low_column: "Low",
        close_column: "Close",
        volume_column: "Volume",
    }
    if value_column:
        rename_map[value_column] = "Value"

    frame = frame.rename(columns=rename_map)
    if "Value" not in frame.columns:
        frame["Value"] = 0.0
    return _normalize_candles(frame)


def load_local_candles(
    ticker: str,
    interval_label: str,
    start_date: dt.date | str,
    end_date: dt.date | str,
) -> pd.DataFrame:
    """Load normalized OHLCV candles from user-provided Kaggle/local files."""

    ticker = ticker.upper().strip()
    start_as_date = _date_to_date(start_date)
    end_as_date = _date_to_date(end_date)

    frames: list[pd.DataFrame] = []
    for path in _local_files():
        try:
            frame = _read_local_file(path, ticker)
        except Exception:
            continue
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame()

    result = _normalize_candles(pd.concat(frames, ignore_index=True))
    has_intraday = (result["DateTime"].dt.time != dt.time(0, 0)).any()

    if interval_label != "1 день" and not has_intraday:
        return pd.DataFrame()

    if interval_label == "4 часа":
        result = _resample_ohlcv(result, "4h")
    elif interval_label == "1 день" and has_intraday:
        result = _resample_ohlcv(result, "1D")

    mask = result["DateTime"].dt.date.between(start_as_date, end_as_date)
    result = result.loc[mask].copy().reset_index(drop=True)
    if not result.empty:
        result["DataSource"] = "Kaggle/local"
        result.attrs["source"] = "Kaggle/local"
    return result


def _normalize_candles(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise DataLoadingError("MOEX ISS returned an empty candles table.")

    rename_map = {
        "begin": "DateTime",
        "open": "Open",
        "high": "High",
        "low": "Low",
        "close": "Close",
        "volume": "Volume",
        "value": "Value",
    }
    frame = frame.rename(columns=rename_map)
    required = ["DateTime", "Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise DataLoadingError(f"MOEX response does not contain columns: {', '.join(missing)}")

    if "Value" not in frame.columns:
        frame["Value"] = 0.0

    frame = frame[["DateTime", "Open", "High", "Low", "Close", "Volume", "Value"]].copy()
    frame["DateTime"] = pd.to_datetime(frame["DateTime"], errors="coerce")
    for column in ["Open", "High", "Low", "Close", "Volume", "Value"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame = frame.dropna(subset=["DateTime", "Open", "High", "Low", "Close"])
    frame = frame.drop_duplicates(subset=["DateTime"]).sort_values("DateTime")
    frame = frame.reset_index(drop=True)
    return frame


def _resample_ohlcv(frame: pd.DataFrame, rule: str) -> pd.DataFrame:
    indexed = frame.set_index("DateTime").sort_index()
    aggregated = indexed.resample(rule, label="right", closed="right").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
            "Value": "sum",
        }
    )
    aggregated = aggregated.dropna(subset=["Open", "High", "Low", "Close"])
    return aggregated.reset_index()


def _download_chunk(base_url: str, params: dict[str, Any]) -> pd.DataFrame:
    last_error: Exception | None = None

    for attempt in range(2):
        try:
            response = requests.get(
                base_url,
                params=params,
                headers=REQUEST_HEADERS,
                timeout=(5, 20),
            )
            if response.status_code != 200:
                raise DataLoadingError(
                    f"MOEX returned HTTP {response.status_code}: {response.text[:200]}"
                )
            payload = response.json()
            return _block_to_frame(payload.get("candles", {}))
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            time.sleep(1.0 + attempt)

    raise DataLoadingError(f"Запрос к MOEX не выполнен после повторных попыток: {last_error}")


def _fetch_chunk_with_split(
    base_url: str,
    chunk_start: dt.date,
    chunk_end: dt.date,
    moex_interval: int,
) -> list[pd.DataFrame]:
    params = {
        "iss.only": "candles",
        "from": chunk_start.isoformat(),
        "till": chunk_end.isoformat(),
        "interval": moex_interval,
        "start": 0,
    }

    try:
        frame = _download_chunk(base_url, params)
        return [frame] if not frame.empty else []
    except DataLoadingError:
        if chunk_start >= chunk_end:
            raise

        chunk_size = (chunk_end - chunk_start).days + 1
        if chunk_size <= 2:
            raise

        middle = chunk_start + dt.timedelta(days=chunk_size // 2 - 1)
        return [
            *_fetch_chunk_with_split(base_url, chunk_start, middle, moex_interval),
            *_fetch_chunk_with_split(base_url, middle + dt.timedelta(days=1), chunk_end, moex_interval),
        ]


def fetch_moex_candles(
    ticker: str,
    interval_label: str,
    start_date: dt.date | str,
    end_date: dt.date | str,
    board: str = "TQBR",
    engine: str = "stock",
    market: str = "shares",
    use_cache: bool = True,
    force_reload: bool = False,
) -> pd.DataFrame:
    """Fetch OHLCV candles from MOEX ISS and return a normalized DataFrame."""

    ticker = ticker.upper().strip()
    if interval_label not in INTERVALS:
        raise ValueError(f"Unsupported interval: {interval_label}")

    start = _date_to_string(start_date)
    end = _date_to_string(end_date)
    start_as_date = _date_to_date(start_date)
    end_as_date = _date_to_date(end_date)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = _cache_path(ticker, interval_label, start, end)

    if use_cache and cache_path.exists() and not force_reload:
        return _read_cache(cache_path)

    interval_config = INTERVALS[interval_label]
    base_url = (
        f"https://iss.moex.com/iss/engines/{engine}/markets/{market}/"
        f"boards/{board}/securities/{ticker}/candles.json"
    )

    frames: list[pd.DataFrame] = []
    # MOEX ISS sometimes hangs on multi-day intraday candle requests.
    # Daily candles can be requested by month, while hourly candles are safer day by day.
    chunk_days = 1 if interval_config["moex_interval"] == 60 else 31

    try:
        current_start = start_as_date
        while current_start <= end_as_date:
            current_end = min(current_start + dt.timedelta(days=chunk_days - 1), end_as_date)
            frames.extend(
                _fetch_chunk_with_split(
                    base_url=base_url,
                    chunk_start=current_start,
                    chunk_end=current_end,
                    moex_interval=interval_config["moex_interval"],
                )
            )
            current_start = current_end + dt.timedelta(days=1)
    except DataLoadingError as exc:
        cached = _fallback_cache(ticker, interval_label, start_as_date, end_as_date)
        if cached is not None:
            return cached
        raise DataLoadingError(
            f"{exc}. В локальном кэше нет подходящих данных для {ticker} / {interval_label}."
        ) from exc

    if not frames:
        cached = _fallback_cache(ticker, interval_label, start_as_date, end_as_date)
        if cached is not None:
            return cached
        raise DataLoadingError(f"MOEX не вернул свечи для {ticker}. Проверьте тикер, даты и режим торгов.")

    result = _normalize_candles(pd.concat(frames, ignore_index=True))
    resample_rule = interval_config["resample_rule"]
    if resample_rule:
        result = _resample_ohlcv(result, resample_rule)

    if result.empty:
        raise DataLoadingError("Данные MOEX были загружены, но после обработки не осталось валидных свечей.")

    result.to_csv(cache_path, index=False)
    result.attrs["source"] = "MOEX ISS"
    return result


def load_market_candles(
    ticker: str,
    interval_label: str,
    start_date: dt.date | str,
    end_date: dt.date | str,
    data_source: str = "Kaggle + MOEX",
    use_cache: bool = True,
    force_reload: bool = False,
) -> pd.DataFrame:
    """Load candles from Kaggle/local data first and fill the missing tail with MOEX."""

    ticker = ticker.upper().strip()
    start = _date_to_string(start_date)
    end = _date_to_string(end_date)
    start_as_date = _date_to_date(start_date)
    end_as_date = _date_to_date(end_date)
    requested_days = (end_as_date - start_as_date).days + 1
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if data_source == "MOEX ISS":
        exact_cache = _cache_path(ticker, interval_label, start, end)
        if (
            interval_label != "1 день"
            and requested_days > MAX_INTRADAY_MOEX_DAYS
            and not (use_cache and exact_cache.exists() and not force_reload)
        ):
            raise DataLoadingError(
                f"Для интервала {interval_label} прямой запрос MOEX ограничен "
                f"{MAX_INTRADAY_MOEX_DAYS} днями. Для 5 лет используйте локальный "
                "интрадей-датасет Kaggle и режим Kaggle + MOEX."
            )
        candles = fetch_moex_candles(
            ticker=ticker,
            interval_label=interval_label,
            start_date=start_as_date,
            end_date=end_as_date,
            use_cache=use_cache,
            force_reload=force_reload,
        )
        candles["DataSource"] = "MOEX ISS"
        candles.attrs["source"] = "MOEX ISS"
        return candles

    if data_source == "Kaggle/local only":
        local = load_local_candles(ticker, interval_label, start_as_date, end_as_date)
        if local.empty:
            raise DataLoadingError(
                f"В папке {KAGGLE_DATA_DIR} нет подходящих локальных данных для {ticker} / {interval_label}."
            )
        return local

    hybrid_cache = _combined_cache_path(ticker, interval_label, start, end)
    local = load_local_candles(ticker, interval_label, start_as_date, end_as_date)
    if local.empty and use_cache and hybrid_cache.exists() and not force_reload:
        cached = _read_cache(hybrid_cache)
        cached.attrs["source"] = "Kaggle + MOEX cache"
        return cached

    frames: list[pd.DataFrame] = []
    if not local.empty:
        frames.append(local)

    moex_start = start_as_date
    if not local.empty:
        last_local_date = local["DateTime"].max().date()
        moex_start = max(start_as_date, last_local_date + dt.timedelta(days=1))

    if moex_start <= end_as_date:
        missing_days = (end_as_date - moex_start).days + 1
        if interval_label != "1 день" and missing_days > MAX_INTRADAY_MOEX_DAYS:
            raise DataLoadingError(
                f"Недостающий интрадей-период для MOEX составляет {missing_days} дней. "
                f"Это слишком много для стабильной загрузки через ISS. Положите "
                f"5-летний интрадей-датасет в {KAGGLE_DATA_DIR} или выберите интервал 1 день."
            )
        try:
            moex = fetch_moex_candles(
                ticker=ticker,
                interval_label=interval_label,
                start_date=moex_start,
                end_date=end_as_date,
                use_cache=use_cache,
                force_reload=force_reload,
            )
            moex["DataSource"] = "MOEX ISS"
            frames.append(moex)
        except DataLoadingError:
            if not frames:
                raise

    if not frames:
        raise DataLoadingError(
            f"Не удалось получить данные для {ticker}: нет локального Kaggle-файла и MOEX не вернул свечи."
        )

    result = _normalize_candles(pd.concat(frames, ignore_index=True))
    if "DataSource" in pd.concat(frames, ignore_index=True).columns:
        source_frame = pd.concat(frames, ignore_index=True)
        source_frame["DateTime"] = pd.to_datetime(source_frame["DateTime"], errors="coerce")
        source_frame = source_frame.dropna(subset=["DateTime"])
        source_frame = source_frame.drop_duplicates(subset=["DateTime"], keep="last")
        result = result.merge(source_frame[["DateTime", "DataSource"]], on="DateTime", how="left")
        result["DataSource"] = result["DataSource"].fillna("Unknown")

    if local.empty:
        result.attrs["source"] = "MOEX ISS"
    elif moex_start <= end_as_date and len(frames) > 1:
        result.attrs["source"] = "Kaggle/local + MOEX ISS"
    else:
        result.attrs["source"] = "Kaggle/local"

    result.to_csv(hybrid_cache, index=False)
    return result
