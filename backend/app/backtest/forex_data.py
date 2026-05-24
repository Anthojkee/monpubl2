"""Forex historical data loader.

The rest of the backtest code already knows how to work with cached OHLCV
parquet candles.  This module downloads Dukascopy tick files, converts them
to monthly 1m candles, and stores them in the same candle-cache shape used by
crypto:

    candles/FX_EURUSD/1m_2024-01-01_2024-01-31.parquet

Dukascopy months in the URL are zero-based (January is ``00``).
"""

from __future__ import annotations

import logging
import lzma
import math
import os
import struct
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

import httpx
import pandas as pd

log = logging.getLogger("backtest.forex_data")

BASE_URL = "https://datafeed.dukascopy.com/datafeed"

FOREX_PAIRS = [
    "EUR/USD",
    "GBP/USD",
    "USD/JPY",
    "USD/CHF",
    "AUD/USD",
    "USD/CAD",
    "NZD/USD",
    "EUR/JPY",
    "EUR/GBP",
    "GBP/JPY",
    "AUD/JPY",
    "CHF/JPY",
    "EUR/CHF",
    "EUR/AUD",
    "EUR/CAD",
    "GBP/CHF",
    "GBP/AUD",
    "CAD/JPY",
]

CANDLE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
_MONTH_CACHE_RE = r"^1m_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})\.parquet$"


def is_forex_symbol(symbol: str) -> bool:
    s = str(symbol or "").strip().upper()
    return s.startswith("FX:") or s.startswith("FX_")


def normalize_symbol(symbol: str) -> str:
    s = str(symbol or "").strip().upper().replace(" ", "")
    if s.startswith("FX:"):
        s = s[3:]
    elif s.startswith("FX_"):
        s = s[3:]
    s = s.replace("/", "").replace("-", "").replace("_", "")
    return f"FX_{s}"


def pair_code(symbol: str) -> str:
    return normalize_symbol(symbol)[3:]


def display_symbol(symbol: str) -> str:
    code = pair_code(symbol)
    if len(code) == 6:
        return f"FX:{code[:3]}/{code[3:]}"
    return f"FX:{code}"


def list_symbols() -> list[str]:
    return [display_symbol(f"FX_{p.replace('/', '')}") for p in FOREX_PAIRS]


def month_iter(start: date, end: date) -> Iterable[tuple[int, int]]:
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    if month == 12:
        end = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        end = date(year, month + 1, 1) - timedelta(days=1)
    return start, end


def month_cache_path(candles_root: Path, symbol: str, year: int, month: int) -> Path:
    start, end = month_bounds(year, month)
    return (
        candles_root
        / normalize_symbol(symbol)
        / f"1m_{start.isoformat()}_{end.isoformat()}.parquet"
    )


def have_month(candles_root: Path, symbol: str, year: int, month: int) -> bool:
    p = month_cache_path(candles_root, symbol, year, month)
    return p.exists() and p.stat().st_size > 0


def list_local_months(candles_root: Path, symbol: str) -> list[str]:
    folder = candles_root / normalize_symbol(symbol)
    if not folder.exists():
        return []
    months: list[str] = []
    import re

    rx = re.compile(_MONTH_CACHE_RE)
    for path in folder.glob("1m_*.parquet"):
        if path.stat().st_size <= 0:
            continue
        match = rx.match(path.name)
        if not match:
            continue
        try:
            start = date.fromisoformat(match.group("start"))
        except ValueError:
            continue
        months.append(f"{start.year:04d}-{start.month:02d}")
    return sorted(set(months))


def list_cached_symbols(candles_root: Path) -> list[dict]:
    if not candles_root.exists():
        return []

    out: list[dict] = []
    for folder in sorted(candles_root.iterdir()):
        if not folder.is_dir() or not folder.name.startswith("FX_"):
            continue
        months = list_local_months(candles_root, folder.name)
        if not months:
            continue
        out.append(
            {
                "symbol": folder.name,
                "display_symbol": display_symbol(folder.name),
                "source": "forex",
                "months": months,
                "first_month": months[0],
                "last_month": months[-1],
                "month_count": len(months),
            }
        )
    return out


def _price_scale(code: str) -> float:
    # Dukascopy integer prices are 1/100000 for most FX pairs and 1/1000 for
    # JPY-quoted pairs.
    return 1000.0 if code.endswith("JPY") else 100000.0


def _dukascopy_url(code: str, day: date, hour: int) -> str:
    return (
        f"{BASE_URL}/{code}/{day.year:04d}/{day.month - 1:02d}/"
        f"{day.day:02d}/{hour:02d}h_ticks.bi5"
    )


def _download_hour(
    client: httpx.Client,
    code: str,
    day: date,
    hour: int,
    job: Optional[object] = None,
) -> pd.DataFrame:
    url = _dukascopy_url(code, day, hour)
    try:
        r = client.get(url)
    except Exception as exc:  # noqa: BLE001
        log.warning("Forex hour download failed %s: %s", url, exc)
        return pd.DataFrame(columns=["timestamp", "price", "qty"])

    if r.status_code == 404:
        return pd.DataFrame(columns=["timestamp", "price", "qty"])
    try:
        r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        log.warning("Forex hour download failed %s: %s", url, exc)
        return pd.DataFrame(columns=["timestamp", "price", "qty"])

    content = r.content
    if job is not None:
        try:
            job.current_bytes += len(content)
        except Exception:
            pass
    if not content:
        return pd.DataFrame(columns=["timestamp", "price", "qty"])

    try:
        raw = lzma.decompress(content)
    except lzma.LZMAError as exc:
        log.warning("Failed to decompress %s: %s", url, exc)
        return pd.DataFrame(columns=["timestamp", "price", "qty"])

    record_size = 20
    usable = len(raw) - (len(raw) % record_size)
    if usable <= 0:
        return pd.DataFrame(columns=["timestamp", "price", "qty"])

    base_ts = datetime(day.year, day.month, day.day, hour, tzinfo=timezone.utc)
    scale = _price_scale(code)
    timestamps: list[datetime] = []
    prices: list[float] = []
    qtys: list[float] = []

    for offset_ms, ask_i, bid_i, ask_vol, bid_vol in struct.iter_unpack(
        ">IIIff", raw[:usable]
    ):
        if ask_i <= 0 or bid_i <= 0:
            continue
        price = ((float(ask_i) + float(bid_i)) / 2.0) / scale
        qty = float(ask_vol) + float(bid_vol)
        if not math.isfinite(price):
            continue
        timestamps.append(base_ts + timedelta(milliseconds=int(offset_ms)))
        prices.append(price)
        qtys.append(qty if math.isfinite(qty) and qty > 0 else 0.0)

    if not timestamps:
        return pd.DataFrame(columns=["timestamp", "price", "qty"])
    return pd.DataFrame({"timestamp": timestamps, "price": prices, "qty": qtys})


def _ticks_to_1m(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df = ticks.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["qty"] = pd.to_numeric(df["qty"], errors="coerce").fillna(0.0)
    df.dropna(subset=["timestamp", "price"], inplace=True)
    if df.empty:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    df.sort_values("timestamp", inplace=True)
    s = df.set_index("timestamp")
    ohlc = s["price"].resample("1min", label="left", closed="left").ohlc()
    vol = s["qty"].resample("1min", label="left", closed="left").sum()
    candles = ohlc.join(vol.rename("Volume"))
    candles.columns = CANDLE_COLUMNS
    candles.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    return candles


def _read_candle_cache(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to read forex candle cache %s: %s", path, exc)
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    missing = [c for c in CANDLE_COLUMNS if c not in df.columns]
    if missing:
        log.warning("Forex candle cache %s is missing %s", path, missing)
        return pd.DataFrame(columns=CANDLE_COLUMNS)
    out = df[CANDLE_COLUMNS].copy()
    out.index = pd.to_datetime(out.index, errors="coerce", utc=True)
    out = out.loc[out.index.notna()]
    out.sort_index(inplace=True)
    return out


def _write_candle_cache(path: Path, candles: pd.DataFrame) -> None:
    if candles.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    candles.to_parquet(tmp)
    os.replace(tmp, path)


def download_month(
    candles_root: Path,
    symbol: str,
    year: int,
    month: int,
    *,
    force: bool = False,
    job: Optional[object] = None,
) -> bool:
    """Download one month and cache monthly 1m OHLCV candles."""
    path = month_cache_path(candles_root, symbol, year, month)
    if path.exists() and path.stat().st_size > 0 and not force:
        return True

    code = pair_code(symbol)
    if code not in {p.replace("/", "") for p in FOREX_PAIRS}:
        log.warning("Unsupported forex pair %s", display_symbol(symbol))
        return False

    month_start, month_end = month_bounds(year, month)
    today = datetime.now(timezone.utc).date()
    if month_start > today:
        return False

    frames: list[pd.DataFrame] = []
    hours: list[tuple[date, int]] = []
    day = month_start
    while day <= min(month_end, today):
        for hour in range(24):
            hours.append((day, hour))
        day += timedelta(days=1)

    if not hours:
        return False

    timeout = httpx.Timeout(30.0, connect=10.0)
    workers = max(1, int(os.getenv("FOREX_DOWNLOAD_WORKERS", "8")))
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_download_hour, client, code, day, hour, job): (day, hour)
                for day, hour in hours
            }
            done = 0
            for future in as_completed(futures):
                done += 1
                if job is not None:
                    try:
                        job.current_month = (
                            f"{year:04d}-{month:02d} {done}/{len(hours)} hours"
                        )
                    except Exception:
                        pass
                try:
                    hour_df = future.result()
                except Exception as exc:  # noqa: BLE001
                    day, hour = futures[future]
                    log.warning(
                        "Forex hour task failed %s %s %02d: %s",
                        code,
                        day,
                        hour,
                        exc,
                    )
                    continue
                if not hour_df.empty:
                    frames.append(hour_df)

    if not frames:
        return False

    ticks = pd.concat(frames, ignore_index=True)
    candles = _ticks_to_1m(ticks)
    if candles.empty:
        return False

    _write_candle_cache(path, candles)
    log.info("Saved forex 1m candles %s (%d rows)", path, len(candles))
    return True


def load_1m_range(
    candles_root: Path,
    symbol: str,
    start: date,
    end: date,
    *,
    auto_download: bool = True,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for y, m in month_iter(start, end):
        if auto_download and not have_month(candles_root, symbol, y, m):
            download_month(candles_root, symbol, y, m)
        path = month_cache_path(candles_root, symbol, y, m)
        if path.exists() and path.stat().st_size > 0:
            df = _read_candle_cache(path)
            if not df.empty:
                frames.append(df)

    if not frames:
        return pd.DataFrame(columns=CANDLE_COLUMNS)

    combined = pd.concat(frames).sort_index()
    if combined.index.has_duplicates:
        combined = combined.groupby(combined.index).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )

    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    return combined.loc[(combined.index >= start_ts) & (combined.index < end_ts)].copy()


def has_start_coverage(
    df: pd.DataFrame,
    start: date,
    timeframe_seconds: int,
) -> bool:
    if df.empty:
        return False
    start_ts = pd.Timestamp(start, tz="UTC")
    first = pd.Timestamp(df.index.min())
    if first.tzinfo is None:
        first = first.tz_localize("UTC")
    else:
        first = first.tz_convert("UTC")
    tolerance = max(timeframe_seconds * 2, 3 * 24 * 60 * 60)
    return first <= start_ts + pd.Timedelta(seconds=tolerance)


def has_end_coverage(
    df: pd.DataFrame,
    end: date,
    timeframe_seconds: int,
) -> bool:
    if df.empty:
        return False
    end_ts = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    last = pd.Timestamp(df.index.max())
    if last.tzinfo is None:
        last = last.tz_localize("UTC")
    else:
        last = last.tz_convert("UTC")
    tolerance = max(timeframe_seconds * 2, 3 * 24 * 60 * 60)
    return last >= end_ts - pd.Timedelta(seconds=tolerance)
