"""
Binance public-data downloader for monthly aggTrades.

Source: https://data.binance.vision/data/spot/monthly/aggTrades/{SYMBOL}/...
Each archive is a CSV (no header in older months, header in newer) with columns:
    a (aggTradeId), p (price), q (qty), f, l, T (timestamp ms), m (isBuyerMaker), M

We cache each month as a Parquet file under DATA_ROOT / aggTrades / SYMBOL / YYYY-MM.parquet
to avoid re-downloading and to read the trades back fast.

Candles are built on-the-fly by resampling the trades.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Iterable, List, Optional

import httpx
import pandas as pd

from app.backtest import forex_data

log = logging.getLogger("backtest.binance_data")

# Global throttle: only ONE month is decompressed/parsed at a time across
# all jobs. A single month already costs ~1-2 GB of transient RAM (zip on
# disk + extracted CSV on disk + DataFrame in RAM); two in parallel were
# enough to push the Docker VM into swap and freeze the asyncio loop.
# HTTP downloads still run in parallel because the actual heavy work waits
# on this semaphore inside ``download_month``.
_DOWNLOAD_SEMAPHORE = threading.Semaphore(1)

DATA_ROOT = Path("/app/data/binance")
AGG_TRADES_ROOT = DATA_ROOT / "aggTrades"
KLINES_ROOT = DATA_ROOT / "klines"
RUNS_ROOT = DATA_ROOT / "runs"

BASE_URL = "https://data.binance.vision/data/spot/monthly/aggTrades"


def normalize_symbol(symbol: str) -> str:
    """Convert ccxt 'BTC/USDT' or 'BTCUSDT' -> 'BTCUSDT'."""
    if forex_data.is_forex_symbol(symbol):
        return forex_data.normalize_symbol(symbol)
    return symbol.replace("/", "").upper()


def list_forex_symbols() -> List[str]:
    return forex_data.list_symbols()


def month_iter(start: date, end: date) -> Iterable[tuple[int, int]]:
    """Yield (year, month) tuples inclusive between start and end."""
    y, m = start.year, start.month
    while (y, m) <= (end.year, end.month):
        yield y, m
        m += 1
        if m > 12:
            m = 1
            y += 1


def parquet_path(symbol: str, year: int, month: int) -> Path:
    return AGG_TRADES_ROOT / normalize_symbol(symbol) / f"{year:04d}-{month:02d}.parquet"


def have_month(symbol: str, year: int, month: int) -> bool:
    if forex_data.is_forex_symbol(symbol):
        return forex_data.have_month(CANDLES_ROOT, symbol, year, month)
    p = parquet_path(symbol, year, month)
    return p.exists() and p.stat().st_size > 0


def list_local_months(symbol: str) -> List[str]:
    if forex_data.is_forex_symbol(symbol):
        return forex_data.list_local_months(CANDLES_ROOT, symbol)
    folder = AGG_TRADES_ROOT / normalize_symbol(symbol)
    if not folder.exists():
        return []
    return sorted(p.stem for p in folder.glob("*.parquet"))


def list_cached_symbols() -> List[dict]:
    """List every locally-cached symbol along with its available months."""
    out = []
    if AGG_TRADES_ROOT.exists():
        for folder in sorted(AGG_TRADES_ROOT.iterdir()):
            if not folder.is_dir():
                continue
            months = sorted(p.stem for p in folder.glob("*.parquet") if p.stat().st_size > 0)
            if not months:
                continue
            out.append(
                {
                    "symbol": folder.name,
                    "source": "binance",
                    "months": months,
                    "first_month": months[0],
                    "last_month": months[-1],
                    "month_count": len(months),
                }
            )
    out.extend(forex_data.list_cached_symbols(CANDLES_ROOT))
    return out


@dataclass
class DownloadJob:
    """In-memory progress tracker for a download job."""

    job_id: str
    symbol: str
    months_total: int
    months_done: int = 0
    months_skipped: int = 0
    failed: List[str] = field(default_factory=list)
    status: str = "running"  # running | done | error
    error: Optional[str] = None
    # Currently active download (None when between months / finished).
    current_month: Optional[str] = None
    current_bytes: int = 0
    current_total_bytes: int = 0
    # Cumulative bytes downloaded across all completed months.
    total_bytes: int = 0

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "symbol": self.symbol,
            "months_total": self.months_total,
            "months_done": self.months_done,
            "months_skipped": self.months_skipped,
            "failed": self.failed,
            "status": self.status,
            "error": self.error,
            "current_month": self.current_month,
            "current_bytes": self.current_bytes,
            "current_total_bytes": self.current_total_bytes,
            "total_bytes": self.total_bytes,
        }


def _stream_zip_to_disk(
    symbol: str,
    year: int,
    month: int,
    dst: Path,
    job: Optional["DownloadJob"] = None,
) -> bool:
    """Stream the monthly zip directly to ``dst`` on disk. Returns False on 404."""
    sym = normalize_symbol(symbol)
    url = f"{BASE_URL}/{sym}/{sym}-aggTrades-{year:04d}-{month:02d}.zip"
    log.info("Downloading %s", url)
    try:
        with httpx.Client(
            timeout=httpx.Timeout(120.0, connect=10.0), follow_redirects=True
        ) as client:
            with client.stream("GET", url) as r:
                if r.status_code == 404:
                    log.warning("Not found on Binance: %s", url)
                    return False
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", "0") or 0)
                if job is not None:
                    job.current_total_bytes = total
                    job.current_bytes = 0
                written = 0
                next_report = 0
                with open(dst, "wb") as fout:
                    for chunk in r.iter_bytes(chunk_size=256 * 1024):
                        if not chunk:
                            continue
                        fout.write(chunk)
                        written += len(chunk)
                        # Throttle progress updates to ~every 1 MB to avoid
                        # pegging the GIL on a tight loop of attribute writes.
                        if job is not None and written >= next_report:
                            job.current_bytes = written
                            next_report = written + 1_048_576
                if job is not None:
                    job.current_bytes = written
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("Download failed %s: %s", url, exc)
        raise


def download_month(
    symbol: str,
    year: int,
    month: int,
    force: bool = False,
    job: Optional["DownloadJob"] = None,
) -> bool:
    """Download a single month's aggTrades. Returns True if file is now on disk."""
    if forex_data.is_forex_symbol(symbol):
        return forex_data.download_month(
            CANDLES_ROOT,
            symbol,
            year,
            month,
            force=force,
            job=job,
        )

    p = parquet_path(symbol, year, month)
    if p.exists() and not force:
        return True

    p.parent.mkdir(parents=True, exist_ok=True)
    # Stream the zip to a temp file on disk so we never hold the whole archive
    # (often 500-700 MB) plus its decompressed CSV (~2 GB) in RAM at once.
    tmp_dir = p.parent
    fd, tmp_zip_name = tempfile.mkstemp(
        prefix=f".{p.stem}-", suffix=".zip", dir=tmp_dir
    )
    tmp_zip = Path(tmp_zip_name)
    os.close(fd)
    # Write parquet to a tmp sibling first, then atomically rename. That way
    # an OOM-kill mid-write can't leave a half-written parquet on disk that
    # would fool ``have_month`` next run.
    tmp_parquet = p.with_suffix(p.suffix + ".part")

    try:
        ok = _stream_zip_to_disk(symbol, year, month, tmp_zip, job=job)
        if not ok:
            return False
        # Run the heavy pandas/pyarrow work in an isolated subprocess. If the
        # kernel OOM-kills it (multi-GB month + tight Docker VM memory), only
        # the child dies — uvicorn / FastAPI keep serving requests.
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.backtest._aggtrade_parser",
                str(tmp_zip),
                str(tmp_parquet),
            ],
            capture_output=True,
            text=True,
            timeout=900,  # 15 min hard cap per month
            check=False,
        )
        if proc.returncode != 0:
            log.error(
                "Parser subprocess failed for %s %04d-%02d (rc=%s): %s",
                symbol,
                year,
                month,
                proc.returncode,
                (proc.stderr or "").strip()[-500:],
            )
            return False
        rows_str = (proc.stdout or "0").strip().splitlines()[-1] if proc.stdout else "0"
        try:
            rows = int(rows_str)
        except ValueError:
            rows = 0
        os.replace(tmp_parquet, p)
        log.info("Saved %s (%d rows)", p, rows)
        return True
    finally:
        for leftover in (tmp_zip, tmp_parquet):
            try:
                leftover.unlink()
            except OSError:
                pass


def run_download_job(job: DownloadJob, start: date, end: date) -> None:
    try:
        for y, m in month_iter(start, end):
            if have_month(job.symbol, y, m):
                job.months_skipped += 1
                continue
            month_label = f"{y:04d}-{m:02d}"
            job.current_month = month_label
            job.current_bytes = 0
            job.current_total_bytes = 0
            try:
                with _DOWNLOAD_SEMAPHORE:
                    ok = download_month(job.symbol, y, m, job=job)
                if ok:
                    job.months_done += 1
                    job.total_bytes += job.current_bytes
                else:
                    # 404 from Binance — symbol wasn't listed yet that month.
                    # Treat as "skipped" rather than "failed" so it doesn't
                    # scare the user red.
                    job.months_skipped += 1
            except BaseException as exc:  # noqa: BLE001
                # Catch BaseException (incl. MemoryError, KeyboardInterrupt
                # bubbling from a child) so a single bad month NEVER kills
                # the worker thread. Log the failure and keep going with the
                # next month.
                log.exception(
                    "Download crashed for %s %s — continuing with next month",
                    job.symbol,
                    month_label,
                )
                job.failed.append(f"{month_label} ({exc})")
        job.current_month = None
        job.current_bytes = 0
        job.current_total_bytes = 0
        job.status = "done"
    except BaseException as exc:  # noqa: BLE001
        log.exception("Download job %s aborted", job.job_id)
        job.status = "error"
        job.error = str(exc)


# ---------------------------------------------------------------------------- #
# Candle building.
# ---------------------------------------------------------------------------- #
TIMEFRAME_TO_PANDAS = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1D",
    "1w": "1W",
}


def load_trades(symbol: str, start: date, end: date) -> pd.DataFrame:
    """Concatenate all locally cached aggTrades parquet files for the range."""
    if forex_data.is_forex_symbol(symbol):
        candles = load_candles_cached(symbol, start, end, "1m")
        if candles.empty:
            return pd.DataFrame(columns=["price", "qty", "timestamp"])
        return pd.DataFrame(
            {
                "timestamp": candles.index,
                "price": candles["Close"].to_numpy(),
                "qty": candles["Volume"].to_numpy(),
            }
        )

    frames = []
    for y, m in month_iter(start, end):
        p = parquet_path(symbol, y, m)
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        return pd.DataFrame(columns=["price", "qty", "timestamp"])
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = _normalize_timestamp_series(df["timestamp"])
    df.dropna(subset=["timestamp", "price", "qty"], inplace=True)
    df.sort_values("timestamp", inplace=True)
    return df


def build_candles(trades: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Resample trades into OHLCV candles."""
    if trades.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    rule = TIMEFRAME_TO_PANDAS.get(timeframe)
    if rule is None:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    trades = trades.copy()
    trades["timestamp"] = _normalize_timestamp_series(trades["timestamp"])
    trades.dropna(subset=["timestamp", "price", "qty"], inplace=True)
    if trades.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    trades.sort_values("timestamp", inplace=True)

    s = trades.set_index("timestamp")
    ohlc = s["price"].resample(rule, label="left", closed="left").ohlc()
    vol = s["qty"].resample(rule, label="left", closed="left").sum()
    df = ohlc.join(vol.rename("Volume"))
    df.columns = ["Open", "High", "Low", "Close", "Volume"]
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    return df


# ---------------------------------------------------------------------------- #
# Cached OHLC candles (avoid re-resampling 1+ GB of agg trades on every run).
# ---------------------------------------------------------------------------- #

CANDLES_ROOT = DATA_ROOT / "candles"
CANDLE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
_CANDLE_CACHE_RE = re.compile(
    r"^(?P<tf>.+)_(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})\.parquet$"
)
_TIMEFRAME_SECONDS = {
    "1m": 60,
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
    "1d": 24 * 60 * 60,
    "1w": 7 * 24 * 60 * 60,
}


def _candles_cache_path(symbol: str, timeframe: str, start: date, end: date) -> Path:
    return (
        CANDLES_ROOT
        / normalize_symbol(symbol)
        / f"{timeframe}_{start.isoformat()}_{end.isoformat()}.parquet"
    )


def _empty_candles() -> pd.DataFrame:
    return pd.DataFrame(columns=CANDLE_COLUMNS)


def _infer_epoch_unit(values) -> Optional[str]:
    """Infer timestamp unit from integer magnitude.

    Some older local parquet files store Binance millisecond timestamps as
    timestamp[ms] even though the physical values are actually microseconds.
    Pandas then renders years like 57056. Use the raw integer magnitude instead
    of trusting the parquet logical unit.
    """
    try:
        s = pd.Series(values).dropna()
        if s.empty:
            return None
        numeric = pd.to_numeric(s, errors="coerce").dropna()
        if numeric.empty:
            return None
        magnitude = float(numeric.abs().median())
    except Exception:
        return None

    if magnitude >= 1e17:
        return "ns"
    if magnitude >= 1e14:
        return "us"
    if magnitude >= 1e11:
        return "ms"
    if magnitude >= 1e8:
        return "s"
    return None


def _raw_datetime_ints(values) -> Optional[pd.Series]:
    try:
        if isinstance(values, pd.Series) and pd.api.types.is_datetime64_any_dtype(
            values
        ):
            return pd.Series(values.array.asi8, index=values.index)
        if isinstance(values, pd.DatetimeIndex):
            return pd.Series(values.asi8)
    except Exception:
        return None
    return None


def _normalize_timestamp_series(values) -> pd.Series:
    """Return UTC timestamps from numeric/string/datetime-like values."""
    index = values.index if isinstance(values, pd.Series) else None

    raw_ints = _raw_datetime_ints(values)
    if raw_ints is not None:
        raw_ints = raw_ints.where(raw_ints != pd.NaT.value)
        unit = _infer_epoch_unit(raw_ints)
        if unit is not None:
            return pd.Series(
                pd.to_datetime(raw_ints, unit=unit, errors="coerce", utc=True),
                index=index,
            )

    unit = _infer_epoch_unit(values)
    if unit is not None:
        numeric = pd.to_numeric(pd.Series(values, index=index), errors="coerce")
        return pd.Series(
            pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True),
            index=index,
        )

    return pd.Series(pd.to_datetime(values, errors="coerce", utc=True), index=index)


def _normalize_candle_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return _empty_candles()
    missing = [c for c in CANDLE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"candle cache missing columns: {', '.join(missing)}")

    out = df[CANDLE_COLUMNS].copy()
    ts = _normalize_timestamp_series(pd.Series(out.index))
    ok = ts.notna().to_numpy()
    out = out.loc[ok]
    out.index = pd.DatetimeIndex(ts.loc[ok], name=df.index.name or "timestamp")
    out.sort_index(inplace=True)

    if out.index.has_duplicates:
        out = out.groupby(out.index).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )
    return out


def _slice_candles(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    if df.empty:
        return _empty_candles()
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    mask = (idx >= start_ts) & (idx < end_ts)
    return df.loc[mask].copy()


def _slice_datetime_index(
    idx: pd.DatetimeIndex,
    start: date,
    end: date,
) -> pd.DatetimeIndex:
    if len(idx) == 0:
        return pd.DatetimeIndex([], name=idx.name)
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    if idx.tz is None:
        cmp_idx = idx.tz_localize("UTC")
    else:
        cmp_idx = idx.tz_convert("UTC")
    mask = (cmp_idx >= start_ts) & (cmp_idx < end_ts)
    return pd.DatetimeIndex(idx[mask], name=idx.name)


def _resample_candle_frame(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    rule = TIMEFRAME_TO_PANDAS.get(timeframe)
    if rule is None or df.empty:
        return _empty_candles()

    out = df.resample(rule, label="left", closed="left").agg(
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
    )
    out.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)
    return out


def _write_candle_cache(path: Path, df: pd.DataFrame) -> None:
    try:
        if df.empty:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        df.to_parquet(tmp)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to write candle cache %s: %s", path, exc)


def _expected_candle_rows(start: date, end: date, timeframe: str) -> Optional[int]:
    step = _TIMEFRAME_SECONDS.get(timeframe)
    if step is None:
        return None
    span = (pd.Timestamp(end + timedelta(days=1)) - pd.Timestamp(start)).total_seconds()
    return int(span // step) + 8


def _parquet_num_rows(path: Path) -> Optional[int]:
    try:
        import pyarrow.parquet as pq

        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:
        return None


def _is_overdense_cache_path(
    path: Path,
    start: date,
    end: date,
    timeframe: str,
) -> bool:
    rows = _parquet_num_rows(path)
    expected = _expected_candle_rows(start, end, timeframe)
    return bool(rows is not None and expected is not None and rows > expected * 2)


def _is_sparse_cache_path(
    path: Path,
    start: date,
    end: date,
    timeframe: str,
) -> bool:
    rows = _parquet_num_rows(path)
    expected = _expected_candle_rows(start, end, timeframe)
    return bool(rows is not None and expected is not None and rows < expected * 0.35)


def _has_start_coverage(df: pd.DataFrame, start: date, timeframe: str) -> bool:
    if df.empty:
        return False
    step = _TIMEFRAME_SECONDS.get(timeframe, 24 * 60 * 60)
    start_ts = pd.Timestamp(start, tz="UTC")
    first = df.index.min()
    if first.tz is None:
        first = first.tz_localize("UTC")
    else:
        first = first.tz_convert("UTC")
    return first <= start_ts + pd.Timedelta(seconds=step * 2)


def _has_end_coverage(df: pd.DataFrame, end: date, timeframe: str) -> bool:
    if df.empty:
        return False
    step = _TIMEFRAME_SECONDS.get(timeframe, 24 * 60 * 60)
    # _slice_candles treats end as an inclusive date and cuts at next midnight.
    end_ts = pd.Timestamp(end + timedelta(days=1), tz="UTC")
    last = df.index.max()
    if last.tz is None:
        last = last.tz_localize("UTC")
    else:
        last = last.tz_convert("UTC")
    return last >= end_ts - pd.Timedelta(seconds=step * 2)


def _has_range_coverage(
    df: pd.DataFrame,
    start: date,
    end: date,
    timeframe: str,
) -> bool:
    return _has_start_coverage(df, start, timeframe) and _has_end_coverage(
        df, end, timeframe
    )


def _has_market_start_coverage(
    symbol: str,
    df: pd.DataFrame,
    start: date,
    timeframe: str,
) -> bool:
    if forex_data.is_forex_symbol(symbol):
        step = _TIMEFRAME_SECONDS.get(timeframe, 24 * 60 * 60)
        return forex_data.has_start_coverage(df, start, step)
    return _has_start_coverage(df, start, timeframe)


def _has_market_end_coverage(
    symbol: str,
    df: pd.DataFrame,
    end: date,
    timeframe: str,
) -> bool:
    if forex_data.is_forex_symbol(symbol):
        step = _TIMEFRAME_SECONDS.get(timeframe, 24 * 60 * 60)
        return forex_data.has_end_coverage(df, end, step)
    return _has_end_coverage(df, end, timeframe)


def _has_market_range_coverage(
    symbol: str,
    df: pd.DataFrame,
    start: date,
    end: date,
    timeframe: str,
) -> bool:
    return _has_market_start_coverage(
        symbol, df, start, timeframe
    ) and _has_market_end_coverage(symbol, df, end, timeframe)


def _read_candle_cache(
    path: Path,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DataFrame:
    try:
        df = _normalize_candle_frame(pd.read_parquet(path))
        sliced = _slice_candles(df, start, end)
        if sliced.empty:
            return _empty_candles()

        expected = _expected_candle_rows(start, end, timeframe)
        if expected is not None and len(sliced) > expected * 2:
            repaired_full = _resample_candle_frame(df, timeframe)
            repaired = _slice_candles(
                repaired_full,
                start,
                end,
            )
            if not repaired.empty and len(repaired) <= expected * 2:
                repaired.attrs["repaired_cache"] = True
                _write_candle_cache(path, repaired_full)
                log.warning(
                    "Repaired over-dense candle cache %s by resampling %d rows "
                    "to %d %s candles for %s..%s",
                    path,
                    len(sliced),
                    len(repaired),
                    timeframe,
                    start,
                    end,
                )
                return repaired

            log.warning(
                "Ignoring invalid candle cache %s: %d rows for %s..%s %s "
                "(expected about %d)",
                path,
                len(sliced),
                start,
                end,
                timeframe,
                expected,
            )
            return _empty_candles()
        return sliced
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to read candle cache %s: %s", path, exc)
        return _empty_candles()


def _parse_candle_cache_path(path: Path) -> Optional[tuple[str, date, date]]:
    m = _CANDLE_CACHE_RE.match(path.name)
    if not m:
        return None
    try:
        return (
            m.group("tf"),
            date.fromisoformat(m.group("start")),
            date.fromisoformat(m.group("end")),
        )
    except ValueError:
        return None


def _select_cache_cover(
    candidates: list[tuple[date, date, Path]],
    start: date,
    end: date,
    timeframe: str,
) -> list[tuple[date, date, Path]]:
    """Pick a small non-overdense set of cache files covering start..end."""
    usable = [
        row
        for row in candidates
        if not _is_overdense_cache_path(row[2], row[0], row[1], timeframe)
        and not _is_sparse_cache_path(row[2], row[0], row[1], timeframe)
    ]
    if not usable:
        return []

    selected: list[tuple[date, date, Path]] = []
    cur = start
    while cur <= end:
        eligible = [row for row in usable if row[0] <= cur <= row[1]]
        if not eligible:
            return []

        def _score(row: tuple[date, date, Path]) -> tuple[date, int, date]:
            rows = _parquet_num_rows(row[2])
            # Farthest coverage first; for ties prefer the smaller parquet
            # because duplicate old caches are often mislabeled dense data.
            return (row[1], -(rows if rows is not None else 10**18), -row[0].toordinal())

        best = max(eligible, key=_score)
        selected.append(best)
        cur = best[1] + timedelta(days=1)

        if best[1] >= end:
            return selected

    return selected


def _read_candle_cache_times(
    path: Path,
    start: date,
    end: date,
) -> pd.DatetimeIndex:
    try:
        # Pandas preserves the parquet index when columns=[] is requested.
        # This avoids loading OHLCV columns for quiet-mode subtick counts.
        raw = pd.read_parquet(path, columns=[])
        ts = _normalize_timestamp_series(pd.Series(raw.index))
        ts = ts.loc[ts.notna()]
        if ts.empty:
            return pd.DatetimeIndex([])
        idx = pd.DatetimeIndex(ts, name=raw.index.name or "timestamp")
        idx = idx.sort_values()
        if idx.has_duplicates:
            idx = idx.drop_duplicates()
        return _slice_datetime_index(idx, start, end)
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to read candle-cache timestamps %s: %s", path, exc)
        return pd.DatetimeIndex([])


def _load_from_existing_candle_caches(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DataFrame:
    folder = CANDLES_ROOT / normalize_symbol(symbol)
    if not folder.exists():
        return _empty_candles()

    candidates: list[tuple[date, date, Path]] = []
    for path in folder.glob(f"{timeframe}_*.parquet"):
        parsed = _parse_candle_cache_path(path)
        if parsed is None:
            continue
        tf, cache_start, cache_end = parsed
        if tf != timeframe:
            continue
        if cache_end < start or cache_start > end:
            continue
        if path.stat().st_size <= 0:
            continue
        candidates.append((cache_start, cache_end, path))

    if not candidates:
        return _empty_candles()

    covering = [
        row
        for row in candidates
        if row[0] <= start
        and row[1] >= end
        and not _is_overdense_cache_path(row[2], row[0], row[1], timeframe)
        and not _is_sparse_cache_path(row[2], row[0], row[1], timeframe)
    ]
    covering.sort(key=lambda row: ((row[1] - row[0]).days, row[0]))
    for _, _, path in covering:
        df = _read_candle_cache(path, start, end, timeframe)
        if not df.empty and _has_market_range_coverage(
            symbol, df, start, end, timeframe
        ):
            log.info(
                "Using existing covering candle cache %s for %s %s %s..%s",
                path,
                symbol,
                timeframe,
                start,
                end,
            )
            return df

    selected = _select_cache_cover(candidates, start, end, timeframe)
    if not selected:
        return _empty_candles()
    candidates_to_read = selected

    frames = []
    for _, _, path in candidates_to_read:
        df = _read_candle_cache(path, start, end, timeframe)
        if not df.empty:
            frames.append(df)

    if not frames:
        return _empty_candles()

    combined = pd.concat(frames).sort_index()
    if combined.index.has_duplicates:
        combined = combined.groupby(combined.index).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )
    expected = _expected_candle_rows(start, end, timeframe)
    if expected is not None and len(combined) > expected * 2:
        return _empty_candles()
    if not _has_market_range_coverage(symbol, combined, start, end, timeframe):
        return _empty_candles()
    log.info(
        "Using %d overlapping candle caches for %s %s %s..%s",
        len(frames),
        symbol,
        timeframe,
        start,
        end,
    )
    return combined


def _load_times_from_existing_candle_caches(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DatetimeIndex:
    folder = CANDLES_ROOT / normalize_symbol(symbol)
    if not folder.exists():
        return pd.DatetimeIndex([])

    candidates: list[tuple[date, date, Path]] = []
    for path in folder.glob(f"{timeframe}_*.parquet"):
        parsed = _parse_candle_cache_path(path)
        if parsed is None:
            continue
        tf, cache_start, cache_end = parsed
        if tf != timeframe:
            continue
        if cache_end < start or cache_start > end:
            continue
        if path.stat().st_size <= 0:
            continue
        candidates.append((cache_start, cache_end, path))

    if not candidates:
        return pd.DatetimeIndex([])

    covering = [
        row
        for row in candidates
        if row[0] <= start
        and row[1] >= end
        and not _is_overdense_cache_path(row[2], row[0], row[1], timeframe)
        and not _is_sparse_cache_path(row[2], row[0], row[1], timeframe)
    ]
    covering.sort(key=lambda row: ((row[1] - row[0]).days, row[0]))
    for _, _, path in covering:
        idx = _read_candle_cache_times(path, start, end)
        if len(idx) > 0 and _has_market_range_coverage(
            symbol, pd.DataFrame(index=idx), start, end, timeframe
        ):
            return idx

    selected = _select_cache_cover(candidates, start, end, timeframe)
    if not selected:
        return pd.DatetimeIndex([])
    candidates_to_read = selected

    pieces: list[pd.DatetimeIndex] = []
    for _, _, path in candidates_to_read:
        idx = _read_candle_cache_times(path, start, end)
        if len(idx) > 0:
            pieces.append(idx)

    if not pieces:
        return pd.DatetimeIndex([])

    combined = pieces[0].append(pieces[1:]).sort_values()
    if combined.has_duplicates:
        combined = combined.drop_duplicates()
    if not _has_market_range_coverage(
        symbol, pd.DataFrame(index=combined), start, end, timeframe
    ):
        return pd.DatetimeIndex([])
    return combined


def _load_from_1m_candle_caches(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DataFrame:
    if timeframe == "1m":
        return _empty_candles()

    minute_df = _load_from_existing_candle_caches(symbol, start, end, "1m")
    if minute_df.empty or not _has_market_range_coverage(
        symbol, minute_df, start, end, "1m"
    ):
        return _empty_candles()

    df = _slice_candles(
        _resample_candle_frame(minute_df, timeframe),
        start,
        end,
    )
    if df.empty:
        return _empty_candles()

    expected = _expected_candle_rows(start, end, timeframe)
    if expected is not None and len(df) > expected * 2:
        return _empty_candles()
    if not _has_market_range_coverage(symbol, df, start, end, timeframe):
        return _empty_candles()

    log.info(
        "Built %s %s candles for %s..%s from existing 1m candle cache",
        symbol,
        timeframe,
        start,
        end,
    )
    return df


def _month_date_ranges(start: date, end: date) -> list[tuple[date, date]]:
    ranges: list[tuple[date, date]] = []
    for y, m in month_iter(start, end):
        month_start = date(y, m, 1)
        if m == 12:
            next_month = date(y + 1, 1, 1)
        else:
            next_month = date(y, m + 1, 1)
        month_end = next_month - timedelta(days=1)
        ranges.append((max(start, month_start), min(end, month_end)))
    return ranges


def _load_candles_monthly(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for chunk_start, chunk_end in _month_date_ranges(start, end):
        df = load_candles_cached(
            symbol,
            chunk_start,
            chunk_end,
            timeframe,
            _allow_chunked=False,
        )
        if df.empty:
            if frames:
                return _empty_candles()
            continue
        if not _has_market_end_coverage(symbol, df, chunk_end, timeframe):
            return _empty_candles()
        if frames and not _has_market_start_coverage(
            symbol, df, chunk_start, timeframe
        ):
            return _empty_candles()
        frames.append(df)

    if not frames:
        return _empty_candles()

    combined = pd.concat(frames).sort_index()
    if combined.index.has_duplicates:
        combined = combined.groupby(combined.index).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )
    combined = _slice_candles(combined, start, end)
    if not _has_market_end_coverage(symbol, combined, end, timeframe):
        return _empty_candles()
    return combined


def load_candle_times_cached(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
) -> pd.DatetimeIndex:
    """Return candle timestamps while avoiding OHLCV column reads when possible."""
    cache = _candles_cache_path(symbol, timeframe, start, end)
    if cache.exists() and cache.stat().st_size > 0:
        idx = _read_candle_cache_times(cache, start, end)
        if len(idx) > 0 and _has_market_range_coverage(
            symbol, pd.DataFrame(index=idx), start, end, timeframe
        ):
            return idx

    idx = _load_times_from_existing_candle_caches(symbol, start, end, timeframe)
    if len(idx) > 0 and _has_market_range_coverage(
        symbol, pd.DataFrame(index=idx), start, end, timeframe
    ):
        return idx

    df = load_candles_cached(symbol, start, end, timeframe)
    if df.empty:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(df.index)


def load_candles_cached(
    symbol: str,
    start: date,
    end: date,
    timeframe: str,
    *,
    _allow_chunked: bool = True,
) -> pd.DataFrame:
    """Return OHLC candles from a parquet cache if present, else build & save.

    The build phase (resampling 1m candles from multi-GB aggTrades) can
    transiently allocate >2 GB of RAM and trigger the kernel OOM-killer.
    To keep the FastAPI server alive even on cache-miss with very large
    symbols (BTC 1m over multiple years), the build is delegated to an
    isolated subprocess via ``app.backtest._candles_builder``. If the
    child gets OOM-killed the parent observes a non-zero return code and
    raises — the asyncio event loop is unaffected.
    """
    cache = _candles_cache_path(symbol, timeframe, start, end)
    if cache.exists() and cache.stat().st_size > 0:
        df = _read_candle_cache(cache, start, end, timeframe)
        if not df.empty and _has_market_end_coverage(symbol, df, end, timeframe):
            if df.attrs.get("repaired_cache"):
                _write_candle_cache(cache, df)
            return df

    df = _load_from_existing_candle_caches(symbol, start, end, timeframe)
    if not df.empty and _has_market_range_coverage(
        symbol, df, start, end, timeframe
    ):
        _write_candle_cache(cache, df)
        return df

    df = _load_from_1m_candle_caches(symbol, start, end, timeframe)
    if not df.empty and _has_market_range_coverage(
        symbol, df, start, end, timeframe
    ):
        _write_candle_cache(cache, df)
        return df

    # Long full-range builds are fragile and make live/quiet preparation look
    # stuck. Build missing candle coverage month-by-month instead, then stitch
    # the exact requested range. Monthly chunks are small enough to rebuild
    # predictably and are reusable by later shard/live requests.
    if _allow_chunked and (end - start).days > 45:
        df = _load_candles_monthly(symbol, start, end, timeframe)
        if not df.empty and _has_market_end_coverage(symbol, df, end, timeframe):
            _write_candle_cache(cache, df)
            return df

    if forex_data.is_forex_symbol(symbol):
        minute_df = forex_data.load_1m_range(CANDLES_ROOT, symbol, start, end)
        if minute_df.empty:
            return _empty_candles()
        if timeframe == "1m":
            df = _slice_candles(minute_df, start, end)
        else:
            df = _slice_candles(
                _resample_candle_frame(minute_df, timeframe),
                start,
                end,
            )
        if not df.empty and _has_market_range_coverage(
            symbol, df, start, end, timeframe
        ):
            _write_candle_cache(cache, df)
            return df
        return _empty_candles()

    # Cold cache → build via subprocess so an OOM-kill in the heavy
    # resample step cannot bring down uvicorn.
    log.info(
        "Building candle cache via subprocess: %s %s %s..%s",
        symbol, timeframe, start, end,
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "app.backtest._candles_builder",
            symbol,
            start.isoformat(),
            end.isoformat(),
            timeframe,
        ],
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()[-500:]
        log.error(
            "Candle builder subprocess failed for %s %s (rc=%s): %s",
            symbol, timeframe, proc.returncode, msg,
        )
        # Fall through and return whatever's on disk (or empty) rather
        # than re-raising — callers already tolerate empty frames.
    if cache.exists() and cache.stat().st_size > 0:
        df = _read_candle_cache(cache, start, end, timeframe)
        if not df.empty and _has_market_end_coverage(symbol, df, end, timeframe):
            if df.attrs.get("repaired_cache"):
                _write_candle_cache(cache, df)
            return df
    return _empty_candles()
