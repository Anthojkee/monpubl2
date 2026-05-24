"""Standalone candle-cache builder.

Invoked by `binance_data.load_candles_cached` as a subprocess whenever
the requested cache parquet does not yet exist. Building 1m candles from
multi-GB aggTrades parquet (e.g. BTC 2021 month ≈ 38M trades / 900 MB
DataFrame) can transiently allocate >2 GB of RAM during the
groupby/concat phase. Running this in a child process means the kernel
OOM-killer (if it fires) only kills the child — the FastAPI parent stays
up.

Usage::

    python -m app.backtest._candles_builder <SYMBOL> <START> <END> <TF>

Writes the cache parquet at the standard cache path. Exits 0 on success
(prints "<rows>"), non-zero on failure (stderr contains the error).
"""

from __future__ import annotations

import gc
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from app.backtest import binance_data


def _make_oom_first_victim() -> None:
    """Tell the Linux OOM-killer to pick *this* process before any other.

    Without this, when the candle builder's resample step transiently
    allocates 2-3 GB on big symbols (BTC/ETH 1m), the kernel can pick
    the parent uvicorn instead — taking the whole API down. Writing the
    maximum score (1000) makes us the first kill candidate; if memory
    ever gets tight, only this short-lived child dies and the parent
    keeps serving requests (it just sees a non-zero rc and logs).
    """
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except Exception:
        # Not Linux, no /proc, or no permission — best-effort hint only.
        pass


_make_oom_first_victim()


def _read_trade_batches(path: Path, batch_size: int = 500_000):
    """Yield bounded pandas chunks from a monthly aggTrades parquet."""
    try:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(
            batch_size=batch_size,
            columns=["price", "qty", "timestamp"],
        ):
            df = batch.to_pandas()
            if not df.empty:
                yield df
        return
    except Exception:
        # Fallback for unusual parquet metadata/engines. This can be heavier,
        # but keeps compatibility with old local files.
        try:
            df = pd.read_parquet(path, columns=["price", "qty", "timestamp"])
        except Exception:
            df = pd.read_parquet(path)
        if not df.empty:
            yield df


def build_one(symbol: str, start: date, end: date, timeframe: str) -> int:
    cache = binance_data._candles_cache_path(symbol, timeframe, start, end)
    cache.parent.mkdir(parents=True, exist_ok=True)

    monthly_frames: list[pd.DataFrame] = []
    for y, m in binance_data.month_iter(start, end):
        p = binance_data.parquet_path(symbol, y, m)
        if not p.exists():
            continue
        for trades_chunk in _read_trade_batches(p):
            candles_chunk = binance_data.build_candles(trades_chunk, timeframe)
            # Drop the heavy trades DataFrame ASAP so peak RAM stays bounded
            # to one parquet batch at a time.
            del trades_chunk
            gc.collect()
            if not candles_chunk.empty:
                monthly_frames.append(candles_chunk)

    if not monthly_frames:
        empty = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
        empty.to_parquet(cache)
        return 0

    df = pd.concat(monthly_frames).sort_index()
    del monthly_frames
    gc.collect()

    if df.index.has_duplicates:
        df = df.groupby(df.index).agg(
            Open=("Open", "first"),
            High=("High", "max"),
            Low=("Low", "min"),
            Close=("Close", "last"),
            Volume=("Volume", "sum"),
        )

    # Write to a .part file then rename atomically so a crash mid-write
    # never leaves a half-written cache the parent would later read.
    tmp = cache.with_suffix(cache.suffix + ".part")
    df.to_parquet(tmp)
    import os as _os
    _os.replace(tmp, cache)
    return int(len(df))


def main() -> int:
    if len(sys.argv) != 5:
        print(
            "usage: python -m app.backtest._candles_builder "
            "<SYMBOL> <START_ISO> <END_ISO> <TF>",
            file=sys.stderr,
        )
        return 2
    symbol = sys.argv[1]
    start = date.fromisoformat(sys.argv[2])
    end = date.fromisoformat(sys.argv[3])
    tf = sys.argv[4]
    rows = build_one(symbol, start, end, tf)
    print(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
