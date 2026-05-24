"""Standalone CSV→parquet parser for Binance aggTrades months.

Run as a subprocess so the heavy pandas/pyarrow work is isolated from the
FastAPI process: if the kernel OOM-kills the worker, uvicorn keeps running
and the parent simply marks the month as failed.

Usage:
    python -m app.backtest._aggtrade_parser <zip_path> <parquet_path>

Exits 0 on success, non-zero on any error.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _make_oom_first_victim() -> None:
    """Mark this process as the OOM-killer's preferred victim so a memory
    spike during CSV→parquet conversion never takes down the parent
    uvicorn. See _candles_builder for full rationale.
    """
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except Exception:
        pass


_make_oom_first_victim()


_HEADER_RENAME = {
    "agg_trade_id": "agg_trade_id",
    "aggTradeId": "agg_trade_id",
    "price": "price",
    "quantity": "qty",
    "qty": "qty",
    "first_trade_id": "first_trade_id",
    "firstTradeId": "first_trade_id",
    "last_trade_id": "last_trade_id",
    "lastTradeId": "last_trade_id",
    "transact_time": "timestamp",
    "transactTime": "timestamp",
    "timestamp": "timestamp",
    "is_buyer_maker": "is_buyer_maker",
    "isBuyerMaker": "is_buyer_maker",
    "is_best_match": "is_best_match",
    "isBestMatch": "is_best_match",
}

_CSV_COLUMNS = [
    "agg_trade_id",
    "price",
    "qty",
    "first_trade_id",
    "last_trade_id",
    "timestamp",
    "is_buyer_maker",
    "is_best_match",
]

# Read 2M rows at a time (~50 MB DataFrame). Caps peak memory regardless of
# how many trades the month has.
_CSV_CHUNK_ROWS = 2_000_000


def parse_zip_to_parquet(zip_path: Path, parquet_path: Path) -> int:
    """Stream-decompress the zip's CSV and write parquet in chunks."""
    with zipfile.ZipFile(zip_path) as zf:
        name = zf.namelist()[0]
        csv_tmp = zip_path.with_suffix(".csv")
        try:
            with zf.open(name) as src, open(csv_tmp, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)

            with open(csv_tmp, "rb") as f:
                first_line = f.readline()
            has_header = (
                b"price" in first_line.lower()
                or b"agg_trade_id" in first_line.lower()
            )

            reader = pd.read_csv(
                csv_tmp,
                header=0 if has_header else None,
                names=_CSV_COLUMNS if not has_header else None,
                dtype={
                    "price": "float64",
                    "qty": "float64",
                    "timestamp": "int64",
                },
                usecols=lambda c: True,
                chunksize=_CSV_CHUNK_ROWS,
            )

            writer = None
            total_rows = 0
            try:
                for chunk_df in reader:
                    if has_header:
                        chunk_df = chunk_df.rename(
                            columns={
                                k: v
                                for k, v in _HEADER_RENAME.items()
                                if k in chunk_df.columns
                            }
                        )
                    chunk_df = chunk_df[["price", "qty", "timestamp"]]
                    chunk_df["timestamp"] = pd.to_datetime(
                        chunk_df["timestamp"], unit="ms", utc=True
                    )
                    table = pa.Table.from_pandas(chunk_df, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(parquet_path, table.schema)
                    writer.write_table(table)
                    total_rows += len(chunk_df)
                    del chunk_df, table
            finally:
                if writer is not None:
                    writer.close()
            return total_rows
        finally:
            try:
                csv_tmp.unlink()
            except OSError:
                pass


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: aggtrade_parser <zip> <parquet>", file=sys.stderr)
        return 2
    zip_path = Path(sys.argv[1])
    parquet_path = Path(sys.argv[2])
    rows = parse_zip_to_parquet(zip_path, parquet_path)
    print(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
