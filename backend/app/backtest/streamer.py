"""
WebSocket-driven streaming backtest.

Supports running multiple symbols *synchronously* (lockstep): for each tick,
the server advances every symbol by one bar, emits a `bar` event tagged with
the symbol, and waits 1/speed seconds before the next tick. Pause / speed
changes apply globally so every chart slows down / pauses together.

Strategy logic mirrors `runner._run_one_symbol`.

Quiet backtest improvements in this version:
- quiet mode no longer replays every 1m sub-tick just to preserve order;
  it computes the live-equivalent symbol order and calls `_step_symbol` once
  per LTF bar per symbol;
- long quiet backtests are processed in sequential half-year shards;
- each shard is loaded with warmup history, then trimmed to the real window;
- strategy/runtime state is carried between shards, so open trades, cooldowns,
  active FVGs, partial-close state and bank state do not reset;
- after every fully closed trade, the next bid is multiplied by that trade's
  realised PnL factor: +3% => bid * 1.03, -3% => bid * 0.97;
- full 1m OHLCV is still used by the WebSocket streamer, but quiet mode uses
  timestamp counts only by default. If you do not need live-order parity, pass
  `_quiet_live_parity=False` in `strategy_config` to avoid 1m loading entirely.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta
from fastapi import WebSocket, WebSocketDisconnect

from app.backtest import binance_data
from app.backtest.runner import _detect_ltf_pois, _detect_market_structure
from app.engine import strategies as _strategies  # noqa: F401  (register bundled strategies)
from app.engine.strategy_base import BaseStrategy
from app.engine.strategy_registry import get_strategy_class

log = logging.getLogger("backtest.streamer")


# ---------------------------------------------------------------------------
# Tuning knobs
# ---------------------------------------------------------------------------

# Main quiet backtest shard size. 182 days is close to 6 months and matches
# the existing rebalance cadence.
QUIET_SHARD_DAYS = 182

# Warmup history loaded before every shard. Required for HTF EMA_200 and for
# stable LTF POI/swing/ATR values at the beginning of each shard.
QUIET_WARMUP_DAYS = 320

# HTF EMA length used by `_build_data_arrays`.
HTF_EMA_LENGTH = 200

# Must match SMCStrategyV2.EFFICIENCY_LOOKBACK. It is fixed on purpose: the
# user/autosetup tunes one 0..1 threshold, not a second hidden period knob.
EFFICIENCY_RATIO_LOOKBACK = 50

# WebSocket replay pacing. The backend still walks every event in order, but
# sends them to the browser in short batches so high-speed replays do not spend
# most of their time on JSON/WebSocket overhead.
STREAM_BATCH_INTERVAL_SECONDS = 0.05
STREAM_MAX_BATCH_EVENTS = 5_000


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


async def _send(ws: WebSocket, payload: dict) -> None:
    await ws.send_json(payload)


@dataclass
class SymbolState:
    symbol: str
    timeframe: str
    times: np.ndarray = field(default_factory=lambda: np.array([]))
    times_sec: np.ndarray = field(default_factory=lambda: np.array([], dtype="int64"))
    opens: np.ndarray = field(default_factory=lambda: np.array([]))
    highs: np.ndarray = field(default_factory=lambda: np.array([]))
    lows: np.ndarray = field(default_factory=lambda: np.array([]))
    closes: np.ndarray = field(default_factory=lambda: np.array([]))
    htf_trends: np.ndarray = field(default_factory=lambda: np.array([]))
    dist_emas: np.ndarray = field(default_factory=lambda: np.array([]))
    efficiency_ratios: np.ndarray = field(default_factory=lambda: np.array([]))
    atr_pcts: np.ndarray = field(default_factory=lambda: np.array([]))
    swing_highs: np.ndarray = field(default_factory=lambda: np.array([]))
    swing_lows: np.ndarray = field(default_factory=lambda: np.array([]))
    bull_tops: np.ndarray = field(default_factory=lambda: np.array([]))
    bull_bots: np.ndarray = field(default_factory=lambda: np.array([]))
    bear_tops: np.ndarray = field(default_factory=lambda: np.array([]))
    bear_bots: np.ndarray = field(default_factory=lambda: np.array([]))

    # 1-minute sub-bars used for intrabar tick streaming. Each LTF bar `i`
    # covers the slice [sub_starts[i] : sub_ends[i]) of these arrays.
    sub_times: np.ndarray = field(
        default_factory=lambda: np.array([], dtype="datetime64[ns]")
    )
    sub_times_sec: np.ndarray = field(default_factory=lambda: np.array([], dtype="int64"))
    sub_o: np.ndarray = field(default_factory=lambda: np.array([]))
    sub_h: np.ndarray = field(default_factory=lambda: np.array([]))
    sub_l: np.ndarray = field(default_factory=lambda: np.array([]))
    sub_c: np.ndarray = field(default_factory=lambda: np.array([]))
    sub_v: np.ndarray = field(default_factory=lambda: np.array([]))
    sub_starts: np.ndarray = field(default_factory=lambda: np.array([], dtype="int64"))
    sub_ends: np.ndarray = field(default_factory=lambda: np.array([], dtype="int64"))
    sub_source: str = "1m_bar"

    # Runtime strategy state. These fields must survive quiet shards.
    active_bull: list = field(default_factory=list)
    active_bear: list = field(default_factory=list)
    in_trade: bool = False
    trade_type: Optional[str] = None
    sl_price: float = 0.0
    tp_price: float = 0.0
    entry_price: float = 0.0
    position_size: float = 0.0  # USDT notional locked in the open trade
    trade_open_size: float = 0.0
    trade_realized_pnl: float = 0.0
    entry_time_iso: Optional[str] = None
    trade_id: int = 0
    current_trade_id: int = -1
    wins: int = 0
    losses: int = 0
    pnl: float = 0.0  # cumulative realised P&L for this symbol
    error: Optional[str] = None

    # Per-symbol strategy instance — owns entry rule, exit rule, and internal
    # state such as cooldown, partial-close flags, trailing/peak return, etc.
    strategy: Optional[BaseStrategy] = None

    @property
    def total_bars(self) -> int:
        return int(len(self.times))


@dataclass
class QuietRunContext:
    """Mutable state for a full quiet run, including all shards."""

    starting_capital: float
    initial_pos_size: float
    trades_by_symbol: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    trade_index: Dict[tuple, int] = field(default_factory=dict)
    equity_events: List[tuple] = field(default_factory=list)
    excursion_trades: List[Dict[str, Any]] = field(default_factory=list)
    # Historical logs kept for API compatibility. Position size is now the
    # explicit user-configured per-trade amount, not an auto-compounded value.
    bid_update_log: List[Dict[str, Any]] = field(default_factory=list)
    # Kept for backward compatibility with older frontend code that may read
    # `rebalance_log`.
    rebalance_log: List[Dict[str, Any]] = field(default_factory=list)
    rebalance_anchor_ns: Optional[int] = None
    rebalance_anchor_equity: float = 0.0
    cancelled: bool = False
    candles_by_symbol: Dict[str, Dict[str, List[Any]]] = field(default_factory=dict)


# Cache of expensive data prep keyed by (symbol, start, end, htf_tf, ltf_tf,
# load_subbars). The cached payload is a dict of read-only numpy arrays plus
# any error string. Strategy params do NOT affect prep so they are not part
# of the key — re-running with different overrides hits the cache.
_PREP_CACHE: "Dict[tuple, dict]" = {}
_PREP_CACHE_MAX = 8
_PREP_LOCK = threading.Lock()
_PREP_KEY_LOCKS: "Dict[tuple, threading.Lock]" = {}

# Bump this whenever timestamp normalization changes. It prevents old cached
# arrays with millisecond timestamps from being reused after a hot reload.
_PREP_CACHE_SCHEMA_VERSION = 5


# ---------------------------------------------------------------------------
# Date / time helpers
# ---------------------------------------------------------------------------


def _infer_epoch_unit(values: Any) -> Optional[str]:
    """Infer epoch unit for numeric timestamps.

    This fixes the recurring `year 56973 is out of range` bug. That error
    happens when millisecond timestamps like 1737460800000 are later treated
    as seconds by the chart/frontend. We normalize every timestamp at the
    data-prep boundary instead of relying on pandas' default interpretation.
    """
    try:
        if isinstance(values, (pd.Series, pd.Index, np.ndarray, list, tuple)):
            s = pd.Series(values).dropna()
            if s.empty:
                return None

            # Numeric dtype is the normal case, but sometimes timestamps arrive
            # as numeric strings. Treat those as epoch values too. This avoids
            # pandas trying to parse "1737460800000" as a calendar year.
            numeric = pd.to_numeric(s, errors="coerce")
            numeric_ratio = float(numeric.notna().mean()) if len(numeric) else 0.0
            if numeric_ratio < 0.8:
                return None

            arr = numeric.dropna().to_numpy(dtype=float)
            if arr.size == 0:
                return None
            magnitude = float(np.nanmedian(np.abs(arr)))
        elif isinstance(values, (int, float, np.integer, np.floating)):
            magnitude = abs(float(values))
        else:
            return None

        # Around 2020-2030:
        # seconds ~= 1.7e9, milliseconds ~= 1.7e12,
        # microseconds ~= 1.7e15, nanoseconds ~= 1.7e18.
        if magnitude >= 1e17:
            return "ns"
        if magnitude >= 1e14:
            return "us"
        if magnitude >= 1e11:
            return "ms"
        if magnitude >= 1e8:
            return "s"
        return None
    except Exception:
        return None


def _coerce_datetime_index(values: Any) -> pd.DatetimeIndex:
    """Convert index/array/series timestamps to naive UTC DatetimeIndex."""
    unit = _infer_epoch_unit(values)
    if unit is not None:
        dt = pd.to_datetime(values, unit=unit, errors="coerce", utc=True)
    else:
        dt = pd.to_datetime(values, errors="coerce", utc=True)
    idx = pd.DatetimeIndex(dt).tz_convert(None)
    return pd.DatetimeIndex(idx.to_numpy(dtype="datetime64[ns]"), name=idx.name)


def _coerce_datetime_series(values: Any) -> pd.Series:
    """Convert a Series/array to a naive UTC datetime Series."""
    index = values.index if isinstance(values, pd.Series) else None
    return pd.Series(_coerce_datetime_index(values), index=index)


def _times_to_epoch_ns(values: Any) -> np.ndarray:
    return _coerce_datetime_index(values).values.astype("datetime64[ns]").astype("int64")


def _times_to_unix_seconds(values: Any) -> np.ndarray:
    return _coerce_datetime_index(values).values.astype("datetime64[s]").astype("int64")


def _to_epoch_ns(v: Any) -> int | None:
    """Best-effort conversion of any scalar timelike value to int64 ns."""
    try:
        return int(_times_to_epoch_ns([v])[0])
    except Exception:
        return None


def _to_unix_seconds(v: Any) -> int:
    return int(_times_to_unix_seconds([v])[0])


def _datetime64_to_unix_seconds(values: Any) -> np.ndarray:
    if values is None or len(values) == 0:
        return np.array([], dtype="int64")
    return (
        _coerce_datetime_index(values)
        .values.astype("datetime64[s]")
        .astype("int64")
    )


def _to_iso(v: Any) -> str:
    return _coerce_datetime_index([v])[0].isoformat()


def _normalize_frontend_time_value(value: Any) -> Any:
    """Return chart-safe Unix seconds for numeric timestamp values.

    The UI/lightweight-charts expects seconds. If any old cached path leaks
    milliseconds/microseconds/nanoseconds, this converts it before the result
    leaves the backend.
    """
    if isinstance(value, (int, float, np.integer, np.floating)):
        unit = _infer_epoch_unit(value)
        if unit == "ns":
            return int(value // 1_000_000_000)
        if unit == "us":
            return int(value // 1_000_000)
        if unit == "ms":
            return int(value // 1_000)
        if unit == "s":
            return int(value)
    return value


def _sanitize_frontend_times(obj: Any) -> Any:
    """Recursively sanitize known frontend timestamp fields.

    This is a final safety net against `year 56973`: any numeric `time`,
    `first_time`, or `last_time` value is forced to Unix seconds.
    """
    time_keys = {"time", "first_time", "last_time"}

    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for key, value in obj.items():
            if key in time_keys:
                if isinstance(value, list):
                    cleaned[key] = [_normalize_frontend_time_value(v) for v in value]
                else:
                    cleaned[key] = _normalize_frontend_time_value(value)
            else:
                cleaned[key] = _sanitize_frontend_times(value)
        return cleaned

    if isinstance(obj, list):
        return [_sanitize_frontend_times(v) for v in obj]

    return obj


def _date_range(df: pd.DataFrame) -> str:
    if df.empty:
        return "none"
    try:
        idx = _coerce_datetime_index(df.index)
        return f"{str(idx.min())[:19]} — {str(idx.max())[:19]}"
    except Exception:
        idx = df.index
        return f"{str(idx.min())[:19]} — {str(idx.max())[:19]}"


def _compute_efficiency_ratios(
    closes: Any,
    lookback: int = EFFICIENCY_RATIO_LOOKBACK,
) -> np.ndarray:
    """Kaufman-style Efficiency Ratio for every close.

    ER = abs(close[t] - close[t-lookback]) /
         sum(abs(close[i] - close[i-1]), i=t-lookback+1..t)

    The output is NaN until enough history exists. Values are clipped to 0..1.
    """
    arr = np.asarray(closes, dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    if lookback <= 0 or len(arr) <= lookback:
        return out

    diffs = np.abs(np.diff(arr))
    window = np.ones(lookback, dtype=float)
    volatility = np.convolve(diffs, window, mode="valid")
    direction = np.abs(arr[lookback:] - arr[:-lookback])
    er = np.divide(
        direction,
        volatility,
        out=np.zeros_like(direction, dtype=float),
        where=volatility > 0,
    )
    out[lookback:] = np.clip(er, 0.0, 1.0)
    return out


def _range_context_for_state(
    state: "SymbolState",
    i: int,
    lookback: int = EFFICIENCY_RATIO_LOOKBACK,
) -> Optional[Dict[str, float]]:
    """Recent LTF range used by SMC ER v2 low-efficiency entries."""
    if i < lookback - 1:
        return None

    start = i - lookback + 1
    highs = state.highs[start : i + 1]
    lows = state.lows[start : i + 1]
    if highs.size == 0 or lows.size == 0:
        return None

    range_high = float(np.nanmax(highs))
    range_low = float(np.nanmin(lows))
    close = float(state.closes[i])
    width = range_high - range_low
    if not np.isfinite(width) or close <= 0.0 or width <= 0.0:
        return None

    pos = (close - range_low) / width
    return {
        "high": range_high,
        "low": range_low,
        "mid": range_low + width * 0.5,
        "pos": max(0.0, min(1.0, float(pos))),
        "width_pct": width / close * 100.0,
    }


def _round_level(value: Any, digits: int = 8) -> Optional[float]:
    try:
        v = float(value)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return round(v, digits)


def _pct_distance(from_price: float, to_price: float, side: str) -> float:
    if from_price <= 0.0:
        return 0.0
    if side == "LONG":
        return (to_price - from_price) / from_price * 100.0
    return (from_price - to_price) / from_price * 100.0


def _build_trade_plan(
    s: "SymbolState",
    i: int,
    *,
    side: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    position_size: float,
    mode: str,
    range_ctx: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compact per-trade plan consumed by both live and quiet UIs."""
    risk_abs = abs(entry_price - sl_price)
    reward_abs = abs(tp_price - entry_price)
    rr = reward_abs / risk_abs if risk_abs > 0.0 else 0.0
    risk_pct = abs(_pct_distance(entry_price, sl_price, side))
    reward_pct = max(0.0, _pct_distance(entry_price, tp_price, side))

    htf_trend_raw = int(s.htf_trends[i]) if i < len(s.htf_trends) else 0
    if htf_trend_raw > 0:
        htf_trend = "bullish"
    elif htf_trend_raw < 0:
        htf_trend = "bearish"
    else:
        htf_trend = "neutral"
    ema_distance = (
        _round_level(s.dist_emas[i], 4) if i < len(s.dist_emas) else None
    )
    efficiency_ratio = (
        _round_level(s.efficiency_ratios[i], 4)
        if i < len(s.efficiency_ratios)
        else None
    )
    atr_pct = _round_level(s.atr_pcts[i], 4) if i < len(s.atr_pcts) else None

    if side == "LONG":
        entry_note = "Enter after bullish FVG reaction closes back above demand."
        stop_note = "Invalidated if price reaches stop loss below the setup."
        target_note = "Primary target is the take-profit level above entry."
    else:
        entry_note = "Enter after bearish FVG reaction closes back below supply."
        stop_note = "Invalidated if price reaches stop loss above the setup."
        target_note = "Primary target is the take-profit level below entry."

    if mode == "RANGE":
        entry_note = (
            "Range entry near the edge; target is capped toward the range mid."
        )
        target_note = "Take profit toward range mid or the configured RR cap."

    plan: Dict[str, Any] = {
        "schema": "trade-plan/v1",
        "mode": mode,
        "side": side,
        "timeframe": s.timeframe,
        "entry_time": _to_iso(s.times[i]),
        "levels": {
            "entry": _round_level(entry_price),
            "stop_loss": _round_level(sl_price),
            "take_profit": _round_level(tp_price),
        },
        "metrics": {
            "risk_abs": _round_level(risk_abs),
            "reward_abs": _round_level(reward_abs),
            "risk_pct": _round_level(risk_pct, 4),
            "reward_pct": _round_level(reward_pct, 4),
            "rr": _round_level(rr, 4),
            "position_size": _round_level(position_size, 2),
        },
        "market": {
            "htf_trend": htf_trend,
            "ema_distance_pct": ema_distance,
            "efficiency_ratio": efficiency_ratio,
            "atr_pct": atr_pct,
        },
        "instructions": [
            {"title": "Entry", "text": entry_note},
            {"title": "Stop", "text": stop_note},
            {"title": "Target", "text": target_note},
        ],
    }

    if range_ctx is not None:
        plan["range"] = {
            "high": _round_level(range_ctx.get("high")),
            "mid": _round_level(range_ctx.get("mid")),
            "low": _round_level(range_ctx.get("low")),
            "position": _round_level(range_ctx.get("pos"), 4),
            "width_pct": _round_level(range_ctx.get("width_pct"), 4),
        }

    return plan


def _enter_trade(
    s: "SymbolState",
    i: int,
    bank: Dict[str, Any],
    *,
    side: str,
    sl_price: float,
    tp_price: float,
    position_size: float,
    mode: str,
    range_ctx: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Mutate runtime state and return the shared open-trade event payload."""
    entry_price = float(s.closes[i])
    s.in_trade = True
    s.trade_type = side
    s.entry_price = entry_price
    s.sl_price = float(sl_price)
    s.tp_price = float(tp_price)
    s.position_size = float(position_size)
    s.trade_open_size = float(position_size)
    s.trade_realized_pnl = 0.0
    bank["locked"] += float(position_size)
    s.entry_time_iso = _to_iso(s.times[i])
    s.trade_id += 1
    s.current_trade_id = s.trade_id

    plan = _build_trade_plan(
        s,
        i,
        side=side,
        entry_price=entry_price,
        sl_price=s.sl_price,
        tp_price=s.tp_price,
        position_size=position_size,
        mode=mode,
        range_ctx=range_ctx,
    )

    event_open = {
        "id": s.trade_id,
        "side": side,
        "entry_time": s.entry_time_iso,
        "entry_price": s.entry_price,
        "sl": s.sl_price,
        "tp": s.tp_price,
        "position_size": float(position_size),
        "mode": mode,
        "plan": plan,
    }

    try:
        s.strategy.after_position_enter(
            {
                "action": side,
                "price": s.entry_price,
                "sl": s.sl_price,
                "tp": s.tp_price,
            }
        )
    except Exception:  # noqa: BLE001
        pass

    return event_open


def _iter_quiet_windows(
    start: date,
    end: date,
    *,
    shard_days: int = QUIET_SHARD_DAYS,
) -> List[tuple[date, date]]:
    """Return half-open quiet windows: [window_start, window_end_exclusive).

    User-facing `end` is treated as inclusive, so internally we use
    `end + 1 day` as exclusive upper bound. This avoids losing the last day
    of data while still keeping shard boundaries non-overlapping.
    """
    end_exclusive = end + timedelta(days=1)
    windows: List[tuple[date, date]] = []
    cur = start
    while cur < end_exclusive:
        nxt = min(cur + timedelta(days=shard_days), end_exclusive)
        windows.append((cur, nxt))
        cur = nxt
    return windows


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _build_data_arrays(
    symbol: str,
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    load_subbars,  # bool | str — True/False/"counts"/"events"/"trades"
) -> dict:
    """Heavy I/O + pandas computation. Returns arrays + metadata.

    No `SymbolState`, no `SMCStrategy` here. `_prepare_symbol` cheaply wraps
    this data in a fresh state object. Quiet sharding calls this with a warmup
    range, then trims the returned state to the actual shard window.
    """
    out: dict = {"error": None}

    htf = binance_data.load_candles_cached(symbol, start, end, htf_tf)
    ltf = binance_data.load_candles_cached(symbol, start, end, ltf_tf)

    MIN_HTF = HTF_EMA_LENGTH + 20
    MIN_LTF = 50
    if len(htf) < MIN_HTF or len(ltf) < MIN_LTF:
        out["error"] = (
            f"Not enough candles: {len(htf)} HTF / {len(ltf)} LTF. "
            f"HTF range: {_date_range(htf)}, LTF range: {_date_range(ltf)}. "
            f"Required: HTF>={MIN_HTF}, LTF>={MIN_LTF}"
        )
        return out

    htf = htf.copy()
    htf["EMA_200"] = ta.ema(htf["Close"], length=HTF_EMA_LENGTH)
    htf.dropna(inplace=True)
    htf = _detect_market_structure(htf, lookback=3)
    htf["Dist_EMA"] = (htf["Close"] - htf["EMA_200"]) / htf["EMA_200"] * 100.0

    htf_subset = htf.reset_index().rename(
        columns={"index": "Close_Time", "Trend": "HTF_Trend"}
    )
    if "timestamp" in htf_subset.columns:
        htf_subset = htf_subset.rename(columns={"timestamp": "Close_Time"})
    htf_subset = htf_subset[["Close_Time", "HTF_Trend", "Dist_EMA"]].copy()
    htf_subset["Close_Time"] = _coerce_datetime_series(htf_subset["Close_Time"])
    htf_subset.sort_values("Close_Time", inplace=True)

    ltf2 = _detect_ltf_pois(ltf.copy())
    ltf2 = ltf2.reset_index().rename(columns={"index": "Open_Time"})
    if "timestamp" in ltf2.columns:
        ltf2 = ltf2.rename(columns={"timestamp": "Open_Time"})
    ltf2["Open_Time"] = _coerce_datetime_series(ltf2["Open_Time"])
    ltf2.sort_values("Open_Time", inplace=True)

    merged = pd.merge_asof(
        ltf2,
        htf_subset,
        left_on="Open_Time",
        right_on="Close_Time",
        direction="backward",
    )
    merged.dropna(subset=["HTF_Trend", "Dist_EMA"], inplace=True)
    merged.reset_index(drop=True, inplace=True)
    if merged.empty:
        out["error"] = "Empty merged dataset"
        return out

    out["times"] = _coerce_datetime_index(merged["Open_Time"]).values
    out["opens"] = merged["Open"].values
    out["highs"] = merged["High"].values
    out["lows"] = merged["Low"].values
    out["closes"] = merged["Close"].values
    out["htf_trends"] = merged["HTF_Trend"].values
    out["dist_emas"] = merged["Dist_EMA"].values
    out["efficiency_ratios"] = _compute_efficiency_ratios(out["closes"])

    try:
        atr_series = ta.atr(merged["High"], merged["Low"], merged["Close"], length=14)
        atr_pct = (atr_series / merged["Close"]) * 100.0
        out["atr_pcts"] = atr_pct.to_numpy(dtype=float)
    except Exception:  # noqa: BLE001
        out["atr_pcts"] = np.full(len(merged), np.nan, dtype=float)

    out["swing_highs"] = merged["Swing_High"].values
    out["swing_lows"] = merged["Swing_Low"].values
    out["bull_tops"] = merged["Bull_FVG_Top"].values
    out["bull_bots"] = merged["Bull_FVG_Bot"].values
    out["bear_tops"] = merged["Bear_FVG_Top"].values
    out["bear_bots"] = merged["Bear_FVG_Bot"].values

    n = len(out["times"])
    if load_subbars is False:
        out["sub_source"] = "none"
        out["sub_times"] = np.array([], dtype="datetime64[ns]")
        out["sub_o"] = np.array([], dtype=float)
        out["sub_h"] = np.array([], dtype=float)
        out["sub_l"] = np.array([], dtype=float)
        out["sub_c"] = np.array([], dtype=float)
        out["sub_v"] = np.array([], dtype=float)
        out["sub_starts"] = np.zeros(n, dtype="int64")
        out["sub_ends"] = np.zeros(n, dtype="int64")
        return out

    counts_only = load_subbars == "counts"
    events_from_1m = load_subbars == "events"
    trades_as_events = load_subbars == "trades"

    if trades_as_events:
        try:
            trades_df = binance_data.load_trades(symbol, start, end)

            if not trades_df.empty:
                required_cols = {"timestamp", "price", "qty"}
                missing_cols = required_cols.difference(trades_df.columns)
                if missing_cols:
                    raise ValueError(
                        "aggTrades parquet is missing columns: "
                        + ", ".join(sorted(missing_cols))
                    )

                trades_df = trades_df[["timestamp", "price", "qty"]].copy()
                trades_df["timestamp"] = _coerce_datetime_series(
                    trades_df["timestamp"]
                )
                trades_df.sort_values("timestamp", inplace=True)

                ltf_ns = _times_to_epoch_ns(out["times"])
                if len(ltf_ns) >= 2:
                    ltf_step = int(np.median(np.diff(ltf_ns)))
                else:
                    ltf_step = 60 * 60 * 10**9
                start_ns = int(ltf_ns[0])
                end_ns = int(ltf_ns[-1] + ltf_step)

                trade_ns = _times_to_epoch_ns(trades_df["timestamp"])
                in_window = (trade_ns >= start_ns) & (trade_ns < end_ns)
                trades_df = trades_df.loc[in_window]
                trade_ns = trade_ns[in_window]

                if not trades_df.empty:
                    prices = trades_df["price"].to_numpy(dtype=float)
                    out["sub_times"] = _coerce_datetime_index(
                        trades_df["timestamp"]
                    ).values
                    # For raw trade events, OHLC are intentionally equal to the
                    # trade price. Consumers can aggregate these events into any
                    # candle shape they need.
                    out["sub_o"] = prices
                    out["sub_h"] = prices
                    out["sub_l"] = prices
                    out["sub_c"] = prices
                    out["sub_v"] = trades_df["qty"].to_numpy(dtype=float)
                    out["sub_source"] = "agg_trade"

                    boundaries = np.append(ltf_ns, ltf_ns[-1] + ltf_step)
                    out["sub_starts"] = np.searchsorted(
                        trade_ns, boundaries[:-1], side="left"
                    ).astype("int64")
                    out["sub_ends"] = np.searchsorted(
                        trade_ns, boundaries[1:], side="left"
                    ).astype("int64")
                    return out

            log.warning(
                "No trade events found for %s %s..%s; falling back to 1m sub-bars",
                symbol,
                start,
                end,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Failed to prepare trade events for %s %s..%s: %s; "
                "falling back to 1m sub-bars",
                symbol,
                start,
                end,
                exc,
            )

    if counts_only:
        try:
            sub_times = binance_data.load_candle_times_cached(symbol, start, end, "1m")
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to load 1m sub-bar timestamps for %s: %s", symbol, exc)
            sub_times = pd.DatetimeIndex([])

        if len(sub_times) > 0:
            sub_ns = _times_to_epoch_ns(sub_times)
            sub_ns.sort()

            out["sub_times"] = np.array([], dtype="datetime64[ns]")
            out["sub_source"] = "counts"
            out["sub_o"] = np.array([], dtype=float)
            out["sub_h"] = np.array([], dtype=float)
            out["sub_l"] = np.array([], dtype=float)
            out["sub_c"] = np.array([], dtype=float)
            out["sub_v"] = np.array([], dtype=float)

            ltf_ns = _times_to_epoch_ns(out["times"])
            if len(ltf_ns) >= 2:
                ltf_step = int(np.median(np.diff(ltf_ns)))
            else:
                ltf_step = 60 * 60 * 10**9
            boundaries = np.append(ltf_ns, ltf_ns[-1] + ltf_step)
            out["sub_starts"] = np.searchsorted(
                sub_ns, boundaries[:-1], side="left"
            ).astype("int64")
            out["sub_ends"] = np.searchsorted(
                sub_ns, boundaries[1:], side="left"
            ).astype("int64")
            return out

    try:
        sub_df = binance_data.load_candles_cached(symbol, start, end, "1m")
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to load 1m sub-bars for %s: %s", symbol, exc)
        sub_df = pd.DataFrame()

    if counts_only and not sub_df.empty:
        sub_ns = _times_to_epoch_ns(sub_df.index)
        sub_ns.sort()
        del sub_df

        out["sub_times"] = np.array([], dtype="datetime64[ns]")
        out["sub_source"] = "counts"
        out["sub_o"] = np.array([], dtype=float)
        out["sub_h"] = np.array([], dtype=float)
        out["sub_l"] = np.array([], dtype=float)
        out["sub_c"] = np.array([], dtype=float)
        out["sub_v"] = np.array([], dtype=float)

        ltf_ns = _times_to_epoch_ns(out["times"])
        if len(ltf_ns) >= 2:
            ltf_step = int(np.median(np.diff(ltf_ns)))
        else:
            ltf_step = 60 * 60 * 10**9
        boundaries = np.append(ltf_ns, ltf_ns[-1] + ltf_step)
        out["sub_starts"] = np.searchsorted(
            sub_ns, boundaries[:-1], side="left"
        ).astype("int64")
        out["sub_ends"] = np.searchsorted(
            sub_ns, boundaries[1:], side="left"
        ).astype("int64")
        return out

    if not sub_df.empty:
        sub_df = sub_df.reset_index().rename(columns={"index": "Open_Time"})
        if "timestamp" in sub_df.columns:
            sub_df = sub_df.rename(columns={"timestamp": "Open_Time"})
        sub_df["Open_Time"] = _coerce_datetime_series(sub_df["Open_Time"])
        sub_df.sort_values("Open_Time", inplace=True)

        if events_from_1m:
            sub_open_times = _times_to_epoch_ns(sub_df["Open_Time"])
            opens = sub_df["Open"].to_numpy(dtype=float)
            highs = sub_df["High"].to_numpy(dtype=float)
            lows = sub_df["Low"].to_numpy(dtype=float)
            closes = sub_df["Close"].to_numpy(dtype=float)
            volumes = sub_df["Volume"].to_numpy(dtype=float)

            # Synthetic price events from the minute OHLC path. We preserve
            # every minute's O/H/L/C without pretending the full minute candle
            # arrived as one event.
            price_path = np.empty((len(sub_df), 4), dtype=float)
            price_path[:, 0] = opens
            price_path[:, 3] = closes
            up_minutes = closes >= opens
            price_path[up_minutes, 1] = lows[up_minutes]
            price_path[up_minutes, 2] = highs[up_minutes]
            price_path[~up_minutes, 1] = highs[~up_minutes]
            price_path[~up_minutes, 2] = lows[~up_minutes]

            offsets_ns = (
                np.array([0, 20, 40, 59], dtype="int64") * 1_000_000_000
            )
            event_ns = (sub_open_times[:, None] + offsets_ns).reshape(-1)
            event_prices = price_path.reshape(-1)

            out["sub_times"] = event_ns.astype("datetime64[ns]")
            out["sub_o"] = event_prices
            out["sub_h"] = event_prices
            out["sub_l"] = event_prices
            out["sub_c"] = event_prices
            out["sub_v"] = np.repeat(volumes / 4.0, 4)
            out["sub_source"] = "1m_ohlc_event"
        else:
            out["sub_times"] = _coerce_datetime_index(sub_df["Open_Time"]).values
            out["sub_o"] = sub_df["Open"].to_numpy(dtype=float)
            out["sub_h"] = sub_df["High"].to_numpy(dtype=float)
            out["sub_l"] = sub_df["Low"].to_numpy(dtype=float)
            out["sub_c"] = sub_df["Close"].to_numpy(dtype=float)
            out["sub_v"] = sub_df["Volume"].to_numpy(dtype=float)
            out["sub_source"] = "1m_bar"

        ltf_ns = _times_to_epoch_ns(out["times"])
        sub_ns = _times_to_epoch_ns(out["sub_times"])
        if len(ltf_ns) >= 2:
            ltf_step = int(np.median(np.diff(ltf_ns)))
        else:
            ltf_step = 60 * 60 * 10**9
        boundaries = np.append(ltf_ns, ltf_ns[-1] + ltf_step)
        out["sub_starts"] = np.searchsorted(
            sub_ns, boundaries[:-1], side="left"
        ).astype("int64")
        out["sub_ends"] = np.searchsorted(
            sub_ns, boundaries[1:], side="left"
        ).astype("int64")
    else:
        out["sub_times"] = np.array([], dtype="datetime64[ns]")
        out["sub_source"] = "none"
        out["sub_o"] = np.array([], dtype=float)
        out["sub_h"] = np.array([], dtype=float)
        out["sub_l"] = np.array([], dtype=float)
        out["sub_c"] = np.array([], dtype=float)
        out["sub_v"] = np.array([], dtype=float)
        out["sub_starts"] = np.zeros(n, dtype="int64")
        out["sub_ends"] = np.zeros(n, dtype="int64")

    return out


def _get_cached_arrays(
    symbol: str,
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    load_subbars,  # bool | str
) -> dict:
    key = (_PREP_CACHE_SCHEMA_VERSION, symbol, start, end, htf_tf, ltf_tf, load_subbars)
    cached = _PREP_CACHE.get(key)
    if cached is not None:
        return cached

    with _PREP_LOCK:
        key_lock = _PREP_KEY_LOCKS.get(key)
        if key_lock is None:
            key_lock = threading.Lock()
            _PREP_KEY_LOCKS[key] = key_lock

    with key_lock:
        cached = _PREP_CACHE.get(key)
        if cached is not None:
            return cached
        arrays = _build_data_arrays(symbol, start, end, htf_tf, ltf_tf, load_subbars)
        if len(_PREP_CACHE) >= _PREP_CACHE_MAX:
            _PREP_CACHE.pop(next(iter(_PREP_CACHE)))
        _PREP_CACHE[key] = arrays

    with _PREP_LOCK:
        _PREP_KEY_LOCKS.pop(key, None)

    return arrays


def _prepare_symbol(
    symbol: str,
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    strategy_config: Optional[Dict[str, Any]] = None,
    *,
    strategy_id: str = "smc_fixed_tp",
    load_subbars=True,  # bool | str ("counts")
) -> SymbolState:
    """Construct a fresh SymbolState with a fresh strategy instance."""
    state = SymbolState(symbol=symbol, timeframe=ltf_tf)
    try:
        strategy_cls = get_strategy_class(strategy_id)
    except KeyError as exc:
        state.error = str(exc)
        return state

    state.strategy = strategy_cls(config=strategy_config or {})
    state.strategy.initialize()
    state.strategy.on_start()

    arrays = _get_cached_arrays(symbol, start, end, htf_tf, ltf_tf, load_subbars)
    if arrays.get("error"):
        state.error = arrays["error"]
        return state

    state.times = _coerce_datetime_index(arrays["times"]).values
    state.times_sec = _datetime64_to_unix_seconds(state.times)
    state.opens = arrays["opens"]
    state.highs = arrays["highs"]
    state.lows = arrays["lows"]
    state.closes = arrays["closes"]
    state.htf_trends = arrays["htf_trends"]
    state.dist_emas = arrays["dist_emas"]
    state.efficiency_ratios = arrays.get(
        "efficiency_ratios",
        _compute_efficiency_ratios(state.closes),
    )
    state.atr_pcts = arrays["atr_pcts"]
    state.swing_highs = arrays["swing_highs"]
    state.swing_lows = arrays["swing_lows"]
    state.bull_tops = arrays["bull_tops"]
    state.bull_bots = arrays["bull_bots"]
    state.bear_tops = arrays["bear_tops"]
    state.bear_bots = arrays["bear_bots"]
    state.sub_times = (
        _coerce_datetime_index(arrays["sub_times"]).values
        if len(arrays["sub_times"]) > 0
        else np.array([], dtype="datetime64[ns]")
    )
    state.sub_times_sec = _datetime64_to_unix_seconds(state.sub_times)
    state.sub_o = arrays["sub_o"]
    state.sub_h = arrays["sub_h"]
    state.sub_l = arrays["sub_l"]
    state.sub_c = arrays["sub_c"]
    state.sub_v = arrays["sub_v"]
    state.sub_starts = arrays["sub_starts"]
    state.sub_ends = arrays["sub_ends"]
    state.sub_source = str(arrays.get("sub_source", "1m_bar"))
    return state


def _carry_runtime(prev: SymbolState, nxt: SymbolState) -> None:
    """Carry path-dependent strategy/runtime state from one shard to next."""
    nxt.active_bull = prev.active_bull
    nxt.active_bear = prev.active_bear

    nxt.in_trade = prev.in_trade
    nxt.trade_type = prev.trade_type
    nxt.sl_price = prev.sl_price
    nxt.tp_price = prev.tp_price
    nxt.entry_price = prev.entry_price
    nxt.position_size = prev.position_size
    nxt.trade_open_size = prev.trade_open_size
    nxt.trade_realized_pnl = prev.trade_realized_pnl
    nxt.entry_time_iso = prev.entry_time_iso
    nxt.trade_id = prev.trade_id
    nxt.current_trade_id = prev.current_trade_id

    nxt.wins = prev.wins
    nxt.losses = prev.losses
    nxt.pnl = prev.pnl

    # Critical: reuse the exact same strategy object so cooldown, partial-close
    # flags, trailing state and any future strategy fields do not reset.
    nxt.strategy = prev.strategy


def _trim_state_to_window(
    state: SymbolState,
    window_start: date,
    window_end_exclusive: date,
) -> None:
    """Trim prepared warmup data to the actual shard window."""
    if state.error or state.total_bars == 0:
        return

    start_ts = np.datetime64(pd.Timestamp(window_start).to_datetime64())
    end_ts = np.datetime64(pd.Timestamp(window_end_exclusive).to_datetime64())
    times_ns = _coerce_datetime_index(state.times).values.astype("datetime64[ns]")
    mask = (times_ns >= start_ts) & (times_ns < end_ts)

    if not np.any(mask):
        state.error = (
            f"No LTF candles in shard {window_start} — {window_end_exclusive}"
        )
        return

    state.times = state.times[mask]
    if len(state.times_sec) == len(mask):
        state.times_sec = state.times_sec[mask]
    else:
        state.times_sec = _datetime64_to_unix_seconds(state.times)
    state.opens = state.opens[mask]
    state.highs = state.highs[mask]
    state.lows = state.lows[mask]
    state.closes = state.closes[mask]
    state.htf_trends = state.htf_trends[mask]
    state.dist_emas = state.dist_emas[mask]
    if len(state.efficiency_ratios) == len(mask):
        state.efficiency_ratios = state.efficiency_ratios[mask]
    else:
        state.efficiency_ratios = _compute_efficiency_ratios(state.closes)
    state.atr_pcts = state.atr_pcts[mask]
    state.swing_highs = state.swing_highs[mask]
    state.swing_lows = state.swing_lows[mask]
    state.bull_tops = state.bull_tops[mask]
    state.bull_bots = state.bull_bots[mask]
    state.bear_tops = state.bear_tops[mask]
    state.bear_bots = state.bear_bots[mask]

    if len(state.sub_starts) == len(mask):
        state.sub_starts = state.sub_starts[mask]
        state.sub_ends = state.sub_ends[mask]
    else:
        n = len(state.times)
        state.sub_starts = np.zeros(n, dtype="int64")
        state.sub_ends = np.zeros(n, dtype="int64")


def _prepare_symbol_window(
    symbol: str,
    window_start: date,
    window_end_exclusive: date,
    htf_tf: str,
    ltf_tf: str,
    strategy_config: Dict[str, Any],
    *,
    strategy_id: str = "smc_fixed_tp",
    previous_state: Optional[SymbolState],
    load_subbars,
    warmup_days: int = QUIET_WARMUP_DAYS,
) -> SymbolState:
    """Prepare one quiet shard with warmup and persistent runtime state."""
    prep_start = window_start - timedelta(days=warmup_days)
    prep_end = window_end_exclusive

    state = _prepare_symbol(
        symbol,
        prep_start,
        prep_end,
        htf_tf,
        ltf_tf,
        strategy_config,
        strategy_id=strategy_id,
        load_subbars=load_subbars,
    )

    if state.error:
        return state

    _trim_state_to_window(state, window_start, window_end_exclusive)

    if previous_state is not None and not state.error:
        _carry_runtime(previous_state, state)

    return state


def _reset_subbars(state: SymbolState, source: str = "none") -> None:
    n = state.total_bars
    state.sub_times = np.array([], dtype="datetime64[ns]")
    state.sub_times_sec = np.array([], dtype="int64")
    state.sub_o = np.array([], dtype=float)
    state.sub_h = np.array([], dtype=float)
    state.sub_l = np.array([], dtype=float)
    state.sub_c = np.array([], dtype=float)
    state.sub_v = np.array([], dtype=float)
    state.sub_starts = np.zeros(n, dtype="int64")
    state.sub_ends = np.zeros(n, dtype="int64")
    state.sub_source = source


def _attach_stream_subbars(
    state: SymbolState,
    symbol: str,
    start: date,
    end: date,
    *,
    load_subbars,
) -> None:
    """Attach visible-window event data after warmup trimming."""
    if state.error or state.total_bars == 0 or load_subbars is False:
        _reset_subbars(state)
        return

    try:
        if load_subbars == "trades":
            trades_df = binance_data.load_trades(symbol, start, end)
            if not trades_df.empty:
                trades_df = trades_df[["timestamp", "price", "qty"]].copy()
                trades_df["timestamp"] = _coerce_datetime_series(
                    trades_df["timestamp"]
                )
                trades_df.sort_values("timestamp", inplace=True)
                prices = trades_df["price"].to_numpy(dtype=float)
                state.sub_times = _coerce_datetime_index(
                    trades_df["timestamp"]
                ).values
                state.sub_times_sec = _datetime64_to_unix_seconds(state.sub_times)
                state.sub_o = prices
                state.sub_h = prices
                state.sub_l = prices
                state.sub_c = prices
                state.sub_v = trades_df["qty"].to_numpy(dtype=float)
                state.sub_source = "agg_trade"
            else:
                _reset_subbars(state)
                return
        else:
            sub_df = binance_data.load_candles_cached(symbol, start, end, "1m")
            if sub_df.empty:
                _reset_subbars(state)
                return

            sub_df = sub_df.reset_index().rename(columns={"index": "Open_Time"})
            if "timestamp" in sub_df.columns:
                sub_df = sub_df.rename(columns={"timestamp": "Open_Time"})
            sub_df["Open_Time"] = _coerce_datetime_series(sub_df["Open_Time"])
            sub_df.sort_values("Open_Time", inplace=True)

            if load_subbars == "events":
                sub_open_times = _times_to_epoch_ns(sub_df["Open_Time"])
                opens = sub_df["Open"].to_numpy(dtype=float)
                highs = sub_df["High"].to_numpy(dtype=float)
                lows = sub_df["Low"].to_numpy(dtype=float)
                closes = sub_df["Close"].to_numpy(dtype=float)
                volumes = sub_df["Volume"].to_numpy(dtype=float)

                price_path = np.empty((len(sub_df), 4), dtype=float)
                price_path[:, 0] = opens
                price_path[:, 3] = closes
                up_minutes = closes >= opens
                price_path[up_minutes, 1] = lows[up_minutes]
                price_path[up_minutes, 2] = highs[up_minutes]
                price_path[~up_minutes, 1] = highs[~up_minutes]
                price_path[~up_minutes, 2] = lows[~up_minutes]

                offsets_ns = (
                    np.array([0, 20, 40, 59], dtype="int64") * 1_000_000_000
                )
                event_ns = (sub_open_times[:, None] + offsets_ns).reshape(-1)
                event_prices = price_path.reshape(-1)

                state.sub_times = event_ns.astype("datetime64[ns]")
                state.sub_times_sec = event_ns.astype("datetime64[s]").astype("int64")
                state.sub_o = event_prices
                state.sub_h = event_prices
                state.sub_l = event_prices
                state.sub_c = event_prices
                state.sub_v = np.repeat(volumes / 4.0, 4)
                state.sub_source = "1m_ohlc_event"
            else:
                state.sub_times = _coerce_datetime_index(sub_df["Open_Time"]).values
                state.sub_times_sec = _datetime64_to_unix_seconds(state.sub_times)
                state.sub_o = sub_df["Open"].to_numpy(dtype=float)
                state.sub_h = sub_df["High"].to_numpy(dtype=float)
                state.sub_l = sub_df["Low"].to_numpy(dtype=float)
                state.sub_c = sub_df["Close"].to_numpy(dtype=float)
                state.sub_v = sub_df["Volume"].to_numpy(dtype=float)
                state.sub_source = "1m_bar"

        ltf_ns = _times_to_epoch_ns(state.times)
        sub_ns = _times_to_epoch_ns(state.sub_times)
        if len(ltf_ns) >= 2:
            ltf_step = int(np.median(np.diff(ltf_ns)))
        else:
            ltf_step = 60 * 60 * 10**9
        boundaries = np.append(ltf_ns, ltf_ns[-1] + ltf_step)
        state.sub_starts = np.searchsorted(
            sub_ns, boundaries[:-1], side="left"
        ).astype("int64")
        state.sub_ends = np.searchsorted(
            sub_ns, boundaries[1:], side="left"
        ).astype("int64")
    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to attach stream events for %s: %s", symbol, exc)
        _reset_subbars(state)


def _prepare_stream_symbol(
    symbol: str,
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    strategy_config: Dict[str, Any],
    *,
    strategy_id: str = "smc_fixed_tp",
    load_subbars,
    warmup_days: int = QUIET_WARMUP_DAYS,
) -> SymbolState:
    """Prepare one streamed symbol with warmup, then expose user window only."""
    prep_start = start - timedelta(days=warmup_days)
    state = _prepare_symbol(
        symbol,
        prep_start,
        end,
        htf_tf,
        ltf_tf,
        strategy_config,
        strategy_id=strategy_id,
        load_subbars=False,
    )
    if not state.error:
        _trim_state_to_window(state, start, end + timedelta(days=1))
        _attach_stream_subbars(
            state,
            symbol,
            start,
            end,
            load_subbars=load_subbars,
        )
    return state


# ---------------------------------------------------------------------------
# Strategy stepping
# ---------------------------------------------------------------------------


def _step_symbol(
    s: SymbolState,
    i: int,
    bank: dict,
    fee: float,
) -> tuple[Optional[dict], Optional[dict], Optional[dict]]:
    """Run one LTF bar of strategy for one symbol."""
    bull_top = s.bull_tops[i]
    bear_top = s.bear_tops[i]

    if not np.isnan(bull_top):
        s.active_bull.append(
            {"top": bull_top, "bot": s.bull_bots[i], "mitigated": False}
        )
    if not np.isnan(bear_top):
        s.active_bear.append(
            {"top": bear_top, "bot": s.bear_bots[i], "mitigated": False}
        )

    for f in s.active_bull:
        if not f["mitigated"] and s.lows[i] <= f["bot"]:
            f["mitigated"] = True
    for f in s.active_bear:
        if not f["mitigated"] and s.highs[i] >= f["top"]:
            f["mitigated"] = True
    s.active_bull = [f for f in s.active_bull if not f["mitigated"]]
    s.active_bear = [f for f in s.active_bear if not f["mitigated"]]

    event_open: Optional[dict] = None
    event_close: Optional[dict] = None
    event_partial: Optional[dict] = None

    pos_size = float(bank["position_size"])
    rr = float(s.strategy.rr) if s.strategy is not None else 2.0
    sl_pct = float(s.strategy.sl_pct) if s.strategy is not None else 10.0
    ema_dist_thr = (
        float(s.strategy.ema_dist_threshold) if s.strategy is not None else 0.5
    )
    atr_min_pct = getattr(s.strategy, "atr_min_pct", None) if s.strategy else None

    # Per-bar cooldown decrement after SL. Mirrors SMCStrategy._advance_state.
    if s.strategy is not None:
        try:
            if getattr(s.strategy, "_cooldown_remaining", 0) > 0:
                s.strategy._cooldown_remaining -= 1
        except Exception:  # noqa: BLE001
            pass

    if not s.in_trade:
        # If per-trade compounding ever drives the bid to zero, stop opening
        # new trades instead of creating zero-size positions.
        if pos_size <= 0.0:
            return None, None, None

        free_cash = bank["balance"] - bank["locked"]
        if free_cash < pos_size:
            return None, None, None

        if s.strategy is not None and getattr(s.strategy, "_cooldown_remaining", 0) > 0:
            return None, None, None

        er_threshold = (
            float(getattr(s.strategy, "efficiency_ratio", 0.0) or 0.0)
            if s.strategy is not None
            else 0.0
        )
        er_here = np.nan
        if er_threshold > 0.0:
            er_here = (
                float(s.efficiency_ratios[i])
                if i < len(s.efficiency_ratios)
                else np.nan
            )
            if not np.isfinite(er_here):
                return None, None, None

        trend_allowed = er_threshold <= 0.0 or er_here >= er_threshold

        if atr_min_pct is not None and i < len(s.atr_pcts):
            atr_here = float(s.atr_pcts[i]) if not np.isnan(s.atr_pcts[i]) else None
            if atr_here is None or atr_here < float(atr_min_pct):
                return None, None, None

        range_ctx = (
            _range_context_for_state(s, i)
            if er_threshold > 0.0 and np.isfinite(er_here) and er_here < er_threshold
            else None
        )
        range_allowed = False
        if range_ctx is not None:
            min_width_pct = max(float(atr_min_pct or 0.0) * 4.0, 0.20)
            range_allowed = (
                range_ctx["width_pct"] >= min_width_pct
            )

        if trend_allowed and s.htf_trends[i] == 1 and s.dist_emas[i] > ema_dist_thr:
            for f in s.active_bull:
                if s.lows[i] <= f["top"] and s.closes[i] > f["bot"]:
                    sl = s.swing_lows[i]
                    if np.isnan(sl) or sl >= s.closes[i]:
                        continue

                    risk = s.closes[i] - sl
                    entry_price = float(s.closes[i])
                    sl_cap = entry_price * (1.0 - sl_pct / 100.0)
                    event_open = _enter_trade(
                        s,
                        i,
                        bank,
                        side="LONG",
                        sl_price=max(float(sl), sl_cap),
                        tp_price=entry_price + risk * rr,
                        position_size=pos_size,
                        mode="TREND",
                    )
                    break

        elif trend_allowed and s.htf_trends[i] == -1 and s.dist_emas[i] < -ema_dist_thr:
            for f in s.active_bear:
                if s.highs[i] >= f["bot"] and s.closes[i] < f["top"]:
                    sh = s.swing_highs[i]
                    if np.isnan(sh) or sh <= s.closes[i]:
                        continue

                    risk = sh - s.closes[i]
                    entry_price = float(s.closes[i])
                    sl_cap = entry_price * (1.0 + sl_pct / 100.0)
                    event_open = _enter_trade(
                        s,
                        i,
                        bank,
                        side="SHORT",
                        sl_price=min(float(sh), sl_cap),
                        tp_price=entry_price - risk * rr,
                        position_size=pos_size,
                        mode="TREND",
                    )
                    break

        if event_open is None and range_allowed and range_ctx is not None:
            edge = 0.25
            min_effective_rr = 0.35

            if range_ctx["pos"] <= edge:
                for f in s.active_bull:
                    if s.lows[i] <= f["top"] and s.closes[i] > f["bot"]:
                        sl = s.swing_lows[i]
                        if np.isnan(sl) or sl >= s.closes[i]:
                            continue

                        risk = s.closes[i] - sl
                        if risk <= 0.0:
                            continue
                        rr_tp = s.closes[i] + risk * rr
                        tp_price = min(float(rr_tp), float(range_ctx["mid"]))
                        if tp_price <= s.closes[i]:
                            continue
                        if (tp_price - s.closes[i]) / risk < min_effective_rr:
                            continue

                        entry_price = float(s.closes[i])
                        sl_cap = entry_price * (1.0 - sl_pct / 100.0)
                        event_open = _enter_trade(
                            s,
                            i,
                            bank,
                            side="LONG",
                            sl_price=max(float(sl), sl_cap),
                            tp_price=tp_price,
                            position_size=pos_size,
                            mode="RANGE",
                            range_ctx=range_ctx,
                        )
                        break

            elif range_ctx["pos"] >= 1.0 - edge:
                for f in s.active_bear:
                    if s.highs[i] >= f["bot"] and s.closes[i] < f["top"]:
                        sh = s.swing_highs[i]
                        if np.isnan(sh) or sh <= s.closes[i]:
                            continue

                        risk = sh - s.closes[i]
                        if risk <= 0.0:
                            continue
                        rr_tp = s.closes[i] - risk * rr
                        tp_price = max(float(rr_tp), float(range_ctx["mid"]))
                        if tp_price >= s.closes[i]:
                            continue
                        if (s.closes[i] - tp_price) / risk < min_effective_rr:
                            continue

                        entry_price = float(s.closes[i])
                        sl_cap = entry_price * (1.0 + sl_pct / 100.0)
                        event_open = _enter_trade(
                            s,
                            i,
                            bank,
                            side="SHORT",
                            sl_price=min(float(sh), sl_cap),
                            tp_price=tp_price,
                            position_size=pos_size,
                            mode="RANGE",
                            range_ctx=range_ctx,
                        )
                        break

    else:
        position = {
            "side": s.trade_type,
            "entry_price": s.entry_price,
            "sl": s.sl_price,
            "tp": s.tp_price,
        }
        bar = {
            "time": _to_iso(s.times[i]),
            "open": float(s.opens[i]),
            "high": float(s.highs[i]),
            "low": float(s.lows[i]),
            "close": float(s.closes[i]),
        }

        exit_signal = s.strategy.on_position_check(position, bar, fee=fee)
        if exit_signal is not None:
            ret_pct = float(exit_signal["ret_pct"])
            exit_price = float(exit_signal["exit_price"])
            reason = str(exit_signal.get("reason", ""))
            fraction = float(exit_signal.get("fraction", 1.0))
            fraction = max(0.0, min(1.0, fraction))

            close_size = s.position_size * fraction
            pnl_usdt = close_size * ret_pct
            bank["balance"] += pnl_usdt
            bank["locked"] -= close_size
            if bank["locked"] < 0:
                bank["locked"] = 0.0

            bank["peak"] = max(bank["peak"], bank["balance"])
            dd = (
                (bank["peak"] - bank["balance"]) / bank["peak"]
                if bank["peak"] > 0
                else 0.0
            )
            bank["max_dd"] = max(bank["max_dd"], dd)

            s.pnl += pnl_usdt
            s.position_size -= close_size
            s.trade_realized_pnl += pnl_usdt

            full_close = fraction >= 0.999999 or s.position_size <= 1e-6
            if full_close:
                total_pnl_pct = (
                    s.trade_realized_pnl / s.trade_open_size
                    if s.trade_open_size > 0
                    else ret_pct
                )
                status = "WON" if total_pnl_pct >= 0 else "LOST"
                if status == "WON":
                    s.wins += 1
                else:
                    s.losses += 1

                event_close = {
                    "id": s.current_trade_id,
                    "side": s.trade_type,
                    "exit_time": _to_iso(s.times[i]),
                    "exit_price": exit_price,
                    "status": status,
                    "reason": reason,
                    "pnl_pct": float(total_pnl_pct * 100),
                    "pnl_usdt": float(s.trade_realized_pnl),
                    "balance": float(bank["balance"]),
                    "position_size": float(bank["position_size"]),
                }

                s.in_trade = False
                s.trade_type = None
                s.position_size = 0.0
                s.trade_open_size = 0.0
                s.trade_realized_pnl = 0.0

                try:
                    s.strategy.after_position_exit(position, reason)
                except Exception:  # noqa: BLE001
                    pass
            else:
                event_partial = {
                    "id": s.current_trade_id,
                    "side": s.trade_type,
                    "exit_time": _to_iso(s.times[i]),
                    "exit_price": exit_price,
                    "reason": reason,
                    "fraction": fraction,
                    "pnl_pct": float(ret_pct * 100),
                    "pnl_usdt": float(pnl_usdt),
                    "balance": float(bank["balance"]),
                    "remaining_size": float(s.position_size),
                }

    return event_open, event_close, event_partial


# ---------------------------------------------------------------------------
# Quiet runner helpers
# ---------------------------------------------------------------------------


def _subtick_count_for_bar(s: SymbolState, i: int) -> int:
    if i >= s.total_bars:
        return 0
    if i < len(s.sub_starts):
        n_sub = int(s.sub_ends[i] - s.sub_starts[i])
    else:
        n_sub = 0
    return n_sub if n_sub > 0 else 1


def _ordered_symbols_for_quiet_bar(
    active: List[SymbolState],
    i: int,
) -> List[SymbolState]:
    """Return the live-equivalent `_step_symbol` order for quiet mode.

    Live streaming loops as:
        for k in range(max_subticks):
            for symbol in symbols:
                if k == symbol_last_subtick: step(symbol)

    Therefore symbols with fewer sub-ticks step earlier in that LTF bar.
    For equal sub-tick counts the original symbol order is preserved.
    This removes the expensive inner `for k` loop while preserving bank-order
    parity with live streaming when `load_subbars="counts"` is used.
    """
    ordered: List[tuple[int, int, SymbolState]] = []
    for original_order, s in enumerate(active):
        if i >= s.total_bars:
            continue
        ordered.append((_subtick_count_for_bar(s, i), original_order, s))
    ordered.sort(key=lambda x: (x[0], x[1]))
    return [s for _, _, s in ordered]


def _record_open_event(
    context: QuietRunContext,
    symbol: str,
    ev_open: Dict[str, Any],
) -> None:
    row = {
        "id": ev_open["id"],
        "side": ev_open["side"],
        "entry_time": ev_open["entry_time"],
        "entry_price": float(ev_open["entry_price"]),
        "sl": float(ev_open["sl"]),
        "tp": float(ev_open["tp"]),
        "mode": ev_open.get("mode"),
        "plan": ev_open.get("plan"),
        "exit_time": None,
        "exit_price": None,
        "status": None,
        "pnl_pct": None,
        "pnl_usdt": None,
        "reason": None,
        "partials": [],
    }
    context.trades_by_symbol.setdefault(symbol, [])
    context.trade_index[(symbol, ev_open["id"])] = len(context.trades_by_symbol[symbol])
    context.trades_by_symbol[symbol].append(row)


def _record_partial_event(
    context: QuietRunContext,
    symbol: str,
    ev_partial: Dict[str, Any],
) -> None:
    idx = context.trade_index.get((symbol, ev_partial["id"]))
    if idx is None:
        return
    context.trades_by_symbol[symbol][idx]["partials"].append(
        {
            "exit_time": ev_partial["exit_time"],
            "exit_price": float(ev_partial["exit_price"]),
            "reason": ev_partial.get("reason"),
            "fraction": float(ev_partial.get("fraction", 0.0)),
            "pnl_pct": float(ev_partial.get("pnl_pct", 0.0)),
            "pnl_usdt": float(ev_partial.get("pnl_usdt", 0.0)),
        }
    )


def _record_close_event(
    context: QuietRunContext,
    symbol: str,
    ev_close: Dict[str, Any],
) -> None:
    idx = context.trade_index.get((symbol, ev_close["id"]))
    if idx is None:
        return
    row = context.trades_by_symbol[symbol][idx]
    row["exit_time"] = ev_close["exit_time"]
    row["exit_price"] = float(ev_close["exit_price"])
    row["status"] = ev_close["status"]
    row["pnl_pct"] = float(ev_close["pnl_pct"])
    row["pnl_usdt"] = float(ev_close["pnl_usdt"])
    row["reason"] = ev_close.get("reason")


def _make_bank(starting_capital: float, position_size: float) -> Dict[str, Any]:
    capital = float(starting_capital)
    return {
        "balance": capital,
        "locked": 0.0,
        "position_size": float(position_size),
        "peak": capital,
        "max_dd": 0.0,
    }


def _record_step_events(
    context: QuietRunContext,
    symbol: str,
    ev_open: Optional[Dict[str, Any]],
    ev_close: Optional[Dict[str, Any]],
    ev_partial: Optional[Dict[str, Any]],
    bank: Dict[str, Any],
) -> None:
    if ev_open is not None:
        _record_open_event(context, symbol, ev_open)

    if ev_partial is not None:
        _record_partial_event(context, symbol, ev_partial)

    if ev_close is not None:
        _record_close_event(context, symbol, ev_close)

    if ev_close is not None or ev_partial is not None:
        ev_time = (
            ev_close["exit_time"] if ev_close is not None else ev_partial["exit_time"]
        )
        context.equity_events.append((ev_time, float(bank["balance"])))


def _stream_step_update(
    s: SymbolState,
    bank: Dict[str, Any],
    ev_open: Optional[Dict[str, Any]],
    ev_close: Optional[Dict[str, Any]],
    ev_partial: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "bank_balance": float(bank["balance"]),
        "bank_locked": float(bank["locked"]),
        "bank_free": float(bank["balance"] - bank["locked"]),
        "wins": s.wins,
        "losses": s.losses,
        "pnl": float(s.pnl),
        "open_trade": ev_open,
        "close_trade": ev_close,
        "partial_close": ev_partial,
    }


def _candle_payload_decimals(symbol: str) -> int:
    if symbol.startswith("FX_"):
        pair = symbol[3:]
        return 3 if pair.endswith("JPY") else 5
    return 8


def _append_candles(context: QuietRunContext, s: SymbolState) -> None:
    c = context.candles_by_symbol.setdefault(
        s.symbol,
        {"time": [], "open": [], "high": [], "low": [], "close": []},
    )
    if len(s.times_sec) == len(s.times):
        c["time"].extend(s.times_sec.astype("int64").tolist())
    else:
        c["time"].extend(_times_to_unix_seconds(s.times).tolist())
    decimals = _candle_payload_decimals(s.symbol)
    c["open"].extend(s.opens.astype(float).round(decimals).tolist())
    c["high"].extend(s.highs.astype(float).round(decimals).tolist())
    c["low"].extend(s.lows.astype(float).round(decimals).tolist())
    c["close"].extend(s.closes.astype(float).round(decimals).tolist())


def _dedupe_equity_events(equity_events: List[tuple]) -> List[Dict[str, Any]]:
    equity_events.sort(key=lambda x: _to_epoch_ns(x[0]) or 0)
    points: List[Dict[str, Any]] = []
    for t, bal in equity_events:
        points.append(
            {
                "time": _to_iso(t) + "Z",
                "balance": round(float(bal), 2),
            }
        )

    if not points:
        return []

    deduped: List[Dict[str, Any]] = []
    for pt in points:
        if deduped and deduped[-1]["time"] == pt["time"]:
            deduped[-1] = pt
        else:
            deduped.append(pt)
    return deduped


def _latest_state_time(states_by_symbol: Dict[str, SymbolState]) -> Optional[Any]:
    latest_ns: Optional[int] = None
    latest_value: Optional[Any] = None
    for state in states_by_symbol.values():
        if state is None or len(state.times) == 0:
            continue
        value = state.times[-1]
        ns = _to_epoch_ns(value)
        if ns is None:
            continue
        if latest_ns is None or ns > latest_ns:
            latest_ns = ns
            latest_value = value
    return latest_value


def _summarize_equity_events(
    starting_capital: float,
    equity_events: List[tuple],
) -> tuple[float, float, float]:
    peak = float(starting_capital)
    max_dd = 0.0

    for _, bal in sorted(equity_events, key=lambda x: _to_epoch_ns(x[0]) or 0):
        balance = float(bal)
        if balance > peak:
            peak = balance
        if peak > 0.0:
            max_dd = max(max_dd, (peak - balance) / peak)

    max_dd_usd = peak * max_dd
    return peak, max_dd * 100.0, max_dd_usd


def _compute_excursions(
    symbols: List[SymbolState],
    trades_by_symbol: Dict[str, List[Dict[str, Any]]],
    lookahead: int,
) -> List[Dict[str, Any]]:
    """Compute MAE / MFE / lookahead-exit% using already-loaded states."""
    out: List[Dict[str, Any]] = []
    by_sym = {s.symbol: s for s in symbols}

    for sym, trades in trades_by_symbol.items():
        s = by_sym.get(sym)
        if s is None or len(s.times) == 0:
            continue
        if len(s.times_sec) == len(s.times):
            t_ns = s.times_sec.astype("int64") * 1_000_000_000
        else:
            t_ns = _times_to_epoch_ns(s.times)
        out.extend(
            _compute_excursions_for_arrays(
                trades,
                t_ns,
                s.highs.astype(float),
                s.lows.astype(float),
                s.closes.astype(float),
                lookahead,
            )
        )
    return out


def _compute_excursions_for_arrays(
    trades: List[Dict[str, Any]],
    t_ns: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    lookahead: int,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if len(t_ns) == 0:
        return out
    first_ns = int(t_ns[0])
    last_ns = int(t_ns[-1])

    for t in trades:
        # Only closed trades belong in analytics.
        if t.get("exit_time") is None:
            continue

        entry_iso = t.get("entry_time")
        entry_price = t.get("entry_price")
        if entry_iso is None or entry_price is None:
            continue

        entry_ns = _to_epoch_ns(entry_iso)
        if entry_ns is None:
            continue
        if entry_ns < first_ns or entry_ns >= last_ns:
            continue

        idx = int(np.searchsorted(t_ns, entry_ns, side="left"))
        if idx >= len(t_ns) - 1:
            continue

        j_end = min(idx + lookahead, len(t_ns) - 1)
        window_h = highs[idx + 1 : j_end + 1]
        window_l = lows[idx + 1 : j_end + 1]
        if window_h.size == 0:
            continue

        ep = float(entry_price)
        if t.get("side") == "LONG":
            mfe = (float(np.max(window_h)) - ep) / ep * 100.0
            mae = (float(np.min(window_l)) - ep) / ep * 100.0
            exit_pct = (float(closes[j_end]) - ep) / ep * 100.0
        else:
            mfe = (ep - float(np.min(window_l))) / ep * 100.0
            mae = (ep - float(np.max(window_h))) / ep * 100.0
            exit_pct = (ep - float(closes[j_end])) / ep * 100.0

        out.append(
            {
                "id": t["id"],
                "side": t["side"],
                "entry_time": entry_iso,
                "entry_price": round(ep, 2),
                "mae_pct": round(mae, 2),
                "mfe_pct": round(mfe, 2),
                "exit_pct": round(exit_pct, 2),
                "bars": j_end - idx,
            }
        )

    return out


def _compute_excursions_from_ltf_data(
    symbols: List[str],
    trades_by_symbol: Dict[str, List[Dict[str, Any]]],
    start: date,
    end: date,
    ltf_tf: str,
    lookahead: int,
) -> List[Dict[str, Any]]:
    """Compute excursions after a sharded run without keeping all data in RAM.

    Only full-range LTF OHLC is loaded per symbol. No HTF, no 1m, no strategy
    prep. This keeps the analytics accurate while the main backtest remains
    chunked.
    """
    out: List[Dict[str, Any]] = []
    load_end = end + timedelta(days=1)

    for sym in symbols:
        trades = trades_by_symbol.get(sym, [])
        if not trades:
            continue

        try:
            df = binance_data.load_candles_cached(sym, start, load_end, ltf_tf)
        except Exception as exc:  # noqa: BLE001
            log.warning("Failed to load LTF candles for excursion %s: %s", sym, exc)
            continue

        if df.empty:
            continue

        idx = _coerce_datetime_index(df.index)
        t_ns = idx.values.astype("datetime64[ns]").astype("int64")
        highs = df["High"].to_numpy(dtype=float)
        lows = df["Low"].to_numpy(dtype=float)
        closes = df["Close"].to_numpy(dtype=float)

        out.extend(_compute_excursions_for_arrays(trades, t_ns, highs, lows, closes, lookahead))

        del df
        gc.collect()

    return out


def _build_quiet_result(
    symbols: List[str],
    states_by_symbol: Dict[str, SymbolState],
    bank: Dict[str, Any],
    context: QuietRunContext,
    lookahead: int,
    include_candles: bool,
    excursion_trades: List[Dict[str, Any]],
    *,
    symbol_errors: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    starting_capital = float(context.starting_capital)
    end_balance = float(bank["balance"])

    equity_events = list(context.equity_events)
    final_time = _latest_state_time(states_by_symbol)
    if final_time is not None:
        equity_events.append((final_time, end_balance))

    equity_points = _dedupe_equity_events(equity_events)

    per_symbol: List[Dict[str, Any]] = []
    for sym in symbols:
        s = states_by_symbol.get(sym)
        sym_trades = context.trades_by_symbol.get(sym, [])
        entry: Dict[str, Any] = {
            "symbol": sym,
            "wins": int(s.wins) if s is not None else 0,
            "losses": int(s.losses) if s is not None else 0,
            "pnl": float(s.pnl) if s is not None else 0.0,
            "trades": sym_trades,
        }
        if include_candles:
            entry["candles"] = context.candles_by_symbol.get(
                sym, {"time": [], "open": [], "high": [], "low": [], "close": []}
            )
        per_symbol.append(entry)

    peak_balance, max_dd_pct, max_dd_usd = _summarize_equity_events(
        starting_capital,
        equity_events,
    )
    pnl_usd = end_balance - starting_capital
    pnl_pct = (pnl_usd / starting_capital * 100.0) if starting_capital > 0 else 0.0

    wins_total = sum(1 for tr in excursion_trades if tr.get("exit_pct", 0) >= 0)
    losses_total = len(excursion_trades) - wins_total
    avg_mae = (
        float(np.mean([tr["mae_pct"] for tr in excursion_trades]))
        if excursion_trades
        else 0.0
    )
    avg_mfe = (
        float(np.mean([tr["mfe_pct"] for tr in excursion_trades]))
        if excursion_trades
        else 0.0
    )
    avg_exit = (
        float(np.mean([tr["exit_pct"] for tr in excursion_trades]))
        if excursion_trades
        else 0.0
    )
    longs = sum(1 for tr in excursion_trades if tr["side"] == "LONG")
    shorts = sum(1 for tr in excursion_trades if tr["side"] == "SHORT")
    wr = (wins_total / len(excursion_trades) * 100.0) if excursion_trades else 0.0

    symbol_errors = symbol_errors or {}

    return {
        "starting_capital": starting_capital,
        "end_balance": round(end_balance, 6),
        "peak_balance": round(peak_balance, 2),
        "pnl_usd": round(pnl_usd, 2),
        "pnl_pct": round(pnl_pct, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "cancelled": bool(context.cancelled),
        "symbol_errors": symbol_errors,
        "symbols_with_errors": symbol_errors,
        "equity_curve": {
            "schema": "equity-curve/v1",
            "run_done": True,
            "start_capital": starting_capital,
            "end_balance": end_balance,
            "pnl_usd": round(pnl_usd, 2),
            "pnl_pct": round(pnl_pct, 2),
            "peak_balance": round(peak_balance, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "max_drawdown_usd": round(max_dd_usd, 2),
            "points": equity_points,
        },
        "excursion": {
            "schema": "excursion-analytics/v1",
            "run_done": True,
            "lookahead_bars": lookahead,
            "count": len(excursion_trades),
            "win_rate_pct": round(wr, 2),
            "wins": wins_total,
            "losses": losses_total,
            "avg_mae_pct": round(avg_mae, 2),
            "avg_mfe_pct": round(avg_mfe, 2),
            "avg_exit_pct": round(avg_exit, 2),
            "side_breakdown": {
                "long": {"count": longs},
                "short": {"count": shorts},
            },
            "trades": excursion_trades,
        },
        "per_symbol": per_symbol,
        "bid_update_log": context.bid_update_log,
        "rebalance_log": context.rebalance_log,
    }


def _run_quiet_compute(
    states: List[SymbolState],
    bank: Dict[str, Any],
    fee: float,
    lookahead: int,
    include_candles: bool,
    *,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    context: Optional[QuietRunContext] = None,
    first_bar_index: int = 1,
    compute_excursion: bool = True,
) -> Dict[str, Any]:
    """Synchronous quiet backtest.

    This is live-order compatible without replaying every sub-tick. For each
    LTF bar it computes the order in which symbols would have reached their
    last sub-tick in the WebSocket streamer, then calls `_step_symbol` once
    per symbol.

    Position size rebalance:
    every ~6 calendar months the next bid is multiplied by the half-year
    equity factor.

    Example:
        anchor equity = 10_000
        current equity = 11_000
        half-year pnl = +10%
        old bid = 100
        new bid = 110

        anchor equity = 10_000
        current equity = 9_000
        half-year pnl = -10%
        old bid = 100
        new bid = 90
    """
    active = [
        s for s in states if not s.error and s.total_bars > max(first_bar_index, 0)
    ]

    if context is None:
        context = QuietRunContext(
            starting_capital=float(bank["balance"]),
            initial_pos_size=float(bank.get("position_size", 0.0)),
            rebalance_anchor_equity=float(bank["balance"]),
        )

    for s in active:
        context.trades_by_symbol.setdefault(s.symbol, [])

    max_bars = max((s.total_bars for s in active), default=0)
    PROGRESS_STRIDE = 1024

    for i in range(first_bar_index, max_bars):
        if (i & (PROGRESS_STRIDE - 1)) == 0:
            if progress_cb is not None:
                try:
                    progress_cb(i, max_bars)
                except Exception:  # noqa: BLE001
                    pass
            if should_stop is not None and should_stop():
                context.cancelled = True
                break

        for s in _ordered_symbols_for_quiet_bar(active, i):
            ev_open, ev_close, ev_partial = _step_symbol(s, i, bank, fee)
            _record_step_events(
                context,
                s.symbol,
                ev_open,
                ev_close,
                ev_partial,
                bank,
            )

    states_by_symbol = {s.symbol: s for s in states if not s.error}

    if compute_excursion:
        excursion_trades = _compute_excursions(
            list(states_by_symbol.values()),
            context.trades_by_symbol,
            lookahead,
        )
    else:
        excursion_trades = []

    return _build_quiet_result(
        [s.symbol for s in states],
        states_by_symbol,
        bank,
        context,
        lookahead,
        include_candles,
        excursion_trades,
        symbol_errors={s.symbol: s.error for s in states if s.error},
    )


# ---------------------------------------------------------------------------
# Quiet public entry point
# ---------------------------------------------------------------------------


async def run_quiet_backtest(
    symbols: List[str],
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    starting_capital: float,
    position_size: float,
    strategy_config: Dict[str, Any],
    fee: float,
    lookahead: int,
    include_candles: bool,
    *,
    strategy_id: str = "smc_fixed_tp",
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """Async quiet backtest with sequential half-year shards.

    The shard loop is sequential on purpose. Time shards cannot be safely
    parallelised because the bank, open positions, active POIs, strategy
    cooldowns and partial-close state are path-dependent.

    Optional speed switch:
        strategy_config["_quiet_live_parity"] = False

    When False, quiet mode does not load 1m timestamps and simply processes
    symbols in the input order inside each LTF bar. This is faster and usually
    produces the same strategy quality, but may differ from WebSocket live
    parity if multiple symbols compete for the same shared bank in the same
    bar.
    """
    canon: List[str] = [binance_data.normalize_symbol(s) for s in symbols]
    if not canon:
        return {"error": "No symbols provided"}

    # Internal quiet-only keys are removed before passing config to the strategy.
    quiet_live_parity = bool(strategy_config.get("_quiet_live_parity", True))
    quiet_shard_days = int(strategy_config.get("_quiet_shard_days", QUIET_SHARD_DAYS))
    quiet_warmup_days = int(strategy_config.get("_quiet_warmup_days", QUIET_WARMUP_DAYS))
    quiet_prep_concurrency = max(
        1,
        int(strategy_config.get("_quiet_prep_concurrency", 1)),
    )
    strategy_params = {
        k: v for k, v in dict(strategy_config or {}).items() if not k.startswith("_quiet_")
    }

    load_subbars = "counts" if quiet_live_parity else False
    if quiet_shard_days > 0:
        windows = _iter_quiet_windows(start, end, shard_days=quiet_shard_days)
    else:
        windows = [(start, end + timedelta(days=1))]
    full_range_mode = len(windows) == 1
    total_prep_steps = max(1, len(windows) * len(canon))
    prep_done = 0

    if progress_cb is not None:
        progress_cb("prep", 0, total_prep_steps)

    bank = _make_bank(starting_capital, position_size)
    context = QuietRunContext(
        starting_capital=float(starting_capital),
        initial_pos_size=float(position_size),
        rebalance_anchor_equity=float(starting_capital),
    )

    # Last successful shard state per symbol. Keeps runtime state while only
    # retaining the latest shard's arrays, not the whole multi-year dataset.
    states_by_symbol: Dict[str, SymbolState] = {}
    last_error_by_symbol: Dict[str, str] = {}
    ever_loaded_symbol: set[str] = set()

    first_global_compute = True

    for shard_idx, (window_start, window_end_exclusive) in enumerate(windows):
        if should_stop is not None and should_stop():
            context.cancelled = True
            break

        shard_states: List[SymbolState] = []
        prep_sem = asyncio.Semaphore(quiet_prep_concurrency)

        async def _prep_one(sym: str) -> tuple[str, SymbolState]:
            try:
                async with prep_sem:
                    ss = await asyncio.to_thread(
                        _prepare_symbol_window,
                        sym,
                        window_start,
                        window_end_exclusive,
                        htf_tf,
                        ltf_tf,
                        strategy_params,
                        strategy_id=strategy_id,
                        previous_state=states_by_symbol.get(sym),
                        load_subbars=load_subbars,
                        warmup_days=quiet_warmup_days,
                    )
            except BaseException as exc:  # noqa: BLE001
                log.exception("Quiet shard prep failed for %s", sym)
                ss = SymbolState(symbol=sym, timeframe=ltf_tf, error=str(exc))
            return sym, ss

        prep_tasks = [asyncio.create_task(_prep_one(sym)) for sym in canon]
        for prep_task in asyncio.as_completed(prep_tasks):
            sym, ss = await prep_task

            if ss.error:
                last_error_by_symbol[sym] = ss.error
            else:
                ever_loaded_symbol.add(sym)
                context.trades_by_symbol.setdefault(sym, [])
                if include_candles:
                    _append_candles(context, ss)
                shard_states.append(ss)

            prep_done += 1
            if progress_cb is not None:
                progress_cb("prep", prep_done, total_prep_steps)

            await asyncio.sleep(0)

        if not shard_states:
            continue

        def _compute_progress(i: int, total: int) -> None:
            if progress_cb is not None:
                # Global compute progress is approximate but monotonic by shard.
                done = shard_idx * 10_000 + i
                max_total = max(1, len(windows) * 10_000)
                progress_cb("compute", min(done, max_total), max_total)

        first_bar_index = 1 if first_global_compute else 0
        await asyncio.to_thread(
            _run_quiet_compute,
            shard_states,
            bank,
            fee,
            lookahead,
            include_candles,
            progress_cb=_compute_progress,
            should_stop=should_stop,
            context=context,
            first_bar_index=first_bar_index,
            compute_excursion=False,
        )
        context.excursion_trades.extend(
            _compute_excursions(shard_states, context.trades_by_symbol, lookahead)
        )

        first_global_compute = False

        # Keep only latest shard state per symbol; runtime fields have already
        # been mutated by `_run_quiet_compute` and will be carried next shard.
        for ss in shard_states:
            states_by_symbol[ss.symbol] = ss

        del shard_states

        if context.cancelled:
            break

    if not states_by_symbol:
        errors = {sym: last_error_by_symbol.get(sym, "No data") for sym in canon}
        return {
            "error": "No symbol has enough data",
            "symbol_errors": errors,
            "symbols_with_errors": errors,
            "starting_capital": starting_capital,
            "end_balance": starting_capital,
            "pnl_usd": 0.0,
            "pnl_pct": 0.0,
            "peak_balance": starting_capital,
            "max_drawdown_pct": 0.0,
            "max_drawdown_usd": 0.0,
            "equity_curve": {"schema": "equity-curve/v1", "points": []},
            "excursion": {"schema": "excursion-analytics/v1", "trades": []},
            "per_symbol": [],
        }

    if progress_cb is not None:
        progress_cb("excursion", 0, len(canon))

    # Accurate post-run excursion analytics. In sharded mode these are computed
    # per shard above so we do not force a slow full-range LTF reload.
    if full_range_mode:
        excursion_trades = await asyncio.to_thread(
            _compute_excursions,
            list(states_by_symbol.values()),
            context.trades_by_symbol,
            lookahead,
        )
    else:
        excursion_trades = context.excursion_trades

    if progress_cb is not None:
        progress_cb("excursion", len(canon), len(canon))

    symbol_errors = {
        sym: last_error_by_symbol[sym]
        for sym in canon
        if sym not in ever_loaded_symbol and sym in last_error_by_symbol
    }

    return _sanitize_frontend_times(
        _build_quiet_result(
            canon,
            states_by_symbol,
            bank,
            context,
            lookahead,
            include_candles,
            excursion_trades,
            symbol_errors=symbol_errors,
        )
    )


# ---------------------------------------------------------------------------
# WebSocket streaming runner
# ---------------------------------------------------------------------------


async def _prepare_live_states(
    ws: WebSocket,
    symbols: List[str],
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    strategy_config: Dict[str, Any],
    *,
    strategy_id: str,
    starting_capital: float,
    position_size: float,
    load_subbars: Any,
    should_stop: Callable[[], bool],
) -> List[SymbolState]:
    states: List[SymbolState] = []

    for sym in symbols:
        if should_stop():
            break

        await _send(ws, {"type": "loading", "symbol": sym})

        try:
            ss = await asyncio.to_thread(
                _prepare_stream_symbol,
                sym,
                start,
                end,
                htf_tf,
                ltf_tf,
                strategy_config,
                strategy_id=strategy_id,
                load_subbars=load_subbars,
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to prepare %s", sym)
            ss = SymbolState(symbol=sym, timeframe=ltf_tf, error=str(exc))

        states.append(ss)
        if should_stop():
            break

        if ss.error:
            await _send(
                ws,
                {
                    "type": "init",
                    "symbol": sym,
                    "timeframe": ltf_tf,
                    "total_bars": 0,
                    "error": ss.error,
                },
            )
        else:
            await _send(
                ws,
                {
                    "type": "init",
                    "symbol": sym,
                    "timeframe": ltf_tf,
                    "total_bars": ss.total_bars,
                    "starting_capital": starting_capital,
                    "position_size": position_size,
                    "first_time": _to_unix_seconds(ss.times[0]),
                    "last_time": _to_unix_seconds(ss.times[-1]),
                },
            )

    return states


async def stream_backtest(ws: WebSocket) -> None:
    """Owns the WebSocket lifecycle for one streaming backtest."""
    await ws.accept()
    state = {"speed": 50.0, "paused": False, "stop": False}

    async def control_reader() -> None:
        try:
            while not state["stop"]:
                msg = await ws.receive_json()
                cmd = msg.get("cmd")
                if cmd == "speed":
                    state["speed"] = max(0.0, float(msg.get("value", 50)))
                elif cmd == "pause":
                    state["paused"] = bool(msg.get("value", True))
                elif cmd == "stop":
                    state["stop"] = True
                    return
        except (WebSocketDisconnect, RuntimeError):
            state["stop"] = True

    reader_task: Optional[asyncio.Task] = None
    try:
        cfg = await ws.receive_json()
        symbols_in: List[str] = cfg["symbols"] if "symbols" in cfg else [cfg["symbol"]]
        symbols: List[str] = [binance_data.normalize_symbol(s) for s in symbols_in]
        start = _parse_date(cfg["start"])
        end = _parse_date(cfg["end"])
        htf_tf = cfg.get("htf", "1d")
        ltf_tf = cfg.get("ltf", "1h")
        strategy_id = str(cfg.get("strategy_id", "smc_fixed_tp"))
        starting_capital = float(cfg.get("starting_capital", 10000.0))
        position_size = float(cfg.get("position_size", 100.0))

        strategy_config: Dict[str, Any] = dict(cfg.get("strategy_config") or {})
        if "rr" in cfg and "rr" not in strategy_config:
            strategy_config["rr"] = float(cfg["rr"])

        fee = float(cfg.get("fee", 0.0))
        state["speed"] = float(cfg.get("speed", 50.0))

        reader_task = asyncio.create_task(control_reader())

        states = await _prepare_live_states(
            ws,
            symbols,
            start,
            end,
            htf_tf,
            ltf_tf,
            strategy_config,
            strategy_id=strategy_id,
            starting_capital=starting_capital,
            position_size=position_size,
            load_subbars="events",
            should_stop=lambda: bool(state["stop"]),
        )

        active = [s for s in states if not s.error and s.total_bars > 1]
        if not active:
            details = {
                s.symbol: s.error or f"Only {s.total_bars} prepared bars"
                for s in states
            }
            await _send(
                ws,
                {
                    "type": "error",
                    "message": "No symbol has enough data",
                    "details": details,
                },
            )
            return

        bank = _make_bank(starting_capital, position_size)

        await _send(
            ws,
            {
                "type": "ready",
                "symbols": [s.symbol for s in active],
                "bank": {
                    "balance": bank["balance"],
                    "position_size": bank["position_size"],
                },
            },
        )

        max_bars = max(s.total_bars for s in active)
        active_symbols = [s.symbol for s in active]
        symbol_to_batch_index = {sym: idx for idx, sym in enumerate(active_symbols)}
        pending_ticks: List[list] = []

        async def flush_ticks() -> None:
            if not pending_ticks:
                return
            payload = {
                "type": "tick_batch",
                "symbols": active_symbols,
                "events": pending_ticks.copy(),
            }
            pending_ticks.clear()
            await ws.send_text(json.dumps(payload, separators=(",", ":")))

        for i in range(1, max_bars):
            if state["stop"]:
                break

            sub_counts = {}
            for s in active:
                if i >= s.total_bars:
                    sub_counts[s.symbol] = 0
                    continue
                n_sub = (
                    int(s.sub_ends[i] - s.sub_starts[i])
                    if i < len(s.sub_starts)
                    else 0
                )
                sub_counts[s.symbol] = n_sub if n_sub > 0 else 1

            max_subticks = max((c for c in sub_counts.values() if c > 0), default=1)

            for k in range(max_subticks):
                for s in active:
                    if i >= s.total_bars:
                        continue

                    n_sub = sub_counts[s.symbol]
                    if k >= n_sub:
                        continue

                    is_last_sym = k == n_sub - 1
                    real_n = (
                        int(s.sub_ends[i] - s.sub_starts[i])
                        if i < len(s.sub_starts)
                        else 0
                    )

                    if real_n > 0:
                        idx = int(s.sub_starts[i]) + k
                        sub_c = float(s.sub_c[idx])
                        sub_v = float(s.sub_v[idx])
                        sub_ts = (
                            int(s.sub_times_sec[idx])
                            if idx < len(s.sub_times_sec)
                            else _to_unix_seconds(s.sub_times[idx])
                        )
                    else:
                        sub_c = float(s.closes[i])
                        sub_v = 0.0
                        sub_ts = (
                            int(s.times_sec[i])
                            if i < len(s.times_sec)
                            else _to_unix_seconds(s.times[i])
                        )

                    event_open = event_close = event_partial = None
                    if is_last_sym:
                        event_open, event_close, event_partial = _step_symbol(
                            s, i, bank, fee
                        )

                    candle_ts = (
                        int(s.times_sec[i])
                        if i < len(s.times_sec)
                        else _to_unix_seconds(s.times[i])
                    )
                    tick = [
                        symbol_to_batch_index[s.symbol],
                        i,
                        k,
                        1 if is_last_sym else 0,
                        candle_ts,
                        sub_ts,
                        sub_c,
                        sub_v,
                    ]
                    if is_last_sym or event_open or event_close or event_partial:
                        tick.append(
                            _stream_step_update(
                                s,
                                bank,
                                event_open,
                                event_close,
                                event_partial,
                            )
                        )
                    pending_ticks.append(tick)

                    speed = state["speed"]
                    if speed > 0:
                        batch_target = min(
                            STREAM_MAX_BATCH_EVENTS,
                            max(
                                1,
                                int(speed * STREAM_BATCH_INTERVAL_SECONDS),
                            ),
                        )
                    else:
                        batch_target = 1

                    if len(pending_ticks) >= batch_target:
                        await flush_ticks()

                        while state["paused"] and not state["stop"]:
                            await asyncio.sleep(0.05)

                        speed = state["speed"]
                        if speed > 0:
                            await asyncio.sleep(STREAM_BATCH_INTERVAL_SECONDS)
                        else:
                            await asyncio.sleep(0)

                if state["stop"]:
                    break

        await flush_ticks()

        await _send(
            ws,
            {
                "type": "done",
                "bank_balance": float(bank["balance"]),
                "max_drawdown": float(bank["max_dd"] * 100),
                "symbols": [
                    {
                        "symbol": s.symbol,
                        "wins": s.wins,
                        "losses": s.losses,
                        "pnl": float(s.pnl),
                    }
                    for s in active
                ],
            },
        )
        state["stop"] = True

    except WebSocketDisconnect:
        log.info("WebSocket disconnected")
    except Exception as exc:  # noqa: BLE001
        log.exception("Stream error")
        try:
            await _send(ws, {"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        state["stop"] = True
        if reader_task is not None:
            try:
                reader_task.cancel()
            except Exception:
                pass
        try:
            await ws.close()
        except Exception:
            pass
