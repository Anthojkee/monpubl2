"""
Backtest runner for the SMC strategy.

Operates on candles built from cached aggTrades. Logic is a faithful port of
`smc_optimizer.run_smc_backtest` from the offline tooling, with results turned
into structured Trade entries (open/close timestamps, prices, side, P&L).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import List, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from app.backtest import binance_data

log = logging.getLogger("backtest.runner")


# ---------------------------------------------------------------------------- #
# Strategy primitives (mirrored from smc_optimizer for byte-for-byte parity).
# ---------------------------------------------------------------------------- #
def _detect_market_structure(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
    highs = df["High"].values
    lows = df["Low"].values
    closes = df["Close"].values
    n = len(df)
    trend = np.zeros(n, dtype=int)
    last_sh_val = np.full(n, np.nan)
    last_sl_val = np.full(n, np.nan)

    current_sh = np.nan
    current_sl = np.nan
    current_trend = 1

    for i in range(lookback * 2, n):
        wh = highs[i - lookback * 2 : i + 1]
        wl = lows[i - lookback * 2 : i + 1]
        if highs[i - lookback] == np.max(wh):
            current_sh = highs[i - lookback]
        if lows[i - lookback] == np.min(wl):
            current_sl = lows[i - lookback]

        if not np.isnan(current_sh) and closes[i] > current_sh:
            current_trend = 1
            current_sh = np.nan
        if not np.isnan(current_sl) and closes[i] < current_sl:
            current_trend = -1
            current_sl = np.nan

        trend[i] = current_trend
        last_sh_val[i] = current_sh
        last_sl_val[i] = current_sl

    df = df.copy()
    df["Trend"] = trend
    df["Swing_High"] = last_sh_val
    df["Swing_Low"] = last_sl_val
    return df


def _detect_ltf_pois(df: pd.DataFrame) -> pd.DataFrame:
    highs = df["High"].values
    lows = df["Low"].values
    n = len(df)
    bull_top = np.full(n, np.nan)
    bull_bot = np.full(n, np.nan)
    bear_top = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan)
    for i in range(2, n):
        if lows[i] > highs[i - 2]:
            bull_bot[i] = highs[i - 2]
            bull_top[i] = lows[i]
        if highs[i] < lows[i - 2]:
            bear_bot[i] = highs[i]
            bear_top[i] = lows[i - 2]
    df = df.copy()
    df["Bull_FVG_Top"] = bull_top
    df["Bull_FVG_Bot"] = bull_bot
    df["Bear_FVG_Top"] = bear_top
    df["Bear_FVG_Bot"] = bear_bot
    return _detect_market_structure(df, lookback=5)


# ---------------------------------------------------------------------------- #
# Result types.
# ---------------------------------------------------------------------------- #
@dataclass
class BacktestTrade:
    symbol: str
    side: str
    entry_time: str
    entry_price: float
    sl: float
    tp: float
    exit_time: Optional[str]
    exit_price: Optional[float]
    status: str  # WON | LOST | OPEN
    pnl_pct: float

    def to_dict(self) -> dict:
        return self.__dict__


@dataclass
class SymbolResult:
    symbol: str
    trades: List[BacktestTrade] = field(default_factory=list)
    wins: int = 0
    losses: int = 0
    final_balance: float = 0.0
    max_drawdown: float = 0.0
    equity_curve: List[dict] = field(default_factory=list)  # {time, balance}
    candles: List[dict] = field(default_factory=list)  # {time, o,h,l,c}
    timeframe: str = ""
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "trades": [t.to_dict() for t in self.trades],
            "wins": self.wins,
            "losses": self.losses,
            "total_trades": self.wins + self.losses,
            "win_rate": (self.wins / max(1, self.wins + self.losses)) * 100.0,
            "final_balance": self.final_balance,
            "max_drawdown": self.max_drawdown,
            "equity_curve": self.equity_curve,
            "candles": self.candles,
            "timeframe": self.timeframe,
            "error": self.error,
        }


# ---------------------------------------------------------------------------- #
# Single-symbol backtest.
# ---------------------------------------------------------------------------- #
def _run_one_symbol(
    symbol: str,
    start: date,
    end: date,
    htf_tf: str,
    ltf_tf: str,
    starting_capital: float,
    risk_per_trade: float,
    rr: float,
    fee: float,
) -> SymbolResult:
    result = SymbolResult(symbol=symbol)

    trades_df = binance_data.load_trades(symbol, start, end)
    if trades_df.empty:
        result.error = "No local data — download aggTrades first"
        return result

    htf = binance_data.build_candles(trades_df, htf_tf)
    ltf = binance_data.build_candles(trades_df, ltf_tf)
    if len(htf) < 220 or len(ltf) < 50:
        result.error = "Not enough candles for backtest"
        return result

    htf["EMA_200"] = ta.ema(htf["Close"], length=200)
    htf.dropna(inplace=True)
    htf = _detect_market_structure(htf, lookback=3)
    htf["Dist_EMA"] = (htf["Close"] - htf["EMA_200"]) / htf["EMA_200"] * 100.0

    htf_subset = htf.reset_index().rename(columns={"index": "Close_Time", "Trend": "HTF_Trend"})
    if "timestamp" in htf_subset.columns:
        htf_subset = htf_subset.rename(columns={"timestamp": "Close_Time"})
    htf_subset = htf_subset[["Close_Time", "HTF_Trend", "Dist_EMA"]].copy()
    htf_subset["Close_Time"] = pd.to_datetime(htf_subset["Close_Time"]).dt.tz_localize(None)
    htf_subset.sort_values("Close_Time", inplace=True)

    ltf = _detect_ltf_pois(ltf)
    ltf = ltf.reset_index().rename(columns={"index": "Open_Time"})
    if "timestamp" in ltf.columns:
        ltf = ltf.rename(columns={"timestamp": "Open_Time"})
    ltf["Open_Time"] = pd.to_datetime(ltf["Open_Time"]).dt.tz_localize(None)
    ltf.sort_values("Open_Time", inplace=True)

    merged = pd.merge_asof(
        ltf, htf_subset, left_on="Open_Time", right_on="Close_Time", direction="backward"
    )
    merged.dropna(subset=["HTF_Trend", "Dist_EMA"], inplace=True)
    merged.reset_index(drop=True, inplace=True)

    opens = merged["Open"].values
    highs = merged["High"].values
    lows = merged["Low"].values
    closes = merged["Close"].values
    times = merged["Open_Time"].values

    htf_trends = merged["HTF_Trend"].values
    dist_emas = merged["Dist_EMA"].values
    swing_highs = merged["Swing_High"].values
    swing_lows = merged["Swing_Low"].values
    bull_tops = merged["Bull_FVG_Top"].values
    bull_bots = merged["Bull_FVG_Bot"].values
    bear_tops = merged["Bear_FVG_Top"].values
    bear_bots = merged["Bear_FVG_Bot"].values

    active_bull, active_bear = [], []

    in_trade = False
    trade_type = None
    sl_price = tp_price = entry_price = 0.0
    entry_time: Optional[str] = None

    balance = starting_capital
    equity = [{"time": pd.Timestamp(times[0]).isoformat() if len(times) else "", "balance": balance}]
    peak = balance
    max_dd = 0.0

    for i in range(1, len(merged)):
        if not np.isnan(bull_tops[i]):
            active_bull.append({"top": bull_tops[i], "bot": bull_bots[i], "mitigated": False})
        if not np.isnan(bear_tops[i]):
            active_bear.append({"top": bear_tops[i], "bot": bear_bots[i], "mitigated": False})

        for f in active_bull:
            if not f["mitigated"] and lows[i] <= f["bot"]:
                f["mitigated"] = True
        for f in active_bear:
            if not f["mitigated"] and highs[i] >= f["top"]:
                f["mitigated"] = True

        active_bull = [f for f in active_bull if not f["mitigated"]]
        active_bear = [f for f in active_bear if not f["mitigated"]]

        if not in_trade:
            if htf_trends[i] == 1 and dist_emas[i] > 0.5:
                for f in active_bull:
                    if lows[i] <= f["top"] and closes[i] > f["bot"]:
                        sl = swing_lows[i]
                        if np.isnan(sl) or sl >= closes[i]:
                            continue
                        risk = closes[i] - sl
                        in_trade = True
                        trade_type = "LONG"
                        entry_price = float(closes[i])
                        sl_price = float(sl)
                        tp_price = entry_price + risk * rr
                        entry_time = pd.Timestamp(times[i]).isoformat()
                        break
            elif htf_trends[i] == -1 and dist_emas[i] < -0.5:
                for f in active_bear:
                    if highs[i] >= f["bot"] and closes[i] < f["top"]:
                        sl = swing_highs[i]
                        if np.isnan(sl) or sl <= closes[i]:
                            continue
                        risk = sl - closes[i]
                        in_trade = True
                        trade_type = "SHORT"
                        entry_price = float(closes[i])
                        sl_price = float(sl)
                        tp_price = entry_price - risk * rr
                        entry_time = pd.Timestamp(times[i]).isoformat()
                        break
            continue

        # In a trade — check SL/TP.
        closed = False
        ret = 0.0
        exit_price = 0.0
        status = ""
        if trade_type == "LONG":
            if lows[i] <= sl_price:
                ret = -risk_per_trade - fee
                exit_price = sl_price
                status = "LOST"
                closed = True
            elif highs[i] >= tp_price:
                ret = (rr * risk_per_trade) - fee
                exit_price = tp_price
                status = "WON"
                closed = True
        else:  # SHORT
            if highs[i] >= sl_price:
                ret = -risk_per_trade - fee
                exit_price = sl_price
                status = "LOST"
                closed = True
            elif lows[i] <= tp_price:
                ret = (rr * risk_per_trade) - fee
                exit_price = tp_price
                status = "WON"
                closed = True

        if closed:
            balance *= 1.0 + ret
            peak = max(peak, balance)
            dd = (peak - balance) / peak if peak > 0 else 0.0
            max_dd = max(max_dd, dd)
            equity.append({"time": pd.Timestamp(times[i]).isoformat(), "balance": float(balance)})
            result.trades.append(
                BacktestTrade(
                    symbol=symbol,
                    side=trade_type,
                    entry_time=entry_time or "",
                    entry_price=entry_price,
                    sl=sl_price,
                    tp=tp_price,
                    exit_time=pd.Timestamp(times[i]).isoformat(),
                    exit_price=float(exit_price),
                    status=status,
                    pnl_pct=float(ret * 100),
                )
            )
            if status == "WON":
                result.wins += 1
            else:
                result.losses += 1
            in_trade = False
            trade_type = None

    result.final_balance = float(balance)
    result.max_drawdown = float(max_dd * 100)
    result.equity_curve = equity
    result.timeframe = ltf_tf

    # Cap candles to keep payload reasonable. ~20k bars covers 2+ years of 1h.
    MAX_CANDLES = 20_000
    rows = list(zip(times, opens, highs, lows, closes))
    if len(rows) > MAX_CANDLES:
        step = len(rows) // MAX_CANDLES + 1
        rows = rows[::step]
    result.candles = [
        {
            "time": int(pd.Timestamp(t).timestamp()),
            "o": float(o),
            "h": float(h),
            "l": float(low),
            "c": float(c),
        }
        for t, o, h, low, c in rows
    ]
    return result


# ---------------------------------------------------------------------------- #
# Public entry-point.
# ---------------------------------------------------------------------------- #
def run_backtest(
    symbols: List[str],
    start: date,
    end: date,
    htf_tf: str = "1d",
    ltf_tf: str = "1h",
    starting_capital: float = 10000.0,
    risk_per_trade: float = 0.01,
    rr: float = 2.0,
    fee: float = 0.0,
) -> dict:
    by_symbol = []
    for sym in symbols:
        try:
            r = _run_one_symbol(
                sym, start, end, htf_tf, ltf_tf, starting_capital, risk_per_trade, rr, fee
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("Backtest error for %s", sym)
            r = SymbolResult(symbol=sym, error=str(exc))
        by_symbol.append(r.to_dict())

    total_wins = sum(s["wins"] for s in by_symbol)
    total_losses = sum(s["losses"] for s in by_symbol)
    return {
        "params": {
            "symbols": symbols,
            "start": start.isoformat(),
            "end": end.isoformat(),
            "htf": htf_tf,
            "ltf": ltf_tf,
            "starting_capital": starting_capital,
            "risk_per_trade": risk_per_trade,
            "rr": rr,
            "fee": fee,
        },
        "summary": {
            "total_trades": total_wins + total_losses,
            "wins": total_wins,
            "losses": total_losses,
            "win_rate": (total_wins / max(1, total_wins + total_losses)) * 100.0,
        },
        "symbols": by_symbol,
        "ran_at": datetime.utcnow().isoformat(),
    }
