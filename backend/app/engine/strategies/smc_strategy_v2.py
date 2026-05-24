"""
SMC strategy v2 with an Efficiency Ratio market-state split.

This implementation starts as a copy of `smc_strategy.py` and keeps the same
entry/exit mechanics, then adds one market-regime coefficient:

  * efficiency_ratio (0..1): market-state split point. Above it, the strategy
    trades directional SMC setups; below it, it can trade structured ranges
    from the range edge. 0 disables the split. Existing positions are still
    managed normally.

The base implementation mirrors the offline backtest:
  * HTF (e.g. 1d): EMA200 trend filter + market-structure based BOS trend
    (lookback=3) and a 0.5% distance-from-EMA confirmation.
  * LTF (e.g. 1h): bullish AND bearish Fair Value Gaps tracked across bars,
    market-structure swing highs/lows (lookback=5), entry on a tap into an
    active FVG with a fixed risk:reward take-profit (default 2.0).
  * FVGs are removed once mitigated (bullish FVG mitigated when low <= bot,
    bearish FVG mitigated when high >= top), exactly like the backtest.

The strategy is stateful: across `on_data` calls it keeps the list of active
FVGs and the index of the last bar already processed, so multiple ticks on
overlapping kline windows do not re-emit the same signal nor lose past gaps.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

from app.engine.strategy_base import (
    BaseStrategy,
    ParamType,
    StrategyDeclaration,
    StrategyParam,
)
from app.engine.strategy_registry import register_strategy


TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w"]


@register_strategy
class SMCStrategyV2(BaseStrategy):
    EFFICIENCY_LOOKBACK = 50

    @classmethod
    def declare(cls) -> StrategyDeclaration:
        return StrategyDeclaration(
            id="smc_er_v2",
            name="SMC ER v2",
            version="2.0.0",
            description=(
                "SMC Fixed TP v2 with an Efficiency Ratio market-state split. "
                "High ER trades directional SMC setups; low ER can trade "
                "structured range edges instead of blocking every flat market."
            ),
            htf_timeframe="1d",
            ltf_timeframe="1h",
            supported_timeframes=TIMEFRAMES,
            tags=["smc", "trend-following", "fvg", "efficiency-ratio"],
            params=[
                StrategyParam("htf_lookback", ParamType.INT, 3, label="HTF Lookback", min=1, max=10, step=1),
                StrategyParam("ltf_lookback", ParamType.INT, 5, label="LTF Lookback", min=1, max=20, step=1),
                StrategyParam("rr", ParamType.FLOAT, 1, label="Risk:Reward", min=0.5, max=10.0, step=0.1),
                StrategyParam("sl_pct", ParamType.FLOAT, 15.0, label="Stop Loss %", min=0.1, max=50.0, step=0.1),
                StrategyParam("ema_dist_threshold", ParamType.FLOAT, 0.5, label="EMA Distance %", min=0.0, max=10.0, step=0.1),
                StrategyParam(
                    "efficiency_ratio",
                    ParamType.FLOAT,
                    0.0,
                    label="Efficiency Ratio",
                    description=(
                        "0..1 market-state threshold. 0 disables the split. "
                        "Above the threshold, entries require directional SMC "
                        "conditions; below it, the strategy may trade structured "
                        f"range edges over the last {cls.EFFICIENCY_LOOKBACK} "
                        "LTF bars."
                    ),
                    min=0.0,
                    max=1.0,
                    step=0.01,
                ),
                StrategyParam("ema_length", ParamType.INT, 200, label="EMA Length", min=20, max=500, step=1),
                StrategyParam(
                    "block_concurrent",
                    ParamType.BOOL,
                    True,
                    label="Block while in trade",
                ),
                StrategyParam(
                    "enable_partial_tp",
                    ParamType.BOOL,
                    True,
                    label="Enable Partial TP / Trailing",
                ),
                StrategyParam(
                    "partial_tp_pct",
                    ParamType.FLOAT,
                    3.0,
                    label="Partial TP trigger %",
                    description="Optional. Disable to skip partial TP.",
                    min=0.5,
                    max=50.0,
                    step=0.1,
                    optional=True,
                ),
                StrategyParam(
                    "partial_tp_size",
                    ParamType.FLOAT,
                    70.0,
                    label="Partial TP size %",
                    description="Optional. Disable to skip partial TP.",
                    min=10.0,
                    max=90.0,
                    step=5.0,
                    optional=True,
                ),
                StrategyParam(
                    "trail_pullback_pct",
                    ParamType.FLOAT,
                    1.5,
                    label="Trail pullback %",
                    description="Optional. Required only when partial TP is enabled.",
                    min=0.1,
                    max=20.0,
                    step=0.1,
                    optional=True,
                ),
                StrategyParam(
                    "max_hold_bars",
                    ParamType.INT,
                    0,
                    label="Max hold bars (time-stop)",
                    description=(
                        "Optional. Force-close the position after N LTF bars "
                        "if neither SL/TP/partial fired. Disable to keep the "
                        "position open indefinitely."
                    ),
                    min=1,
                    max=2000,
                    step=1,
                    optional=True,
                ),
                StrategyParam(
                    "move_sl_to_breakeven",
                    ParamType.BOOL,
                    False,
                    label="Move SL to break-even after partial TP",
                    description=(
                        "Once the partial TP fires, tighten the stop-loss to "
                        "the entry price so the remaining position cannot "
                        "turn into a loss."
                    ),
                ),
                StrategyParam(
                    "unblock_after_partial",
                    ParamType.BOOL,
                    False,
                    label="Allow new entries after partial TP",
                    description=(
                        "Lift the 'block while in trade' guard once the "
                        "partial TP has fired, so the strategy can take new "
                        "setups while the runner is trailing."
                    ),
                ),
                StrategyParam(
                    "cooldown_bars_after_sl",
                    ParamType.INT,
                    0,
                    label="Cooldown bars after SL",
                    description=(
                        "Optional. After a stop-loss exit, block new entries "
                        "for N LTF bars to avoid revenge entries during a "
                        "stop-run cluster. Disable to enter immediately."
                    ),
                    min=1,
                    max=200,
                    step=1,
                    optional=True,
                ),
                StrategyParam(
                    "atr_min_pct",
                    ParamType.FLOAT,
                    0.0,
                    label="ATR min % (volatility filter)",
                    description=(
                        "Optional. Skip new entries when ATR(14)/close on "
                        "the LTF is below this percentage. Filters out "
                        "low-volatility chop. Disable to take all setups."
                    ),
                    min=0.05,
                    max=10.0,
                    step=0.05,
                    optional=True,
                ),
            ],
        )

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.htf_lookback: int = int(self.config["htf_lookback"])
        self.ltf_lookback: int = int(self.config["ltf_lookback"])
        self.rr: float = float(self.config["rr"])
        self.sl_pct: float = float(self.config["sl_pct"])
        self.ema_dist_threshold: float = float(self.config["ema_dist_threshold"])
        self.efficiency_ratio: float = max(
            0.0,
            min(1.0, float(self.config.get("efficiency_ratio", 0.0) or 0.0)),
        )
        self.ema_length: int = int(self.config["ema_length"])
        self.block_concurrent: bool = bool(self.config["block_concurrent"])

        # Partial TP / trailing-stop are fully optional. Any of the three
        # knobs missing or set to None disables the feature gracefully so a
        # caller can omit them from the config.
        def _opt_float(key: str) -> Optional[float]:
            v = self.config.get(key, None)
            try:
                return float(v) if v is not None else None
            except (TypeError, ValueError):
                return None

        enable_flag = self.config.get("enable_partial_tp", None)
        self.partial_tp_pct: Optional[float] = _opt_float("partial_tp_pct")
        self.partial_tp_size: Optional[float] = _opt_float("partial_tp_size")
        self.trail_pullback_pct: Optional[float] = _opt_float("trail_pullback_pct")
        self.enable_partial_tp: bool = bool(
            (True if enable_flag is None else enable_flag)
            and self.partial_tp_pct is not None
            and self.partial_tp_size is not None
            and self.trail_pullback_pct is not None
        )

        # Optional time-stop: force-close after N LTF bars if no SL/TP/partial.
        _max_hold = self.config.get("max_hold_bars", None)
        try:
            mh = int(_max_hold) if _max_hold is not None else 0
        except (TypeError, ValueError):
            mh = 0
        self.max_hold_bars: Optional[int] = mh if mh > 0 else None

        # Optional break-even SL move + unblock-after-partial. Both default
        # to False so existing configs behave exactly as before.
        self.move_sl_to_breakeven: bool = bool(
            self.config.get("move_sl_to_breakeven", False)
        )
        self.unblock_after_partial: bool = bool(
            self.config.get("unblock_after_partial", False)
        )

        # Optional cooldown after a stop-loss exit (in LTF bars).
        _cd = self.config.get("cooldown_bars_after_sl", None)
        try:
            cd = int(_cd) if _cd is not None else 0
        except (TypeError, ValueError):
            cd = 0
        self.cooldown_bars_after_sl: Optional[int] = cd if cd > 0 else None
        self._cooldown_remaining: int = 0

        # Optional ATR-based volatility filter (% of price).
        _atr_min = self.config.get("atr_min_pct", None)
        try:
            am = float(_atr_min) if _atr_min is not None else 0.0
        except (TypeError, ValueError):
            am = 0.0
        self.atr_min_pct: Optional[float] = am if am > 0.0 else None

        # Side of the currently-open position ("LONG" / "SHORT") or None.
        # Maintained via lifecycle hooks; used to suppress new entries when
        # `block_concurrent` is True.
        self._open_side: Optional[str] = None
        # Per-position trackers for partial-TP / trailing-stop logic.
        self._peak_ret_pct: float = 0.0   # best favourable return seen so far (%)
        self._partial_done: bool = False  # True once partial-TP has fired
        self._bars_held: int = 0          # LTF bars elapsed since entry
        self._sl_floor: Optional[float] = None  # tightened SL (e.g. break-even)

        # Stateful trackers (per strategy instance, i.e. per pair).
        self._active_bull_fvgs: List[Dict[str, float]] = []
        self._active_bear_fvgs: List[Dict[str, float]] = []
        # Timestamp (ns) of the last LTF bar we have already incorporated into
        # the FVG/mitigation state. Prevents double-processing on overlapping
        # fetches.
        self._last_ltf_ts: Optional[pd.Timestamp] = None

    # ------------------------------------------------------------------ #
    # Helpers — direct ports of the offline detection routines.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _detect_market_structure(df: pd.DataFrame, lookback: int) -> pd.DataFrame:
        """Trend / Swing High / Swing Low — same algorithm as the optimizer."""
        out = df.copy()
        highs = out["High"].values
        lows = out["Low"].values
        closes = out["Close"].values
        n = len(out)

        trend = np.zeros(n, dtype=int)
        last_sh_val = np.full(n, np.nan)
        last_sl_val = np.full(n, np.nan)

        current_sh = np.nan
        current_sl = np.nan
        current_trend = 1

        for i in range(lookback * 2, n):
            window_highs = highs[i - lookback * 2 : i + 1]
            window_lows = lows[i - lookback * 2 : i + 1]

            if highs[i - lookback] == np.max(window_highs):
                current_sh = highs[i - lookback]
            if lows[i - lookback] == np.min(window_lows):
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

        out["Trend"] = trend
        out["Swing_High"] = last_sh_val
        out["Swing_Low"] = last_sl_val
        return out

    @staticmethod
    def _detect_fvgs(df: pd.DataFrame) -> pd.DataFrame:
        """Bullish + bearish Fair Value Gaps (same definition as the optimizer)."""
        out = df.copy()
        highs = out["High"].values
        lows = out["Low"].values
        n = len(out)

        bull_top = np.full(n, np.nan)
        bull_bot = np.full(n, np.nan)
        bear_top = np.full(n, np.nan)
        bear_bot = np.full(n, np.nan)

        for i in range(2, n):
            # Bullish FVG: low[i] > high[i-2]
            if lows[i] > highs[i - 2]:
                bull_bot[i] = highs[i - 2]
                bull_top[i] = lows[i]
            # Bearish FVG: high[i] < low[i-2]
            if highs[i] < lows[i - 2]:
                bear_bot[i] = highs[i]
                bear_top[i] = lows[i - 2]

        out["Bull_FVG_Top"] = bull_top
        out["Bull_FVG_Bot"] = bull_bot
        out["Bear_FVG_Top"] = bear_top
        out["Bear_FVG_Bot"] = bear_bot
        return out

    @classmethod
    def _latest_efficiency_ratio(cls, closes: pd.Series) -> Optional[float]:
        """Kaufman-style ER over the latest LTF close window."""
        if closes is None or len(closes) <= cls.EFFICIENCY_LOOKBACK:
            return None
        arr = pd.to_numeric(closes, errors="coerce").to_numpy(dtype=float)
        window = arr[-(cls.EFFICIENCY_LOOKBACK + 1):]
        if not np.all(np.isfinite(window)):
            return None
        direction = abs(float(window[-1] - window[0]))
        volatility = float(np.sum(np.abs(np.diff(window))))
        if volatility <= 0.0:
            return 0.0
        return max(0.0, min(1.0, direction / volatility))

    @classmethod
    def _range_context(cls, ltf: pd.DataFrame) -> Optional[Dict[str, float]]:
        """Compact recent range description for low-ER markets."""
        if ltf is None or len(ltf) < cls.EFFICIENCY_LOOKBACK:
            return None

        window = ltf.iloc[-cls.EFFICIENCY_LOOKBACK:]
        range_high = float(window["High"].max())
        range_low = float(window["Low"].min())
        close = float(ltf.iloc[-1]["Close"])
        width = range_high - range_low
        if close <= 0.0 or width <= 0.0:
            return None

        pos = (close - range_low) / width
        return {
            "high": range_high,
            "low": range_low,
            "mid": range_low + width * 0.5,
            "pos": max(0.0, min(1.0, float(pos))),
            "width_pct": width / close * 100.0,
        }

    # ------------------------------------------------------------------ #
    # State maintenance.
    # ------------------------------------------------------------------ #
    def _advance_state(self, ltf: pd.DataFrame) -> None:
        """Iterate over LTF bars not yet seen, accumulate FVGs, drop mitigated.

        Mirrors the optimizer loop body that updates the active FVG lists.
        """
        if "Open_Time" in ltf.columns:
            times = pd.to_datetime(ltf["Open_Time"]).values
        else:
            times = ltf.index.values

        start_idx = 0
        if self._last_ltf_ts is not None:
            # Process only bars strictly newer than the last seen.
            mask = times > np.datetime64(self._last_ltf_ts)
            if mask.any():
                start_idx = int(np.argmax(mask))
            else:
                return

        highs = ltf["High"].values
        lows = ltf["Low"].values
        bull_tops = ltf["Bull_FVG_Top"].values
        bull_bots = ltf["Bull_FVG_Bot"].values
        bear_tops = ltf["Bear_FVG_Top"].values
        bear_bots = ltf["Bear_FVG_Bot"].values

        for i in range(start_idx, len(ltf)):
            if not np.isnan(bull_tops[i]):
                self._active_bull_fvgs.append(
                    {"top": float(bull_tops[i]), "bot": float(bull_bots[i]), "mitigated": False}
                )
            if not np.isnan(bear_tops[i]):
                self._active_bear_fvgs.append(
                    {"top": float(bear_tops[i]), "bot": float(bear_bots[i]), "mitigated": False}
                )

            # Mitigate against this bar's range.
            for fvg in self._active_bull_fvgs:
                if not fvg["mitigated"] and lows[i] <= fvg["bot"]:
                    fvg["mitigated"] = True
            for fvg in self._active_bear_fvgs:
                if not fvg["mitigated"] and highs[i] >= fvg["top"]:
                    fvg["mitigated"] = True

            self._active_bull_fvgs = [f for f in self._active_bull_fvgs if not f["mitigated"]]
            self._active_bear_fvgs = [f for f in self._active_bear_fvgs if not f["mitigated"]]

            # Burn one bar off any active SL-cooldown.
            if self._cooldown_remaining > 0:
                self._cooldown_remaining -= 1

        self._last_ltf_ts = pd.Timestamp(times[-1])

    def reset_state(self) -> None:
        """Clear all FVGs and last-seen pointer (used when timeframe/symbol changes)."""
        super().reset_state()
        self._active_bull_fvgs.clear()
        self._active_bear_fvgs.clear()
        self._last_ltf_ts = None
        self._open_side = None
        self._peak_ret_pct = 0.0
        self._partial_done = False
        self._bars_held = 0
        self._sl_floor = None
        self._cooldown_remaining = 0

    # ------------------------------------------------------------------ #
    # Position lifecycle — used to gate concurrent entries.
    # ------------------------------------------------------------------ #
    def after_position_enter(self, signal: Dict[str, Any]) -> None:
        super().after_position_enter(signal)
        side = signal.get("action") or signal.get("side")
        if side in ("LONG", "SHORT"):
            self._open_side = side
        self._peak_ret_pct = 0.0
        self._partial_done = False
        self._bars_held = 0
        self._sl_floor = None

    def after_position_exit(self, position: Dict[str, Any], reason: str) -> None:
        super().after_position_exit(position, reason)
        self._open_side = None
        self._peak_ret_pct = 0.0
        self._partial_done = False
        self._bars_held = 0
        self._sl_floor = None
        # Arm the post-SL cooldown so we don't re-enter into a stop-run
        # cluster on the very next bar.
        if reason == "SL" and self.cooldown_bars_after_sl is not None:
            self._cooldown_remaining = int(self.cooldown_bars_after_sl)

    # ------------------------------------------------------------------ #
    # Exit logic — owned by the strategy.
    # ------------------------------------------------------------------ #
    def on_position_check(
        self,
        position: Dict[str, Any],
        bar: Dict[str, float],
        fee: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Combined exit logic: SL / TP / partial-TP / trailing-stop.

        Priority (in order, on the same bar):
          1. SL hit  -> full close at SL price.
          2. TP hit  -> full close at TP price.
          3. Partial TP: if unrealised return >= ``partial_tp_pct`` and the
             partial has not fired yet, close ``partial_tp_size %`` of the
             remaining position at the bar close.
          4. Trailing stop: once the partial fired, track the favourable peak
             of the unrealised return and close the rest as soon as the
             return retraces by ``trail_pullback_pct`` from that peak.

        All returned dicts contain a ``fraction`` field (0..1] that tells
        the caller how much of the *current remaining* position to close.
        """
        side = position.get("side") or position.get("action")
        entry = float(position["entry_price"])
        sl = float(position["sl"])
        tp = float(position["tp"]) if position.get("tp") is not None else None
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar.get("close", high))

        # Tighten the active SL if a floor was set (e.g. break-even after
        # partial TP). For LONG we move SL UP (max), for SHORT we move it
        # DOWN (min) so the stop only ever gets closer to entry.
        if self._sl_floor is not None:
            if side == "LONG":
                sl = max(sl, self._sl_floor)
            else:
                sl = min(sl, self._sl_floor)

        # Count this bar against the time-stop budget. Done up front so the
        # counter advances even when SL/TP fire on this very bar.
        self._bars_held += 1

        def _ret(price: float) -> float:
            r = (price - entry) / entry if side == "LONG" else (entry - price) / entry
            return r - fee

        # 1) Stop-loss has absolute priority.
        if side == "LONG" and low <= sl:
            return {"reason": "SL", "exit_price": sl, "ret_pct": _ret(sl), "fraction": 1.0}
        if side == "SHORT" and high >= sl:
            return {"reason": "SL", "exit_price": sl, "ret_pct": _ret(sl), "fraction": 1.0}

        # 2) Fixed take-profit.
        if tp is not None:
            if side == "LONG" and high >= tp:
                return {"reason": "TP", "exit_price": tp, "ret_pct": _ret(tp), "fraction": 1.0}
            if side == "SHORT" and low <= tp:
                return {"reason": "TP", "exit_price": tp, "ret_pct": _ret(tp), "fraction": 1.0}

        # 3) Time-stop has lower priority than SL/TP (which fire intra-bar
        # at known prices) but higher priority than partial/trail. Applies
        # regardless of whether partial-TP is enabled.
        if (
            self.max_hold_bars is not None
            and self._bars_held >= self.max_hold_bars
        ):
            return {
                "reason": "TIME_STOP",
                "exit_price": close,
                "ret_pct": _ret(close),
                "fraction": 1.0,
            }

        # 4 & 5) Partial-TP and trailing-stop work off the bar close.
        if not self.enable_partial_tp:
            return None

        cur_ret_pct = _ret(close) * 100.0
        # Track favourable peak for the trailing logic.
        if cur_ret_pct > self._peak_ret_pct:
            self._peak_ret_pct = cur_ret_pct

        # Partial fires once when profit first reaches the trigger.
        if not self._partial_done and cur_ret_pct >= self.partial_tp_pct:
            self._partial_done = True
            # Break-even: tighten the SL to entry on the *next* bar.
            if self.move_sl_to_breakeven:
                self._sl_floor = entry
            # Unblock new entries once the runner is "free money".
            if self.unblock_after_partial:
                self._open_side = None
            return {
                "reason": "PARTIAL_TP",
                "exit_price": close,
                "ret_pct": _ret(close),
                "fraction": max(0.0, min(1.0, self.partial_tp_size / 100.0)),
            }

        # Trail: only after the partial has fired, close on a pullback from
        # the favourable peak.
        if self._partial_done and (self._peak_ret_pct - cur_ret_pct) >= self.trail_pullback_pct:
            return {
                "reason": "TRAIL_STOP",
                "exit_price": close,
                "ret_pct": _ret(close),
                "fraction": 1.0,
            }

        return None

    # ------------------------------------------------------------------ #
    # Public hook.
    # ------------------------------------------------------------------ #
    def on_data(
        self, htf_df: pd.DataFrame, ltf_df: pd.DataFrame
    ) -> Optional[Dict[str, Any]]:
        # If a position is already open and concurrent entries are blocked,
        # do not emit any new entry signal — regardless of side.
        if self.block_concurrent and self._open_side is not None:
            return None

        # Post-SL cooldown: skip entries until the cooldown bars have elapsed.
        if self._cooldown_remaining > 0:
            return None

        # Need enough HTF history for EMA200 + structure and at least one
        # full lookback window on LTF.
        if (
            htf_df is None
            or ltf_df is None
            or htf_df.empty
            or ltf_df.empty
            or len(htf_df) < self.ema_length + self.htf_lookback * 2 + 2
            or len(ltf_df) < self.ltf_lookback * 2 + 3
        ):
            return None

        # ---- HTF: EMA200 + structure --------------------------------- #
        htf = htf_df.copy()
        htf["EMA_200"] = ta.ema(htf["Close"], length=self.ema_length)
        htf = htf.dropna(subset=["EMA_200"])
        if htf.empty:
            return None
        htf = self._detect_market_structure(htf, lookback=self.htf_lookback)

        latest_htf = htf.iloc[-1]
        htf_trend = int(latest_htf["Trend"])
        dist_ema = (
            (latest_htf["Close"] - latest_htf["EMA_200"]) / latest_htf["EMA_200"] * 100.0
        )

        # ---- LTF: FVGs + structure ----------------------------------- #
        ltf = self._detect_fvgs(ltf_df)
        ltf = self._detect_market_structure(ltf, lookback=self.ltf_lookback)

        # Update FVG state with all yet-unseen bars (including the latest).
        self._advance_state(ltf)

        latest = ltf.iloc[-1]
        close = float(latest["Close"])
        high = float(latest["High"])
        low = float(latest["Low"])
        swing_high = float(latest["Swing_High"]) if not pd.isna(latest["Swing_High"]) else np.nan
        swing_low = float(latest["Swing_Low"]) if not pd.isna(latest["Swing_Low"]) else np.nan

        # ATR-based volatility filter: skip entries when the LTF is too
        # quiet (chop). Computed only when the user enabled the filter.
        if self.atr_min_pct is not None and close > 0:
            atr_series = ta.atr(
                ltf["High"], ltf["Low"], ltf["Close"], length=14
            )
            if atr_series is not None and len(atr_series) > 0:
                atr_val = atr_series.iloc[-1]
                if pd.notna(atr_val):
                    atr_pct = float(atr_val) / close * 100.0
                    if atr_pct < self.atr_min_pct:
                        return None

        current_er = self._latest_efficiency_ratio(ltf["Close"])
        if self.efficiency_ratio > 0.0 and current_er is None:
            return None

        trend_allowed = (
            self.efficiency_ratio <= 0.0
            or (current_er is not None and current_er >= self.efficiency_ratio)
        )
        range_ctx: Optional[Dict[str, float]] = None
        range_allowed = False
        if self.efficiency_ratio > 0.0 and current_er is not None:
            range_ctx = self._range_context(ltf)
            if range_ctx is not None:
                min_width_pct = max(float(self.atr_min_pct or 0.0) * 4.0, 0.20)
                range_allowed = (
                    current_er < self.efficiency_ratio
                    and range_ctx["width_pct"] >= min_width_pct
                )

        # ---- LONG entry --------------------------------------------- #
        if trend_allowed and htf_trend == 1 and dist_ema > self.ema_dist_threshold:
            for fvg in self._active_bull_fvgs:
                # Tap-in confirmation, same predicate as the optimizer.
                if low <= fvg["top"] and close > fvg["bot"]:
                    if np.isnan(swing_low) or swing_low >= close:
                        continue
                    # Risk-based TP from market structure (swing low).
                    risk = close - swing_low
                    tp_price = close + risk * self.rr
                    # Stop loss = whichever is CLOSER to entry: structural
                    # swing low or fixed-percent cap. The cap only kicks in
                    # when the swing is further than `sl_pct` away — so it
                    # acts purely as a loss-protection mechanism.
                    sl_cap = close * (1.0 - self.sl_pct / 100.0)
                    sl_price = max(float(swing_low), sl_cap)
                    return {
                        "action": "LONG",
                        "price": close,
                        "sl": sl_price,
                        "tp": tp_price,
                        "risk": risk,
                        "rr": self.rr,
                        "mode": "TREND",
                        "fvg": {"top": fvg["top"], "bot": fvg["bot"]},
                        "htf_trend": htf_trend,
                        "dist_ema": dist_ema,
                    }

        # ---- SHORT entry -------------------------------------------- #
        if trend_allowed and htf_trend == -1 and dist_ema < -self.ema_dist_threshold:
            for fvg in self._active_bear_fvgs:
                if high >= fvg["bot"] and close < fvg["top"]:
                    if np.isnan(swing_high) or swing_high <= close:
                        continue
                    # Risk-based TP from market structure (swing high).
                    risk = swing_high - close
                    tp_price = close - risk * self.rr
                    # Stop loss = whichever is CLOSER to entry: structural
                    # swing high or fixed-percent cap.
                    sl_cap = close * (1.0 + self.sl_pct / 100.0)
                    sl_price = min(float(swing_high), sl_cap)
                    return {
                        "action": "SHORT",
                        "price": close,
                        "sl": sl_price,
                        "tp": tp_price,
                        "risk": risk,
                        "rr": self.rr,
                        "mode": "TREND",
                        "fvg": {"top": fvg["top"], "bot": fvg["bot"]},
                        "htf_trend": htf_trend,
                        "dist_ema": dist_ema,
                    }

        # ---- RANGE entries ------------------------------------------ #
        # Low ER is not always bad. If price is near a recent range edge and
        # volatility is still alive, use the FVG tap as a mean-reversion setup
        # toward the midpoint instead of blocking every flat market.
        if range_allowed and range_ctx is not None:
            edge = 0.25
            min_effective_rr = 0.35

            if range_ctx["pos"] <= edge:
                for fvg in self._active_bull_fvgs:
                    if low <= fvg["top"] and close > fvg["bot"]:
                        if np.isnan(swing_low) or swing_low >= close:
                            continue
                        risk = close - swing_low
                        if risk <= 0.0:
                            continue
                        rr_tp = close + risk * self.rr
                        tp_price = min(rr_tp, range_ctx["mid"])
                        if tp_price <= close:
                            continue
                        if (tp_price - close) / risk < min_effective_rr:
                            continue
                        sl_cap = close * (1.0 - self.sl_pct / 100.0)
                        sl_price = max(float(swing_low), sl_cap)
                        return {
                            "action": "LONG",
                            "price": close,
                            "sl": sl_price,
                            "tp": tp_price,
                            "risk": risk,
                            "rr": self.rr,
                            "mode": "RANGE",
                            "fvg": {"top": fvg["top"], "bot": fvg["bot"]},
                            "range": range_ctx,
                            "htf_trend": htf_trend,
                            "dist_ema": dist_ema,
                        }

            if range_ctx["pos"] >= 1.0 - edge:
                for fvg in self._active_bear_fvgs:
                    if high >= fvg["bot"] and close < fvg["top"]:
                        if np.isnan(swing_high) or swing_high <= close:
                            continue
                        risk = swing_high - close
                        if risk <= 0.0:
                            continue
                        rr_tp = close - risk * self.rr
                        tp_price = max(rr_tp, range_ctx["mid"])
                        if tp_price >= close:
                            continue
                        if (close - tp_price) / risk < min_effective_rr:
                            continue
                        sl_cap = close * (1.0 + self.sl_pct / 100.0)
                        sl_price = min(float(swing_high), sl_cap)
                        return {
                            "action": "SHORT",
                            "price": close,
                            "sl": sl_price,
                            "tp": tp_price,
                            "risk": risk,
                            "rr": self.rr,
                            "mode": "RANGE",
                            "fvg": {"top": fvg["top"], "bot": fvg["bot"]},
                            "range": range_ctx,
                            "htf_trend": htf_trend,
                            "dist_ema": dist_ema,
                        }

        return None
