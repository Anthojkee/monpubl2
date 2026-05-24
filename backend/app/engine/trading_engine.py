"""
Trading engine: iterates over each user's active pairs, runs the SMC strategy
per pair with isolated state, executes new signals (sim or real), and watches
existing OPEN trades to close them on SL / TP hits.

Key design decisions:
* One `SMCStrategy` instance per (user, symbol, timeframe) tuple — strategies
  are stateful (active FVGs, last-seen LTF bar) and must NOT be shared.
* On each tick we re-read active pairs from the DB, so toggling a pair's
  `active` flag from the UI takes effect on the next tick.
* Simulation mode debits/credits `User.sim_balance`; real mode does the same
  on `User.real_balance` and additionally sends a market order to Binance.
* No more than one OPEN trade per (user, symbol, mode) at a time.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Optional, Tuple

import ccxt
import pandas as pd
from sqlalchemy.orm import Session

from app.database import SessionLocal, Trade, User, UserPair
from app.engine.strategies.smc_strategy import SMCStrategy

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("trading_engine")


HTF_TIMEFRAME = "1d"
LTF_TIMEFRAME = "1h"
HTF_LIMIT = 500
LTF_LIMIT = 500


class TradingEngine:
    def __init__(self, user_id: int):
        self.user_id = user_id
        # Per-pair strategy state, keyed by symbol.
        self._strategies: Dict[str, SMCStrategy] = {}
        # Cached exchange handle, rebuilt if user keys change.
        self._exchange: Optional[ccxt.binance] = None
        self._exchange_keys: Tuple[Optional[str], Optional[str], bool] = (None, None, True)

    # ------------------------------------------------------------------ #
    # Exchange helpers.
    # ------------------------------------------------------------------ #
    def _get_exchange(self, user: User) -> ccxt.binance:
        keys = (user.binance_api_key, user.binance_secret_key, bool(user.is_simulation))
        if self._exchange is None or keys != self._exchange_keys:
            ex = ccxt.binance(
                {
                    "apiKey": user.binance_api_key or "",
                    "secret": user.binance_secret_key or "",
                    "enableRateLimit": True,
                }
            )
            self._exchange = ex
            self._exchange_keys = keys
        return self._exchange

    def _fetch_ohlcv(self, exchange: ccxt.binance, symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(
            ohlcv, columns=["Open_Time", "Open", "High", "Low", "Close", "Volume"]
        )
        df["Open_Time"] = pd.to_datetime(df["Open_Time"], unit="ms")
        return df

    # ------------------------------------------------------------------ #
    # Position management.
    # ------------------------------------------------------------------ #
    @staticmethod
    def _balance_field(is_sim: bool) -> str:
        return "sim_balance" if is_sim else "real_balance"

    def _has_open_trade(
        self, db: Session, symbol: str, is_sim: bool
    ) -> Optional[Trade]:
        return (
            db.query(Trade)
            .filter(
                Trade.user_id == self.user_id,
                Trade.symbol == symbol,
                Trade.status == "OPEN",
                Trade.is_simulation == is_sim,
            )
            .first()
        )

    def _open_trade(
        self,
        db: Session,
        user: User,
        symbol: str,
        signal: dict,
    ) -> None:
        bid = float(user.bid_amount or 0)
        if bid <= 0:
            log.warning("Bid amount is 0 — skipping signal for %s", symbol)
            return

        is_sim = bool(user.is_simulation)
        balance_field = self._balance_field(is_sim)
        balance = float(getattr(user, balance_field) or 0)
        if balance < bid:
            log.warning(
                "Insufficient %s balance for %s: have %.2f, need %.2f",
                "sim" if is_sim else "real",
                symbol,
                balance,
                bid,
            )
            return

        # Debit the bid from available capital.
        setattr(user, balance_field, balance - bid)

        trade = Trade(
            user_id=user.id,
            symbol=symbol,
            side=signal["action"],
            entry_price=float(signal["price"]),
            sl=float(signal["sl"]),
            tp=float(signal["tp"]),
            status="OPEN",
            is_simulation=is_sim,
            timestamp=datetime.utcnow(),
        )
        db.add(trade)
        db.commit()
        log.info(
            "[%s] OPEN %s %s @ %.6f sl=%.6f tp=%.6f (mode=%s)",
            user.id,
            signal["action"],
            symbol,
            signal["price"],
            signal["sl"],
            signal["tp"],
            "sim" if is_sim else "real",
        )

        if not is_sim:
            try:
                exchange = self._get_exchange(user)
                side = "buy" if signal["action"] == "LONG" else "sell"
                # Convert USDT bid to base-asset amount via current price.
                amount = bid / float(signal["price"])
                exchange.create_market_order(symbol, side, amount)
                log.info("Real market order sent: %s %s amount=%s", side, symbol, amount)
            except Exception as exc:  # noqa: BLE001
                log.error("Real order failed for %s: %s", symbol, exc)

    def _close_trade_if_hit(
        self,
        db: Session,
        user: User,
        trade: Trade,
        strategy: "SMCStrategy",
        latest_open: float,
        latest_high: float,
        latest_low: float,
        latest_close: float,
    ) -> None:
        """Delegate the close decision to the strategy.

        The strategy's :py:meth:`on_position_check` returns either ``None`` or
        ``{"reason", "exit_price", "ret_pct"}``. The engine is responsible
        only for accounting (debit / credit the user balance).
        """
        if trade.sl is None:
            log.warning("Trade %s missing SL, cannot evaluate exit", trade.id)
            return

        position = {
            "side": trade.side,
            "entry_price": float(trade.entry_price),
            "sl": float(trade.sl),
            "tp": float(trade.tp) if trade.tp is not None else None,
        }
        bar = {
            "open": latest_open,
            "high": latest_high,
            "low": latest_low,
            "close": latest_close,
        }

        # Allow the strategy to mutate / veto the close intent.
        exit_signal = strategy.on_position_check(position, bar)
        if exit_signal is None:
            return

        intent = strategy.before_position_exit(position, str(exit_signal.get("reason", "")))
        if intent is None:
            return

        ret_pct = float(exit_signal["ret_pct"])
        exit_price = float(exit_signal["exit_price"])
        reason = str(exit_signal.get("reason", ""))

        bid = float(user.bid_amount or 0)
        is_sim = bool(trade.is_simulation)
        balance_field = self._balance_field(is_sim)
        balance = float(getattr(user, balance_field) or 0)
        credit = bid * (1.0 + ret_pct)

        trade.exit_price = exit_price
        trade.status = "WON" if ret_pct >= 0 else "LOST"
        trade.closed_at = datetime.utcnow()
        setattr(user, balance_field, balance + credit)
        db.commit()

        strategy.after_position_exit(position, reason)

        log.info(
            "[%s] CLOSE %s %s status=%s reason=%s pnl=%.4f balance=%.2f",
            user.id,
            trade.side,
            trade.symbol,
            trade.status,
            reason,
            credit - bid,
            getattr(user, balance_field),
        )

    # ------------------------------------------------------------------ #
    # Per-pair logic.
    # ------------------------------------------------------------------ #
    def _strategy_for(self, symbol: str) -> SMCStrategy:
        strat = self._strategies.get(symbol)
        if strat is None:
            strat = SMCStrategy(config={"rr": 2.0})
            strat.initialize()
            strat.on_start()
            self._strategies[symbol] = strat
        return strat

    def _process_pair(self, db: Session, user: User, symbol: str) -> None:
        try:
            exchange = self._get_exchange(user)
            htf_df = self._fetch_ohlcv(exchange, symbol, HTF_TIMEFRAME, HTF_LIMIT)
            ltf_df = self._fetch_ohlcv(exchange, symbol, LTF_TIMEFRAME, LTF_LIMIT)
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to fetch klines for %s: %s", symbol, exc)
            return

        if ltf_df.empty:
            return

        latest = ltf_df.iloc[-1]
        latest_open = float(latest["Open"])
        latest_high = float(latest["High"])
        latest_low = float(latest["Low"])
        latest_close = float(latest["Close"])
        is_sim = bool(user.is_simulation)

        # 1) Manage existing open trade (close on SL / TP).
        open_trade = self._has_open_trade(db, symbol, is_sim)
        if open_trade is not None:
            strat = self._strategy_for(symbol)
            self._close_trade_if_hit(
                db,
                user,
                open_trade,
                strat,
                latest_open,
                latest_high,
                latest_low,
                latest_close,
            )
            # Re-fetch state after potential close.
            open_trade = self._has_open_trade(db, symbol, is_sim)

        # 2) If no open trade, look for a new entry.
        if open_trade is None:
            strat = self._strategy_for(symbol)
            signal = strat.on_data(htf_df, ltf_df)
            if signal:
                # Pre-entry hook (may veto / mutate the signal).
                signal = strat.before_position_enter(signal)
                if signal is None:
                    log.info("[%s] entry vetoed by strategy on %s", user.id, symbol)
                    return
                log.info("[%s] %s signal on %s: %s", user.id, signal["action"], symbol, signal)
                self._open_trade(db, user, symbol, signal)
                # Post-entry hook (engine confirmed the order).
                strat.after_position_enter(
                    {
                        "symbol": symbol,
                        "side": signal["action"],
                        "entry_price": signal["price"],
                        "sl": signal["sl"],
                        "tp": signal["tp"],
                    }
                )

    # ------------------------------------------------------------------ #
    # Public entry-point — one tick = one pass over every active pair.
    # ------------------------------------------------------------------ #
    def run_tick(self) -> None:
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.id == self.user_id).first()
            if user is None:
                log.error("User %s not found, stopping tick", self.user_id)
                return

            active_pairs = (
                db.query(UserPair)
                .filter(
                    UserPair.user_id == self.user_id,
                    UserPair.active == True,  # noqa: E712
                )
                .all()
            )
            symbols = [p.symbol for p in active_pairs]

            # Drop strategies for pairs that are no longer active to free memory
            # and reset state when a pair is re-enabled later.
            stale = set(self._strategies.keys()) - set(symbols)
            for s in stale:
                strat = self._strategies.pop(s, None)
                if strat is not None:
                    try:
                        strat.on_stop()
                    except Exception as exc:  # noqa: BLE001
                        log.warning("on_stop() failed for %s: %s", s, exc)

            if not symbols:
                log.info("[%s] No active pairs — idle tick", self.user_id)
                return

            log.info("[%s] Tick over %d active pairs: %s", self.user_id, len(symbols), symbols)
            for symbol in symbols:
                self._process_pair(db, user, symbol)
        finally:
            db.close()

    # ------------------------------------------------------------------ #
    # Safety: emergency stop closes every open trade for this engine and
    # tells every live strategy to refuse new entries.
    # ------------------------------------------------------------------ #
    def emergency_stop(self, reason: str = "manual") -> dict:
        """Flatten every open trade for this user and freeze all strategies.

        Returns a summary of what was closed. Idempotent — calling it twice
        on an already-stopped engine is a no-op.
        """
        log.warning("[%s] EMERGENCY STOP triggered (reason=%s)", self.user_id, reason)
        for symbol, strat in self._strategies.items():
            try:
                strat.on_emergency_stop(reason=reason)
            except Exception as exc:  # noqa: BLE001
                log.error("on_emergency_stop() failed for %s: %s", symbol, exc)

        db = SessionLocal()
        closed: list[dict] = []
        try:
            user = db.query(User).filter(User.id == self.user_id).first()
            if user is None:
                return {"closed": [], "reason": reason, "error": "user-not-found"}

            open_trades = (
                db.query(Trade)
                .filter(Trade.user_id == self.user_id, Trade.status == "OPEN")
                .all()
            )
            for trade in open_trades:
                # Force-close at entry price (no PnL change) — the engine has
                # no live mark for the symbol here, and closing at entry is
                # the safest "flatten now" semantics.
                bid = float(user.bid_amount or 0)
                is_sim = bool(trade.is_simulation)
                balance_field = self._balance_field(is_sim)
                balance = float(getattr(user, balance_field) or 0)
                trade.exit_price = float(trade.entry_price)
                trade.status = "EMERGENCY_CLOSED"
                trade.closed_at = datetime.utcnow()
                # Refund the locked bid (no PnL applied).
                setattr(user, balance_field, balance + bid)
                closed.append(
                    {
                        "id": trade.id,
                        "symbol": trade.symbol,
                        "side": trade.side,
                        "entry": trade.entry_price,
                    }
                )
            db.commit()
        finally:
            db.close()

        log.warning(
            "[%s] EMERGENCY STOP closed %d trades", self.user_id, len(closed)
        )
        return {"closed": closed, "reason": reason}
