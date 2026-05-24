"""
Strategy interface for the trading engine and the backtester.

A strategy is a self-contained, stateful object that:

  1. **declares itself** via :py:meth:`BaseStrategy.declare` so the UI can list
     it in a select-box and feed it the right config schema;
  2. exposes a clear **lifecycle** (`initialize` -> `on_start` -> many `on_data`
     calls + position hooks -> `on_stop` / `on_emergency_stop`);
  3. owns its **safety / shutdown** behaviour: when the engine flips the
     emergency-stop flag the strategy is told to flatten and refuses to open
     new positions.

The contract is deliberately small: hooks are *pure signal generators* and
must not touch the DB or the exchange directly. They return *intent* dicts
that the engine / backtester translate into concrete orders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import pandas as pd


# --------------------------------------------------------------------------- #
# Public dataclasses & enums (also serialisable as JSON for the frontend).
# --------------------------------------------------------------------------- #


class ParamType(str, Enum):
    INT = "int"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"
    SELECT = "select"


@dataclass
class StrategyParam:
    """Declarative description of a single strategy parameter."""

    name: str
    type: ParamType
    default: Any
    label: Optional[str] = None
    description: Optional[str] = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    choices: Optional[List[Any]] = None
    #: Optional params can be cleared by the user (sent as ``None``) and the
    #: strategy must treat that as "feature disabled / fall back to default".
    optional: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "type": self.type.value,
            "default": self.default,
            "label": self.label or self.name,
            "description": self.description,
            "min": self.min,
            "max": self.max,
            "step": self.step,
            "choices": self.choices,
            "optional": self.optional,
        }


@dataclass
class StrategyDeclaration:
    """Self-description of a strategy class - the unit the registry exposes."""

    id: str
    name: str
    version: str = "1.0.0"
    description: str = ""
    htf_timeframe: Optional[str] = None
    ltf_timeframe: Optional[str] = None
    supported_timeframes: List[str] = field(default_factory=list)
    params: List[StrategyParam] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "htf_timeframe": self.htf_timeframe,
            "ltf_timeframe": self.ltf_timeframe,
            "supported_timeframes": list(self.supported_timeframes),
            "params": [p.to_dict() for p in self.params],
            "tags": list(self.tags),
        }


class StrategyState(str, Enum):
    CREATED = "created"
    INITIALIZED = "initialized"
    RUNNING = "running"
    STOPPED = "stopped"
    EMERGENCY = "emergency"


# --------------------------------------------------------------------------- #
# Base class.
# --------------------------------------------------------------------------- #


class BaseStrategy:
    """Abstract strategy contract.

    Subclasses must override :py:meth:`declare` and :py:meth:`on_data`. The
    other lifecycle hooks default to no-ops so simple strategies stay short.

    All hooks must be pure (no IO). The engine / backtester translate the
    returned dicts into real positions.
    """

    #: Class-level identifier; populated from `declare().id` by the registry.
    id: str = ""
    name: str = "BaseStrategy"

    # ------------------------------------------------------------------ #
    # Declaration (subclasses MUST override).
    # ------------------------------------------------------------------ #
    @classmethod
    def declare(cls) -> StrategyDeclaration:
        raise NotImplementedError(
            f"{cls.__name__}.declare() must return a StrategyDeclaration"
        )

    # ------------------------------------------------------------------ #
    # Construction.
    # ------------------------------------------------------------------ #
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config: Dict[str, Any] = self._coerce_config(config or {})
        self.state: StrategyState = StrategyState.CREATED
        self._emergency_stop: bool = False
        # Strategies do NOT manage capital - they keep a snapshot of intents
        # confirmed by the engine so safety hooks can flatten on shutdown.
        self._open_positions: List[Dict[str, Any]] = []

    @classmethod
    def _coerce_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """Apply declared defaults for missing keys, pass through extras.

        Optional params are *not* defaulted: if the caller omits them or
        sets them to ``None`` they stay as ``None`` so the strategy can
        detect "user explicitly disabled this knob".
        """
        try:
            decl = cls.declare()
        except NotImplementedError:
            return dict(config)
        coerced: Dict[str, Any] = {}
        for p in decl.params:
            if p.name in config:
                coerced[p.name] = config[p.name]
            elif p.optional:
                coerced[p.name] = None
            else:
                coerced[p.name] = p.default
        for k, v in config.items():
            coerced.setdefault(k, v)
        return coerced

    # ------------------------------------------------------------------ #
    # Lifecycle hooks.
    # ------------------------------------------------------------------ #
    def initialize(self) -> None:
        """One-time setup. Called once before the first `on_start`."""
        self.state = StrategyState.INITIALIZED

    def on_start(self) -> None:
        """Called every time the strategy starts (initial run or resume)."""
        self._emergency_stop = False
        self.state = StrategyState.RUNNING

    def on_data(
        self,
        htf_df: pd.DataFrame,
        ltf_df: pd.DataFrame,
    ) -> Optional[Dict[str, Any]]:
        """Generate at most one entry intent for the current bar.

        Returns a dict of the form
        ``{"action": "LONG"|"SHORT", "price": float, "sl": float, "tp": float, ...}``
        or ``None`` when no entry is taken.

        ``sl`` is **mandatory** for every entry signal: the strategy is
        responsible for declaring its risk stop. Returning a signal without
        ``sl`` raises ``ValueError`` at the engine boundary.
        """
        raise NotImplementedError("Strategy must implement on_data()")

    def on_position_check(
        self,
        position: Dict[str, Any],
        bar: Dict[str, float],
        fee: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Decide whether ``position`` should be closed against the current bar.

        The engine / backtester calls this once per LTF bar while the position
        is open. ``bar`` is ``{"time", "open", "high", "low", "close"}`` for
        the bar just closed. ``position`` is the dict produced by
        :py:meth:`on_data` augmented with ``entry_price``.

        Default implementation closes on the first SL/TP touch (SL takes
        priority on the same bar), matching the offline backtest semantics::

            LONG:  low  <= sl  -> SL,  high >= tp -> TP
            SHORT: high >= sl  -> SL,  low  <= tp -> TP

        Returns ``{"reason": "SL"|"TP"|str, "exit_price": float,
        "ret_pct": float}`` or ``None`` to keep the position open.
        """
        side = position.get("side") or position.get("action")
        entry = float(position["entry_price"])
        sl = float(position["sl"])
        tp = float(position.get("tp", 0.0)) if position.get("tp") is not None else None
        high = float(bar["high"])
        low = float(bar["low"])

        if side == "LONG":
            if low <= sl:
                return {
                    "reason": "SL",
                    "exit_price": sl,
                    "ret_pct": (sl - entry) / entry - fee,
                }
            if tp is not None and high >= tp:
                return {
                    "reason": "TP",
                    "exit_price": tp,
                    "ret_pct": (tp - entry) / entry - fee,
                }
        elif side == "SHORT":
            if high >= sl:
                return {
                    "reason": "SL",
                    "exit_price": sl,
                    "ret_pct": (entry - sl) / entry - fee,
                }
            if tp is not None and low <= tp:
                return {
                    "reason": "TP",
                    "exit_price": tp,
                    "ret_pct": (entry - tp) / entry - fee,
                }
        return None

    # -- Position lifecycle. The engine calls these around the actual order;
    #    strategies use them to update internal state, attach metadata, or veto.
    def before_position_enter(
        self, signal: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """Last chance to mutate / veto an entry.

        Return the (possibly modified) signal to proceed, or ``None`` to abort.
        Default implementation rejects all entries while in emergency state
        and enforces the contract that every entry signal carries a stop-loss.
        """
        if self._emergency_stop or self.state == StrategyState.EMERGENCY:
            return None
        if "sl" not in signal or signal["sl"] is None:
            raise ValueError(
                f"{type(self).__name__}.on_data() returned an entry signal without"
                " a stop-loss; `sl` is a mandatory field."
            )
        return signal

    def after_position_enter(self, position: Dict[str, Any]) -> None:
        """Called once the engine has confirmed the position is open."""
        self._open_positions.append(position)

    def before_position_exit(
        self, position: Dict[str, Any], reason: str
    ) -> Optional[Dict[str, Any]]:
        """Last chance to mutate the close intent (e.g. trail SL)."""
        return position

    def after_position_exit(self, position: Dict[str, Any], reason: str) -> None:
        """Called after the engine has closed and accounted for the position."""
        self._open_positions = [
            p for p in self._open_positions if p.get("id") != position.get("id")
        ]

    # -- Shutdown / safety. ------------------------------------------- #
    def on_stop(self) -> None:
        """Graceful shutdown - strategy is being deactivated."""
        self.state = StrategyState.STOPPED

    def on_emergency_stop(self, reason: str = "manual") -> List[Dict[str, Any]]:
        """Emergency stop: declare which positions to flatten.

        The engine actually closes them; this hook just returns the list of
        *intents*. Subsequent ``before_position_enter`` calls are vetoed.
        """
        self._emergency_stop = True
        self.state = StrategyState.EMERGENCY
        return [
            {**p, "reason": f"emergency:{reason}"} for p in list(self._open_positions)
        ]

    # ------------------------------------------------------------------ #
    # Read-only helpers.
    # ------------------------------------------------------------------ #
    @property
    def emergency_stopped(self) -> bool:
        return self._emergency_stop

    @property
    def open_positions(self) -> List[Dict[str, Any]]:
        return list(self._open_positions)

    def reset_state(self) -> None:
        """Wipe internal trackers (called on timeframe / symbol switch)."""
        self._open_positions.clear()
        self._emergency_stop = False
        self.state = StrategyState.CREATED
