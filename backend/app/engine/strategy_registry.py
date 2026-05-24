"""
Strategy registry: stores every concrete strategy under its declared `id` so
the API and the backtester can list / instantiate them by name.

Strategies register themselves via the ``@register_strategy`` class decorator
in their own module. Importing :mod:`app.engine.strategies` runs every
sub-module's import side-effects, populating the registry.
"""

from __future__ import annotations

from typing import Dict, List, Type

from app.engine.strategy_base import BaseStrategy, StrategyDeclaration


_REGISTRY: Dict[str, Type[BaseStrategy]] = {}


def register_strategy(cls: Type[BaseStrategy]) -> Type[BaseStrategy]:
    """Class decorator: validate `declare()` and add the class to the registry."""
    decl = cls.declare()
    if not isinstance(decl, StrategyDeclaration):
        raise TypeError(
            f"{cls.__name__}.declare() must return StrategyDeclaration, "
            f"got {type(decl).__name__}"
        )
    if not decl.id:
        raise ValueError(f"{cls.__name__}.declare().id must be a non-empty string")
    if decl.id in _REGISTRY and _REGISTRY[decl.id] is not cls:
        raise ValueError(
            f"Strategy id '{decl.id}' already registered by "
            f"{_REGISTRY[decl.id].__name__}"
        )
    cls.id = decl.id
    cls.name = decl.name
    _REGISTRY[decl.id] = cls
    return cls


def list_strategies() -> List[StrategyDeclaration]:
    """Return all registered strategy declarations (sorted by name)."""
    return sorted(
        (cls.declare() for cls in _REGISTRY.values()),
        key=lambda d: d.name.lower(),
    )


def get_strategy_class(strategy_id: str) -> Type[BaseStrategy]:
    """Look up a strategy class by its declared id. Raises ``KeyError``."""
    try:
        return _REGISTRY[strategy_id]
    except KeyError as exc:
        raise KeyError(
            f"No strategy registered with id '{strategy_id}'. "
            f"Available: {sorted(_REGISTRY)}"
        ) from exc


def has_strategy(strategy_id: str) -> bool:
    return strategy_id in _REGISTRY
