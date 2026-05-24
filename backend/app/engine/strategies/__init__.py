"""Strategy package — importing this module registers all bundled strategies."""

from app.engine.strategies import smc_strategy  # noqa: F401  (side-effect: register)
from app.engine.strategies import smc_strategy_v2  # noqa: F401  (side-effect: register)

__all__ = ["smc_strategy", "smc_strategy_v2"]
