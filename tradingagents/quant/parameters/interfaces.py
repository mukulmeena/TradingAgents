"""Walk-Forward Optimization interfaces (no optimizer implementation).

Live trading must never call these. An offline job will:
1. optimize parameters on a rolling training window
2. validate on the immediately following OOS window
3. approve via ParameterManager only if OOS improves
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from tradingagents.quant.parameters.manager import ParameterSet


@dataclass
class OOSResult:
    improved: bool
    metrics: dict[str, float] = field(default_factory=dict)
    reason: str = ""


class ParameterOptimizer(Protocol):
    """Offline optimizer protocol — implement later; do not call from live path."""

    def optimize(self, train_window: Any, base_params: dict[str, Any]) -> ParameterSet:
        """Fit candidate parameters on the in-sample window."""
        ...

    def validate(self, oos_window: Any, params: ParameterSet) -> OOSResult:
        """Score the candidate on unseen data. Reject in-sample-only gains."""
        ...
