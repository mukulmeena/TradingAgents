"""Deterministic Feature Engine — computes frozen numeric snapshots per TF."""

from __future__ import annotations

from typing import Any

import pandas as pd

from tradingagents.quant.features import providers as _providers  # noqa: F401 — register builtins
from tradingagents.quant.features.registry import FeatureRegistry, get_registry, register_feature
from tradingagents.quant.types import FeatureSnapshot, Timeframe


class FeatureEngine:
    """Compute features independently for every timeframe from OHLCV bars."""

    def __init__(self, registry: FeatureRegistry | None = None):
        self.registry = registry or get_registry()

    def compute(
        self,
        bars: pd.DataFrame,
        timeframe: Timeframe,
        params: dict[str, Any],
        *,
        as_of: str | None = None,
    ) -> FeatureSnapshot:
        if bars is None or bars.empty:
            return FeatureSnapshot(timeframe=timeframe, as_of=as_of or "", values={})
        values = self.registry.compute_all(bars, params)
        stamp = as_of
        if stamp is None and "Date" in bars.columns:
            stamp = str(bars["Date"].iloc[-1])
        return FeatureSnapshot(timeframe=timeframe, as_of=stamp or "", values=values)

    def compute_mtf(
        self,
        frames: dict[Timeframe, pd.DataFrame],
        params: dict[str, Any],
    ) -> dict[Timeframe, FeatureSnapshot]:
        return {
            tf: self.compute(bars, tf, params)
            for tf, bars in frames.items()
        }


__all__ = ["FeatureEngine", "register_feature", "get_registry"]
