"""Pluggable feature provider registry."""

from __future__ import annotations

from typing import Any, Callable, Protocol

import pandas as pd

FeatureFn = Callable[[pd.DataFrame, dict[str, Any]], dict[str, float]]


class FeatureProvider(Protocol):
    name: str

    def compute(self, bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        ...


class FeatureRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, FeatureFn] = {}

    def register(self, name: str, fn: FeatureFn) -> None:
        self._providers[name] = fn

    def unregister(self, name: str) -> None:
        self._providers.pop(name, None)

    def names(self) -> list[str]:
        return sorted(self._providers)

    def compute_all(self, bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for name, fn in self._providers.items():
            try:
                out.update(fn(bars, params))
            except Exception:  # noqa: BLE001 — one bad feature must not kill the snapshot
                continue
        return out


_GLOBAL_REGISTRY = FeatureRegistry()


def get_registry() -> FeatureRegistry:
    return _GLOBAL_REGISTRY


def register_feature(name: str, fn: FeatureFn | None = None):
    """Register a feature provider. Usable as ``@register_feature("x")`` or call."""

    def decorator(func: FeatureFn) -> FeatureFn:
        _GLOBAL_REGISTRY.register(name, func)
        return func

    if fn is not None:
        return decorator(fn)
    return decorator
