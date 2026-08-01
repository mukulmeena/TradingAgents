"""Nightly reflection engine (offline batch — never imported by the live loop)."""

from __future__ import annotations

__all__ = ["ReflectionEngine", "build_reflection_stats", "load_ledger_frame"]


def __getattr__(name: str):
    if name == "ReflectionEngine":
        from tradingagents.reflection.engine import ReflectionEngine

        return ReflectionEngine
    if name in ("build_reflection_stats", "load_ledger_frame"):
        from tradingagents.reflection import stats

        return getattr(stats, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
