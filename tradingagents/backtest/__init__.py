"""Isolated end-to-end backtest (Phases 1–3). Never writes to live paths."""

from __future__ import annotations

__all__ = ["BacktestRunner", "build_summary", "print_summary"]


def __getattr__(name: str):
    if name == "BacktestRunner":
        from tradingagents.backtest.runner import BacktestRunner

        return BacktestRunner
    if name in ("build_summary", "print_summary"):
        from tradingagents.backtest import summary as _summary

        return getattr(_summary, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
