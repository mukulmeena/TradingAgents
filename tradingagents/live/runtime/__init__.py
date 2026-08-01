"""Event-driven live trading runtime (separate from research CLI)."""

# Intentionally lightweight — do not import TradingEngine at module load
# (pulls ledger and can circular-import with ledger.shadow).

__all__ = ["TradingEngine"]


def __getattr__(name: str):
    if name == "TradingEngine":
        from tradingagents.live.runtime.engine import TradingEngine

        return TradingEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
