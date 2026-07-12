"""Headless live trading bot package.

Default runtime is the event-driven ``TradingEngine``. Use ``--once`` for a
single hybrid pipeline run. Research CLI is separate and unchanged.

Start:
    python -m tradingagents.live.bot --ticker BTC-USD
    tradingagents-bot --ticker SPY --asset-class stocks
    tradingagents-bot --ticker BTC-USD --once
"""

__all__ = ["TradingEngine", "main", "run_bot", "run_engine", "write_live_reports"]


def __getattr__(name: str):
    if name in {"main", "run_bot", "run_engine"}:
        from tradingagents.live import bot as bot_mod

        return getattr(bot_mod, name)
    if name == "TradingEngine":
        from tradingagents.live.runtime.engine import TradingEngine

        return TradingEngine
    if name == "write_live_reports":
        from tradingagents.live.reports_writer import write_live_reports

        return write_live_reports
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
