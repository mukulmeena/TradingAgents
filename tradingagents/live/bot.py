"""Headless hybrid trading bot — event-driven; universe from live/config.py by default.

Usage:
    # Continuous engine — trades everything in LIVE_UNIVERSE (LLM off by default)
    python -m tradingagents.live.bot
    python -m tradingagents.live.bot -v
    python -m tradingagents.live.bot --llm -v

    # Optional override: single/multi ticker (class auto or --asset-class)
    python -m tradingagents.live.bot --ticker BTC-USDT

    # One-shot hybrid (requires exactly one --ticker)
    python -m tradingagents.live.bot --ticker BTC-USDT --once --date 2026-07-10

Edit the universe in ``tradingagents/live/config.py``::

    LIVE_UNIVERSE = {
        "crypto": ["BTC-USDT", "ETH-USDT"],
        "forex": ["EUR-USDT", "GBP-USDT"],
        "gold": ["PAXG-USDT"],
    }

Each asset loads ``defaults.yaml`` + ``assets/{class}.yaml`` via ParameterManager.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from typing import Any

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.live.config import (
    DEFAULT_ANALYSTS,
    DEFAULT_POLL_SECONDS,
    LIVE_UNIVERSE,
    expand_live_universe,
)
from tradingagents.live.reports_writer import write_live_reports
from tradingagents.live.runtime.console import configure_live_logging, console
from tradingagents.live.runtime.engine import TradingEngine

logger = logging.getLogger(__name__)

_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-USDC", "-BTC", "-ETH")


def _normalize_ticker(ticker: str) -> str:
    try:
        from tradingagents.dataflows.symbol_utils import normalize_symbol

        return normalize_symbol(ticker)
    except Exception:
        return ticker.strip().upper()


def _detect_asset_type(ticker: str) -> str:
    canonical = _normalize_ticker(ticker)
    if canonical.endswith(_CRYPTO_SUFFIXES) or canonical.upper().endswith(
        ("USDT", "USDC")
    ):
        return "crypto"
    return "stock"


def _parse_date(value: str | None) -> str:
    if not value:
        return date.today().isoformat()
    datetime.strptime(value, "%Y-%m-%d")  # validate
    return value


def build_bot_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Merge DEFAULT_CONFIG with bot overrides; always hybrid."""
    config = DEFAULT_CONFIG.copy()
    config["pipeline_mode"] = "hybrid"
    if overrides:
        config.update(overrides)
    config["pipeline_mode"] = "hybrid"  # never allow research from this entry
    return config


def run_bot(
    ticker: str,
    *,
    trade_date: str | None = None,
    asset_class: str | None = None,
    asset_type: str | None = None,
    debug: bool = False,
) -> tuple[dict[str, Any], str, Any]:
    """One-shot hybrid pipeline (``--once``). Not used by the continuous engine."""
    ticker = _normalize_ticker(ticker)
    trade_date = _parse_date(trade_date)
    resolved_asset_type = asset_type or _detect_asset_type(ticker)

    overrides: dict[str, Any] = {}
    if asset_class:
        overrides["quant_asset_class"] = asset_class
    elif resolved_asset_type == "crypto":
        overrides["quant_asset_class"] = "crypto"

    config = build_bot_config(overrides)
    logger.info(
        "Starting one-shot live bot ticker=%s date=%s asset_type=%s asset_class=%s",
        ticker,
        trade_date,
        resolved_asset_type,
        config.get("quant_asset_class"),
    )

    graph = TradingAgentsGraph(
        selected_analysts=DEFAULT_ANALYSTS,
        debug=debug,
        config=config,
    )
    final_state, decision = graph.propagate(
        ticker, trade_date, asset_type=resolved_asset_type
    )
    report_dir = write_live_reports(
        final_state, ticker, trade_date, decision=str(decision)
    )
    logger.info("Reports written to %s", report_dir)
    return final_state, decision, report_dir


def run_engine(
    tickers: list[str] | None = None,
    *,
    asset_class: str | None = None,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    enable_llm: bool = False,
    debug: bool = False,
    poll_once: bool = False,
    use_live_universe: bool = True,
    execution_mode: str | None = None,
    exchange_profile: str | None = None,
) -> TradingEngine | dict[str, Any]:
    """Start the event-driven TradingEngine (default live runtime).

    When ``tickers`` is empty/None and ``use_live_universe`` is True, loads
    ``LIVE_UNIVERSE`` from ``live/config.py`` so each symbol uses its own
    asset-class YAML (merged with ``defaults.yaml``).
    """
    config = build_bot_config()
    engine_kwargs: dict[str, Any] = {}
    if execution_mode:
        engine_kwargs["execution_mode"] = execution_mode
    if exchange_profile:
        engine_kwargs["exchange_profile"] = exchange_profile
    if tickers:
        engine = TradingEngine(
            [_normalize_ticker(t) for t in tickers],
            config=config,
            asset_class=asset_class,
            poll_seconds=poll_seconds,
            enable_llm=enable_llm,
            debug=debug,
            **engine_kwargs,
        )
    elif use_live_universe:
        pairs = expand_live_universe(LIVE_UNIVERSE)
        console(
            "Using LIVE_UNIVERSE: "
            + ", ".join(f"{t}[{c}]" for t, c in pairs)
        )
        engine = TradingEngine(
            universe=pairs,
            config=config,
            poll_seconds=poll_seconds,
            enable_llm=enable_llm,
            debug=debug,
            **engine_kwargs,
        )
    else:
        raise ValueError("No tickers and LIVE_UNIVERSE disabled")

    if poll_once:
        engine._wire_subscriptions()
        return engine.run_once_poll()
    engine.run_forever()
    return engine


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tradingagents-bot",
        description=(
            "Headless TradingAgents live bot. Default: continuous engine over "
            "LIVE_UNIVERSE in tradingagents/live/config.py (no --ticker needed). "
            "LLM validation is OFF by default; pass --llm to enable. "
            "Use --once with one --ticker for a single hybrid run."
        ),
    )
    parser.add_argument(
        "--ticker",
        "-t",
        action="append",
        dest="tickers",
        required=False,
        default=None,
        help=(
            "Optional override symbol(s). If omitted, uses LIVE_UNIVERSE from "
            "live/config.py (crypto/forex/gold lists)."
        ),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="One-shot hybrid pipeline (requires exactly one --ticker).",
    )
    parser.add_argument(
        "--date",
        "-d",
        default=None,
        help="Analysis date YYYY-MM-DD for --once (default: today)",
    )
    parser.add_argument(
        "--asset-class",
        choices=("stocks", "crypto", "forex", "gold", "indices"),
        default=None,
        help="Class override when using --ticker (ignored for LIVE_UNIVERSE)",
    )
    parser.add_argument(
        "--asset-type",
        choices=("stock", "crypto"),
        default=None,
        help="Instrument context mode for --once (default: auto-detect)",
    )
    parser.add_argument(
        "--poll-seconds",
        type=float,
        default=DEFAULT_POLL_SECONDS,
        help=(
            "Deprecated for live WS (kept for compatibility). "
            f"Default {DEFAULT_POLL_SECONDS}."
        ),
    )
    parser.add_argument(
        "--poll-once",
        action="store_true",
        help="Binance REST sync once (debug) then exit — no WebSocket",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Enable LLM hybrid validation (off by default in Phase 1)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Deprecated: LLM is off by default (kept for compatibility)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Stream LLM node output to stdout",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Debug logging (verbose internals)",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Only warnings/errors (hides candle tick + heartbeat logs)",
    )
    parser.add_argument(
        "--execution",
        choices=("paper", "binance-testnet", "lighter"),
        default=None,
        help=(
            "Order execution mode (default: EXECUTION_MODE in live/config.py). "
            "binance-testnet mirrors paper trades as real testnet orders."
        ),
    )
    parser.add_argument(
        "--exchange-profile",
        choices=("frictionless", "binance", "binance-testnet", "lighter"),
        default=None,
        help=(
            "Fee/slippage profile for paper fills "
            "(default: EXCHANGE_PROFILE in live/config.py; currently lighter)."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.quiet:
        level = logging.WARNING
    elif args.verbose or args.debug:
        level = logging.DEBUG
    elif args.once:
        level = logging.WARNING
    else:
        level = logging.INFO
    configure_live_logging(level)
    tickers = args.tickers or []
    enable_llm = bool(args.llm) and not bool(args.no_llm)
    try:
        if args.once:
            if len(tickers) != 1:
                print(
                    "ERROR: --once requires exactly one --ticker "
                    "(LIVE_UNIVERSE is for continuous mode only)",
                    file=sys.stderr,
                )
                return 2
            final_state, decision, report_dir = run_bot(
                tickers[0],
                trade_date=args.date,
                asset_class=args.asset_class,
                asset_type=args.asset_type,
                debug=args.debug,
            )
            print(f"Routing: {final_state.get('routing_tier', 'n/a')}")
            print(f"Decision: {decision}")
            print(f"Reports: {report_dir}")
            return 0

        if tickers:
            console(f"Starting live bot tickers={tickers} llm={enable_llm}")
        else:
            console(
                f"Starting live bot from LIVE_UNIVERSE "
                f"({sum(len(v) for v in LIVE_UNIVERSE.values())} symbols) "
                f"llm={enable_llm}"
            )
        result = run_engine(
            tickers or None,
            asset_class=args.asset_class,
            poll_seconds=args.poll_seconds,
            enable_llm=enable_llm,
            debug=args.debug,
            poll_once=args.poll_once,
            use_live_universe=not tickers,
            execution_mode=args.execution,
            exchange_profile=args.exchange_profile,
        )
        if args.poll_once and isinstance(result, dict):
            import json

            print(json.dumps(result, indent=2, default=str), flush=True)
        return 0
    except KeyboardInterrupt:
        console("Stopped")
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI boundary
        logger.exception("Live bot failed")
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
