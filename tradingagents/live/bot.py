"""Headless hybrid trading bot — event-driven; universe from live/config.py by default.

Usage:
    # Continuous engine — trades everything in LIVE_UNIVERSE (LLM off by default)
    python -m tradingagents.live.bot
    python -m tradingagents.live.bot -v
    python -m tradingagents.live.bot --llm -v

    # FundedNext prop soak (MT5 M5 feed + PropRiskGate; paper first)
    python -m tradingagents.live.bot --prop-mode --universe prop --execution paper
    python -m tradingagents.live.bot --prop-mode --universe prop --execution mt5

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
    PROP_UNIVERSE,
    expand_live_universe,
)
from tradingagents.live.reports_writer import write_live_reports
from tradingagents.live.runtime.console import configure_live_logging, console
from tradingagents.live.runtime.engine import TradingEngine

logger = logging.getLogger(__name__)

_CRYPTO_SUFFIXES = ("-USD", "-USDT", "-USDC", "-BTC", "-ETH")


def _normalize_ticker(ticker: str, *, keep_broker: bool = False) -> str:
    if keep_broker:
        return str(ticker).strip().upper().rstrip("+")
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
    prop_mode: bool = False,
    universe_name: str | None = None,
    feed: str | None = None,
    max_concurrent: int | None = None,
    quant_profile: str | None = None,
) -> TradingEngine | dict[str, Any]:
    """Start the event-driven TradingEngine (default live runtime).

    When ``tickers`` is empty/None and ``use_live_universe`` is True, loads
    ``LIVE_UNIVERSE`` (or ``PROP_UNIVERSE`` when ``universe_name=prop`` /
    ``prop_mode``) so each symbol uses its own asset-class YAML.
    """
    config = build_bot_config()
    if prop_mode:
        from tradingagents.live.config import PROP_ACCOUNT_SIZE

        config["equity_usd"] = float(PROP_ACCOUNT_SIZE)
        config["max_concurrent_positions"] = int(max_concurrent or 2)
        if not exchange_profile:
            exchange_profile = "mt5-cfd"
        if max_concurrent is None:
            max_concurrent = 2

    engine_kwargs: dict[str, Any] = {
        "prop_mode": prop_mode,
        "feed": feed,
        "max_concurrent": max_concurrent,
        "quant_profile": quant_profile,
    }
    if execution_mode:
        engine_kwargs["execution_mode"] = execution_mode
    if exchange_profile:
        engine_kwargs["exchange_profile"] = exchange_profile

    keep_broker = bool(prop_mode) or str(feed or "").lower() == "mt5" or (
        str(execution_mode or "").lower() == "mt5"
    )

    if tickers:
        engine = TradingEngine(
            [_normalize_ticker(t, keep_broker=keep_broker) for t in tickers],
            config=config,
            asset_class=asset_class,
            poll_seconds=poll_seconds,
            enable_llm=enable_llm,
            debug=debug,
            **engine_kwargs,
        )
    elif use_live_universe:
        uni_key = (universe_name or ("prop" if prop_mode else "live")).strip().lower()
        if uni_key == "prop":
            universe = PROP_UNIVERSE
            label = "PROP_UNIVERSE"
        else:
            universe = LIVE_UNIVERSE
            label = "LIVE_UNIVERSE"
        pairs = expand_live_universe(universe)
        console(
            f"Using {label}: " + ", ".join(f"{t}[{c}]" for t, c in pairs)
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
            "Use --once with one --ticker for a single hybrid run. "
            "FundedNext: --prop-mode --universe prop (paper then --execution mt5)."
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
            "Binance: unused (WS). MT5 feed: poll interval for closed M5. "
            f"Default {DEFAULT_POLL_SECONDS}."
        ),
    )
    parser.add_argument(
        "--poll-once",
        action="store_true",
        help="Sync once (Binance REST or MT5 rates) then exit — no long-running feed",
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
        choices=("paper", "binance-testnet", "lighter", "mt5"),
        default=None,
        help=(
            "Order execution mode (default: EXECUTION_MODE in live/config.py). "
            "paper = simulator; mt5 = FundedNext demo/live terminal orders."
        ),
    )
    parser.add_argument(
        "--exchange-profile",
        choices=("frictionless", "binance", "binance-testnet", "lighter", "mt5-cfd"),
        default=None,
        help=(
            "Fee/slippage profile for paper fills "
            "(default: EXCHANGE_PROFILE; prop-mode forces mt5-cfd)."
        ),
    )
    parser.add_argument(
        "--prop-mode",
        action="store_true",
        help=(
            "Enable FundedNext PropRiskGate at PROP_ACCOUNT_SIZE without "
            "permanently flipping PROP_MODE in config. Forces concurrent=2, "
            "mt5-cfd costs, and MT5 feed when --feed is auto."
        ),
    )
    parser.add_argument(
        "--universe",
        choices=("live", "prop"),
        default=None,
        help=(
            "Universe source: live=LIVE_UNIVERSE, prop=PROP_UNIVERSE (XAUUSD). "
            "Default: prop when --prop-mode else live."
        ),
    )
    parser.add_argument(
        "--feed",
        choices=("auto", "binance", "mt5"),
        default=None,
        help=(
            "Candle feed. auto → MT5 when prop-mode or --execution mt5, "
            "else Binance WS."
        ),
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Max open positions (prop-mode default 2).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help=(
            "Quant profile overlay (fundednext_tp_mr, ls_research, "
            "fundednext_tp_mr_ltf, fundednext_tp_mr_ls_geo). "
            "Do not edit XAUUSD.yaml for sleeves."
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
    prop_mode = bool(args.prop_mode)
    if prop_mode and not args.profile:
        print(
            "ERROR: --prop-mode requires --profile "
            "(fundednext_tp_mr | ls_research | fundednext_tp_mr_ltf | "
            "fundednext_tp_mr_ls_geo). "
            "Do not edit XAUUSD.yaml for sleeves.",
            file=sys.stderr,
        )
        return 2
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
            console(
                f"Starting live bot tickers={tickers} llm={enable_llm} "
                f"prop_mode={prop_mode}"
            )
        else:
            uni = args.universe or ("prop" if prop_mode else "live")
            console(
                f"Starting live bot universe={uni} "
                f"llm={enable_llm} prop_mode={prop_mode}"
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
            prop_mode=prop_mode,
            universe_name=args.universe,
            feed=args.feed,
            max_concurrent=args.max_concurrent,
            quant_profile=args.profile,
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
