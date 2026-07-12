"""Event-driven trading engine — continuous live runtime."""

from __future__ import annotations

import contextlib
import logging
import signal
import threading
from datetime import date
from typing import Any

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.live.config import (
    DEFAULT_POLL_SECONDS,
    DEFAULT_POSITION_SIZE,
    LIVE_UNIVERSE,
    expand_live_universe,
)
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.bus import EventBus
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import EventType
from tradingagents.live.runtime.llm_bridge import HybridLLMBridge
from tradingagents.live.runtime.market_context_service import MarketContextService
from tradingagents.live.runtime.market_data_service import MarketDataService
from tradingagents.live.runtime.position_service import PositionManagementService
from tradingagents.live.runtime.scheduler import BackgroundScheduler
from tradingagents.live.runtime.signal_service import SignalGenerationService
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)


def _normalize_symbol(raw: str) -> str:
    from tradingagents.dataflows.symbol_utils import normalize_symbol

    try:
        return normalize_symbol(raw)
    except Exception:
        return raw.strip().upper()


def _detect_asset_class(ticker: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    t = ticker.upper()
    if t.endswith(("-USD", "-USDT", "-USDC", "-BTC", "-ETH")) or t.endswith(
        ("USDT", "USDC")
    ):
        if any(x in t for x in ("EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF")):
            return "forex"
        if "PAXG" in t or "XAU" in t:
            return "gold"
        return "crypto"
    return "stocks"


class TradingEngine:
    """
    System Startup → Load config → Init services → Subscribe → Wait for
    candle closes → Update caches → Run appropriate service → Wait.
    """

    def __init__(
        self,
        tickers: list[str] | None = None,
        *,
        universe: dict[str, list[str]] | list[tuple[str, str]] | None = None,
        config: dict[str, Any] | None = None,
        asset_class: str | None = None,
        poll_seconds: float = DEFAULT_POLL_SECONDS,
        enable_llm: bool = True,
        debug: bool = False,
    ):
        """
        Parameters
        ----------
        tickers:
            Optional CLI override list. When set (without ``universe`` pairs),
            every ticker uses ``asset_class`` or auto-detect.
        universe:
            Either ``LIVE_UNIVERSE``-style ``{class: [tickers]}`` or an explicit
            list of ``(ticker, asset_class)`` pairs. When neither tickers nor
            universe is passed, ``LIVE_UNIVERSE`` from live config is used.
        asset_class:
            Single-class override for ``tickers`` only (ignored when universe
            supplies per-asset classes).
        """
        self.config = dict(config or DEFAULT_CONFIG)
        self.config["pipeline_mode"] = "hybrid"
        self.poll_seconds = poll_seconds
        self.enable_llm = enable_llm
        self.debug = debug

        self.bus = EventBus()
        self.params = ParameterManager(self.config.get("quant_config_dir"))
        self.assets: dict[str, AssetRuntime] = {}

        specs = self._resolve_specs(
            tickers=tickers, universe=universe, asset_class=asset_class
        )
        if not specs:
            raise ValueError(
                "No assets to trade. Edit LIVE_UNIVERSE in tradingagents/live/config.py "
                "or pass --ticker / universe."
            )

        for raw, cls in specs:
            sym = _normalize_symbol(raw)
            key = sym.upper()
            self.assets[key] = AssetRuntime(sym, asset_class=cls)
            logger.info("Universe member %s → asset_class=%s", key, cls)

        self.market_data = MarketDataService(
            self.assets, self.bus, poll_seconds=poll_seconds
        )
        self.context_service = MarketContextService(self.assets, self.params)
        self.position_service = PositionManagementService(self.assets, params=self.params)

        llm_invoker = None
        if enable_llm:
            llm_invoker = HybridLLMBridge(self.config, debug=debug)

        self.signal_service = SignalGenerationService(
            self.assets,
            params=self.params,
            llm_invoker=llm_invoker,
            default_size=float(
                self.config.get("live_position_size", DEFAULT_POSITION_SIZE)
            ),
            graph_config=self.config,
        )
        self.scheduler = BackgroundScheduler(self.assets)
        self._stop = threading.Event()
        self._wired = False

    @staticmethod
    def _resolve_specs(
        *,
        tickers: list[str] | None,
        universe: dict[str, list[str]] | list[tuple[str, str]] | None,
        asset_class: str | None,
    ) -> list[tuple[str, str]]:
        if isinstance(universe, list):
            return [(str(t), str(c)) for t, c in universe if t and c]
        if isinstance(universe, dict):
            return expand_live_universe(universe)
        if tickers:
            return [(t, _detect_asset_class(t, asset_class)) for t in tickers if t]
        return expand_live_universe(LIVE_UNIVERSE)

    def _wire_subscriptions(self) -> None:
        if self._wired:
            return
        self.bus.subscribe(
            EventType.CANDLE_CLOSE,
            self.position_service.on_candle_close,
            timeframes={Timeframe.M5},
        )
        self.bus.subscribe(
            EventType.CANDLE_CLOSE,
            self.signal_service.on_candle_close,
            timeframes={Timeframe.M15},
        )
        self.bus.subscribe(
            EventType.CANDLE_CLOSE,
            self.context_service.on_candle_close,
            timeframes={Timeframe.H1, Timeframe.H4, Timeframe.D1},
        )
        self._wired = True

    def start(self) -> None:
        """Start all long-running services."""
        self._wire_subscriptions()
        by_class: dict[str, list[str]] = {}
        for a, r in self.assets.items():
            by_class.setdefault(r.asset_class, []).append(a)
        console(f"Engine start universe={by_class} llm={self.enable_llm}")
        self.market_data.start()
        for runtime in self.assets.values():
            if runtime.bars_5m is not None:
                self.context_service.refresh(runtime)

        self.scheduler.start()
        console("Listening for Binance 5m candle closes (Ctrl+C to stop)")

    def stop(self) -> None:
        self._stop.set()
        self.market_data.stop()
        self.scheduler.stop()
        with contextlib.suppress(Exception):
            from tradingagents.live.runtime.persistence import (
                write_continuous_status_snapshot,
            )

            write_continuous_status_snapshot(self.assets)
        self.bus.shutdown(wait=False)
        console("Engine stopped")

    def run_forever(self) -> None:
        """Block until SIGINT/SIGTERM or stop()."""
        self.start()

        def _handle_sig(_signum, _frame):
            self._stop.set()

        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, _handle_sig)

        while not self._stop.is_set():
            self._stop.wait(1.0)
        self.stop()

    def run_once_poll(self) -> dict[str, Any]:
        """REST sync once (debug). Seeds history then emits only if last 5m advanced."""
        self._wire_subscriptions()
        self.market_data.bootstrap_history(emit_events=False)
        for runtime in self.assets.values():
            if runtime.bars_5m is not None:
                self.context_service.refresh(runtime)
        events = self.market_data.poll_once()
        return {
            "date": date.today().isoformat(),
            "feed": "binance",
            "universe": {a: r.asset_class for a, r in self.assets.items()},
            "events": [
                {
                    "asset": e.asset,
                    "timeframe": e.timeframe.value,
                    "candle_time": e.candle_time,
                    "close": e.close_price,
                }
                for e in events
            ],
            "assets": {
                a: {
                    "asset_class": r.asset_class,
                    "binance_symbol": self.market_data._symbol_map.get(r.asset),
                    "bars_5m": 0 if r.bars_5m is None else len(r.bars_5m),
                    "last_5m": r.last_candle_times.get("5m"),
                    "context": (r.get_context().model_dump() if r.get_context() else None),
                    "positions": len(r.positions),
                    "journal_entries": len(r.journal.entries()),
                    "stats": {
                        "trades": r.stats.trades,
                        "pnl": r.stats.realized_pnl,
                    },
                }
                for a, r in self.assets.items()
            },
        }
