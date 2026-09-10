"""Event-driven trading engine — continuous live runtime."""

from __future__ import annotations

import contextlib
import logging
import signal
import threading
from datetime import date
from typing import Any

from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.ledger.breakers import CircuitBreakers
from tradingagents.ledger.gates import MemoryGateEngine
from tradingagents.ledger.index import LedgerIndex
from tradingagents.ledger.playbook import Playbook
from tradingagents.ledger.shadow import ShadowTracker
from tradingagents.ledger.writer import TradeLedger
from tradingagents.exchange.base import fee_model_for_profile
from tradingagents.live.config import (
    DEFAULT_POLL_SECONDS,
    DEFAULT_POSITION_SIZE,
    EQUITY_USD,
    BASE_RISK_PCT,
    EXCHANGE_PROFILE,
    EXECUTION_MODE,
    LEDGER_DIR,
    LEVERAGE_ENABLED,
    LIVE_UNIVERSE,
    MAX_CONCURRENT_POSITIONS,
    MAX_HOLD_BARS_5M,
    MAX_LEVERAGE,
    MAX_PORTFOLIO_HEAT_PCT,
    PLAYBOOK_PATH,
    PROP_ACCOUNT_SIZE,
    PROP_MODE,
    PROP_TRAIL_TICK_SECONDS,
    PWIN_ENFORCE,
    PWIN_THRESHOLD,
    expand_live_universe,
)
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.bus import EventBus
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import EventType
from tradingagents.live.runtime.llm_bridge import HybridLLMBridge
from tradingagents.live.runtime.market_context_service import MarketContextService
from tradingagents.live.runtime.market_data_service import MarketDataService
from tradingagents.live.runtime.mt5_feed import Mt5MarketDataService
from tradingagents.live.runtime.position_service import PositionManagementService
from tradingagents.live.runtime.scheduler import BackgroundScheduler
from tradingagents.live.runtime.signal_service import SignalGenerationService
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.types import Timeframe

logger = logging.getLogger(__name__)


def _normalize_symbol(raw: str, *, keep_broker: bool = False) -> str:
    """Yahoo-canonicalize unless prop/MT5 needs broker research ids (XAUUSD)."""
    if keep_broker:
        return str(raw).strip().upper().rstrip("+")
    from tradingagents.dataflows.symbol_utils import normalize_symbol

    try:
        return normalize_symbol(raw)
    except Exception:
        return str(raw).strip().upper()


def _detect_asset_class(ticker: str, explicit: str | None) -> str:
    if explicit:
        return explicit
    t = ticker.upper().replace("/", "-").rstrip("+")
    compact = t.replace("-", "").replace("_", "")
    if compact in ("XAUUSD", "XAUUSDT", "GC=F", "GOLD") or "PAXG" in compact:
        return "gold"
    if compact in ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF"):
        return "forex"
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
        enable_llm: bool = False,
        debug: bool = False,
        execution_mode: str = EXECUTION_MODE,
        exchange_profile: str = EXCHANGE_PROFILE,
        prop_mode: bool | None = None,
        feed: str | None = None,
        max_concurrent: int | None = None,
        quant_profile: str | None = None,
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
        prop_mode:
            Runtime FundedNext gate. When True, enables PropRiskGate at
            ``PROP_ACCOUNT_SIZE`` without permanently flipping config.PROP_MODE.
        feed:
            ``binance`` | ``mt5`` | ``auto`` (default). Auto selects MT5 when
            prop_mode or execution_mode is mt5.
        max_concurrent:
            Override for open position concurrency (prop soak forces 2).
        """
        self.config = dict(config or DEFAULT_CONFIG)
        self.config["pipeline_mode"] = "hybrid"
        self.poll_seconds = poll_seconds
        self.enable_llm = enable_llm
        self.debug = debug
        self.prop_mode = bool(PROP_MODE if prop_mode is None else prop_mode)
        self.execution_mode = str(execution_mode or "paper").strip().lower()
        feed_key = str(feed or "auto").strip().lower()
        if feed_key not in ("auto", "binance", "mt5"):
            raise ValueError(f"Unknown feed {feed!r}; use auto|binance|mt5")
        use_mt5_feed = feed_key == "mt5" or (
            feed_key == "auto"
            and (self.prop_mode or self.execution_mode == "mt5")
        )
        self.feed = "mt5" if use_mt5_feed else "binance"

        self.bus = EventBus()
        profile = quant_profile or self.config.get("quant_profile")
        self.params = ParameterManager(
            self.config.get("quant_config_dir"),
            profile=profile,
        )
        console(f"Quant profile={profile or 'none'}")
        self.assets: dict[str, AssetRuntime] = {}

        specs = self._resolve_specs(
            tickers=tickers, universe=universe, asset_class=asset_class
        )
        if not specs:
            raise ValueError(
                "No assets to trade. Edit LIVE_UNIVERSE in tradingagents/live/config.py "
                "or pass --ticker / universe."
            )

        keep_broker = self.prop_mode or self.feed == "mt5"
        for raw, cls in specs:
            sym = _normalize_symbol(raw, keep_broker=keep_broker)
            key = sym.upper()
            self.assets[key] = AssetRuntime(sym, asset_class=cls)
            logger.info("Universe member %s → asset_class=%s", key, cls)

        # Shared MT5 adapter when both feed + execution need the terminal.
        self._mt5_adapter = None
        if self.feed == "mt5" or self.execution_mode == "mt5":
            from tradingagents.exchange.mt5 import MT5ExchangeAdapter

            self._mt5_adapter = MT5ExchangeAdapter(mock=False)

        if self.feed == "mt5":
            self.market_data = Mt5MarketDataService(
                self.assets,
                self.bus,
                adapter=self._mt5_adapter,
                poll_seconds=poll_seconds,
                own_adapter=False,
            )
        else:
            self.market_data = MarketDataService(
                self.assets, self.bus, poll_seconds=poll_seconds
            )
        self.context_service = MarketContextService(self.assets, self.params)

        self.ledger = TradeLedger(LEDGER_DIR)
        self.ledger_index = LedgerIndex(LEDGER_DIR)
        n_loaded = self.ledger_index.load()
        self.playbook = Playbook.load(PLAYBOOK_PATH)
        self.breakers = CircuitBreakers()
        self.memory_gate = MemoryGateEngine(
            index=self.ledger_index,
            playbook=self.playbook,
            breakers=self.breakers,
        )
        console(
            f"LedgerIndex loaded {n_loaded} rows | "
            f"Playbook: {self.playbook.n_active} active / "
            f"{self.playbook.n_probation} probation"
        )

        meta_model = None
        try:
            from tradingagents.ml.model import MetaModel, resolve_model_dir

            if resolve_model_dir("latest") is not None:
                meta_model = MetaModel.load("latest")
                mode = "ENFORCE" if PWIN_ENFORCE else "log-only"
                console(
                    f"MetaModel loaded ({mode}) threshold={PWIN_THRESHOLD:.2f} "
                    f"from {meta_model.path}"
                )
        except Exception:  # noqa: BLE001 — fail open: no model is fine
            logger.exception("MetaModel load failed — continuing without p_win")

        self.shadow_tracker = ShadowTracker(
            self.ledger,
            max_hold_bars=MAX_HOLD_BARS_5M,
            ledger_index=self.ledger_index,
            breakers=self.breakers,
        )

        # Paper fills carry venue friction; testnet/mt5 force matching profiles.
        if self.execution_mode == "binance-testnet":
            profile = "binance-testnet"
        elif self.execution_mode == "mt5" or self.prop_mode:
            profile = exchange_profile if exchange_profile == "mt5-cfd" else "mt5-cfd"
        else:
            profile = exchange_profile
        self.fee_model = fee_model_for_profile(profile)
        console(
            f"Costs: {self.fee_model.name} taker={self.fee_model.taker_bps}bps "
            f"slippage={self.fee_model.slippage_bps}bps | execution={self.execution_mode} "
            f"| feed={self.feed} | prop_mode={self.prop_mode}"
        )

        self.execution_service = None

        def _on_open_filled(position_id: str, ticket: str) -> None:
            """Bind MT5 ticket onto the live OpenPosition (+ journal)."""
            for rt in self.assets.values():
                with rt.lock:
                    for p in rt.positions:
                        if p.position_id != position_id:
                            continue
                        p.extras["mt5_ticket"] = str(ticket)
                        rt.journal.append(
                            {
                                "event": "mt5_ticket_bound",
                                "position_id": position_id,
                                "mt5_ticket": str(ticket),
                            }
                        )
                        console(
                            f"Position OPEN {rt.asset} {p.direction} "
                            f"@ {p.entry:.2f} SL={p.stop_loss:.2f} TP={p.take_profit:.2f} "
                            f"size={p.size:.6f} ticket={ticket}"
                        )
                        return

        def _on_open_rejected(
            position_id: str, status: str, error: str
        ) -> None:
            """Drop paper ghost when the venue never filled the open."""
            pid = str(position_id or "")
            if not pid:
                return
            for rt in self.assets.values():
                dropped = None
                sid = ""
                with rt.lock:
                    kept = []
                    for p in rt.positions:
                        ticket = str((p.extras or {}).get("mt5_ticket") or "").strip()
                        if p.position_id == pid and not ticket:
                            dropped = p
                        else:
                            kept.append(p)
                    if dropped is None:
                        continue
                    rt.positions = kept
                    sid = str((dropped.extras or {}).get("signal_id") or "")
                    rt.journal.append(
                        {
                            "event": "mt5_open_rejected",
                            "position_id": pid,
                            "signal_id": sid,
                            "status": status,
                            "error": error,
                        }
                    )
                console(
                    f"MT5 OPEN REJECTED {rt.asset} id={pid} "
                    f"status={status or 'ERR'} err={error} — paper ghost dropped"
                )
                ss = getattr(self, "signal_service", None)
                pp = getattr(ss, "prop_progress", None) if ss is not None else None
                if pp is not None and sid:
                    try:
                        pp.void_executed(signal_id=sid)
                    except Exception:  # noqa: BLE001
                        logger.exception("void_executed failed")
                soak_on = bool(getattr(ss, "soak_log_enabled", False)) if ss else False
                if sid and soak_on:
                    try:
                        from tradingagents.live.runtime.soak_log import (
                            append_soak_decision,
                        )

                        append_soak_decision(
                            symbol=rt.asset,
                            decision="OPEN_FAILED",
                            reasons=[str(error or status or "open_rejected")],
                            signal_id=sid,
                        )
                    except Exception:  # noqa: BLE001
                        logger.debug("soak OPEN_FAILED append failed", exc_info=True)
                return

        if self.execution_mode == "binance-testnet":
            from tradingagents.exchange.binance_testnet import BinanceTestnetAdapter
            from tradingagents.live.runtime.execution_service import ExecutionService

            adapter = BinanceTestnetAdapter(fee_model=self.fee_model)
            if not adapter.configured:
                console(
                    "WARNING: BINANCE_TESTNET_API_KEY/SECRET missing — "
                    "orders will be logged as failed"
                )
            self.execution_service = ExecutionService(
                adapter,
                on_open_filled=_on_open_filled,
                on_open_rejected=_on_open_rejected,
            )
        elif self.execution_mode == "mt5":
            from tradingagents.live.runtime.execution_service import ExecutionService

            assert self._mt5_adapter is not None
            self._mt5_adapter.fee_model = self.fee_model
            if not self._mt5_adapter.configured:
                console(
                    "WARNING: MetaTrader5 package/terminal unavailable — "
                    "orders will fail until the FN terminal is connected"
                )
            self.execution_service = ExecutionService(
                self._mt5_adapter,
                on_open_filled=_on_open_filled,
                on_open_rejected=_on_open_rejected,
            )
        elif self.execution_mode == "lighter":
            raise NotImplementedError(
                "Lighter execution is scaffolded but not wired for live orders yet "
                "(see tradingagents/exchange/lighter.py)."
            )

        prop_gate = None
        if self.prop_mode:
            from tradingagents.ledger.prop_gates import PropRiskGate

            prop_gate = PropRiskGate(
                enabled=True,
                account_size=float(
                    self.config.get("prop_account_size", PROP_ACCOUNT_SIZE)
                ),
            )
            console(
                f"PropRiskGate ON account_size={prop_gate.account_size:.0f} "
                f"(FundedNext Stellar buffers)"
            )

        if max_concurrent is not None:
            concurrent = max(1, int(max_concurrent))
        elif self.prop_mode:
            concurrent = 2
        else:
            concurrent = int(
                self.config.get("max_concurrent_positions", MAX_CONCURRENT_POSITIONS)
            )
        self.config["max_concurrent_positions"] = concurrent

        self.position_service = PositionManagementService(
            self.assets,
            params=self.params,
            ledger=self.ledger,
            ledger_index=self.ledger_index,
            breakers=self.breakers,
            fee_model=self.fee_model,
        )
        self.position_service.prop_risk_gate = prop_gate

        llm_invoker = None
        if enable_llm:
            llm_invoker = HybridLLMBridge(self.config, debug=debug)

        equity_default = (
            float(PROP_ACCOUNT_SIZE) if self.prop_mode else float(EQUITY_USD)
        )
        self.signal_service = SignalGenerationService(
            self.assets,
            params=self.params,
            llm_invoker=llm_invoker,
            default_size=float(
                self.config.get("live_position_size", DEFAULT_POSITION_SIZE)
            ),
            graph_config=self.config,
            ledger=self.ledger,
            shadow_tracker=self.shadow_tracker,
            memory_gate=self.memory_gate,
            ledger_index=self.ledger_index,
            equity_usd=float(self.config.get("equity_usd", equity_default)),
            base_risk_pct=float(self.config.get("base_risk_pct", BASE_RISK_PCT)),
            leverage_enabled=bool(
                self.config.get("leverage_enabled", LEVERAGE_ENABLED)
            ),
            max_leverage=float(self.config.get("max_leverage", MAX_LEVERAGE)),
            meta_model=meta_model,
            pwin_threshold=PWIN_THRESHOLD,
            pwin_enforce=PWIN_ENFORCE,
            fee_model=self.fee_model,
            max_concurrent_positions=concurrent,
            max_portfolio_heat_pct=float(
                self.config.get("max_portfolio_heat_pct", MAX_PORTFOLIO_HEAT_PCT)
            ),
            prop_risk_gate=prop_gate,
        )
        # Wire after signal_service exists so closes compound available equity
        self.position_service.equity_account = self.signal_service
        self.position_service.prop_news_gate = self.signal_service.prop_news_gate
        if self.execution_service is not None:
            self.signal_service.execution = self.execution_service
            self.position_service.execution = self.execution_service

        # Trail / breakeven ratchet → console (+ broker SL when execution=mt5)
        def _on_stop_updated(pos: Any, new_sl: float) -> None:
            console(
                f"Trail SL {pos.asset} id={pos.position_id} → {new_sl:.5f} "
                f"(mfe_r={pos.mfe_r:.2f} bars={pos.bars_held_5m})"
            )
            if (
                self.execution_service is not None
                and self.execution_mode == "mt5"
            ):
                try:
                    self.execution_service.submit_modify_sl(pos, float(new_sl))
                except Exception:  # noqa: BLE001
                    logger.exception("submit_modify_sl failed")

        self.position_service.on_stop_updated = _on_stop_updated
        self._trail_tick: Any | None = None

        def _status_cb(assets: dict[str, AssetRuntime]) -> Any:
            prog = None
            pp = getattr(self.signal_service, "prop_progress", None)
            if pp is not None:
                prog = pp.snapshot()
            from tradingagents.live.runtime.persistence import (
                write_continuous_status_snapshot,
            )

            return write_continuous_status_snapshot(assets, prop_progress=prog)

        self.scheduler = BackgroundScheduler(
            self.assets, report_callback=_status_cb
        )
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
            self.shadow_tracker.on_candle_close,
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
        if self.execution_mode == "mt5" and self._mt5_adapter is not None:
            at = self._mt5_adapter.autotrading_enabled()
            if at is False:
                console(
                    "WARNING: MT5 AutoTrading is OFF — opens will be rejected "
                    "(retcode 10027). Enable Algo Trading in the terminal toolbar."
                )
        for runtime in self.assets.values():
            if runtime.bars_5m is not None:
                self.context_service.refresh(runtime)

        if self.execution_service is not None:
            self.execution_service.start()
            live_ids = {
                p.position_id
                for rt in self.assets.values()
                for p in rt.positions
            }
            purged = self.execution_service.purge_orphan_tickets(live_ids)
            if purged:
                console(f"MT5 ticket map: dropped {len(purged)} orphan ghost(s)")
            n_ghosts = self.position_service.reconcile_broker_ghosts()
            console(
                f"MT5 reconcile: paper ghosts flattened={n_ghosts} "
                f"live_paper={sum(len(r.positions) for r in self.assets.values())}"
            )
        if self.feed == "mt5" and self._mt5_adapter is not None:
            from tradingagents.live.runtime.trail_tick_service import TrailTickService

            self._trail_tick = TrailTickService(
                self.assets,
                self.position_service,
                self._mt5_adapter,
                interval_seconds=float(
                    self.config.get("prop_trail_tick_seconds", PROP_TRAIL_TICK_SECONDS)
                ),
            )
            # Ticks sample the bar; M5 close only credits bars_held (default).
            self._trail_tick.start()
        self.scheduler.start()
        if self.feed == "mt5":
            console("Listening for MT5 closed M5 bars (Ctrl+C to stop)")
        else:
            console("Listening for Binance 5m candle closes (Ctrl+C to stop)")

    def stop(self) -> None:
        self._stop.set()
        if self._trail_tick is not None:
            with contextlib.suppress(Exception):
                self._trail_tick.stop()
            self._trail_tick = None
        self.market_data.stop()
        self.scheduler.stop()
        if self.execution_service is not None:
            with contextlib.suppress(Exception):
                self.execution_service.stop()
        if self._mt5_adapter is not None:
            with contextlib.suppress(Exception):
                self._mt5_adapter.shutdown()
        with contextlib.suppress(Exception):
            self.ledger.shutdown(timeout=3.0)
        with contextlib.suppress(Exception):
            from tradingagents.live.runtime.persistence import (
                write_continuous_status_snapshot,
            )

            prog = None
            pp = getattr(self.signal_service, "prop_progress", None)
            if pp is not None:
                prog = pp.snapshot()
            write_continuous_status_snapshot(self.assets, prop_progress=prog)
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
            "feed": self.feed,
            "prop_mode": self.prop_mode,
            "execution_mode": self.execution_mode,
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
                    "feed_symbol": getattr(
                        self.market_data, "_symbol_map", {}
                    ).get(r.asset),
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
