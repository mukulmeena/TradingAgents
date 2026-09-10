"""Signal Generation Service — runs only on 15m candle close."""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from typing import Any

from tradingagents.ledger.schema import (
    allocation_size,
    build_ledger_row,
    effective_risk_dollars,
    freeze_features,
    risk_to_stop_size,
    side_from_direction,
)
from tradingagents.ledger.shadow import ShadowTracker
from tradingagents.ledger.writer import TradeLedger
from tradingagents.live.config import (
    BASE_RISK_PCT,
    DEFAULT_POSITION_SIZE,
    EQUITY_USD,
    LEVERAGE_ENABLED,
    LLM_STICKY_VETO_BARS_15M,
    MAX_CONCURRENT_POSITIONS,
    MAX_COST_PER_R,
    MAX_LEVERAGE,
    MAX_PORTFOLIO_HEAT_PCT,
    META_TRAIN_ALLOWLIST,
    PROP_ACCOUNT_SIZE,
    PROP_MAX_RISK_DOLLARS_HARD,
    PROP_MODE,
    PROP_OPEN_RISK_INTERNAL_PCT,
    PROP_PER_TRADE_RISK_PCT,
    PROP_PHASE,
    PROP_SERVER_TZ,
    PROP_XAU_BLOCK_HOURS_SERVER,
    PROP_XAU_BLOCK_REGIMES,
    PWIN_ENFORCE,
    PWIN_THRESHOLD,
    mr_regime_size_mult,
    strategy_regime_blocked,
)
from tradingagents.live.runtime.asset_state import AssetRuntime, OpenPosition
from tradingagents.live.runtime.console import console
from tradingagents.live.runtime.events import CandleCloseEvent
from tradingagents.quant.data import aggregate_ohlcv
from tradingagents.quant.entry_refinement import refine_entry_5m
from tradingagents.quant.features.engine import FeatureEngine
from tradingagents.quant.market_context.alignment import (
    apply_alignment_gate,
    compute_alignment_score,
    compute_directional_alignment,
    strategy_alignment_mode,
)
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.pipeline import build_agent_context_payload
from tradingagents.quant.regime.detector import RegimeDetector
from tradingagents.quant.scoring.engine import CandidateQualityScorer
from tradingagents.quant.scoring.router import CandidateRouter
from tradingagents.quant.strategies.engine import StrategyEngine
from tradingagents.quant.structure.engine import StructureEngine
from tradingagents.quant.structure.incremental import (
    DEFAULT_M5_MAX,
    IncrementalStructureEngine,
)
from tradingagents.quant.structure.liquidity import consume_pool
from tradingagents.quant.structure.setup import (
    SetupBook,
    SetupState,
    advance_setup_book,
)
from tradingagents.quant.time_contract import iso_utc
from tradingagents.quant.types import (
    MarketContext,
    QuantPipelineResult,
    RoutingTier,
    Timeframe,
    TradeCandidate,
)

logger = logging.getLogger(__name__)

LLMInvoker = Callable[[QuantPipelineResult, AssetRuntime, dict[str, Any]], dict[str, Any] | None]

# Late import type — avoid circular imports at module load
MemoryGateEngine = Any
LedgerIndex = Any
CircuitBreakers = Any


class SignalGenerationService:
    """15m-only setups. Never recalculates HTF context — reads cache."""

    def __init__(
        self,
        assets: dict[str, AssetRuntime],
        *,
        params: ParameterManager | None = None,
        feature_engine: FeatureEngine | None = None,
        strategy_engine: StrategyEngine | None = None,
        scorer: CandidateQualityScorer | None = None,
        router: CandidateRouter | None = None,
        llm_invoker: LLMInvoker | None = None,
        open_on_approve: bool = True,
        default_size: float = DEFAULT_POSITION_SIZE,
        graph_config: dict[str, Any] | None = None,
        ledger: TradeLedger | None = None,
        shadow_tracker: ShadowTracker | None = None,
        equity_usd: float = EQUITY_USD,
        base_risk_pct: float = BASE_RISK_PCT,
        leverage_enabled: bool = LEVERAGE_ENABLED,
        max_leverage: float = MAX_LEVERAGE,
        memory_gate: Any | None = None,
        ledger_index: Any | None = None,
        source: str = "live",
        meta_model: Any | None = None,
        pwin_threshold: float = PWIN_THRESHOLD,
        pwin_enforce: bool = PWIN_ENFORCE,
        fee_model: Any | None = None,
        max_concurrent_positions: int = MAX_CONCURRENT_POSITIONS,
        max_portfolio_heat_pct: float = MAX_PORTFOLIO_HEAT_PCT,
        prop_risk_gate: Any | None = None,
        soak_log_enabled: bool = True,
        occurrence_log_path: Any | None = None,
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.strategies = strategy_engine or StrategyEngine()
        self.structure_engine = StructureEngine()
        self.scorer = scorer or CandidateQualityScorer()
        self.router = router or CandidateRouter()
        self.llm_invoker = llm_invoker
        self.open_on_approve = open_on_approve
        self.default_size = default_size
        self.graph_config = graph_config or {}
        self.ledger = ledger
        self.shadow_tracker = shadow_tracker
        self.equity_usd = equity_usd
        self.base_risk_pct = base_risk_pct
        self.leverage_enabled = bool(leverage_enabled)
        self.max_leverage = float(max_leverage)
        self.regime_detector = RegimeDetector()
        self.memory_gate = memory_gate
        self.ledger_index = ledger_index
        self.source = source or "live"
        self.meta_model = meta_model
        self.pwin_threshold = float(pwin_threshold)
        self.pwin_enforce = bool(pwin_enforce)
        # Optional FeeModel — entry fills get adverse slippage applied
        self.fee_model = fee_model
        self.max_cost_per_r = float(MAX_COST_PER_R)
        # Phase 4 portfolio heat
        self.max_concurrent_positions = max(1, int(max_concurrent_positions))
        self.max_portfolio_heat_pct = max(0.0, float(max_portfolio_heat_pct))
        self._portfolio_lock = threading.Lock()
        # Optional ExecutionService — mirrors opens to a real venue (testnet)
        self.execution: Any | None = None
        # FundedNext prop gate — idle unless PROP_MODE or explicit instance
        if prop_risk_gate is not None:
            self.prop_risk_gate = prop_risk_gate
        elif PROP_MODE:
            from tradingagents.ledger.prop_gates import PropRiskGate

            self.prop_risk_gate = PropRiskGate(enabled=True)
        else:
            self.prop_risk_gate = None
        self.prop_progress = None
        self.prop_news_gate = None
        # Live P6 soak JSONL — must stay False in BacktestRunner
        self.soak_log_enabled = bool(soak_log_enabled)
        self.occurrence_log_path = occurrence_log_path
        # LLM sticky veto: key → remaining 15m generate ticks
        self._llm_sticky: dict[str, int] = {}
        if self.prop_risk_gate is not None:
            from tradingagents.ledger.prop_progress import PropProgressTracker
            from tradingagents.live.runtime.prop_news_gate import PropNewsGate

            phase = str(getattr(self.prop_risk_gate, "phase", PROP_PHASE) or PROP_PHASE)
            self.prop_progress = PropProgressTracker(phase=phase)
            self.prop_news_gate = PropNewsGate(phase=phase)

    def on_candle_close(self, event: CandleCloseEvent) -> None:
        if event.timeframe != Timeframe.M15:
            return
        runtime = self.assets.get(event.asset.upper())
        if runtime is None:
            return
        self.generate(runtime)

    def _reserved_notional(self) -> float:
        """Capital locked in open positions across the whole portfolio."""
        total = 0.0
        for runtime in self.assets.values():
            for pos in runtime.positions:
                total += abs(float(pos.size) * float(pos.entry))
        return total

    def _open_position_count(self) -> int:
        return sum(len(rt.positions) for rt in self.assets.values())

    def _open_count_for_class(self, asset_class: str) -> int:
        cls = str(asset_class or "").strip().lower()
        return sum(
            len(rt.positions)
            for rt in self.assets.values()
            if str(rt.asset_class or "").strip().lower() == cls
        )

    def _max_per_asset_class(self) -> int:
        """When gold+crypto are both present, diversify: 1 open per class."""
        classes = {
            str(rt.asset_class or "").strip().lower()
            for rt in self.assets.values()
            if rt.asset_class
        }
        if "gold" in classes and "crypto" in classes:
            return 1
        return self.max_concurrent_positions

    def _portfolio_heat_ok(self, extra_notional: float = 0.0) -> bool:
        # Prop path sizes by risk-to-stop; gold/FX notionals routinely exceed
        # equity (broker leverage). Crypto Model-A heat must not veto those —
        # PropRiskGate already caps $ risk vs initial balance.
        if self._prop_sizing_active():
            return True
        eq = float(self.equity_usd)
        if eq <= 0:
            return False
        heat = (self._reserved_notional() + abs(float(extra_notional))) / eq
        return heat <= self.max_portfolio_heat_pct + 1e-12

    def _portfolio_open_allowed(
        self, runtime: AssetRuntime, *, new_notional: float
    ) -> tuple[bool, str]:
        """Portfolio-level concurrency / heat gate (Phase 4).

        Per-symbol single-position rule is checked separately by the caller.
        """
        if self._open_position_count() >= self.max_concurrent_positions:
            return False, "max_concurrent_positions"
        per_class = self._max_per_asset_class()
        if self._open_count_for_class(runtime.asset_class) >= per_class:
            return False, "max_per_asset_class"
        if not self._portfolio_heat_ok(new_notional):
            return False, "max_portfolio_heat"
        return True, ""

    def _available_equity(self) -> float:
        return max(0.0, float(self.equity_usd) - self._reserved_notional())

    def _cost_per_r(self, candidate: TradeCandidate) -> float | None:
        """Round-trip venue friction expressed in R (fraction of stop distance).

        None when no fee model or the setup has no measurable stop distance.
        """
        if self.fee_model is None:
            return None
        entry = float(candidate.entry)
        stop_dist = abs(entry - float(candidate.stop_loss))
        if entry <= 0 or stop_dist <= 0:
            return None
        round_trip_bps = 2.0 * (
            float(self.fee_model.taker_bps) + float(self.fee_model.slippage_bps)
        )
        stop_bps = stop_dist / entry * 10_000.0
        return round_trip_bps / stop_bps

    def _consume_ls_setup(
        self,
        runtime: AssetRuntime,
        *,
        structure: Any,
        params: dict[str, Any],
        reason: str = "consumed_executed",
        direction: str = "",
        pool_id: str = "",
        sweep_kind: str = "",
    ) -> None:
        """Reset LS state only after a fill so cost/hour vetoes can retry in-zone."""
        as_of = ""
        if structure is not None:
            as_of = str(getattr(structure, "as_of", "") or "")
        idle = SetupState(as_of=as_of, last_reason=reason)
        book = runtime.setup_book
        prev_phase = ""
        if book is not None:
            side = str(direction or "")
            if side == "Short":
                prev_phase = book.short.phase
                book.short = idle
            else:
                prev_phase = book.long.phase
                book.long = idle
            runtime.setup_state = book.primary()
        else:
            if runtime.setup_state is None:
                return
            if str(runtime.setup_state.phase or "") == "IDLE":
                return
            prev_phase = runtime.setup_state.phase
            runtime.setup_state = idle
        if runtime.ls_structure is not None and pool_id:
            consume_pool(runtime.ls_structure.lifecycle, pool_id, kind=sweep_kind)
        consumed = {
            "event": "ls_setup",
            "prev_phase": prev_phase,
            **idle.to_dict(),
        }
        runtime.journal.append(consumed)
        if self.occurrence_log_path is not None and structure is not None:
            from tradingagents.quant.structure.research import append_ls_occurrences

            append_ls_occurrences(
                self.occurrence_log_path,
                symbol=runtime.asset,
                snap=structure,
                events=[consumed],
                params=params,
            )

    def _prop_sizing_active(self) -> bool:
        gate = self.prop_risk_gate
        if gate is not None:
            return bool(getattr(gate, "enabled", False))
        return bool(PROP_MODE)

    def _decay_llm_sticky(self, symbol: str) -> None:
        """Count down sticky windows for this symbol on each 15m generate."""
        if not self._llm_sticky:
            return
        sym = str(symbol or "").upper().replace("-", "").replace("_", "")
        prefix = f"{sym}|"
        dead: list[str] = []
        for key, left in list(self._llm_sticky.items()):
            if not str(key).startswith(prefix):
                continue
            nxt = int(left) - 1
            if nxt <= 0:
                dead.append(key)
            else:
                self._llm_sticky[key] = nxt
        for key in dead:
            self._llm_sticky.pop(key, None)

    def _llm_sticky_remaining(self, key: str) -> int:
        return max(0, int(self._llm_sticky.get(key, 0) or 0))

    def _set_llm_sticky(self, key: str) -> None:
        bars = max(1, int(LLM_STICKY_VETO_BARS_15M))
        self._llm_sticky[key] = bars

    def _prop_weekend_entry_reasons(self, *, when: Any | None) -> list[str]:
        """Veto opens Fri flat cutoff → Sun reopen when prop mode is on."""
        if not self._prop_sizing_active():
            return []
        try:
            from tradingagents.ledger.prop_weekend import block_new_entries_for_weekend

            if block_new_entries_for_weekend(when):
                return ["prop_weekend_flat"]
        except Exception:  # noqa: BLE001
            logger.exception("weekend entry block check failed")
        return []

    def _prop_xau_hygiene_reasons(
        self,
        *,
        symbol: str,
        regime: str,
        when: Any | None,
        strategy: str = "",
    ) -> list[str]:
        """Veto weak XAU hours/regimes under prop mode (v6 diagnosis)."""
        if not self._prop_sizing_active():
            return []
        sym = str(symbol or "").upper().replace("-", "").replace("_", "")
        if not (sym.startswith("XAU") or sym in ("GC=F", "GOLD", "PAXGUSDT", "PAXGUSD")):
            return []
        reasons: list[str] = []
        reg = str(regime or "").strip()
        # TP-era cluster. LS17 HOLD: LS16 trend_up__vol_high n=6 both-neg, LS15
        # both-pos — do not apply to liquidity_sweep until LS both-half n>=10.
        if (
            str(strategy or "") != "liquidity_sweep"
            and reg in PROP_XAU_BLOCK_REGIMES
        ):
            reasons.append(f"prop_xau_regime:{reg}")
        hour = None
        if when is not None:
            try:
                from zoneinfo import ZoneInfo

                ts = when
                if getattr(ts, "tzinfo", None) is None:
                    from datetime import timezone as _tz

                    ts = ts.replace(tzinfo=_tz.utc)
                hour = int(ts.astimezone(ZoneInfo(PROP_SERVER_TZ)).hour)
            except Exception:  # noqa: BLE001
                hour = None
        if hour is not None and int(hour) in set(PROP_XAU_BLOCK_HOURS_SERVER):
            reasons.append(f"prop_xau_hour:{hour}")
        return reasons

    def _prop_risk_dollars_budget(self, candidate: TradeCandidate) -> float:
        """USD risk for the next trade: min(per-trade, remaining open-risk, hard cap).

        FundedNext measures risk vs initial balance — use prop gate account
        size when present (matches BT ``--equity``), else ``PROP_ACCOUNT_SIZE``.
        ``PROP_MAX_RISK_DOLLARS_HARD`` is an absolute fail-closed ceiling.
        """
        if self.prop_risk_gate is not None:
            account = float(self.prop_risk_gate.account_size)
        else:
            account = float(PROP_ACCOUNT_SIZE)
        open_cap = account * float(PROP_OPEN_RISK_INTERNAL_PCT)
        per_trade = account * float(PROP_PER_TRADE_RISK_PCT)
        from tradingagents.ledger.prop_gates import position_risk_dollars

        used = sum(position_risk_dollars(p) for p in self._all_open_positions())
        remaining = max(0.0, open_cap - used)
        hard = float(PROP_MAX_RISK_DOLLARS_HARD)
        budget = min(per_trade, remaining)
        if hard > 0:
            budget = min(budget, hard)
        return budget

    def _position_size(self, candidate: TradeCandidate) -> float:
        if self._prop_sizing_active():
            risk_dollars = self._prop_risk_dollars_budget(candidate)
            size = risk_to_stop_size(
                float(candidate.entry),
                float(candidate.stop_loss),
                risk_dollars=risk_dollars,
            )
            if size <= 0:
                return 0.0
            return size
        size = allocation_size(
            candidate.entry,
            equity_usd=self.equity_usd,
            base_risk_pct=self.base_risk_pct,
            reserved_notional=self._reserved_notional(),
            leverage_enabled=self.leverage_enabled,
            max_leverage=self.max_leverage,
        )
        if size <= 0:
            return 0.0
        return size

    def _sizing_extras(self, candidate: TradeCandidate, size: float) -> dict[str, Any]:
        reserved = self._reserved_notional()
        available = max(0.0, float(self.equity_usd) - reserved)
        notional = abs(float(size) * float(candidate.entry))
        prop = self._prop_sizing_active()
        extras: dict[str, Any] = {
            "equity_before": float(self.equity_usd),
            "base_risk_pct": float(self.base_risk_pct),
            "reserved_notional": round(reserved, 4),
            "available_equity": round(available, 4),
            "notional": round(notional, 4),
            "leverage_enabled": bool(self.leverage_enabled),
            "max_leverage": float(self.max_leverage),
            "effective_risk_dollars": round(
                effective_risk_dollars(candidate.entry, candidate.stop_loss, size), 4
            ),
            "size": float(size),
            "entry": float(candidate.entry),
            "stop_loss": float(candidate.stop_loss),
            "sizing_model": "risk_to_stop" if prop else "allocation_a",
        }
        if prop:
            extras["prop_account_size"] = float(PROP_ACCOUNT_SIZE)
            extras["prop_per_trade_risk_pct"] = float(PROP_PER_TRADE_RISK_PCT)
            extras["prop_open_risk_internal_pct"] = float(PROP_OPEN_RISK_INTERNAL_PCT)
            extras["prop_max_risk_dollars_hard"] = float(PROP_MAX_RISK_DOLLARS_HARD)
            extras["prop_risk_budget_usd"] = round(
                self._prop_risk_dollars_budget(candidate), 4
            )
        return extras

    def _log_and_shadow(
        self,
        runtime: AssetRuntime,
        candidate: TradeCandidate,
        *,
        features: dict[str, float] | Any,
        regime: str,
        decision: str,
        size: float,
        veto_reasons: list[str] | None = None,
        ts: str | None = None,
        gate_results: str = "",
        p_win: float | None = None,
    ) -> str | None:
        """Write ledger row; shadow-track if VETOED. Returns signal_id."""
        if self.ledger is None:
            return None
        try:
            feat_payload = features
            extra = candidate.supporting_features or {}
            if extra:
                base = freeze_features(features)
                for key, raw in extra.items():
                    try:
                        base[str(key)] = float(raw)
                    except (TypeError, ValueError):
                        continue
                feat_payload = base
            row = build_ledger_row(
                symbol=runtime.asset,
                candidate=candidate,
                regime=regime,
                features=feat_payload,
                decision=decision,
                size=size,
                veto_reasons=veto_reasons,
                ts=ts,
                source=self.source,
                gate_results=gate_results,
                equity_before=float(self.equity_usd),
                p_win=p_win,
            )
            self.ledger.log_signal(row)
            if self.ledger_index is not None:
                try:
                    self.ledger_index.add_row(row.to_dict())
                except Exception:  # noqa: BLE001
                    logger.exception("ledger_index add_row failed")
            try:
                if self.soak_log_enabled:
                    from tradingagents.live.runtime.soak_log import append_soak_decision

                    append_soak_decision(
                        symbol=runtime.asset,
                        decision=decision,
                        reasons=list(veto_reasons or []),
                        strategy=str(candidate.strategy_name or ""),
                        signal_id=str(row.signal_id or ""),
                        ts=ts or row.ts,
                    )
                if self.prop_progress is not None:
                    when = None
                    raw = ts or getattr(row, "ts", None)
                    if raw:
                        from datetime import datetime

                        try:
                            when = datetime.fromisoformat(
                                str(raw).replace("Z", "+00:00")
                            )
                        except ValueError:
                            when = None
                    self.prop_progress.record_decision(
                        decision=decision,
                        when=when,
                        signal_id=str(row.signal_id or ""),
                    )
            except Exception:  # noqa: BLE001 — never break signal path
                logger.debug("soak_decision hook failed", exc_info=True)
            if decision == "VETOED" and self.shadow_tracker is not None:
                self.shadow_tracker.register(
                    signal_id=row.signal_id,
                    symbol=runtime.asset,
                    direction=candidate.direction.value,
                    entry=candidate.entry,
                    stop_loss=candidate.stop_loss,
                    take_profit=candidate.take_profit,
                    opened_at=ts or "",
                    extras={
                        "regime": regime,
                        "veto_reasons": list(veto_reasons or []),
                        "strategy": candidate.strategy_name,
                    },
                )
            return row.signal_id
        except Exception:  # noqa: BLE001 — never break signal path
            logger.exception("ledger write failed for %s", runtime.asset)
            return None

    def _run_memory_gates(
        self,
        *,
        symbol: str,
        candidate: TradeCandidate,
        regime: str,
        features: Any,
        now: Any | None = None,
        log: bool = True,
    ) -> tuple[float, list[str], str]:
        """Returns (size_mult, veto_reasons, summary). Fail-open → (1.0, [], '')."""
        if self.memory_gate is None:
            return 1.0, [], ""
        try:
            result = self.memory_gate.evaluate(
                symbol=symbol,
                candidate=candidate,
                regime=regime,
                features=features,
                now=now,
            )
            if log:
                console(result.summary)
            if result.hard_veto:
                return 0.0, list(result.reasons), result.summary
            return float(result.size_mult), list(result.reasons), result.summary
        except Exception:  # noqa: BLE001
            logger.exception("memory gate invoke failed — fail-open")
            return 1.0, ["gate_error_fail_open"], "gates: error (fail-open)"

    def _hard_gates_before_llm(
        self,
        runtime: AssetRuntime,
        candidate: TradeCandidate,
        *,
        regime: str,
        features: Any,
        when: Any | None,
        now: Any | None = None,
    ) -> tuple[list[str], str]:
        """Hard vetoes that must skip LLM (hygiene / weekend / Q1_hard / playbook / Q3).

        Soft size-downs are not returned — LLM still runs on those.
        ``when`` is used for weekend/hygiene (bar stamp). ``now`` is used for
        memory gates and must match the later open-path call (live: None → utcnow).
        """
        reasons: list[str] = []
        reasons.extend(self._prop_weekend_entry_reasons(when=when))
        reasons.extend(
            self._prop_xau_hygiene_reasons(
                symbol=runtime.asset,
                regime=regime,
                when=when,
                strategy=candidate.strategy_name,
            )
        )
        if reasons:
            return reasons, "gates: " + "; ".join(reasons)
        size_mult, gate_reasons, summary = self._run_memory_gates(
            symbol=runtime.asset,
            candidate=candidate,
            regime=regime,
            features=features,
            now=now,
            log=False,
        )
        if size_mult <= 0:
            return list(gate_reasons), summary or (
                "gates: " + "; ".join(gate_reasons)
            )
        return [], summary

    def _mark_prices(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for key, rt in self.assets.items():
            bars = getattr(rt, "bars_5m", None)
            if bars is None or getattr(bars, "empty", True):
                continue
            try:
                out[str(key).upper()] = float(bars["Close"].iloc[-1])
            except Exception:  # noqa: BLE001
                continue
        return out

    def _all_open_positions(self) -> list[Any]:
        rows: list[Any] = []
        for rt in self.assets.values():
            rows.extend(list(rt.positions))
        return rows

    def _mt5_mark_equity(self) -> float | None:
        """Broker equity (incl. swap/fees) when ExecutionService has MT5 adapter."""
        exec_svc = self.execution
        if exec_svc is None:
            return None
        adapter = getattr(exec_svc, "adapter", None)
        if adapter is None or not hasattr(adapter, "get_balance"):
            return None
        try:
            bal = adapter.get_balance()
            eq = float(bal.get("equity") or 0.0)
            return eq if eq > 0 else None
        except Exception:  # noqa: BLE001
            logger.debug("mt5 mark equity read failed", exc_info=True)
            return None

    def _run_prop_gate(
        self,
        *,
        candidate: TradeCandidate,
        size: float,
        now: Any | None = None,
        symbol: str = "",
    ) -> tuple[bool, list[str], str]:
        """Returns (ok, reasons, summary). Skip when prop gate unset."""
        gate = self.prop_risk_gate
        if gate is None:
            return True, [], ""
        # Funded news window (challenge allows)
        if self.prop_news_gate is not None:
            try:
                ok_n, reasons_n, summary_n = self.prop_news_gate.evaluate(
                    symbol=symbol or getattr(candidate, "symbol", "") or "",
                    when=now,
                    phase=str(getattr(gate, "phase", PROP_PHASE)),
                )
                if not ok_n:
                    console(summary_n)
                    return False, list(reasons_n), summary_n
            except Exception:  # noqa: BLE001
                logger.exception("prop news gate failed — fail-closed")
                return False, ["prop_news_error"], "prop_news: error (fail-closed)"
        try:
            result = gate.evaluate_open(
                entry=float(candidate.entry),
                stop_loss=float(candidate.stop_loss),
                size=float(size),
                equity_usd=float(self.equity_usd),
                open_positions=self._all_open_positions(),
                mark_prices=self._mark_prices(),
                when=now,
                mark_equity_override=self._mt5_mark_equity(),
            )
            console(result.summary)
            if result.hard_veto:
                return False, list(result.reasons), result.summary
            return True, list(result.reasons), result.summary
        except Exception:  # noqa: BLE001
            # Prop path must not fail-open into a firm breach.
            logger.exception("prop gate invoke failed — fail-closed")
            return False, ["prop_gate_error"], "prop: error (fail-closed)"

    def _predict_p_win(
        self,
        *,
        symbol: str,
        candidate: TradeCandidate,
        regime: str,
        features: Any,
    ) -> float | None:
        """Return calibrated P(win) or None if no model / failure (fail-open)."""
        if self.meta_model is None:
            return None
        try:
            return float(
                self.meta_model.predict_p_win(
                    features if features is not None else {},
                    strategy=candidate.strategy_name,
                    regime=regime,
                    side=side_from_direction(candidate.direction),
                    symbol=symbol,
                    quality_score=float(candidate.candidate_score),
                    rr=float(candidate.risk_reward),
                    ts=getattr(candidate, "ts", None),
                )
            )
        except Exception:  # noqa: BLE001
            logger.exception("meta_model predict failed — skip p_win")
            return None

    def generate(
        self, runtime: AssetRuntime, *, as_of: Any | None = None
    ) -> QuantPipelineResult | None:
        result: QuantPipelineResult | None = None
        best: TradeCandidate | None = None
        tier: RoutingTier | None = None
        regime_tag = "range__vol_normal"
        features_15m = None
        feat_5m = None
        signal_ts = ""
        self._decay_llm_sticky(runtime.asset)

        with runtime.lock:
            if runtime.bars_5m is None or runtime.bars_5m.empty:
                logger.warning("Signal skip %s: no 5m bars", runtime.asset)
                return None

            params = self.params.load(runtime.asset_class, symbol=runtime.asset)
            if self._prop_sizing_active() and self.ledger_index is not None:
                from tradingagents.live.config import (
                    PROP_INACTIVITY_CRITICAL_DAYS,
                    PROP_INACTIVITY_WARN_DAYS,
                )
                from tradingagents.live.runtime.prop_inactivity import inactivity_status

                status = inactivity_status(
                    self.ledger_index,
                    now=as_of,
                    warn_days=PROP_INACTIVITY_WARN_DAYS,
                    critical_days=PROP_INACTIVITY_CRITICAL_DAYS,
                )
                if str(status.get("level") or "") in ("warning", "critical"):
                    runtime.journal.append({"event": "prop_inactivity", **status})
                    console(
                        f"PROP INACTIVITY {status['level']} "
                        f"days={status.get('days_since_last_trade')}"
                    )
            bars_15m = aggregate_ohlcv(runtime.bars_5m, Timeframe.M15)
            features_15m = self.features.compute(bars_15m, Timeframe.M15, params)
            runtime.set_features(Timeframe.M15, features_15m)
            regime_tag = self.regime_detector.composite_tag(features_15m, params)
            signal_ts = iso_utc(runtime.last_candle_times.get("15m") or as_of) or str(
                runtime.last_candle_times.get("15m") or ""
            )

            context = runtime.get_context()
            if context is None:
                from tradingagents.live.runtime.market_context_service import (
                    MarketContextService,
                )

                MarketContextService(
                    {runtime.asset: runtime}, self.params, self.features
                ).refresh(runtime)
                context = runtime.get_context()
            if context is None:
                context = MarketContext(asset=runtime.asset)

            if runtime.ls_structure is None:
                runtime.ls_structure = IncrementalStructureEngine(
                    m5_max=int(getattr(runtime, "ls_m5_max", None) or DEFAULT_M5_MAX)
                )
                runtime.ls_structure.bootstrap_rows(runtime.bars_5m)
            else:
                tail = runtime.bars_5m.iloc[-8:]
                for _, row in tail.iterrows():
                    runtime.ls_structure.ingest_row(row)
            structure = runtime.ls_structure.snapshot(params)
            runtime.structure = structure
            structure_payload = structure.to_journal()
            if runtime.setup_book is None:
                runtime.setup_book = SetupBook()
            runtime.setup_book, setup_events = advance_setup_book(
                runtime.setup_book, structure, params
            )
            runtime.setup_state = runtime.setup_book.primary()
            for ev in setup_events:
                if str(ev.get("phase") or "") == "SWEPT" and ev.get("sweep_pool_id"):
                    consume_pool(
                        runtime.ls_structure.lifecycle,
                        str(ev.get("sweep_pool_id")),
                        kind=str(ev.get("sweep_kind") or ""),
                    )
            tick_ctx = context.model_copy(deep=True)
            extras = dict(tick_ctx.extras or {})
            extras["structure"] = structure_payload
            extras["setup"] = runtime.setup_state.to_dict()
            extras["setups"] = runtime.setup_book.to_dicts()
            tick_ctx.extras = extras
            if runtime.journal.persist:
                runtime.journal.append({"event": "structure_tick", **structure_payload})
            for ev in setup_events:
                runtime.journal.append(ev)
            occ_events: list[dict[str, Any]] = []
            if structure.sweep.swept or structure.sweep.candidates:
                from tradingagents.quant.structure.research import sweep_scan_event

                scan = sweep_scan_event(structure)
                occ_events.append(scan)
                if runtime.journal.persist:
                    runtime.journal.append(scan)
            occ_events.extend(setup_events)
            if self.occurrence_log_path is not None and occ_events:
                from tradingagents.quant.structure.research import append_ls_occurrences

                append_ls_occurrences(
                    self.occurrence_log_path,
                    symbol=runtime.asset,
                    snap=structure,
                    events=occ_events,
                    params=params,
                )
            context = tick_ctx

            raw_candidates = self.strategies.generate(features_15m, context, params)
            ls_evals = list((context.extras or {}).get("ls_evals") or [])
            if self.occurrence_log_path is not None and ls_evals:
                from tradingagents.quant.structure.research import append_ls_occurrences

                append_ls_occurrences(
                    self.occurrence_log_path,
                    symbol=runtime.asset,
                    snap=structure,
                    events=[
                        {"event": "ls_eval", **ev}
                        for ev in ls_evals
                        if ev.get("reason") and ev.get("reason") != "not_retrace"
                    ],
                    params=params,
                )
            # Regime-Gated MR v1: drop MR candidates in blocked regimes before scoring.
            def _regime_blocked(name: str) -> bool:
                return strategy_regime_blocked(
                    name,
                    regime_tag,
                    symbol=runtime.asset,
                    asset_class=runtime.asset_class,
                    params=params,
                )

            n_regime_blocked = sum(
                1 for c in raw_candidates if _regime_blocked(c.strategy_name)
            )
            candidates = [
                c for c in raw_candidates if not _regime_blocked(c.strategy_name)
            ]
            scored: list[TradeCandidate] = []
            for cand in candidates:
                align = compute_alignment_score(context, cand, features_15m, params)
                cand.alignment_score = align
                cand.candidate_score = self.scorer.score(
                    cand, params, alignment_score=align
                )
                scored.append(cand)

            if not scored:
                reason = (
                    f"regime_block:{regime_tag}"
                    if n_regime_blocked and not candidates
                    else "No strategy produced a candidate setup"
                )
                result = QuantPipelineResult(
                    asset=runtime.asset,
                    trade_date=signal_ts,
                    asset_class=runtime.asset_class,
                    market_context=context,
                    features_by_tf={"15m": features_15m},
                    routing_tier=RoutingTier.REJECT,
                    rejection_reason=reason,
                )
                runtime.journal.append(
                    {"event": "signal_reject", "reason": result.rejection_reason}
                )
                logger.debug("No candidates for %s on 15m close", runtime.asset)
                console(f"Signal {runtime.asset}: {reason}")
                return result

            scored.sort(key=lambda c: c.candidate_score, reverse=True)
            best = scored[0]
            best, confirmed, feat_5m = refine_entry_5m(
                best, runtime.bars_5m, params, self.features
            )
            runtime.set_features(Timeframe.M5, feat_5m)
            align = compute_alignment_score(
                context, best, features_15m, params, entry_5m_confirmed=confirmed
            )
            best.alignment_score = align
            best.candidate_score = self.scorer.score(best, params, alignment_score=align)
            directional_alignment = compute_directional_alignment(
                context,
                best,
                features_15m,
                feat_5m,
                params,
            )
            align_mode = strategy_alignment_mode(best.strategy_name, params)
            align_reject = apply_alignment_gate(directional_alignment, align_mode)
            _sync_code = {
                "aligned": 1.0,
                "mixed": 0.0,
                "neutral": 0.0,
                "opposed": -1.0,
            }
            best.supporting_features["htf_sync_code"] = _sync_code.get(
                str(directional_alignment.get("htf_sync") or ""), 0.0
            )
            best.supporting_features["ltf_sync_code"] = _sync_code.get(
                str(directional_alignment.get("ltf_sync") or ""), 0.0
            )
            runtime.journal.append(
                {
                    "event": "deterministic_alignment",
                    **directional_alignment,
                }
            )
            mode_label = {
                "htf_ltf": "enforced-1h-ltf",
                "ltf": "enforced-ltf",
                "structural": "enforced-structural",
            }.get(align_mode, "log-only")
            console(
                f"Alignment {runtime.asset} {best.direction.value}: "
                f"HTF(1h)={directional_alignment['htf_sync']} "
                f"LTF={directional_alignment['ltf_sync']} "
                f"score={directional_alignment['directional_score']:.1f} "
                f"→ {directional_alignment['recommendation']} ({mode_label})"
            )
            tier = self.router.route(
                best.candidate_score, params, strategy=best.strategy_name
            )

            # Safety net: if best somehow still matches a blocked regime, veto.
            if best is not None and _regime_blocked(best.strategy_name):
                tier = RoutingTier.REJECT
                regime_reject = f"regime_block:{regime_tag}"
            else:
                regime_reject = ""

            if align_reject:
                tier = RoutingTier.REJECT

            result = QuantPipelineResult(
                asset=runtime.asset,
                trade_date=signal_ts,
                asset_class=runtime.asset_class,
                market_context=context,
                features_by_tf={"15m": features_15m, "5m": feat_5m},
                candidates=scored,
                selected_candidate=best,
                routing_tier=tier,
                rejection_reason=(
                    regime_reject
                    or align_reject
                    or (
                        f"Score {best.candidate_score:.1f} below threshold"
                        if tier == RoutingTier.REJECT
                        else ""
                    )
                ),
                alignment_score=best.alignment_score,
            )

            runtime.journal.append(
                {
                    "event": "signal_candidate",
                    "strategy": best.strategy_name,
                    "score": best.candidate_score,
                    "tier": tier.value,
                    "direction": best.direction.value,
                    "entry": best.entry,
                    "stop": best.stop_loss,
                    "tp": best.take_profit,
                    "regime": regime_tag,
                    "alignment_score": best.alignment_score,
                    "directional_alignment": directional_alignment,
                }
            )

            if tier == RoutingTier.REJECT and (regime_reject or align_reject):
                size = self._position_size(best)
                reject_reason = regime_reject or align_reject
                self._log_and_shadow(
                    runtime,
                    best,
                    features=features_15m,
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=[reject_reason],
                    ts=signal_ts,
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=features_15m,
                    ),
                )
                console(
                    f"Signal {runtime.asset}: REJECT {reject_reason} "
                    f"({best.strategy_name} {best.direction.value})"
                )
                return result

            if tier == RoutingTier.REJECT:
                size = self._position_size(best)
                self._log_and_shadow(
                    runtime,
                    best,
                    features=features_15m,
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=[f"score_gate:{best.candidate_score:.1f}"],
                    ts=signal_ts,
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=features_15m,
                    ),
                )
                console(
                    f"Signal {runtime.asset}: REJECT score={best.candidate_score:.1f} "
                    f"({best.strategy_name} {best.direction.value}) regime={regime_tag}"
                )
                return result

        # LLM outside lock so PositionManagement can still run on this asset
        if result is not None and tier is not None and tier != RoutingTier.REJECT:
            console(
                f"Signal {runtime.asset}: {tier.value} score={best.candidate_score:.1f} "
                f"{best.strategy_name} {best.direction.value} @ {best.entry:.2f} "
                f"regime={regime_tag}"
            )

        final_state = None
        payload: dict[str, Any] | None = None
        llm_decision = None
        if result is not None and tier != RoutingTier.REJECT:
            with runtime.lock:
                sentiment = dict(runtime.sentiment_cache)
                alt = dict(runtime.alt_data_cache)
            payload = build_agent_context_payload(
                result, sentiment_cache=sentiment or None, alt_data_cache=alt or None
            )
            # Hard gates before LLM — do not pay for SUPPORT then VETO.
            if best is not None and self.llm_invoker is not None:
                snap_pre = features_15m if features_15m is not None else feat_5m
                skip_reasons, skip_summary = self._hard_gates_before_llm(
                    runtime,
                    best,
                    regime=regime_tag,
                    features=snap_pre or {},
                    when=as_of or signal_ts,
                    now=as_of,
                )
                if skip_reasons:
                    size = self._position_size(best)
                    self._log_and_shadow(
                        runtime,
                        best,
                        features=snap_pre or {},
                        regime=regime_tag,
                        decision="VETOED",
                        size=size,
                        veto_reasons=skip_reasons,
                        ts=signal_ts,
                        gate_results=skip_summary,
                        p_win=self._predict_p_win(
                            symbol=runtime.asset,
                            candidate=best,
                            regime=regime_tag,
                            features=snap_pre or {},
                        ),
                    )
                    console(
                        f"Signal {runtime.asset}: PRE-LLM VETO "
                        f"{'; '.join(skip_reasons)}"
                    )
                    runtime.journal.append(
                        {
                            "event": "pre_llm_veto",
                            "reasons": list(skip_reasons),
                            "gate_results": skip_summary,
                        }
                    )
                    from tradingagents.live.runtime.persistence import (
                        write_signal_decision_report,
                    )

                    write_signal_decision_report(
                        runtime, result_payload=payload, final_state=None
                    )
                    return result
            # Sticky LLM Flat/Risk-REJECT: skip re-debate on same setup.
            sticky_key = ""
            if best is not None and self.llm_invoker is not None:
                from tradingagents.live.runtime.llm_decision import sticky_setup_key

                sticky_key = sticky_setup_key(
                    runtime.asset,
                    best.strategy_name,
                    best.direction.value,
                )
                left = self._llm_sticky_remaining(sticky_key)
                if left > 0:
                    size = self._position_size(best)
                    snap = features_15m if features_15m is not None else feat_5m
                    self._log_and_shadow(
                        runtime,
                        best,
                        features=snap or {},
                        regime=regime_tag,
                        decision="VETOED",
                        size=size,
                        veto_reasons=[f"llm_sticky_veto:left={left}"],
                        ts=signal_ts,
                        gate_results=(
                            f"gates: llm sticky veto — same setup blocked "
                            f"({left}×15m left)"
                        ),
                        p_win=self._predict_p_win(
                            symbol=runtime.asset,
                            candidate=best,
                            regime=regime_tag,
                            features=snap or {},
                        ),
                    )
                    console(
                        f"Signal {runtime.asset}: LLM STICKY VETO "
                        f"{best.strategy_name} {best.direction.value} "
                        f"left={left}"
                    )
                    return result
            if self.llm_invoker is not None:
                try:
                    final_state = self.llm_invoker(result, runtime, payload)
                except Exception:  # noqa: BLE001
                    logger.exception(
                        "LLM invoker failed for %s — fail-closed (no open)",
                        runtime.asset,
                    )
                    final_state = None
                from tradingagents.live.runtime.llm_decision import (
                    parse_llm_trade_decision,
                )

                llm_decision = parse_llm_trade_decision(final_state)
                if llm_decision.sticky and sticky_key:
                    self._set_llm_sticky(sticky_key)
                    console(
                        f"Signal {runtime.asset}: LLM sticky armed "
                        f"{sticky_key} bars={LLM_STICKY_VETO_BARS_15M} "
                        f"({llm_decision.reason})"
                    )
            # Persist qualified-signal report (with or without LLM)
            from tradingagents.live.runtime.persistence import write_signal_decision_report

            write_signal_decision_report(
                runtime, result_payload=payload, final_state=final_state
            )

        if (
            result is not None
            and best is not None
            and tier is not None
            and tier != RoutingTier.REJECT
            and self.open_on_approve
        ):
            size = self._position_size(best)
            snap = features_15m if features_15m is not None else feat_5m
            if llm_decision is None and final_state is not None:
                from tradingagents.live.runtime.llm_decision import (
                    parse_llm_trade_decision,
                )

                llm_decision = parse_llm_trade_decision(final_state)
            if llm_decision is not None:
                approved = bool(llm_decision.approved)
                if approved and float(llm_decision.size_mult) < 1.0:
                    size *= float(llm_decision.size_mult)
                    console(
                        f"Signal {runtime.asset}: LLM size×"
                        f"{float(llm_decision.size_mult):.2f} "
                        f"({llm_decision.reason}) → {size:.6f}"
                    )
            else:
                approved = self._decision_approves(final_state, best)

            # LLM path requested but no usable decision → never open full-size.
            if self.llm_invoker is not None:
                llm_missing = (
                    final_state is None
                    or llm_decision is None
                    or str(getattr(llm_decision, "reason", "")) == "no_llm"
                )
                if llm_missing:
                    self._log_and_shadow(
                        runtime,
                        best,
                        features=snap or {},
                        regime=regime_tag,
                        decision="VETOED",
                        size=size,
                        veto_reasons=["llm_unavailable"],
                        ts=signal_ts,
                        gate_results="gates: llm unavailable — fail-closed",
                        p_win=self._predict_p_win(
                            symbol=runtime.asset,
                            candidate=best,
                            regime=regime_tag,
                            features=snap or {},
                        ),
                    )
                    console(
                        f"Signal {runtime.asset}: LLM UNAVAILABLE VETO "
                        f"(fail-closed, no open)"
                    )
                    return result

            if size <= 0:
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=0.0,
                    veto_reasons=["insufficient_available_equity"],
                    ts=signal_ts,
                    gate_results="gates: insufficient available equity for allocation",
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=snap or {},
                    ),
                )
                console(
                    f"Signal {runtime.asset}: VETO insufficient available equity "
                    f"(equity={self.equity_usd:.2f} reserved={self._reserved_notional():.2f})"
                )
                return result

            # Prop: no new risk into weekend gap (Fri flat → Sun reopen).
            weekend_veto = self._prop_weekend_entry_reasons(when=as_of or signal_ts)
            if weekend_veto:
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=weekend_veto,
                    ts=signal_ts,
                    gate_results="gates: " + "; ".join(weekend_veto),
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=snap or {},
                    ),
                )
                console(
                    f"Signal {runtime.asset}: PROP WEEKEND VETO "
                    f"{'; '.join(weekend_veto)}"
                )
                return result

            # Prop XAU hygiene: skip historically weak hours / regimes (v6).
            hygiene = self._prop_xau_hygiene_reasons(
                symbol=runtime.asset,
                regime=regime_tag,
                when=as_of or signal_ts,
                strategy=best.strategy_name if best is not None else "",
            )
            if hygiene:
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=hygiene,
                    ts=signal_ts,
                    gate_results="gates: " + "; ".join(hygiene),
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=snap or {},
                    ),
                )
                console(
                    f"Signal {runtime.asset}: PROP XAU VETO {'; '.join(hygiene)}"
                )
                return result

            # Phase 5 cost floor: stop too tight for venue fees + slippage
            cost_r = self._cost_per_r(best)
            if cost_r is not None and cost_r > self.max_cost_per_r:
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=[f"cost_floor:{cost_r:.2f}R>{self.max_cost_per_r:.2f}R"],
                    ts=signal_ts,
                    gate_results=(
                        f"gates: cost floor — round-trip friction {cost_r:.2f}R "
                        f"exceeds {self.max_cost_per_r:.2f}R"
                    ),
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=snap or {},
                    ),
                )
                console(
                    f"Signal {runtime.asset}: COST VETO friction={cost_r:.2f}R "
                    f"(stop too tight for {self.fee_model.name})"
                )
                return result

            # Phase 2 memory gates (after score gate, before open)
            size_mult, gate_reasons, gate_summary = self._run_memory_gates(
                symbol=runtime.asset,
                candidate=best,
                regime=regime_tag,
                features=snap or {},
                now=as_of,
            )
            if size_mult <= 0:
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=gate_reasons or ["memory_gate"],
                    ts=signal_ts,
                    gate_results=gate_summary,
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=snap or {},
                    ),
                )
                console(
                    f"Signal {runtime.asset}: MEMORY VETO "
                    f"{best.strategy_name} {best.direction.value} "
                    f"reasons={gate_reasons}"
                )
                return result
            if size_mult < 1.0:
                size *= size_mult
                console(
                    f"Signal {runtime.asset}: MEMORY SOFT size×{size_mult:.2f} "
                    f"→ {size:.6f}"
                )

            # Expectancy Lift v1: soft-size MR in flat regimes (keeps n, cuts USD risk).
            regime_mult = mr_regime_size_mult(best.strategy_name, regime_tag)
            if regime_mult < 1.0:
                size *= regime_mult
                console(
                    f"Signal {runtime.asset}: REGIME SOFT size×{regime_mult:.2f} "
                    f"({regime_tag}) → {size:.6f}"
                )

            # Phase 4 meta-model: stamp p_win; optionally veto / resize
            # Enforce/size only on META_TRAIN_ALLOWLIST pairs (Step F).
            p_win = self._predict_p_win(
                symbol=runtime.asset,
                candidate=best,
                regime=regime_tag,
                features=snap or {},
            )
            meta_pair = (str(runtime.asset).upper(), str(best.strategy_name))
            meta_in_scope = meta_pair in META_TRAIN_ALLOWLIST
            if p_win is not None:
                console(f"Signal {runtime.asset}: p_win={p_win:.3f}")
                if (
                    meta_in_scope
                    and self.pwin_enforce
                    and p_win < self.pwin_threshold
                ):
                    reasons = list(gate_reasons) + [
                        f"pwin_veto:p={p_win:.3f}<{self.pwin_threshold:.2f}"
                    ]
                    summary = (gate_summary or "gates:") + f" | p_win={p_win:.3f} VETO"
                    self._log_and_shadow(
                        runtime,
                        best,
                        features=snap or {},
                        regime=regime_tag,
                        decision="VETOED",
                        size=size,
                        veto_reasons=reasons,
                        ts=signal_ts,
                        gate_results=summary,
                        p_win=p_win,
                    )
                    console(
                        f"Signal {runtime.asset}: PWIN VETO "
                        f"{best.strategy_name} p={p_win:.3f}"
                    )
                    return result
                if meta_in_scope and self.meta_model is not None:
                    conf_mult = float(self.meta_model.size_multiplier(p_win))
                    if conf_mult != 1.0:
                        size *= conf_mult
                        console(
                            f"Signal {runtime.asset}: PWIN size×{conf_mult:.2f} "
                            f"→ {size:.6f}"
                        )

            # FundedNext prop gate (after final size; idle when PROP_MODE=False)
            prop_ok, prop_reasons, prop_summary = self._run_prop_gate(
                candidate=best,
                size=size,
                now=as_of,
                symbol=runtime.asset,
            )
            if not prop_ok:
                reasons = list(gate_reasons) + list(prop_reasons)
                summary = (gate_summary or "gates:") + f" | {prop_summary}"
                self._log_and_shadow(
                    runtime,
                    best,
                    features=snap or {},
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=reasons or ["prop_gate"],
                    ts=signal_ts,
                    gate_results=summary,
                    p_win=p_win,
                )
                console(
                    f"Signal {runtime.asset}: PROP VETO "
                    f"{best.strategy_name} {best.direction.value} "
                    f"reasons={prop_reasons}"
                )
                return result

            with self._portfolio_lock:
                # Decide EXECUTED vs VETOED *before* logging so every ledger row
                # gets an outcome (real or shadow). An EXECUTED row without a
                # position would be an orphan that never resolves.
                new_notional = abs(float(size) * float(best.entry))
                portfolio_ok, portfolio_reason = self._portfolio_open_allowed(
                    runtime, new_notional=new_notional
                )
                can_open = (
                    approved
                    and not runtime.positions
                    and portfolio_ok
                )
                if can_open:
                    signal_id = self._log_and_shadow(
                        runtime,
                        best,
                        features=snap or {},
                        regime=regime_tag,
                        decision="EXECUTED",
                        size=size,
                        veto_reasons=gate_reasons if size_mult < 1.0 else None,
                        ts=signal_ts,
                        gate_results=gate_summary,
                        p_win=p_win,
                    )
                    entry_fill = float(best.entry)
                    if self.fee_model is not None:
                        entry_fill = self.fee_model.fill_price(
                            best.entry, side=best.direction.value, is_entry=True
                        )
                    sizing = self._sizing_extras(best, size)
                    sizing["entry"] = float(entry_fill)
                    sizing["signal_entry"] = float(best.entry)
                    pos = OpenPosition(
                        position_id=uuid.uuid4().hex[:12],
                        asset=runtime.asset,
                        direction=best.direction.value,
                        entry=entry_fill,
                        stop_loss=best.stop_loss,
                        take_profit=best.take_profit,
                        size=size,
                        opened_at=signal_ts,
                        strategy_name=best.strategy_name,
                        invalidation=best.invalidation,
                        extras={
                            "signal_id": signal_id,
                            "regime": regime_tag,
                            "quality_score": best.candidate_score,
                            "gate_results": gate_summary,
                            **sizing,
                        },
                    )
                    runtime.positions.append(pos)
                    if best.strategy_name == "liquidity_sweep":
                        book = runtime.setup_book
                        side = best.direction.value
                        st = (
                            (book.short if side == "Short" else book.long)
                            if book is not None
                            else runtime.setup_state
                        )
                        self._consume_ls_setup(
                            runtime,
                            structure=structure,
                            params=params,
                            reason="consumed_executed",
                            direction=side,
                            pool_id=str(getattr(st, "sweep_pool_id", "") or ""),
                            sweep_kind=str(getattr(st, "sweep_kind", "") or ""),
                        )
                    runtime.journal.append(
                        {
                            "event": "position_opened",
                            "position_id": pos.position_id,
                            "signal_id": signal_id,
                            "direction": pos.direction,
                            "entry": pos.entry,
                            "stop": pos.stop_loss,
                            "tp": pos.take_profit,
                            "size": pos.size,
                            "regime": regime_tag,
                            "gates": gate_summary,
                        }
                    )
                    if self.execution is not None:
                        try:
                            self.execution.submit_open(pos)
                        except Exception:  # noqa: BLE001 — mirror never blocks
                            logger.exception("execution submit_open failed")
                    else:
                        console(
                            f"Position OPEN {runtime.asset} {pos.direction} "
                            f"@ {pos.entry:.2f} SL={pos.stop_loss:.2f} TP={pos.take_profit:.2f} "
                            f"size={pos.size:.6f} score={best.candidate_score:.1f} "
                            f"tier={tier.value} regime={regime_tag}"
                        )
                else:
                    if not approved:
                        reasons = ["llm_reject"]
                    elif runtime.positions:
                        reasons = ["position_already_open"]
                    elif not portfolio_ok:
                        reasons = [portfolio_reason or "portfolio_heat"]
                    else:
                        reasons = ["position_already_open"]
                    if gate_reasons:
                        reasons = reasons + gate_reasons
                    self._log_and_shadow(
                        runtime,
                        best,
                        features=snap or {},
                        regime=regime_tag,
                        decision="VETOED",
                        size=size,
                        veto_reasons=reasons,
                        ts=signal_ts,
                        gate_results=gate_summary,
                        p_win=p_win,
                    )
                    console(
                        f"Signal {runtime.asset}: VETO ({reasons[0]}) "
                        f"{best.strategy_name} {best.direction.value} regime={regime_tag}"
                    )
        return result

    @staticmethod
    def _decision_approves(final_state: dict[str, Any] | None, candidate: TradeCandidate) -> bool:
        if final_state is None:
            # No LLM configured — open on score gate alone
            return True
        from tradingagents.live.runtime.llm_decision import parse_llm_trade_decision

        return bool(parse_llm_trade_decision(final_state).approved)
