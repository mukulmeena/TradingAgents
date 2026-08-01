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
    side_from_direction,
)
from tradingagents.ledger.shadow import ShadowTracker
from tradingagents.ledger.writer import TradeLedger
from tradingagents.live.config import (
    BASE_RISK_PCT,
    DEFAULT_POSITION_SIZE,
    EQUITY_USD,
    LEVERAGE_ENABLED,
    MAX_CONCURRENT_POSITIONS,
    MAX_COST_PER_R,
    MAX_LEVERAGE,
    MAX_PORTFOLIO_HEAT_PCT,
    META_TRAIN_ALLOWLIST,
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
from tradingagents.quant.market_context.alignment import compute_alignment_score
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.pipeline import build_agent_context_payload
from tradingagents.quant.regime.detector import RegimeDetector
from tradingagents.quant.scoring.engine import CandidateQualityScorer
from tradingagents.quant.scoring.router import CandidateRouter
from tradingagents.quant.strategies.engine import StrategyEngine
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
    ):
        self.assets = assets
        self.params = params or ParameterManager()
        self.features = feature_engine or FeatureEngine()
        self.strategies = strategy_engine or StrategyEngine()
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

    def _position_size(self, candidate: TradeCandidate) -> float:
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
        return {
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
        }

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
            row = build_ledger_row(
                symbol=runtime.asset,
                candidate=candidate,
                regime=regime,
                features=features,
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
            console(result.summary)
            if result.hard_veto:
                return 0.0, list(result.reasons), result.summary
            return float(result.size_mult), list(result.reasons), result.summary
        except Exception:  # noqa: BLE001
            logger.exception("memory gate invoke failed — fail-open")
            return 1.0, ["gate_error_fail_open"], "gates: error (fail-open)"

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

        with runtime.lock:
            if runtime.bars_5m is None or runtime.bars_5m.empty:
                logger.warning("Signal skip %s: no 5m bars", runtime.asset)
                return None

            params = self.params.load(runtime.asset_class, symbol=runtime.asset)
            bars_15m = aggregate_ohlcv(runtime.bars_5m, Timeframe.M15)
            features_15m = self.features.compute(bars_15m, Timeframe.M15, params)
            runtime.set_features(Timeframe.M15, features_15m)
            regime_tag = self.regime_detector.composite_tag(features_15m, params)
            signal_ts = runtime.last_candle_times.get("15m", "")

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

            raw_candidates = self.strategies.generate(features_15m, context, params)
            # Regime-Gated MR v1: drop MR candidates in blocked regimes before scoring.
            n_regime_blocked = sum(
                1
                for c in raw_candidates
                if strategy_regime_blocked(c.strategy_name, regime_tag)
            )
            candidates = [
                c
                for c in raw_candidates
                if not strategy_regime_blocked(c.strategy_name, regime_tag)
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
            tier = self.router.route(
                best.candidate_score, params, strategy=best.strategy_name
            )

            # Safety net: if best somehow still matches a blocked regime, veto.
            if best is not None and strategy_regime_blocked(best.strategy_name, regime_tag):
                tier = RoutingTier.REJECT
                regime_reject = f"regime_block:{regime_tag}"
            else:
                regime_reject = ""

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
                }
            )

            if tier == RoutingTier.REJECT and regime_reject:
                size = self._position_size(best)
                self._log_and_shadow(
                    runtime,
                    best,
                    features=features_15m,
                    regime=regime_tag,
                    decision="VETOED",
                    size=size,
                    veto_reasons=[regime_reject],
                    ts=signal_ts,
                    p_win=self._predict_p_win(
                        symbol=runtime.asset,
                        candidate=best,
                        regime=regime_tag,
                        features=features_15m,
                    ),
                )
                console(
                    f"Signal {runtime.asset}: REJECT {regime_reject} "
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
        if result is not None and tier != RoutingTier.REJECT:
            with runtime.lock:
                sentiment = dict(runtime.sentiment_cache)
                alt = dict(runtime.alt_data_cache)
            payload = build_agent_context_payload(
                result, sentiment_cache=sentiment or None, alt_data_cache=alt or None
            )
            if self.llm_invoker is not None:
                final_state = self.llm_invoker(result, runtime, payload)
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
            approved = self._decision_approves(final_state, best)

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
                    if self.execution is not None:
                        try:
                            self.execution.submit_open(pos)
                        except Exception:  # noqa: BLE001 — mirror never blocks
                            logger.exception("execution submit_open failed")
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
        text = (final_state.get("final_trade_decision") or "").lower()
        if any(
            w in text
            for w in (
                "reject",
                "no trade",
                "do not",
                "trade direction**: flat",
                "trade direction: flat",
                "direction: flat",
                "**flat**",
            )
        ):
            return False
        if "flat" in text and "long" not in text and "short" not in text:
            return False
        return True
