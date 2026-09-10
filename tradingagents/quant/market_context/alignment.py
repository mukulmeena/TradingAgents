"""Timeframe Alignment Score (0–100)."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.types import (
    DailyBias,
    FeatureSnapshot,
    MarketContext,
    Regime,
    TradeCandidate,
    TradeDirection,
    TrendHealth,
)


def _direction_sign(direction: TradeDirection) -> float:
    if direction == TradeDirection.LONG:
        return 1.0
    if direction == TradeDirection.SHORT:
        return -1.0
    return 0.0


def _feature_direction(features: FeatureSnapshot | None) -> float:
    if features is None:
        return 0.0
    direction = features.get("trend_direction")
    if direction > 0:
        return 1.0
    if direction < 0:
        return -1.0
    return 0.0


def _bias_direction(bias: DailyBias) -> float:
    if bias == DailyBias.BULLISH:
        return 1.0
    if bias == DailyBias.BEARISH:
        return -1.0
    return 0.0


def _direction_label(direction: float) -> str:
    if direction > 0:
        return "bullish"
    if direction < 0:
        return "bearish"
    return "neutral"


def _sync_status(candidate_sign: float, timeframe_sign: float) -> str:
    if candidate_sign == 0 or timeframe_sign == 0:
        return "neutral"
    return "aligned" if candidate_sign == timeframe_sign else "opposed"


def compute_directional_alignment(
    context: MarketContext,
    candidate: TradeCandidate,
    features_15m: FeatureSnapshot | None,
    features_5m: FeatureSnapshot | None,
    params: dict[str, Any],
) -> dict[str, Any]:
    """HTF/LTF directional diagnosis. Routing is unchanged unless the caller enforces it."""
    sign = _direction_sign(candidate.direction)
    directions = {
        "1d": _bias_direction(context.daily_bias),
        "4h": float(context.trend_direction_4h),
        "1h": float(context.trend_direction_1h),
        "15m": _feature_direction(features_15m),
        "5m": _feature_direction(features_5m),
    }
    statuses = {
        timeframe: _sync_status(sign, direction)
        for timeframe, direction in directions.items()
    }

    weights = params.get("alignment_weights", {})
    frame_weights = {
        "1d": float(weights.get("daily_bias", 20)),
        "4h": float(weights.get("regime_4h", 25)),
        "1h": float(weights.get("trend_1h", 20)),
        "15m": float(weights.get("strategy_15m", 25)),
        "5m": float(weights.get("entry_5m", 10)),
    }
    points = {"aligned": 100.0, "neutral": 50.0, "opposed": 0.0}
    total_weight = sum(frame_weights.values())
    score = (
        sum(points[statuses[tf]] * frame_weights[tf] for tf in frame_weights)
        / total_weight
        if total_weight > 0
        else 0.0
    )

    # Enforced HTF is 1h only. 1d/4h stay in status[] for journals.
    htf_sync = statuses["1h"]

    ltf_statuses = [statuses[tf] for tf in ("15m", "5m")]
    if "opposed" in ltf_statuses:
        ltf_sync = "opposed"
    elif all(status == "aligned" for status in ltf_statuses):
        ltf_sync = "aligned"
    else:
        ltf_sync = "mixed"

    if htf_sync == "aligned" and ltf_sync == "aligned":
        recommendation = "ALLOW"
    else:
        recommendation = "VETO"

    structural_sync = "aligned"
    if candidate.strategy_name == "liquidity_sweep":
        mss_ok = float((candidate.supporting_features or {}).get("mss_confirmed") or 0.0) > 0.5
        structural_sync = "aligned" if mss_ok else "opposed"

    return {
        "candidate_direction": candidate.direction.value,
        "structural_sync": structural_sync,
        "ema_ltf_would_veto": ltf_sync == "opposed",
        "directions": {
            timeframe: _direction_label(direction)
            for timeframe, direction in directions.items()
        },
        "status": statuses,
        "htf_sync": htf_sync,
        "ltf_sync": ltf_sync,
        "directional_score": round(score, 2),
        "recommendation": recommendation,
        "enforced": False,
    }


def directional_htf_ltf_aligned(alignment: dict[str, Any]) -> bool:
    """True when 1h and both LTF frames (15m, 5m) match the candidate."""
    return (
        str(alignment.get("htf_sync") or "") == "aligned"
        and str(alignment.get("ltf_sync") or "") == "aligned"
    )


def directional_ltf_aligned(alignment: dict[str, Any]) -> bool:
    """True when 15m and 5m both match the candidate. 1h is not required."""
    return str(alignment.get("ltf_sync") or "") == "aligned"


def strategy_alignment_mode(strategy_name: str, params: dict[str, Any]) -> str:
    """Execution gate: ``htf_ltf`` (TP), ``structural`` (LS), ``ltf``, or empty.

    ``require_htf_ltf_aligned`` wins if both HTF and LTF flags are set so TP
    cannot silently drop to LTF-only. LS structural confirmation (LS6) wins
    over EMA LTF when ``require_structural_aligned`` is set.
    """
    strat = (params.get("strategies") or {}).get(strategy_name) or {}
    if bool(strat.get("require_htf_ltf_aligned", False)):
        return "htf_ltf"
    if bool(strat.get("require_structural_aligned", False)):
        return "structural"
    if bool(strat.get("require_ltf_aligned", False)):
        return "ltf"
    return ""


def strategy_requires_htf_ltf(strategy_name: str, params: dict[str, Any]) -> bool:
    """True when the strategy uses the strict 1h=15m=5m execution gate."""
    return strategy_alignment_mode(strategy_name, params) == "htf_ltf"


def apply_alignment_gate(alignment: dict[str, Any], mode: str) -> str:
    """Set ``enforced`` / ``recommendation``; return reject reason or ``""``."""
    alignment["gate_mode"] = mode or "none"
    alignment["enforced"] = bool(mode)
    if mode == "htf_ltf":
        ok = directional_htf_ltf_aligned(alignment)
        alignment["recommendation"] = "ALLOW" if ok else "VETO"
        if ok:
            return ""
        st = alignment.get("status") or {}
        return (
            f"h1_ltf_sync:1h={st.get('1h', alignment.get('htf_sync'))}"
            f"/15m={st.get('15m', '?')}/5m={st.get('5m', '?')}"
        )
    if mode == "structural":
        ema_ok = directional_ltf_aligned(alignment)
        alignment["ema_ltf_shadow"] = "aligned" if ema_ok else "opposed"
        alignment["ema_ltf_would_veto"] = not ema_ok
        structural_ok = str(alignment.get("structural_sync") or "aligned") == "aligned"
        alignment["recommendation"] = "ALLOW" if structural_ok else "VETO"
        if structural_ok:
            return ""
        return "ls_structural:mss_not_confirmed"
    if mode == "ltf":
        ok = directional_ltf_aligned(alignment)
        alignment["recommendation"] = "ALLOW" if ok else "VETO"
        if ok:
            return ""
        st = alignment.get("status") or {}
        return (
            f"ltf_sync:15m={st.get('15m', '?')}/5m={st.get('5m', '?')}"
        )
    return ""


def compute_alignment_score(
    context: MarketContext,
    candidate: TradeCandidate | None,
    features_15m: FeatureSnapshot | None,
    params: dict[str, Any],
    *,
    entry_5m_confirmed: bool | None = None,
) -> float:
    weights = params.get("alignment_weights", {})
    w_daily = float(weights.get("daily_bias", 20))
    w_4h = float(weights.get("regime_4h", 25))
    w_1h = float(weights.get("trend_1h", 20))
    w_15m = float(weights.get("strategy_15m", 25))
    w_5m = float(weights.get("entry_5m", 10))
    total_w = w_daily + w_4h + w_1h + w_15m + w_5m
    if total_w <= 0:
        return 0.0

    direction = candidate.direction if candidate else TradeDirection.FLAT
    sign = _direction_sign(direction)

    # Daily bias
    if context.daily_bias == DailyBias.BULLISH:
        daily = 100.0 if sign >= 0 else 20.0
    elif context.daily_bias == DailyBias.BEARISH:
        daily = 100.0 if sign <= 0 else 20.0
    else:
        daily = 55.0

    # 4H regime
    bullish_regimes = {Regime.BULL_TREND}
    bearish_regimes = {Regime.BEAR_TREND}
    if context.regime_4h in bullish_regimes:
        regime = 100.0 if sign > 0 else 25.0
    elif context.regime_4h in bearish_regimes:
        regime = 100.0 if sign < 0 else 25.0
    elif context.regime_4h == Regime.RANGE:
        regime = 70.0 if direction != TradeDirection.FLAT else 50.0
    else:
        regime = 50.0

    # 1H trend confirmation
    if context.trend_1h in (TrendHealth.HEALTHY_TREND, TrendHealth.HEALTHY_PULLBACK):
        trend_1h = 90.0
    elif context.trend_1h == TrendHealth.EXTENDED:
        trend_1h = 55.0
    elif context.trend_1h == TrendHealth.WEAK:
        trend_1h = 35.0
    else:
        trend_1h = 50.0

    # 15M strategy quality
    if candidate is not None:
        strat_15m = float(candidate.candidate_score or 0.0)
    elif features_15m is not None:
        strat_15m = 50.0
    else:
        strat_15m = 0.0

    # 5M entry confirmation (0 until refinement runs)
    if entry_5m_confirmed is True:
        entry_5m = 100.0
    elif entry_5m_confirmed is False:
        entry_5m = 20.0
    else:
        entry_5m = 0.0
        # Re-normalize without unused 5m weight when not yet evaluated
        total_w = w_daily + w_4h + w_1h + w_15m
        if total_w <= 0:
            return 0.0
        score = (daily * w_daily + regime * w_4h + trend_1h * w_1h + strat_15m * w_15m) / total_w
        return max(0.0, min(100.0, score))

    score = (
        daily * w_daily
        + regime * w_4h
        + trend_1h * w_1h
        + strat_15m * w_15m
        + entry_5m * w_5m
    ) / (w_daily + w_4h + w_1h + w_15m + w_5m)
    return max(0.0, min(100.0, score))
