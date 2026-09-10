"""Liquidity sweep strategy — conservative retrace only (15M clock)."""

from __future__ import annotations

from typing import Any

from tradingagents.quant.strategies.base import clamp_score, _rr
from tradingagents.quant.structure.edge_store import edge_allows
from tradingagents.quant.structure.liquidity import nearest_opposing_pool
from tradingagents.quant.structure.research import sweep_kind_code
from tradingagents.quant.structure.setup import PHASE_RETRACE, ls_setup_cfg
from tradingagents.quant.types import (
    FeatureSnapshot,
    MarketContext,
    Timeframe,
    TradeCandidate,
    TradeDirection,
)


def _apply_min_stop_bps(
    entry: float,
    stop: float,
    *,
    long: bool,
    min_bps: float,
) -> tuple[float, bool]:
    """Push stop further from entry if stop distance is below ``min_bps``."""
    if min_bps <= 0 or entry <= 0:
        return stop, False
    min_dist = float(entry) * float(min_bps) / 10_000.0
    if abs(entry - stop) + 1e-12 >= min_dist:
        return stop, False
    if long:
        widened = entry - min_dist
        if widened >= entry:
            return stop, False
        return min(stop, widened), True
    widened = entry + min_dist
    if widened <= entry:
        return stop, False
    return max(stop, widened), True


def _candidate_from_setup(
    setup: dict[str, Any],
    struct: dict[str, Any],
    features_15m: FeatureSnapshot,
    params: dict[str, Any],
) -> tuple[TradeCandidate | None, dict[str, Any]]:
    """Reason-coded evaluation. Does not change pass/fail vs thresholds."""
    ev: dict[str, Any] = {
        "setup_id": str(setup.get("setup_id") or ""),
        "sweep_as_of": str(setup.get("sweep_as_of") or ""),
        "mss_as_of": str(setup.get("mss_as_of") or ""),
        "family": str(setup.get("family") or ""),
        "phase": str(setup.get("phase") or ""),
        "sweep_pool_id": str(setup.get("sweep_pool_id") or ""),
        "sweep_kind": str(setup.get("sweep_kind") or ""),
        "sweep_pool_tag": str(setup.get("sweep_pool_tag") or ""),
        "geometry_ready": bool(setup.get("geometry_ready")),
        "geometry_fail_reason": str(setup.get("geometry_fail_reason") or ""),
        "extension": float(setup.get("extension") or 0.0),
        "extension_atr": float(setup.get("extension_atr") or 0.0),
        "reason": "",
        "terminal": True,
    }
    if str(setup.get("phase") or "") != PHASE_RETRACE:
        ev["reason"] = "not_retrace"
        ev["terminal"] = False
        return None, ev

    direction_s = str(setup.get("direction") or "")
    if direction_s == TradeDirection.LONG.value:
        direction = TradeDirection.LONG
        long = True
    elif direction_s == TradeDirection.SHORT.value:
        direction = TradeDirection.SHORT
        long = False
    else:
        ev["reason"] = "bad_direction"
        return None, ev

    cfg = ls_setup_cfg(params)
    if not edge_allows(str(setup.get("sweep_kind") or ""), params=params):
        ev["reason"] = "edge_blocked"
        return None, ev
    risk = params.get("risk") or {}
    min_rr = float(risk.get("min_risk_reward", 1.6))
    atr = float(setup.get("atr") or struct.get("atr_15m") or features_15m.get("atr") or 0.0)
    if atr <= 0:
        ev["reason"] = "atr_invalid"
        return None, ev

    entry = float(struct.get("bar_close") or features_15m.get("close") or 0.0)
    extreme = setup.get("sweep_extreme")
    if entry <= 0 or extreme is None:
        ev["reason"] = "invalid_entry"
        return None, ev
    buf = float(cfg["stop_buffer_atr"]) * atr
    if long:
        stop = float(extreme) - buf
    else:
        stop = float(extreme) + buf
    stop, min_stop_applied = _apply_min_stop_bps(
        entry, stop, long=long, min_bps=float(cfg.get("min_stop_bps") or 0.0)
    )
    if long and stop >= entry:
        ev["reason"] = "stop_invalid"
        return None, ev
    if (not long) and stop <= entry:
        ev["reason"] = "stop_invalid"
        return None, ev

    policy = str(cfg.get("target_policy") or "nearest_internal")
    tp, tp_kind, tp_diag = nearest_opposing_pool(
        entry,
        long=long,
        pools=list(struct.get("pools") or []),
        sweep_pool=setup.get("sweep_pool"),
        policy=policy,
        stop=stop,
        min_rr=min_rr,
    )
    ev["target_diag"] = tp_diag
    if tp is None:
        ev["reason"] = "no_target"
        return None, ev

    rr = _rr(entry, stop, float(tp), long)
    ev["rr"] = round(rr, 4)
    if rr < min_rr:
        ev["reason"] = "rr_below_min"
        ev["min_rr"] = min_rr
        return None, ev

    bias_aligned = bool(struct.get("bias_aligned"))
    disp = struct.get("displacement") or {}
    range_ratio = float(disp.get("range_ratio") or 0.0)
    components = {
        "trend_quality": 50.0,
        "ema_alignment": 50.0,
        "adx_strength": 50.0,
        "volume_confirmation": 50.0,
        "volatility_quality": clamp_score(range_ratio * 50.0),
        "setup_quality": 90.0,
        "market_structure": 100.0 if bias_aligned else 0.0,
        "sr_alignment": 90.0 if struct.get("at_poi") or setup.get("sweep_pool") else 60.0,
    }
    zone_top = setup.get("zone_top")
    zone_bottom = setup.get("zone_bottom")
    family = str(setup.get("family") or "")
    cand = TradeCandidate(
        strategy_name="liquidity_sweep",
        direction=direction,
        entry=entry,
        stop_loss=stop,
        take_profit=float(tp),
        risk_reward=rr,
        supporting_features={
            "atr": atr,
            "sweep_extreme": float(extreme),
            "sweep_pool": float(setup.get("sweep_pool") or 0.0),
            "zone_top": float(zone_top or 0.0),
            "zone_bottom": float(zone_bottom or 0.0),
            "mss_level": float(setup.get("mss_level") or 0.0),
            "tp_kind": 1.0 if tp_kind else 0.0,
            "stop_buffer_atr": float(cfg["stop_buffer_atr"]),
            "min_stop_bps": float(cfg.get("min_stop_bps") or 0.0),
            "min_stop_applied": 1.0 if min_stop_applied else 0.0,
            "stop_bps": abs(entry - stop) / entry * 10_000.0,
            "range_ratio": range_ratio,
            "body_ratio": float(disp.get("body_ratio") or 0.0),
            "disp_atr": float(disp.get("disp_atr") or 0.0),
            "fvg_size_atr": float((struct.get("fvg") or {}).get("size_atr") or 0.0),
            "bars_in_zone": float(setup.get("bars_in_zone") or 0.0),
            "sweep_kind_code": sweep_kind_code(str(setup.get("sweep_kind") or "")),
            "bias_aligned": 1.0 if bias_aligned else 0.0,
            "mss_confirmed": 1.0,
            "family_code": 1.0 if family == "continuation" else 2.0,
            "geometry_ready": 1.0 if setup.get("geometry_ready") else 0.0,
            "extension_atr": float(setup.get("extension_atr") or 0.0),
        },
        score_components=components,
        timeframe=Timeframe.M15,
        invalidation=(
            f"Close through sweep extreme {float(extreme):.4f}; "
            f"stop {stop:.4f}"
        ),
        diagnostics={
            "setup_id": ev["setup_id"],
            "family": family,
            "sweep_pool_id": ev["sweep_pool_id"],
            "sweep_kind": ev["sweep_kind"],
            "sweep_pool_tag": ev["sweep_pool_tag"],
            "sweep_as_of": ev["sweep_as_of"],
            "mss_as_of": ev["mss_as_of"],
            "tp_kind": tp_kind,
            "target_kind": tp_kind,
            "target_policy": policy,
            "target_diag": tp_diag,
            "reason": "emitted",
            "geometry_ready": bool(setup.get("geometry_ready")),
            "geometry_fail_reason": str(setup.get("geometry_fail_reason") or ""),
        },
    )
    ev["reason"] = "emitted"
    ev["terminal"] = False
    ev["target_kind"] = tp_kind
    ev["target_policy"] = policy
    return cand, ev


class LiquiditySweepStrategy:
    name = "liquidity_sweep"

    def generate(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> TradeCandidate | None:
        cands = self.generate_many(features_15m, market_context, params)
        return cands[0] if cands else None

    def generate_many(
        self,
        features_15m: FeatureSnapshot,
        market_context: MarketContext,
        params: dict[str, Any],
    ) -> list[TradeCandidate]:
        extras = dict(market_context.extras or {})
        struct = extras.get("structure") or {}
        setups = list(extras.get("setups") or [])
        if not setups:
            one = extras.get("setup") or {}
            if one:
                setups = [one]
        evals: list[dict[str, Any]] = []
        out: list[TradeCandidate] = []
        for setup in setups:
            cand, ev = _candidate_from_setup(setup, struct, features_15m, params)
            evals.append(ev)
            if cand is not None:
                out.append(cand)
        extras["ls_eval"] = evals[-1] if evals else {"reason": "no_setup"}
        extras["ls_evals"] = evals
        market_context.extras = extras
        return out
