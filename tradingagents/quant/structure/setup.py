"""LS setup state machine — sequence only; does not emit trades.

IDLE → AT_POI → SWEPT → DISPLACEMENT → MSS → ZONE → RETRACE → (strategy)
Aggressive-after-wick is journalled at SWEPT and never becomes a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tradingagents.quant.structure.types import ReversalGeometry, StructureSnapshot
from tradingagents.quant.time_contract import to_utc

PHASE_IDLE = "IDLE"
PHASE_AT_POI = "AT_POI"
PHASE_SWEPT = "SWEPT"
PHASE_DISPLACEMENT = "DISPLACEMENT"
PHASE_MSS = "MSS"
PHASE_ZONE = "ZONE"
PHASE_RETRACE = "RETRACE"

_EXTERNAL_KINDS = (
    "pdh",
    "pdl",
    "h1_swing_high",
    "h1_swing_low",
    "asia_high",
    "asia_low",
    "london_high",
    "london_low",
    "ny_high",
    "ny_low",
)


def ls_setup_cfg(params: dict[str, Any] | None) -> dict[str, Any]:
    params = params or {}
    s = params.get("strategy") or {}
    if not s:
        s = (params.get("strategies") or {}).get("liquidity_sweep") or {}
    return {
        "expire_bars": int(s.get("expire_bars", 8)),
        "stop_buffer_atr": float(s.get("stop_buffer_atr", 0.1)),
        "require_bias_aligned": bool(s.get("require_bias_aligned", True)),
        "min_range_ratio": float(s.get("min_range_ratio", 0.0)),
        "min_body_ratio": float(s.get("min_body_ratio", 0.0)),
        "min_stop_bps": float(s.get("min_stop_bps", 0.0)),
        "use_edge_store": bool(s.get("use_edge_store", False)),
        "edge_min_n": int(s.get("edge_min_n", 5)),
        "edge_min_exp": float(s.get("edge_min_exp", 0.0)),
        "poi_atr": float(
            ((params.get("structure") or {}).get("poi_atr", 0.25))
        ),
        "family_mode": str(s.get("family_mode", "shadow")),
        "target_policy": str(s.get("target_policy", "nearest_internal")),
        "confirm_timeframe": str(s.get("confirm_timeframe") or (params.get("structure") or {}).get("confirm_timeframe") or "15m"),
        "max_setups_per_side": int(s.get("max_setups_per_side", 1)),
        "require_structural_aligned": bool(s.get("require_structural_aligned", False)),
        "require_geometry_ready": bool(s.get("require_geometry_ready", False)),
    }


@dataclass
class SetupState:
    phase: str = PHASE_IDLE
    direction: str = ""  # Long | Short
    bars_in_zone: int = 0
    sweep_extreme: float | None = None
    sweep_pool: float | None = None
    sweep_side: str = ""
    sweep_kind: str = ""
    zone_top: float | None = None
    zone_bottom: float | None = None
    zone_as_of: str = ""
    mss_level: float | None = None
    atr: float = 0.0
    as_of: str = ""
    last_reason: str = ""
    aggressive_logged: bool = False
    bars_alive: int = 0
    setup_id: str = ""
    sweep_as_of: str = ""
    mss_as_of: str = ""
    mss_timeframe: str = ""
    family: str = ""
    sweep_pool_id: str = ""
    sweep_pool_tag: str = ""
    bias_shadow_key: str = ""
    extension: float = 0.0
    extension_atr: float = 0.0
    geometry_ready: bool = False
    geometry_fail_reason: str = ""
    geometry_mss_side: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "phase": self.phase,
            "direction": self.direction,
            "bars_in_zone": int(self.bars_in_zone),
            "sweep_extreme": self.sweep_extreme,
            "sweep_pool": self.sweep_pool,
            "sweep_side": self.sweep_side,
            "sweep_kind": self.sweep_kind,
            "zone_top": self.zone_top,
            "zone_bottom": self.zone_bottom,
            "zone_as_of": self.zone_as_of,
            "mss_level": self.mss_level,
            "atr": round(float(self.atr), 6) if self.atr else 0.0,
            "as_of": self.as_of,
            "last_reason": self.last_reason,
            "bars_alive": int(self.bars_alive),
            "setup_id": self.setup_id,
            "sweep_as_of": self.sweep_as_of,
            "mss_as_of": self.mss_as_of,
            "mss_timeframe": self.mss_timeframe,
            "family": self.family,
            "sweep_pool_id": self.sweep_pool_id,
            "sweep_pool_tag": self.sweep_pool_tag,
            "extension": round(float(self.extension), 6),
            "extension_atr": round(float(self.extension_atr), 6),
            "geometry_ready": bool(self.geometry_ready),
            "geometry_fail_reason": self.geometry_fail_reason,
            "geometry_mss_side": self.geometry_mss_side,
        }

    def reset(self, *, reason: str, as_of: str) -> SetupState:
        return SetupState(phase=PHASE_IDLE, as_of=as_of, last_reason=reason)


def _direction_from_sweep(side: str) -> str:
    if side == "sell":
        return "Long"
    if side == "buy":
        return "Short"
    return ""


def _bias_matches(snap: StructureSnapshot, direction: str, *, require: bool) -> bool:
    if not require:
        return True
    if not snap.bias_aligned:
        return False
    if direction == "Long":
        return snap.bias_1h == "bullish"
    if direction == "Short":
        return snap.bias_1h == "bearish"
    return False


def location_ok_for_kind(kind: str, *, at_poi: bool) -> bool:
    if at_poi:
        return True
    return str(kind or "") in _EXTERNAL_KINDS


def _location_ok(snap: StructureSnapshot) -> bool:
    if snap.at_poi:
        return True
    if snap.sweep.swept and str(snap.sweep.pool_kind) in _EXTERNAL_KINDS:
        return True
    return False


def annotate_sweep_telemetry(
    snap: StructureSnapshot,
    params: dict[str, Any] | None = None,
) -> None:
    """Counterfactual location/bias flags for simultaneous polar hits.

    Does not change the selected winner.
    """
    sweep = snap.sweep
    cands = list(sweep.candidates or [])
    if not cands:
        return
    cfg = ls_setup_cfg(params)
    require = bool(cfg["require_bias_aligned"])
    winner_external = (
        str(sweep.pool_tag or "") == "external"
        or str(sweep.pool_kind or "") in _EXTERNAL_KINDS
    )
    suppressed_n = 0
    any_loc = False
    any_bias = False
    for c in cands:
        kind = str(c.get("kind") or "")
        family = classify_ls_family(kind)
        direction = _direction_from_sweep(str(c.get("side") or ""))
        would_location = location_ok_for_kind(kind, at_poi=bool(snap.at_poi))
        would_bias = True
        if family == "continuation" and require:
            would_bias = _bias_matches(snap, direction, require=True)
        elif family != "external_reversal" and require:
            would_bias = _bias_matches(snap, direction, require=True)
        suppressed = (
            (not bool(c.get("selected")))
            and str(c.get("tag") or "") == "internal"
            and winner_external
        )
        c["family"] = family
        c["would_location"] = would_location
        c["would_bias"] = would_bias
        c["suppressed_by_outer"] = suppressed
        if suppressed:
            suppressed_n += 1
            any_loc = any_loc or would_location
            any_bias = any_bias or would_bias
    sweep.candidates = cands
    if not sweep.select_reason:
        sweep.select_reason = "min_wick_excess"
    sweep.internal_suppressed = suppressed_n > 0
    sweep.internal_suppressed_n = suppressed_n
    sweep.internal_would_location = any_loc
    sweep.internal_would_bias = any_bias


def _disp_ok(snap: StructureSnapshot, cfg: dict[str, Any]) -> bool:
    d = snap.displacement
    if d.closed_through_opposing:
        return True
    if snap.mss:
        return True
    min_r = float(cfg["min_range_ratio"])
    min_b = float(cfg["min_body_ratio"])
    if min_r > 0 and d.range_ratio >= min_r:
        return True
    if min_b > 0 and d.body_ratio >= min_b:
        return True
    return False


def _mss_ok(snap: StructureSnapshot, direction: str) -> bool:
    if not snap.mss:
        return False
    if direction == "Long":
        return snap.mss_side == "bullish"
    if direction == "Short":
        return snap.mss_side == "bearish"
    return False


def _invalidated(state: SetupState, snap: StructureSnapshot) -> bool:
    if state.sweep_extreme is None:
        return False
    close = float(snap.bar_close or snap.sweep.close)
    if state.direction == "Long" and close < float(state.sweep_extreme):
        return True
    if state.direction == "Short" and close > float(state.sweep_extreme):
        return True
    return False


def _zone_from_snap(snap: StructureSnapshot, direction: str) -> tuple[float, float]:
    fvg = snap.fvg
    if fvg is not None:
        want = "bull" if direction == "Long" else "bear"
        if fvg.direction == want and float(fvg.top) > float(fvg.bottom):
            return float(fvg.top), float(fvg.bottom)
    # Displacement origin: last 15m body, bounded by sweep extreme.
    o, c = float(snap.bar_open), float(snap.bar_close)
    body_hi, body_lo = max(o, c), min(o, c)
    if direction == "Long":
        bottom = float(snap.sweep.low or body_lo)
        top = max(body_hi, body_lo)
        if top <= bottom:
            top = bottom + max(float(snap.atr_15m) * 0.1, 1e-6)
        return top, bottom
    top = float(snap.sweep.high or body_hi)
    bottom = min(body_hi, body_lo)
    if top <= bottom:
        bottom = top - max(float(snap.atr_15m) * 0.1, 1e-6)
    return top, bottom


def _in_zone(snap: StructureSnapshot, state: SetupState, cfg: dict[str, Any]) -> bool:
    if state.zone_top is None or state.zone_bottom is None:
        return False
    pad = float(cfg["poi_atr"]) * float(state.atr or snap.atr_15m or 0.0)
    high = float(snap.bar_high or snap.sweep.high)
    low = float(snap.bar_low or snap.sweep.low)
    return high >= float(state.zone_bottom) - pad and low <= float(state.zone_top) + pad


def classify_ls_family(sweep_kind: str | None) -> str:
    """Operational family from pool kind. LS14 geometry does not change this."""
    k = str(sweep_kind or "")
    if k in _EXTERNAL_KINDS:
        return "external_reversal"
    return "continuation"


def opposing_mss_side(sweep_side: str) -> str:
    """MSS side that reverses a polar sweep: sell-side → long/bullish, buy-side → short/bearish."""
    if sweep_side == "sell":
        return "bullish"
    if sweep_side == "buy":
        return "bearish"
    return ""


def wick_extension(
    side: str,
    *,
    high: float,
    low: float,
    pool: float | None,
) -> float:
    """Wick excess beyond the swept pool. Buy-side uses high, sell-side uses low."""
    if pool is None:
        return 0.0
    if side == "buy":
        return max(0.0, float(high) - float(pool))
    if side == "sell":
        return max(0.0, float(pool) - float(low))
    return 0.0


def timestamp_later(later: str, earlier: str) -> bool:
    """True iff ``later`` is strictly after ``earlier``. Same-bar does not count."""
    if not later or not earlier:
        return False
    if later == earlier:
        return False
    try:
        a = to_utc(later)
        b = to_utc(earlier)
    except (TypeError, ValueError):
        a, b = None, None
    if a is not None and b is not None:
        return a > b
    return str(later) > str(earlier)


def evaluate_reversal_geometry(
    *,
    family: str,
    sweep_side: str,
    sweep_as_of: str,
    mss_as_of: str,
    mss_side: str,
    extension: float,
    atr: float,
) -> ReversalGeometry:
    """Counterfactual LS14 flag. Does not change family, arming, or fills.

    Ready only when: operational family is external_reversal, wick extension
    beyond the pool is > 0, and an opposing M5 MSS prints strictly after the sweep.
    """
    ext = max(0.0, float(extension or 0.0))
    atr_f = float(atr or 0.0)
    ext_atr = (ext / atr_f) if atr_f > 0 else 0.0
    geo = ReversalGeometry(
        extension=ext,
        extension_atr=ext_atr,
        sweep_as_of=str(sweep_as_of or ""),
        mss_as_of=str(mss_as_of or ""),
        mss_side=str(mss_side or ""),
    )
    if str(family or "") != "external_reversal":
        geo.fail_reason = "not_external"
        return geo
    if ext <= 0:
        geo.fail_reason = "no_extension"
        return geo
    if not geo.sweep_as_of or not geo.mss_as_of:
        geo.fail_reason = "missing_timestamps"
        return geo
    if not timestamp_later(geo.mss_as_of, geo.sweep_as_of):
        geo.fail_reason = "mss_not_after_sweep"
        return geo
    want = opposing_mss_side(sweep_side)
    if str(mss_side or "") != want:
        geo.fail_reason = "mss_not_opposing"
        return geo
    geo.geometry_ready = True
    return geo


def _snap_high_low(snap: StructureSnapshot) -> tuple[float, float]:
    highs = [float(v) for v in (snap.bar_high, snap.sweep.high) if v]
    lows = [float(v) for v in (snap.bar_low, snap.sweep.low) if v]
    high = max(highs) if highs else 0.0
    low = min(lows) if lows else 0.0
    return high, low


def annotate_reversal_geometry(snap: StructureSnapshot) -> None:
    """Current-bar geometry snapshot. Sequential ready-flag lives on SetupState."""
    side = str(snap.sweep.side or "")
    high, low = _snap_high_low(snap)
    ext = wick_extension(side, high=high, low=low, pool=snap.sweep.pool_price)
    family = classify_ls_family(snap.sweep.pool_kind) if snap.sweep.swept else ""
    sweep_as_of = snap.as_of if snap.sweep.swept else ""
    mss_as_of = snap.as_of if snap.mss else ""
    snap.geometry = evaluate_reversal_geometry(
        family=family,
        sweep_side=side,
        sweep_as_of=sweep_as_of,
        mss_as_of=mss_as_of,
        mss_side=str(snap.mss_side or "") if snap.mss else "",
        extension=ext,
        atr=float(snap.atr_15m or 0.0),
    )


def _pool_id_from_snap(snap: StructureSnapshot) -> str:
    price = snap.sweep.pool_price
    kind = str(snap.sweep.pool_kind or "")
    if price is None:
        return ""
    for p in snap.pools or []:
        if str(p.kind) == kind and abs(float(p.price) - float(price)) < 1e-9:
            return str(p.pool_id or "")
    return f"{kind}:{round(float(price), 2)}:{snap.as_of}"


def _family_allows(family: str, mode: str) -> bool:
    mode = str(mode or "shadow").strip().lower()
    if mode in ("", "shadow", "both"):
        return True
    return family == mode


def _arm_from_sweep(state: SetupState, snap: StructureSnapshot) -> SetupState:
    side = snap.sweep.side
    direction = _direction_from_sweep(side)
    extreme = float(snap.sweep.low) if direction == "Long" else float(snap.sweep.high)
    kind = str(snap.sweep.pool_kind or "")
    family = classify_ls_family(kind)
    setup_id = f"{direction}:{kind}:{snap.as_of}"
    high, low = _snap_high_low(snap)
    ext = wick_extension(side, high=high, low=low, pool=snap.sweep.pool_price)
    atr = float(snap.atr_15m)
    return replace(
        state,
        phase=PHASE_SWEPT,
        direction=direction,
        sweep_extreme=extreme,
        sweep_pool=snap.sweep.pool_price,
        sweep_side=side,
        sweep_kind=kind,
        atr=atr,
        as_of=snap.as_of,
        last_reason="sweep",
        aggressive_logged=False,
        bars_in_zone=0,
        zone_top=None,
        zone_bottom=None,
        zone_as_of="",
        mss_level=None,
        bars_alive=0,
        setup_id=setup_id,
        sweep_as_of=snap.as_of,
        mss_as_of="",
        mss_timeframe="",
        family=family,
        sweep_pool_id=_pool_id_from_snap(snap) or str(snap.sweep.pool_id or ""),
        sweep_pool_tag=str(snap.sweep.pool_tag or ""),
        extension=ext,
        extension_atr=(ext / atr) if atr > 0 else 0.0,
        geometry_ready=False,
        geometry_fail_reason="",
        geometry_mss_side="",
    )


def advance_setup(
    state: SetupState | None,
    snap: StructureSnapshot,
    params: dict[str, Any] | None = None,
    *,
    only_direction: str | None = None,
) -> tuple[SetupState, list[dict[str, Any]]]:
    cfg = ls_setup_cfg(params)
    events: list[dict[str, Any]] = []
    st = state or SetupState()
    as_of = snap.as_of

    def _go(new_st: SetupState) -> None:
        nonlocal st
        if new_st.phase != st.phase:
            events.append(
                {
                    "event": "ls_setup",
                    "prev_phase": st.phase,
                    **new_st.to_dict(),
                }
            )
        st = new_st

    if st.phase != PHASE_IDLE and st.as_of and as_of and as_of != st.as_of:
        st = replace(st, bars_alive=int(st.bars_alive) + 1)
        if int(st.bars_alive) > int(cfg["expire_bars"]):
            _go(st.reset(reason="expire_setup", as_of=as_of))
            return st, events

    if st.phase != PHASE_IDLE and _invalidated(st, snap):
        _go(st.reset(reason="invalidated_sweep_extreme", as_of=as_of))
        return st, events

    require = bool(cfg["require_bias_aligned"])
    family_mode = str(cfg.get("family_mode") or "shadow")

    # Same-bar cascade from idle / at_poi when a valid sweep prints.
    if st.phase in (PHASE_IDLE, PHASE_AT_POI) and snap.sweep.swept and _location_ok(snap):
        direction = _direction_from_sweep(snap.sweep.side)
        family = classify_ls_family(str(snap.sweep.pool_kind or ""))
        allow_dir = (not only_direction) or direction == only_direction
        allow_family = _family_allows(family, family_mode)
        bias_ok = True
        if family == "continuation" and require:
            bias_ok = _bias_matches(snap, direction, require=True)
        elif family != "external_reversal" and require:
            bias_ok = _bias_matches(snap, direction, require=True)
        if direction and allow_dir and allow_family and bias_ok:
            if st.phase == PHASE_AT_POI and st.direction and direction != st.direction:
                _go(st.reset(reason="sweep_against_poi_bias", as_of=as_of))
            else:
                _go(_arm_from_sweep(st, snap))
                events.append(
                    {
                        "event": "ls_aggressive_shadow",
                        "direction": st.direction,
                        "sweep_side": st.sweep_side,
                        "sweep_extreme": st.sweep_extreme,
                        "pool": st.sweep_pool,
                        "setup_id": st.setup_id,
                        "family": st.family,
                        "note": "watch_only_not_an_entry",
                    }
                )
        elif (
            direction
            and allow_dir
            and not bias_ok
            and family == "continuation"
        ):
            key = f"{snap.sweep.pool_id}|{snap.sweep.pool_kind}|{snap.sweep.side}"
            if st.bias_shadow_key != key:
                events.append(
                    {
                        "event": "ls_internal_bias_shadow",
                        "reason": "require_bias_aligned",
                        "direction": direction,
                        "sweep_side": snap.sweep.side,
                        "sweep_kind": str(snap.sweep.pool_kind or ""),
                        "sweep_pool_id": str(snap.sweep.pool_id or ""),
                        "sweep_pool_tag": str(snap.sweep.pool_tag or ""),
                        "setup_id": f"{direction}:{snap.sweep.pool_kind}:{as_of}",
                        "family": family,
                        "phase": PHASE_IDLE,
                        "bias_1h": snap.bias_1h,
                        "bias_15m": snap.bias_15m,
                        "bias_aligned": bool(snap.bias_aligned),
                        "at_poi": bool(snap.at_poi),
                        "note": "watch_only_not_an_entry",
                    }
                )
                st = replace(
                    st,
                    bias_shadow_key=key,
                    last_reason="internal_bias_shadow",
                    as_of=as_of,
                )

    if st.phase != PHASE_IDLE and st.sweep_side and st.sweep_pool is not None:
        high, low = _snap_high_low(snap)
        ext = wick_extension(st.sweep_side, high=high, low=low, pool=st.sweep_pool)
        if ext > float(st.extension or 0.0):
            atr = float(st.atr or snap.atr_15m or 0.0)
            st = replace(
                st,
                extension=ext,
                extension_atr=(ext / atr) if atr > 0 else 0.0,
            )

    if st.phase == PHASE_IDLE and snap.at_poi and _family_allows("continuation", family_mode):
        guess = "Long" if snap.bias_1h == "bullish" else (
            "Short" if snap.bias_1h == "bearish" else ""
        )
        if only_direction and guess != only_direction:
            guess = ""
        if guess and _bias_matches(snap, guess, require=require):
            _go(
                replace(
                    st,
                    phase=PHASE_AT_POI,
                    direction=guess,
                    as_of=as_of,
                    last_reason="at_poi",
                    atr=float(snap.atr_15m),
                    family="continuation",
                )
            )

    if st.phase == PHASE_SWEPT and _disp_ok(snap, cfg):
        _go(replace(st, phase=PHASE_DISPLACEMENT, as_of=as_of, last_reason="displacement"))

    if st.phase == PHASE_DISPLACEMENT and _mss_ok(snap, st.direction):
        top, bottom = _zone_from_snap(snap, st.direction)
        geo = evaluate_reversal_geometry(
            family=str(st.family or ""),
            sweep_side=str(st.sweep_side or ""),
            sweep_as_of=str(st.sweep_as_of or ""),
            mss_as_of=as_of,
            mss_side=str(snap.mss_side or ""),
            extension=float(st.extension or 0.0),
            atr=float(st.atr or snap.atr_15m or 0.0),
        )
        require = bool(cfg.get("require_geometry_ready"))
        wait = (
            require
            and str(st.family or "") == "external_reversal"
            and not bool(geo.geometry_ready)
        )
        geo_fields = {
            "geometry_ready": bool(geo.geometry_ready),
            "geometry_fail_reason": str(geo.fail_reason or ""),
            "geometry_mss_side": str(geo.mss_side or ""),
            "extension": float(geo.extension),
            "extension_atr": float(geo.extension_atr),
        }
        if wait:
            st = replace(
                st,
                as_of=as_of,
                last_reason="geometry_wait",
                **geo_fields,
            )
            events.append(
                {
                    "event": "ls_geometry",
                    "setup_id": st.setup_id,
                    "family": st.family,
                    "geometry_ready": False,
                    "geometry_fail_reason": st.geometry_fail_reason,
                    "extension": st.extension,
                    "extension_atr": st.extension_atr,
                    "sweep_as_of": st.sweep_as_of,
                    "mss_as_of": as_of,
                    "mss_side": st.geometry_mss_side,
                    "sweep_side": st.sweep_side,
                    "note": "require_geometry_ready",
                }
            )
        else:
            _go(
                replace(
                    st,
                    phase=PHASE_MSS,
                    as_of=as_of,
                    last_reason="mss",
                    mss_level=snap.mss_level,
                    mss_as_of=as_of,
                    mss_timeframe=str(cfg.get("confirm_timeframe") or "15m"),
                    zone_top=top,
                    zone_bottom=bottom,
                    **geo_fields,
                )
            )
            events.append(
                {
                    "event": "ls_geometry",
                    "setup_id": st.setup_id,
                    "family": st.family,
                    "geometry_ready": bool(st.geometry_ready),
                    "geometry_fail_reason": st.geometry_fail_reason,
                    "extension": st.extension,
                    "extension_atr": st.extension_atr,
                    "sweep_as_of": st.sweep_as_of,
                    "mss_as_of": st.mss_as_of,
                    "mss_side": st.geometry_mss_side,
                    "sweep_side": st.sweep_side,
                    "note": (
                        "geometry_ready"
                        if require and geo.geometry_ready
                        else "counterfactual_not_a_gate"
                    ),
                }
            )

    if st.phase == PHASE_MSS:
        _go(
            replace(
                st,
                phase=PHASE_ZONE,
                zone_as_of=as_of,
                as_of=as_of,
                last_reason="zone",
                bars_in_zone=0,
            )
        )

    if st.phase == PHASE_ZONE:
        if st.zone_as_of and st.zone_as_of != as_of:
            nxt = replace(st, bars_in_zone=int(st.bars_in_zone) + 1, as_of=as_of)
            if nxt.bars_in_zone > int(cfg["expire_bars"]):
                _go(nxt.reset(reason="expire_no_retrace", as_of=as_of))
            elif _in_zone(snap, nxt, cfg):
                _go(replace(nxt, phase=PHASE_RETRACE, last_reason="retrace", as_of=as_of))
            else:
                st = nxt
        # Same bar as zone creation: wait; do not chase displacement.

    elif st.phase == PHASE_RETRACE:
        if st.zone_as_of != as_of:
            st = replace(st, bars_in_zone=int(st.bars_in_zone) + 1, as_of=as_of)
        if st.bars_in_zone > int(cfg["expire_bars"]):
            _go(st.reset(reason="expire_no_retrace", as_of=as_of))
        elif not _in_zone(snap, st, cfg) and _invalidated(st, snap):
            _go(st.reset(reason="invalidated_sweep_extreme", as_of=as_of))

    return st, events


@dataclass
class SetupBook:
    """Bounded: at most one long and one short setup (LS7)."""

    long: SetupState = None  # type: ignore[assignment]
    short: SetupState = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.long is None:
            self.long = SetupState()
        if self.short is None:
            self.short = SetupState()

    def primary(self) -> SetupState:
        if self.long.phase == PHASE_RETRACE:
            return self.long
        if self.short.phase == PHASE_RETRACE:
            return self.short
        if self.long.phase != PHASE_IDLE:
            return self.long
        return self.short

    def retraces(self) -> list[SetupState]:
        return [s for s in (self.long, self.short) if s.phase == PHASE_RETRACE]

    def to_dicts(self) -> list[dict[str, Any]]:
        return [self.long.to_dict(), self.short.to_dict()]


def advance_setup_book(
    book: SetupBook | None,
    snap: StructureSnapshot,
    params: dict[str, Any] | None = None,
) -> tuple[SetupBook, list[dict[str, Any]]]:
    book = book or SetupBook()
    long_st, e1 = advance_setup(book.long, snap, params, only_direction="Long")
    short_st, e2 = advance_setup(book.short, snap, params, only_direction="Short")
    book.long = long_st
    book.short = short_st
    return book, e1 + e2
