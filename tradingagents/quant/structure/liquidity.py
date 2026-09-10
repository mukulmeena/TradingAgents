"""Liquidity pools, session highs/lows, and sweep test for LS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from tradingagents.quant.structure.swings import structure_cfg
from tradingagents.quant.structure.types import LiquidityPool, SweepEvent, SwingPoint
from tradingagents.quant.time_contract import iso_utc, to_utc, to_server_tz

POOL_ACTIVE = "active"
POOL_CONSUMED = "consumed"
POOL_COOLDOWN = "cooldown"
POOL_FORMING = "forming"


def is_buy_side_sweep(high: float, close: float, pool: float) -> bool:
    """Wick above pool, close back below. Close >= pool is not a sweep."""
    return high > pool and close < pool


def is_sell_side_sweep(low: float, close: float, pool: float) -> bool:
    """Wick below pool, close back above. Close <= pool is not a sweep."""
    return low < pool and close > pool


def sweep_side_for_kind(kind: str | None) -> str | None:
    """Pool polarity: highs are buy-side (short), lows are sell-side (long)."""
    k = str(kind or "").strip().lower()
    if not k:
        return None
    if k in ("pdh", "eqh") or k.endswith("_high"):
        return "buy"
    if k in ("pdl", "eql") or k.endswith("_low"):
        return "sell"
    return None


def _event_if_polar_sweep(
    pool: LiquidityPool,
    *,
    high: float,
    low: float,
    close: float,
) -> SweepEvent | None:
    price = float(pool.price)
    side = sweep_side_for_kind(pool.kind)
    if side == "buy" and is_buy_side_sweep(high, close, price):
        return SweepEvent(
            swept=True,
            side="buy",
            pool_price=price,
            pool_kind=pool.kind,
            pool_id=str(pool.pool_id or ""),
            pool_tag=str(pool.tag or ""),
            high=high,
            low=low,
            close=close,
        )
    if side == "sell" and is_sell_side_sweep(low, close, price):
        return SweepEvent(
            swept=True,
            side="sell",
            pool_price=price,
            pool_kind=pool.kind,
            pool_id=str(pool.pool_id or ""),
            pool_tag=str(pool.tag or ""),
            high=high,
            low=low,
            close=close,
        )
    return None


def _ts_key(ts: Any) -> float:
    t = to_utc(ts)
    if t is None:
        return 0.0
    return float(t.timestamp())


def pool_visible_at(pool: LiquidityPool | dict[str, Any], bar_ts: Any) -> bool:
    """True when the pool was already confirmed at ``bar_ts`` and is sweepable."""
    if isinstance(pool, dict):
        state = str(pool.get("state") or POOL_ACTIVE)
        confirmed = pool.get("confirmed_at") or pool.get("time")
    else:
        state = str(pool.state or POOL_ACTIVE)
        confirmed = pool.confirmed_at or pool.time
    if state in (POOL_FORMING, POOL_CONSUMED, POOL_COOLDOWN):
        return False
    if not confirmed or bar_ts is None:
        return False
    return _ts_key(confirmed) <= _ts_key(bar_ts)


def previous_day_high_low(bars_d1: pd.DataFrame | None) -> tuple[float | None, float | None]:
    """Legacy UTC D1 helper — prefer ``previous_trade_day_hl_from_5m``."""
    if bars_d1 is None or bars_d1.empty:
        return None, None
    row = bars_d1.iloc[-1]
    return float(row["High"]), float(row["Low"])


def previous_trade_day_hl_from_5m(
    times: Sequence[Any],
    highs: Sequence[float],
    lows: Sequence[float],
    *,
    tz_name: str,
) -> tuple[float | None, float | None, str | None]:
    """PDH/PDL from the last *completed* broker/trade day (Athens), not UTC D1."""
    n = min(len(times), len(highs), len(lows))
    if n < 2:
        return None, None, None
    by_day: dict[str, list[int]] = {}
    last_day = ""
    for i in range(n):
        loc = to_server_tz(times[i], tz_name)
        if loc is None:
            continue
        day = loc.date().isoformat()
        by_day.setdefault(day, []).append(i)
        last_day = day
    prior_days = sorted(d for d in by_day if d < last_day)
    if not prior_days:
        return None, None, None
    prev = prior_days[-1]
    idxs = by_day[prev]
    hi = max(float(highs[i]) for i in idxs)
    lo = min(float(lows[i]) for i in idxs)
    last_i = idxs[-1]
    confirmed = iso_utc(times[last_i])
    return hi, lo, confirmed


def previous_trade_day_hl(
    bars_5m: pd.DataFrame | None,
    *,
    params: dict[str, Any] | None = None,
) -> tuple[float | None, float | None, str | None]:
    cfg = structure_cfg(params)
    if bars_5m is None or bars_5m.empty or "Date" not in bars_5m.columns:
        return None, None, None
    return previous_trade_day_hl_from_5m(
        bars_5m["Date"].tolist(),
        bars_5m["High"].astype(float).tolist(),
        bars_5m["Low"].astype(float).tolist(),
        tz_name=str(cfg["timezone"]),
    )


def session_highs_lows_from_bars(
    times: Sequence[Any],
    highs: Sequence[float],
    lows: Sequence[float],
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Completed Asia / London / NY ranges only. Forming sessions are omitted."""
    cfg = structure_cfg(params)
    tz_name = str(cfg["timezone"])
    sessions = cfg["sessions"]
    empty = {name: {"high": None, "low": None, "confirmed_at": None, "complete": False} for name in sessions}
    n = min(len(times), len(highs), len(lows))
    if n == 0:
        return empty

    last_local = to_server_tz(times[-1], tz_name)
    if last_local is None:
        return empty
    day = last_local.date()
    last_hour = int(last_local.hour)

    out: dict[str, dict[str, Any]] = {}
    for name, window in sessions.items():
        if not isinstance(window, (list, tuple)) or len(window) < 2:
            out[name] = {"high": None, "low": None, "confirmed_at": None, "complete": False}
            continue
        start_h = int(window[0])
        end_h = int(window[1])
        # Session is complete on this server day once last bar hour >= end (non-wrap)
        # or, for wrap windows, when we have crossed end_h after start.
        if start_h <= end_h:
            complete = last_hour >= end_h
        else:
            complete = last_hour >= end_h and last_hour < start_h
        idxs: list[int] = []
        last_in: int | None = None
        for i in range(n):
            loc = to_server_tz(times[i], tz_name)
            if loc is None or loc.date() != day:
                continue
            hour = int(loc.hour)
            if start_h <= end_h:
                inside = start_h <= hour < end_h
            else:
                inside = hour >= start_h or hour < end_h
            if inside:
                idxs.append(i)
                last_in = i
        if not complete or not idxs:
            out[name] = {"high": None, "low": None, "confirmed_at": None, "complete": False}
            continue
        confirmed = iso_utc(times[last_in]) if last_in is not None else None
        out[name] = {
            "high": max(float(highs[i]) for i in idxs),
            "low": min(float(lows[i]) for i in idxs),
            "confirmed_at": confirmed,
            "complete": True,
        }
    return out


def session_highs_lows(
    bars_5m: pd.DataFrame | None,
    *,
    params: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Completed session high-low for the current server-local day."""
    cfg = structure_cfg(params)
    empty = {
        name: {"high": None, "low": None, "confirmed_at": None, "complete": False}
        for name in cfg["sessions"]
    }
    if bars_5m is None or bars_5m.empty or "Date" not in bars_5m.columns:
        return empty
    return session_highs_lows_from_bars(
        bars_5m["Date"].tolist(),
        bars_5m["High"].astype(float).tolist(),
        bars_5m["Low"].astype(float).tolist(),
        params=params,
    )


def session_name_for_ts(ts: Any, *, params: dict[str, Any] | None = None) -> str:
    """Athens hour → asia | london | ny | off. NY wins the 15:00 overlap."""
    cfg = structure_cfg(params)
    loc = to_server_tz(ts, str(cfg["timezone"]))
    if loc is None:
        return "unknown"
    hour = int(loc.hour)
    hit: list[str] = []
    for name, window in (cfg["sessions"] or {}).items():
        if not isinstance(window, (list, tuple)) or len(window) < 2:
            continue
        start_h = int(window[0])
        end_h = int(window[1])
        if start_h <= end_h:
            inside = start_h <= hour < end_h
        else:
            inside = hour >= start_h or hour < end_h
        if inside:
            hit.append(str(name))
    if "ny" in hit:
        return "ny"
    if "london" in hit:
        return "london"
    if "asia" in hit:
        return "asia"
    return hit[0] if hit else "off"


def _equal_tag(
    swings: list[SwingPoint],
    *,
    atr: float,
    equal_atr: float,
) -> set[int]:
    """Indices of swings that have another same-kind swing within ``equal_atr * ATR``."""
    tagged: set[int] = set()
    if atr <= 0:
        return tagged
    tol = equal_atr * atr
    highs = [s for s in swings if s.kind == "high"]
    lows = [s for s in swings if s.kind == "low"]
    for group in (highs, lows):
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                if abs(a.price - b.price) <= tol:
                    tagged.add(a.index)
                    tagged.add(b.index)
    return tagged


def _as_pool(p: LiquidityPool | dict[str, Any]) -> LiquidityPool:
    if isinstance(p, LiquidityPool):
        return p
    return LiquidityPool(
        price=float(p.get("price") or 0.0),
        kind=str(p.get("kind") or ""),
        tag=str(p.get("tag") or "internal"),
        time=p.get("time"),
        confirmed_at=p.get("confirmed_at"),
        pool_id=str(p.get("pool_id") or ""),
        state=str(p.get("state") or POOL_ACTIVE),
    )


def apply_pool_lifecycle(
    pools: list[LiquidityPool],
    lifecycle: dict[str, str] | None,
) -> list[LiquidityPool]:
    """Stamp consumed/cooldown from persistent per-asset state."""
    if not lifecycle:
        return pools
    out: list[LiquidityPool] = []
    for p in pools:
        state = lifecycle.get(p.pool_id)
        if state in (POOL_CONSUMED, POOL_COOLDOWN):
            p.state = state
        out.append(p)
    return out


def consume_pool(lifecycle: dict[str, str], pool_id: str, *, kind: str = "") -> None:
    """Mark this pool_id consumed. A later pool with a new id stays active.

    ``kind`` is accepted for call-site compatibility and is not applied globally
    (a kind-level cooldown would freeze the next day's PDH/PDL).
    """
    if pool_id:
        lifecycle[pool_id] = POOL_CONSUMED
    _ = kind


def build_pools(
    *,
    swings_15m: list[SwingPoint],
    swings_1h: list[SwingPoint],
    pdh: float | None,
    pdl: float | None,
    sessions: dict[str, dict[str, Any]],
    atr: float,
    params: dict[str, Any] | None = None,
    pdh_confirmed_at: str | None = None,
    pdl_confirmed_at: str | None = None,
    lifecycle: dict[str, str] | None = None,
) -> list[LiquidityPool]:
    cfg = structure_cfg(params)
    equal_idx = _equal_tag(swings_15m, atr=atr, equal_atr=float(cfg["equal_atr"]))
    pools: list[LiquidityPool] = []

    if pdh is not None:
        pools.append(
            LiquidityPool(
                price=pdh,
                kind="pdh",
                tag="external",
                time=pdh_confirmed_at,
                confirmed_at=pdh_confirmed_at,
            )
        )
    if pdl is not None:
        pools.append(
            LiquidityPool(
                price=pdl,
                kind="pdl",
                tag="external",
                time=pdl_confirmed_at,
                confirmed_at=pdl_confirmed_at,
            )
        )

    for name, hl in (sessions or {}).items():
        if not isinstance(hl, dict):
            continue
        if not hl.get("complete"):
            continue
        confirmed = hl.get("confirmed_at")
        if hl.get("high") is not None:
            pools.append(
                LiquidityPool(
                    price=float(hl["high"]),
                    kind=f"{name}_high",
                    tag="external",
                    time=confirmed,
                    confirmed_at=confirmed,
                )
            )
        if hl.get("low") is not None:
            pools.append(
                LiquidityPool(
                    price=float(hl["low"]),
                    kind=f"{name}_low",
                    tag="external",
                    time=confirmed,
                    confirmed_at=confirmed,
                )
            )

    for s in swings_1h:
        confirm = str(s.confirmed_at or s.time or "")
        pools.append(
            LiquidityPool(
                price=s.price,
                kind=f"h1_swing_{s.kind}",
                tag="external",
                time=s.time,
                confirmed_at=confirm,
            )
        )

    for s in swings_15m:
        kind = f"equal_{s.kind}" if s.index in equal_idx else f"swing_{s.kind}"
        confirm = str(s.confirmed_at or s.time or "")
        pools.append(
            LiquidityPool(
                price=s.price,
                kind=kind,
                tag="internal",
                time=s.time,
                confirmed_at=confirm,
            )
        )
    return apply_pool_lifecycle(pools, lifecycle)


SELECT_REASON_MIN_EXCESS = "min_wick_excess"
SELECT_REASON_INTERNAL_INNERMOST = "prefer_internal_innermost"


def _confirm_key(pool: LiquidityPool) -> float:
    return _ts_key(pool.confirmed_at or pool.time)


def _pick_sweep_hit(
    hits: list[tuple[float, SweepEvent, LiquidityPool]],
) -> tuple[SweepEvent, LiquidityPool, str]:
    """LS10: internals beat outers; innermost internal = max wick excess.

    No internal polar hit → LS9 min-excess among remaining pools.
    """
    internals = [h for h in hits if str(h[2].tag or "") == "internal"]
    if internals:
        winner = internals[0]
        for excess, ev, pool in internals[1:]:
            w_ex, _, w_pool = winner
            if excess > w_ex:
                winner = (excess, ev, pool)
            elif excess == w_ex and _confirm_key(pool) > _confirm_key(w_pool):
                winner = (excess, ev, pool)
        return winner[1], winner[2], SELECT_REASON_INTERNAL_INNERMOST
    winner = hits[0]
    for excess, ev, pool in hits[1:]:
        if excess < winner[0]:
            winner = (excess, ev, pool)
    return winner[1], winner[2], SELECT_REASON_MIN_EXCESS


def detect_sweep_from_bar(
    *,
    high: float,
    low: float,
    close: float,
    bar_ts: Any,
    pools: list[LiquidityPool],
) -> SweepEvent:
    """Polar sweep picker. LS10 prefers causal internal/innermost when present."""
    hits: list[tuple[float, SweepEvent, LiquidityPool]] = []
    for pool in pools:
        if not pool_visible_at(pool, bar_ts):
            continue
        ev = _event_if_polar_sweep(pool, high=high, low=low, close=close)
        if ev is None:
            continue
        excess = (high - float(ev.pool_price)) if ev.side == "buy" else (
            float(ev.pool_price) - low
        )
        hits.append((float(excess), ev, pool))
    empty = SweepEvent(high=high, low=low, close=close, select_reason=SELECT_REASON_MIN_EXCESS)
    if not hits:
        return empty
    winner_ev, winner_pool, reason = _pick_sweep_hit(hits)
    candidates: list[dict[str, Any]] = []
    for excess, ev, pool in hits:
        candidates.append(
            {
                "pool_id": str(pool.pool_id or ""),
                "kind": str(pool.kind or ""),
                "tag": str(pool.tag or ""),
                "side": ev.side,
                "excess": round(float(excess), 6),
                "selected": pool is winner_pool,
            }
        )
    winner_ev.pool_id = str(winner_pool.pool_id or "")
    winner_ev.pool_tag = str(winner_pool.tag or "")
    winner_ev.select_reason = reason
    winner_ev.candidates = candidates
    return winner_ev


def detect_sweep(
    bars_15m: pd.DataFrame | None,
    pools: list[LiquidityPool],
) -> SweepEvent:
    """Sweep on the last closed 15m bar against matching-polarity *causal* pools."""
    if bars_15m is None or bars_15m.empty or not pools:
        return SweepEvent()
    row = bars_15m.iloc[-1]
    return detect_sweep_from_bar(
        high=float(row["High"]),
        low=float(row["Low"]),
        close=float(row["Close"]),
        bar_ts=row["Date"] if "Date" in bars_15m.columns else None,
        pools=pools,
    )


def bars_since_sweep_from_arrays(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    times: Sequence[Any],
    pools: list[LiquidityPool],
    *,
    lookback: int = 8,
) -> int | None:
    n = min(len(highs), len(lows), len(closes), len(times))
    if n == 0 or not pools:
        return None
    start = max(0, n - lookback)
    for offset, i in enumerate(range(n - 1, start - 1, -1)):
        ev = detect_sweep_from_bar(
            high=float(highs[i]),
            low=float(lows[i]),
            close=float(closes[i]),
            bar_ts=times[i],
            pools=pools,
        )
        if ev.swept:
            return offset
    return None


def bars_since_sweep(
    bars_15m: pd.DataFrame | None,
    pools: list[LiquidityPool],
    *,
    lookback: int = 8,
) -> int | None:
    if bars_15m is None or bars_15m.empty or not pools:
        return None
    times = bars_15m["Date"].tolist() if "Date" in bars_15m.columns else [None] * len(bars_15m)
    return bars_since_sweep_from_arrays(
        bars_15m["High"].astype(float).tolist(),
        bars_15m["Low"].astype(float).tolist(),
        bars_15m["Close"].astype(float).tolist(),
        times,
        pools,
        lookback=lookback,
    )


def _rr(entry: float, stop: float, target: float, long: bool) -> float:
    risk = (entry - stop) if long else (stop - entry)
    reward = (target - entry) if long else (entry - target)
    if risk <= 0:
        return 0.0
    return reward / risk


def nearest_opposing_pool(
    entry: float,
    *,
    long: bool,
    pools: list[LiquidityPool] | list[dict[str, Any]],
    sweep_pool: float | None = None,
    policy: str = "nearest_internal",
    stop: float | None = None,
    min_rr: float = 0.0,
) -> tuple[float | None, str, dict[str, Any]]:
    """Target selection. Default: nearest internal, else any remaining pool.

    ``first_external_min_rr``: first causal external pool that clears ``min_rr``,
    logging nearer internal obstacles (LS5).
    """

    def _px(p: LiquidityPool | dict[str, Any]) -> float:
        return float(p.price if isinstance(p, LiquidityPool) else p.get("price") or 0.0)

    def _kind(p: LiquidityPool | dict[str, Any]) -> str:
        return str(p.kind if isinstance(p, LiquidityPool) else p.get("kind") or "")

    def _tag(p: LiquidityPool | dict[str, Any]) -> str:
        return str(p.tag if isinstance(p, LiquidityPool) else p.get("tag") or "")

    def _beyond(px: float) -> bool:
        if px <= 0:
            return False
        if sweep_pool is not None and abs(px - float(sweep_pool)) < 1e-9:
            return False
        if long and px <= entry:
            return False
        if (not long) and px >= entry:
            return False
        return True

    def _dist(px: float) -> float:
        return (px - entry) if long else (entry - px)

    def _pick(cands: list[Any]) -> tuple[float | None, str]:
        best_price: float | None = None
        best_kind = ""
        best_d = float("inf")
        for p in cands:
            px = _px(p)
            if not _beyond(px):
                continue
            d = _dist(px)
            if d < best_d:
                best_d = d
                best_price = px
                best_kind = _kind(p)
        return best_price, best_kind

    internal = [p for p in pools if _tag(p) == "internal"]
    external = [p for p in pools if _tag(p) == "external"]
    diag: dict[str, Any] = {"policy": policy, "internal_obstacles": []}

    if policy == "first_external_min_rr" and stop is not None and min_rr > 0:
        internals_sorted = sorted(
            [p for p in internal if _beyond(_px(p))],
            key=lambda p: _dist(_px(p)),
        )
        externals_sorted = sorted(
            [p for p in external if _beyond(_px(p))],
            key=lambda p: _dist(_px(p)),
        )
        for p in internals_sorted:
            px = _px(p)
            diag["internal_obstacles"].append(
                {
                    "kind": _kind(p),
                    "price": px,
                    "rr": round(_rr(entry, float(stop), px, long), 4),
                }
            )
        for p in externals_sorted:
            px = _px(p)
            if _rr(entry, float(stop), px, long) + 1e-12 >= float(min_rr):
                return px, _kind(p), diag
        # Fall back to nearest internal so we still emit when no external clears.
        price, kind = _pick(internal)
        if price is not None:
            return price, kind, diag
        return (*_pick(list(pools)), diag)

    price, kind = _pick(internal)
    if price is not None:
        return price, kind, diag
    price, kind = _pick(list(pools))
    return price, kind, diag


def nearest_pool_distance(close: float, pools: list[LiquidityPool]) -> tuple[float, LiquidityPool | None]:
    if not pools:
        return float("inf"), None
    best_p: LiquidityPool | None = None
    best_d = float("inf")
    for p in pools:
        if p.state in (POOL_CONSUMED, POOL_COOLDOWN, POOL_FORMING):
            continue
        d = abs(close - float(p.price))
        if d < best_d:
            best_d = d
            best_p = p
    return best_d, best_p
