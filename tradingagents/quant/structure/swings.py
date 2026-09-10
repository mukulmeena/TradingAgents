"""Fractal swing pivots for LS (not the FeatureEngine rolling high/low)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from tradingagents.quant.structure.types import SwingPoint
from tradingagents.quant.time_contract import iso_utc


def _bar_time(df: pd.DataFrame, idx: int) -> str:
    if "Date" not in df.columns or idx < 0 or idx >= len(df):
        return ""
    return iso_utc(df["Date"].iloc[idx]) or str(df["Date"].iloc[idx])


def fractal_swings_from_arrays(
    highs: Sequence[float],
    lows: Sequence[float],
    times: Sequence[str],
    *,
    n: int = 2,
    keep: int = 8,
    timeframe: str = "15m",
) -> list[SwingPoint]:
    """Confirmed fractals: high[i] is unique max of highs[i-n:i+n]."""
    if n < 1:
        return []
    size = min(len(highs), len(lows), len(times))
    if size < 2 * n + 1:
        return []

    out: list[SwingPoint] = []
    for i in range(n, size - n):
        hi = float(highs[i])
        lo = float(lows[i])
        window_h = [float(highs[j]) for j in range(i - n, i + n + 1)]
        window_l = [float(lows[j]) for j in range(i - n, i + n + 1)]
        confirm_i = i + n
        confirm_ts = str(times[confirm_i] if confirm_i < len(times) else "")
        pivot_ts = str(times[i] if i < len(times) else "")
        if hi >= max(window_h) and window_h.count(hi) == 1:
            out.append(
                SwingPoint(
                    price=hi,
                    time=pivot_ts,
                    kind="high",
                    index=i,
                    timeframe=timeframe,
                    confirmed_at=confirm_ts,
                    confirm_index=confirm_i,
                )
            )
        if lo <= min(window_l) and window_l.count(lo) == 1:
            out.append(
                SwingPoint(
                    price=lo,
                    time=pivot_ts,
                    kind="low",
                    index=i,
                    timeframe=timeframe,
                    confirmed_at=confirm_ts,
                    confirm_index=confirm_i,
                )
            )

    out.sort(key=lambda s: s.index)
    if keep > 0 and len(out) > keep * 2:
        highs_only = [s for s in out if s.kind == "high"][-keep:]
        lows_only = [s for s in out if s.kind == "low"][-keep:]
        out = sorted(highs_only + lows_only, key=lambda s: s.index)
    return out


def fractal_swings(
    bars: pd.DataFrame,
    *,
    n: int = 2,
    keep: int = 8,
    timeframe: str = "15m",
) -> list[SwingPoint]:
    """Confirmed fractals: high[i] is max of highs[i-n:i+n], exclusive of edges.

    The last ``n`` bars cannot confirm a pivot (need right-side bars).
    """
    if bars is None or bars.empty or n < 1:
        return []
    times = [_bar_time(bars, i) for i in range(len(bars))]
    return fractal_swings_from_arrays(
        bars["High"].astype(float).tolist(),
        bars["Low"].astype(float).tolist(),
        times,
        n=n,
        keep=keep,
        timeframe=timeframe,
    )


def last_bos_bias_from_arrays(
    closes: Sequence[float],
    swings: list[SwingPoint],
) -> str:
    if not closes or not swings:
        return "neutral"
    last = "neutral"
    for i, close_v in enumerate(closes):
        close = float(close_v)
        prior_highs = [s for s in swings if s.kind == "high" and s.index < i]
        prior_lows = [s for s in swings if s.kind == "low" and s.index < i]
        if prior_highs and close > prior_highs[-1].price:
            last = "bullish"
        if prior_lows and close < prior_lows[-1].price:
            last = "bearish"
    return last


def last_bos_bias(bars: pd.DataFrame, swings: list[SwingPoint]) -> str:
    """Last close through a prior confirmed swing: bullish / bearish / neutral."""
    if bars is None or bars.empty or not swings:
        return "neutral"
    return last_bos_bias_from_arrays(bars["Close"].astype(float).tolist(), swings)


def opposing_swing_before(
    swings: list[SwingPoint],
    *,
    bar_index: int,
    side: str,
) -> SwingPoint | None:
    """Swing that existed before ``bar_index`` on the opposing side of ``side``.

    ``side`` bullish → prior swing high (break of that high is bullish MSS).
    ``side`` bearish → prior swing low.
    """
    kind = "high" if side == "bullish" else "low"
    prior = [s for s in swings if s.kind == kind and s.index < bar_index]
    return prior[-1] if prior else None


def structure_cfg(params: dict[str, Any] | None) -> dict[str, Any]:
    cfg = dict((params or {}).get("structure") or {})
    return {
        "timezone": str(cfg.get("timezone", "Europe/Athens")),
        "swing_n_15m": int(cfg.get("swing_n_15m", 2)),
        "swing_n_1h": int(cfg.get("swing_n_1h", 1)),
        "swing_n_5m": int(cfg.get("swing_n_5m", 2)),
        "swing_keep": int(cfg.get("swing_keep", 8)),
        "confirm_timeframe": str(cfg.get("confirm_timeframe", "15m")),
        "equal_atr": float(cfg.get("equal_atr", 0.15)),
        "poi_atr": float(cfg.get("poi_atr", 0.25)),
        "atr_period": int(cfg.get("atr_period", 14)),
        "median_range_bars": int(cfg.get("median_range_bars", 20)),
        "sessions": dict(
            cfg.get("sessions")
            or {"asia": [0, 8], "london": [8, 16], "ny": [15, 22]}
        ),
    }
