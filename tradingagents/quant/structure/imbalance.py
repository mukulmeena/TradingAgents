"""3-candle FVG and displacement stats for LS."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from tradingagents.quant.structure.swings import opposing_swing_before, structure_cfg
from tradingagents.quant.structure.types import DisplacementStats, FVGZone, SwingPoint


def true_range_last(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
) -> list[float]:
    out: list[float] = []
    prev = None
    n = min(len(highs), len(lows), len(closes))
    for i in range(n):
        h, lo, c = float(highs[i]), float(lows[i]), float(closes[i])
        if prev is None:
            out.append(h - lo)
        else:
            out.append(max(h - lo, abs(h - prev), abs(lo - prev)))
        prev = c
    return out


def atr_last_from_arrays(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 14,
) -> float:
    tr = true_range_last(highs, lows, closes)
    if len(tr) < 2:
        return 0.0
    window = tr[-max(1, int(period)) :]
    if not window:
        return 0.0
    return float(sum(window) / len(window))


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev = df["Close"].shift(1)
    return pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev).abs(),
            (df["Low"] - prev).abs(),
        ],
        axis=1,
    ).max(axis=1)


def atr_last(bars: pd.DataFrame | None, period: int = 14) -> float:
    if bars is None or bars.empty or len(bars) < 2:
        return 0.0
    return atr_last_from_arrays(
        bars["High"].astype(float).tolist(),
        bars["Low"].astype(float).tolist(),
        bars["Close"].astype(float).tolist(),
        period,
    )


def detect_fvg_from_arrays(
    highs: Sequence[float],
    lows: Sequence[float],
    *,
    atr: float,
    timeframe: str,
) -> FVGZone | None:
    """FVG on the last three closed candles (c1, c2 impulse, c3)."""
    if len(highs) < 3 or len(lows) < 3:
        return None
    c1_high = float(highs[-3])
    c1_low = float(lows[-3])
    c3_high = float(highs[-1])
    c3_low = float(lows[-1])
    idx = len(highs) - 1
    if c1_high < c3_low:
        top = c3_low
        bottom = c1_high
        direction = "bull"
    elif c1_low > c3_high:
        top = c1_low
        bottom = c3_high
        direction = "bear"
    else:
        return None
    size = abs(top - bottom)
    size_atr = (size / atr) if atr > 0 else 0.0
    return FVGZone(
        top=top,
        bottom=bottom,
        direction=direction,
        index=idx,
        timeframe=timeframe,
        size_atr=size_atr,
    )


def detect_fvg(
    bars: pd.DataFrame | None,
    *,
    atr: float,
    timeframe: str,
) -> FVGZone | None:
    if bars is None or len(bars) < 3:
        return None
    return detect_fvg_from_arrays(
        bars["High"].astype(float).tolist(),
        bars["Low"].astype(float).tolist(),
        atr=atr,
        timeframe=timeframe,
    )


def displacement_stats_from_arrays(
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    *,
    atr: float,
    swings: list[SwingPoint],
    bars_after_sweep: int | None,
    params: dict[str, Any] | None = None,
) -> DisplacementStats:
    cfg = structure_cfg(params)
    median_n = int(cfg["median_range_bars"])
    if not highs or not lows or not closes or not opens:
        return DisplacementStats(bars_after_sweep=bars_after_sweep)
    high = float(highs[-1])
    low = float(lows[-1])
    close = float(closes[-1])
    open_ = float(opens[-1])
    rng = high - low
    body = abs(close - open_)
    ranges = [float(highs[i]) - float(lows[i]) for i in range(max(0, len(highs) - median_n), len(highs))]
    ranges.sort()
    median_range = 0.0
    if ranges:
        mid = len(ranges) // 2
        median_range = (
            float(ranges[mid])
            if len(ranges) % 2
            else float(ranges[mid - 1] + ranges[mid]) / 2.0
        )
    body_ratio = (body / rng) if rng > 0 else 0.0
    range_ratio = (rng / median_range) if median_range > 0 else 0.0
    disp_atr = (rng / atr) if atr > 0 else 0.0

    last_i = len(closes) - 1
    through = False
    bull_sw = opposing_swing_before(swings, bar_index=last_i, side="bullish")
    bear_sw = opposing_swing_before(swings, bar_index=last_i, side="bearish")
    if bull_sw is not None and close > bull_sw.price:
        through = True
    if bear_sw is not None and close < bear_sw.price:
        through = True

    return DisplacementStats(
        range=rng,
        median_range=median_range,
        range_ratio=range_ratio,
        body_ratio=body_ratio,
        disp_atr=disp_atr,
        bars_after_sweep=bars_after_sweep,
        closed_through_opposing=through,
    )


def displacement_stats(
    bars: pd.DataFrame | None,
    *,
    atr: float,
    swings: list[SwingPoint],
    bars_after_sweep: int | None,
    params: dict[str, Any] | None = None,
) -> DisplacementStats:
    if bars is None or bars.empty:
        return DisplacementStats(bars_after_sweep=bars_after_sweep)
    return displacement_stats_from_arrays(
        bars["Open"].astype(float).tolist(),
        bars["High"].astype(float).tolist(),
        bars["Low"].astype(float).tolist(),
        bars["Close"].astype(float).tolist(),
        atr=atr,
        swings=swings,
        bars_after_sweep=bars_after_sweep,
        params=params,
    )


def detect_mss_from_arrays(
    closes: Sequence[float],
    swings: list[SwingPoint],
) -> tuple[bool, float | None, str]:
    if not closes:
        return False, None, "none"
    last_i = len(closes) - 1
    close = float(closes[-1])
    bull_sw = opposing_swing_before(swings, bar_index=last_i, side="bullish")
    bear_sw = opposing_swing_before(swings, bar_index=last_i, side="bearish")
    bull = bull_sw is not None and close > bull_sw.price
    bear = bear_sw is not None and close < bear_sw.price
    if bull and not bear:
        return True, float(bull_sw.price), "bullish"
    if bear and not bull:
        return True, float(bear_sw.price), "bearish"
    if bull and bear:
        if abs(close - bull_sw.price) <= abs(close - bear_sw.price):
            return True, float(bull_sw.price), "bullish"
        return True, float(bear_sw.price), "bearish"
    return False, None, "none"


def detect_mss(
    bars: pd.DataFrame | None,
    swings: list[SwingPoint],
) -> tuple[bool, float | None, str]:
    """MSS on the last bar: close through a swing that existed before this bar."""
    if bars is None or bars.empty:
        return False, None, "none"
    return detect_mss_from_arrays(bars["Close"].astype(float).tolist(), swings)
