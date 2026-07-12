"""Deterministic feature providers. All return numeric dicts only."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from tradingagents.quant.features.registry import register_feature


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    ranges = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    return _true_range(df).rolling(period).mean()


def _adx(df: pd.DataFrame, period: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    up = df["High"].diff()
    down = -df["Low"].diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = _true_range(df)
    atr = tr.rolling(period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).rolling(period).mean() / atr.replace(0, np.nan)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).rolling(period).mean() / atr.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    adx = dx.rolling(period).mean()
    return adx, plus_di, minus_di


def _safe(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


@register_feature("ema_stack")
def ema_stack(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    close = bars["Close"]
    fast = int(ind.get("ema_fast", 9))
    mid = int(ind.get("ema_mid", 21))
    slow = int(ind.get("ema_slow", 50))
    trend = int(ind.get("ema_trend", 200))
    e_fast = _ema(close, fast)
    e_mid = _ema(close, mid)
    e_slow = _ema(close, slow)
    e_trend = _ema(close, min(trend, max(len(close) - 1, 2)))
    c = _safe(close.iloc[-1])
    return {
        f"ema_{fast}": _safe(e_fast.iloc[-1]),
        f"ema_{mid}": _safe(e_mid.iloc[-1]),
        f"ema_{slow}": _safe(e_slow.iloc[-1]),
        f"ema_{trend}": _safe(e_trend.iloc[-1]),
        "ema_fast": _safe(e_fast.iloc[-1]),
        "ema_mid": _safe(e_mid.iloc[-1]),
        "ema_slow": _safe(e_slow.iloc[-1]),
        "ema_trend": _safe(e_trend.iloc[-1]),
        "ema_diff_fast_mid": _safe(e_fast.iloc[-1] - e_mid.iloc[-1]),
        "ema_diff_mid_slow": _safe(e_mid.iloc[-1] - e_slow.iloc[-1]),
        "close": c,
        "ema_bull_stack": 1.0 if _safe(e_fast.iloc[-1]) > _safe(e_mid.iloc[-1]) > _safe(e_slow.iloc[-1]) else 0.0,
        "ema_bear_stack": 1.0 if _safe(e_fast.iloc[-1]) < _safe(e_mid.iloc[-1]) < _safe(e_slow.iloc[-1]) else 0.0,
    }


@register_feature("adx")
def adx_feature(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    period = int(ind.get("adx_period", 14))
    adx, plus_di, minus_di = _adx(bars, period)
    return {
        "adx": _safe(adx.iloc[-1]),
        "plus_di": _safe(plus_di.iloc[-1]),
        "minus_di": _safe(minus_di.iloc[-1]),
    }


@register_feature("atr")
def atr_feature(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    period = int(ind.get("atr_period", 14))
    atr = _atr(bars, period)
    atr_now = _safe(atr.iloc[-1])
    hist = atr.dropna()
    percentile = 50.0
    if len(hist) >= 20:
        percentile = float((hist <= atr_now).mean() * 100.0)
    return {
        "atr": atr_now,
        "atr_percentile": _safe(percentile),
        "atr_pct_of_price": _safe(atr_now / bars["Close"].iloc[-1] * 100.0) if bars["Close"].iloc[-1] else 0.0,
    }


@register_feature("volume")
def volume_feature(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    period = int(ind.get("volume_ma_period", 20))
    vol = bars["Volume"].fillna(0)
    vol_ma = vol.rolling(period).mean()
    last = _safe(vol.iloc[-1])
    ma = _safe(vol_ma.iloc[-1], 1.0) or 1.0
    return {
        "volume": last,
        "volume_ma": ma,
        "volume_ratio": _safe(last / ma),
    }


@register_feature("support_resistance")
def support_resistance(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    lookback = int(ind.get("support_resistance_lookback", 50))
    window = bars.tail(max(lookback, 5))
    support = _safe(window["Low"].min())
    resistance = _safe(window["High"].max())
    close = _safe(window["Close"].iloc[-1])
    mid = (support + resistance) / 2.0 if resistance != support else close
    return {
        "support": support,
        "resistance": resistance,
        "sr_mid": mid,
        "dist_to_support": _safe(close - support),
        "dist_to_resistance": _safe(resistance - close),
    }


@register_feature("swings")
def swings(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    lb = int(ind.get("swing_lookback", 5))
    highs = bars["High"]
    lows = bars["Low"]
    swing_high = _safe(highs.iloc[-lb - 1 : -1].max()) if len(highs) > lb else _safe(highs.max())
    swing_low = _safe(lows.iloc[-lb - 1 : -1].min()) if len(lows) > lb else _safe(lows.min())
    return {
        "swing_high": swing_high,
        "swing_low": swing_low,
    }


@register_feature("trend_direction")
def trend_direction(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    mid = int(ind.get("ema_mid", 21))
    slow = int(ind.get("ema_slow", 50))
    e_mid = _ema(bars["Close"], mid)
    e_slow = _ema(bars["Close"], slow)
    slope = _safe(e_mid.iloc[-1] - e_mid.iloc[-min(5, len(e_mid))])
    direction = 1.0 if _safe(e_mid.iloc[-1]) > _safe(e_slow.iloc[-1]) else (-1.0 if _safe(e_mid.iloc[-1]) < _safe(e_slow.iloc[-1]) else 0.0)
    return {
        "trend_direction": direction,
        "ema_mid_slope": slope,
    }


@register_feature("volatility_regime")
def volatility_regime(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    period = int(ind.get("atr_period", 14))
    high_p = float(ind.get("atr_high_percentile", 80))
    low_p = float(ind.get("atr_low_percentile", 20))
    atr = _atr(bars, period)
    atr_now = _safe(atr.iloc[-1])
    hist = atr.dropna()
    percentile = 50.0
    if len(hist) >= 20:
        percentile = float((hist <= atr_now).mean() * 100.0)
    # 1=high, 0=normal, -1=low
    regime = 1.0 if percentile >= high_p else (-1.0 if percentile <= low_p else 0.0)
    return {
        "volatility_regime": regime,
        "volatility_percentile": _safe(percentile),
    }


@register_feature("bollinger_keltner")
def bollinger_keltner(bars: pd.DataFrame, params: dict[str, Any]) -> dict[str, float]:
    ind = params.get("indicators", params)
    bb_period = int(ind.get("bollinger_period", 20))
    bb_std = float(ind.get("bollinger_std", 2.0))
    kc_period = int(ind.get("keltner_period", 20))
    kc_mult = float(ind.get("keltner_atr_mult", 1.5))
    mid = bars["Close"].rolling(bb_period).mean()
    std = bars["Close"].rolling(bb_period).std()
    bb_upper = mid + bb_std * std
    bb_lower = mid - bb_std * std
    atr = _atr(bars, kc_period)
    kc_mid = bars["Close"].ewm(span=kc_period, adjust=False).mean()
    kc_upper = kc_mid + kc_mult * atr
    kc_lower = kc_mid - kc_mult * atr
    # Squeeze when Bollinger inside Keltner
    squeeze = 1.0 if _safe(bb_upper.iloc[-1]) < _safe(kc_upper.iloc[-1]) and _safe(bb_lower.iloc[-1]) > _safe(kc_lower.iloc[-1]) else 0.0
    return {
        "bb_upper": _safe(bb_upper.iloc[-1]),
        "bb_mid": _safe(mid.iloc[-1]),
        "bb_lower": _safe(bb_lower.iloc[-1]),
        "kc_upper": _safe(kc_upper.iloc[-1]),
        "kc_lower": _safe(kc_lower.iloc[-1]),
        "bb_squeeze": squeeze,
    }


def ensure_builtin_providers_loaded() -> None:
    """Import side-effects register providers; call once from FeatureEngine."""
    # Providers register on import of this module.
    return
