"""Incremental live LS structure engine — closed candles, bounded deques, no pandas."""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

from tradingagents.quant.structure.bars import (
    Bar,
    bar_time,
    epoch_utc,
    floor_epoch,
    from_mapping,
)
from tradingagents.quant.structure.imbalance import (
    atr_last_from_arrays,
    detect_fvg_from_arrays,
    detect_mss_from_arrays,
    displacement_stats_from_arrays,
)
from tradingagents.quant.structure.liquidity import (
    bars_since_sweep_from_arrays,
    build_pools,
    detect_sweep_from_bar,
    previous_trade_day_hl_from_5m,
    session_highs_lows_from_bars,
)
from tradingagents.quant.structure.swings import (
    fractal_swings_from_arrays,
    last_bos_bias_from_arrays,
    structure_cfg,
)
from tradingagents.quant.structure.types import StructureSnapshot, SweepEvent
from tradingagents.quant.time_contract import iso_utc

# Runner/live `--lookback` sets deque ceiling. 2880 is the LS11 cap, not the freeze.
DEFAULT_M5_MAX = 800
M5_LOOKBACK_CEILING = 2880


def clamp_m5_lookback(m5_max: int) -> int:
    return max(1, min(int(m5_max), M5_LOOKBACK_CEILING))


def htf_deque_maxes(m5_max: int) -> tuple[int, int]:
    n = clamp_m5_lookback(m5_max)
    return max(1, n // 3), max(1, n // 12)


def _ohlc(bars: Sequence[Bar]) -> tuple[list[str], list[float], list[float], list[float], list[float]]:
    times = [b[0] for b in bars]
    opens = [b[1] for b in bars]
    highs = [b[2] for b in bars]
    lows = [b[3] for b in bars]
    closes = [b[4] for b in bars]
    return times, opens, highs, lows, closes


def _confirm_tf(params: dict[str, Any] | None) -> str:
    cfg = structure_cfg(params)
    ls = {}
    if params:
        ls = params.get("strategy") or (params.get("strategies") or {}).get("liquidity_sweep") or {}
    return str(ls.get("confirm_timeframe") or cfg.get("confirm_timeframe") or "15m").lower()


class IncrementalStructureEngine:
    """O(1) per closed M5: update HTF buckets, then snapshot from deques."""

    def __init__(self, *, m5_max: int = DEFAULT_M5_MAX) -> None:
        self.m5_max = clamp_m5_lookback(m5_max)
        m15_max, h1_max = htf_deque_maxes(self.m5_max)
        self.m5: deque[Bar] = deque(maxlen=self.m5_max)
        self.m15: deque[Bar] = deque(maxlen=m15_max)
        self.h1: deque[Bar] = deque(maxlen=h1_max)
        self._open_15: Bar | None = None
        self._open_15_start = 0
        self._open_1h: Bar | None = None
        self._open_1h_start = 0
        self.lifecycle: dict[str, str] = {}
        self._last_m5 = ""

    def reset(self) -> None:
        self.__init__(m5_max=self.m5_max)

    def ingest_closed_5m(
        self,
        ts: Any,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float = 0.0,
    ) -> bool:
        stamp = iso_utc(ts) or bar_time(ts)
        if stamp and stamp == self._last_m5:
            return False
        bar: Bar = (stamp, float(open_), float(high), float(low), float(close), float(volume))
        self.m5.append(bar)
        self._last_m5 = stamp
        epoch = epoch_utc(ts)
        self._roll_htf(bar, epoch, minutes=15, open_attr="_open_15", start_attr="_open_15_start", dest=self.m15)
        self._roll_htf(bar, epoch, minutes=60, open_attr="_open_1h", start_attr="_open_1h_start", dest=self.h1)
        return True

    def ingest_row(self, row: Any) -> bool:
        bar = from_mapping(row)
        return self.ingest_closed_5m(bar[0], bar[1], bar[2], bar[3], bar[4], bar[5])

    def bootstrap_rows(self, rows: Any) -> None:
        """One-time ingest of historical 5m rows (pandas iterable or mappings)."""
        if rows is None:
            return
        if hasattr(rows, "iterrows"):
            for _, row in rows.iterrows():
                self.ingest_row(row)
            return
        for row in rows:
            self.ingest_row(row)

    def _roll_htf(
        self,
        bar: Bar,
        epoch: float,
        *,
        minutes: int,
        open_attr: str,
        start_attr: str,
        dest: deque[Bar],
    ) -> None:
        start = floor_epoch(epoch, minutes)
        cur: Bar | None = getattr(self, open_attr)
        cur_start = int(getattr(self, start_attr))
        if cur is None:
            setattr(self, open_attr, bar)
            setattr(self, start_attr, start)
            return
        if start == cur_start:
            merged: Bar = (
                cur[0],
                cur[1],
                max(cur[2], bar[2]),
                min(cur[3], bar[3]),
                bar[4],
                cur[5] + bar[5],
            )
            setattr(self, open_attr, merged)
            return
        dest.append(cur)
        setattr(self, open_attr, bar)
        setattr(self, start_attr, start)

    def _closed_htf(
        self,
        dest: deque[Bar],
        open_bar: Bar | None,
        start: int,
        minutes: int,
        last_epoch: float,
    ) -> list[Bar]:
        out = list(dest)
        if open_bar is None:
            return out
        last_slot = int(start) + max(0, int(minutes) - 5) * 60
        if last_epoch + 1e-6 >= last_slot:
            out.append(open_bar)
        return out

    def snapshot(self, params: dict[str, Any] | None = None) -> StructureSnapshot:
        cfg = structure_cfg(params)
        confirm = _confirm_tf(params)
        last_epoch = epoch_utc(self.m5[-1][0]) if self.m5 else 0.0
        bars_15 = self._closed_htf(self.m15, self._open_15, self._open_15_start, 15, last_epoch)
        bars_1h = self._closed_htf(self.h1, self._open_1h, self._open_1h_start, 60, last_epoch)
        t5, o5, h5, l5, c5 = _ohlc(self.m5)
        t15, o15, h15, l15, c15 = _ohlc(bars_15)
        t1, o1, h1, l1, c1 = _ohlc(bars_1h)

        swings_15m = fractal_swings_from_arrays(
            h15, l15, t15, n=int(cfg["swing_n_15m"]), keep=int(cfg["swing_keep"]), timeframe="15m"
        )
        swings_1h = fractal_swings_from_arrays(
            h1, l1, t1, n=int(cfg["swing_n_1h"]), keep=int(cfg["swing_keep"]), timeframe="1h"
        )
        swings_5m = fractal_swings_from_arrays(
            h5, l5, t5, n=int(cfg["swing_n_5m"]), keep=int(cfg["swing_keep"]), timeframe="5m"
        )
        bias_15m = last_bos_bias_from_arrays(c15, swings_15m)
        bias_1h = last_bos_bias_from_arrays(c1, swings_1h)
        atr_15 = atr_last_from_arrays(h15, l15, c15, int(cfg["atr_period"]))
        atr_5 = atr_last_from_arrays(h5, l5, c5, int(cfg["atr_period"]))

        pdh, pdl, pd_conf = previous_trade_day_hl_from_5m(
            t5, h5, l5, tz_name=str(cfg["timezone"])
        )
        sessions = session_highs_lows_from_bars(t5, h5, l5, params=params)
        pools = build_pools(
            swings_15m=swings_15m,
            swings_1h=swings_1h,
            pdh=pdh,
            pdl=pdl,
            sessions=sessions,
            atr=atr_15,
            params=params,
            pdh_confirmed_at=pd_conf,
            pdl_confirmed_at=pd_conf,
            lifecycle=self.lifecycle,
        )

        if h15 and l15 and c15:
            sweep = detect_sweep_from_bar(
                high=h15[-1], low=l15[-1], close=c15[-1], bar_ts=t15[-1], pools=pools
            )
            since = bars_since_sweep_from_arrays(h15, l15, c15, t15, pools, lookback=8)
        else:
            sweep = SweepEvent()
            since = None

        use_5m = confirm in ("5m", "m5")
        conf_h, conf_l, conf_c, conf_o, conf_sw, conf_tf, conf_atr = (
            (h5, l5, c5, o5, swings_5m, "5m", atr_5)
            if use_5m
            else (h15, l15, c15, o15, swings_15m, "15m", atr_15)
        )
        fvg = detect_fvg_from_arrays(conf_h, conf_l, atr=conf_atr, timeframe=conf_tf)
        disp = displacement_stats_from_arrays(
            conf_o, conf_h, conf_l, conf_c, atr=conf_atr, swings=conf_sw,
            bars_after_sweep=since, params=params,
        )
        mss, mss_level, mss_side = detect_mss_from_arrays(conf_c, conf_sw)

        bar_open = bar_high = bar_low = bar_close = 0.0
        as_of = ""
        if use_5m and self.m5:
            as_of = self.m5[-1][0]
            bar_open, bar_high, bar_low, bar_close = self.m5[-1][1], self.m5[-1][2], self.m5[-1][3], self.m5[-1][4]
        elif bars_15:
            last = bars_15[-1]
            as_of = last[0]
            bar_open, bar_high, bar_low, bar_close = last[1], last[2], last[3], last[4]

        close = bar_close
        poi_atr = float(cfg["poi_atr"])
        from tradingagents.quant.structure.liquidity import nearest_pool_distance

        dist, near_pool = nearest_pool_distance(close, pools)
        poi_price = None
        poi_kind = ""
        at_poi = False
        if atr_15 > 0 and dist <= poi_atr * atr_15 and near_pool is not None:
            at_poi = True
            poi_price = float(near_pool.price)
            poi_kind = near_pool.kind
        if fvg is not None:
            mid = (float(fvg.top) + float(fvg.bottom)) / 2.0
            fvg_dist = min(abs(close - float(fvg.top)), abs(close - float(fvg.bottom)), abs(close - mid))
            if conf_atr > 0 and fvg_dist <= poi_atr * conf_atr:
                at_poi = True
                if poi_price is None or fvg_dist <= dist:
                    poi_price = mid
                    poi_kind = f"fvg_{fvg.direction}"

        aligned = (
            bias_1h != "neutral"
            and bias_15m != "neutral"
            and bias_1h == bias_15m
        )
        snap = StructureSnapshot(
            as_of=as_of,
            bias_1h=bias_1h,
            bias_15m=bias_15m,
            bias_aligned=aligned,
            atr_15m=atr_15,
            swings_15m=swings_15m,
            swings_1h=swings_1h,
            pdh=pdh,
            pdl=pdl,
            sessions=sessions,
            pools=pools,
            at_poi=at_poi,
            poi_price=poi_price,
            poi_kind=poi_kind,
            sweep=sweep,
            fvg=fvg,
            displacement=disp,
            mss=mss,
            mss_level=mss_level,
            mss_side=mss_side,
            bar_open=bar_open,
            bar_high=bar_high,
            bar_low=bar_low,
            bar_close=bar_close,
        )
        from tradingagents.quant.structure.setup import (
            annotate_reversal_geometry,
            annotate_sweep_telemetry,
        )

        annotate_sweep_telemetry(snap, params)
        annotate_reversal_geometry(snap)
        return snap
