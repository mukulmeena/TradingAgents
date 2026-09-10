"""Cycle 1 checklist — run from repo root: python scripts/verify_ls_cycle1.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.signal_service import SignalGenerationService
from tradingagents.quant.data import aggregate_ohlcv
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.strategies.engine import StrategyEngine
from tradingagents.quant.structure.engine import StructureEngine
from tradingagents.quant.structure.imbalance import detect_fvg
from tradingagents.quant.structure.liquidity import (
    detect_sweep,
    is_buy_side_sweep,
    is_sell_side_sweep,
    sweep_side_for_kind,
)
from tradingagents.quant.structure.research import sweep_kind_code
from tradingagents.quant.structure.types import LiquidityPool
from tradingagents.quant.types import FeatureSnapshot, MarketContext, Timeframe


def _fail(msg: str) -> None:
    print(f"FAIL  {msg}")
    raise SystemExit(1)


def _ok(msg: str) -> None:
    print(f"PASS  {msg}")


def _ohlcv(times: list[pd.Timestamp], o, h, l, c, v=1.0) -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "Date": times,
            "Open": [float(o)] * n if not isinstance(o, list) else o,
            "High": [float(h)] * n if not isinstance(h, list) else h,
            "Low": [float(l)] * n if not isinstance(l, list) else l,
            "Close": [float(c)] * n if not isinstance(c, list) else c,
            "Volume": [float(v)] * n,
        }
    )


def _grid(start: str, periods: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=periods, freq="5min"))


def check_sweep_close_beyond() -> None:
    pool = 2000.0
    if is_buy_side_sweep(high=2010.0, close=2011.0, pool=pool):
        _fail("wick above pool that closes above was tagged buy-side sweep")
    if is_sell_side_sweep(low=1990.0, close=1989.0, pool=pool):
        _fail("wick below pool that closes below was tagged sell-side sweep")
    if not is_buy_side_sweep(high=2010.0, close=1995.0, pool=pool):
        _fail("wick above + close below should be buy-side sweep")
    if not is_sell_side_sweep(low=1990.0, close=2005.0, pool=pool):
        _fail("wick below + close above should be sell-side sweep")
    _ok("2. wick through a level that closes beyond it is not a sweep")


def check_sweep_polarity() -> None:
    if sweep_side_for_kind("swing_high") != "buy":
        _fail("swing_high must be buy-side")
    if sweep_side_for_kind("equal_high") != "buy":
        _fail("equal_high must be buy-side")
    if sweep_side_for_kind("pdh") != "buy":
        _fail("pdh must be buy-side")
    if sweep_side_for_kind("h1_swing_low") != "sell":
        _fail("h1_swing_low must be sell-side")
    if sweep_side_for_kind("pdl") != "sell":
        _fail("pdl must be sell-side")
    if sweep_side_for_kind("mystery") is not None:
        _fail("unknown kind must fail closed")
    if sweep_kind_code("equal_high") != 13.0 or sweep_kind_code("eqh") != 13.0:
        _fail("equal_high/eqh must share code 13")
    if sweep_kind_code("equal_low") != 14.0:
        _fail("equal_low must be code 14")

    ts = [pd.Timestamp("2026-01-01 12:00", tz="UTC")]
    confirmed = "2026-01-01T00:00:00.000Z"
    high_pool = [
        LiquidityPool(
            price=2005.0,
            kind="swing_high",
            tag="internal",
            time=confirmed,
            confirmed_at=confirmed,
        )
    ]
    brk = _ohlcv(ts, 2000.0, 2012.0, 1998.0, 2008.0)
    ev = detect_sweep(brk, high_pool)
    if ev.swept:
        _fail(f"breakout through swing_high tagged as sweep: {ev}")
    buy = _ohlcv(ts, 2004.0, 2012.0, 2000.0, 2002.0)
    ev = detect_sweep(buy, high_pool)
    if not ev.swept or ev.side != "buy" or ev.pool_kind != "swing_high":
        _fail(f"expected buy-side sweep of swing_high, got {ev}")
    low_pool = [
        LiquidityPool(
            price=1995.0,
            kind="swing_low",
            tag="internal",
            time=confirmed,
            confirmed_at=confirmed,
        )
    ]
    sell = _ohlcv(ts, 1998.0, 2002.0, 1990.0, 1997.0)
    ev = detect_sweep(sell, low_pool)
    if not ev.swept or ev.side != "sell" or ev.pool_kind != "swing_low":
        _fail(f"expected sell-side sweep of swing_low, got {ev}")
    _ok("2b. sweep polarity: highs=buy-side, lows=sell-side; breakouts ignored")


def check_fvg_math() -> None:
    times = _grid("2026-08-28 12:00", 3)
    bars = pd.DataFrame(
        {
            "Date": times,
            "Open": [100.0, 101.0, 103.0],
            "High": [100.5, 104.0, 105.0],
            "Low": [99.0, 100.8, 102.0],
            "Close": [100.2, 103.5, 104.0],
            "Volume": [1.0, 1.0, 1.0],
        }
    )
    # c1.high 100.5 < c3.low 102.0 → bullish FVG bottom=100.5 top=102.0
    fvg = detect_fvg(bars, atr=2.0, timeframe="15m")
    if fvg is None:
        _fail("expected bullish 3-candle FVG")
    if abs(fvg.bottom - 100.5) > 1e-9 or abs(fvg.top - 102.0) > 1e-9:
        _fail(f"FVG {fvg.bottom}/{fvg.top} != 100.5/102.0")
    if fvg.direction != "bull":
        _fail(f"FVG direction {fvg.direction} != bull")
    _ok("4. FVG top/bottom match the 3-candle gap")


def check_midrange_at_poi() -> None:
    # Oscillate 1990–2010 for days, then last 15m jumps to 2050.
    # Last stamp 19:30 UTC ≈ 22:30 Athens (outside Asia/London/NY) so the
    # 2050 print is not a session pool, and it cannot confirm as a fractal.
    times = list(pd.date_range("2026-08-25 00:00", end="2026-08-28 19:30", freq="5min"))
    n = len(times)
    opens, highs, lows, closes = [], [], [], []
    for i in range(n):
        if i >= n - 3:
            px = 2050.0
            opens.append(px)
            closes.append(px)
            highs.append(px + 0.2)
            lows.append(px - 0.2)
            continue
        mid = 2000.0 + (4.0 if i % 20 < 10 else -4.0)
        opens.append(mid)
        closes.append(mid + 0.3)
        highs.append(mid + 1.0)
        lows.append(mid - 0.8)
    highs[12] = 2010.0
    lows[18] = 1990.0
    bars = pd.DataFrame(
        {
            "Date": times,
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": [1.0] * n,
        }
    )
    frames = {
        Timeframe.M5: bars,
        Timeframe.M15: aggregate_ohlcv(bars, Timeframe.M15),
        Timeframe.H1: aggregate_ohlcv(bars, Timeframe.H1),
        Timeframe.H4: aggregate_ohlcv(bars, Timeframe.H4),
        Timeframe.D1: aggregate_ohlcv(bars, Timeframe.D1),
    }
    snap = StructureEngine().build(
        frames, ParameterManager(profile="ls_research").load("gold", symbol="XAUUSD")
    )
    if snap.at_poi:
        _fail(f"mid-range close marked at_poi (poi={snap.poi_kind} {snap.poi_price})")
    _ok("3. mid-range 15m with no nearby pool: at_poi false")


def _synthetic_gold_5m() -> pd.DataFrame:
    times = list(pd.date_range("2026-08-25 00:00", end="2026-08-28 19:30", freq="5min"))
    n = len(times)
    close = 2000.0
    rows = []
    for i, ts in enumerate(times):
        drift = 0.15 if i < n - 20 else 0.0
        o = close
        close = close + drift + (0.4 if i % 7 == 0 else -0.2)
        h = max(o, close) + 0.8
        l = min(o, close) - 0.8
        # Last 15m (last 3 fives): sweep a high then close back.
        if i >= n - 3:
            h = 2040.0
            l = close - 0.5
            close = 2025.0
        rows.append((ts, o, h, l, close, 10.0))
    return pd.DataFrame(
        rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"]
    )


class _ExecProbe:
    def __init__(self) -> None:
        self.opens: list[object] = []

    def submit_open(self, pos: object) -> None:
        self.opens.append(pos)


def check_journal_and_no_orders() -> None:
    bars = _synthetic_gold_5m()
    runtime = AssetRuntime("XAUUSD", asset_class="gold")
    runtime.journal.persist = False
    runtime.bars_5m = bars
    last_15 = aggregate_ohlcv(bars, Timeframe.M15)
    runtime.last_candle_times["15m"] = str(last_15["Date"].iloc[-1]) if not last_15.empty else ""
    runtime.last_candle_times["5m"] = str(bars["Date"].iloc[-1])

    probe = _ExecProbe()
    svc = SignalGenerationService(
        {runtime.asset: runtime},
        params=ParameterManager(profile="ls_research"),
        open_on_approve=True,
        soak_log_enabled=False,
    )
    svc.execution = probe
    result = svc.generate(runtime)
    # persist=False skips disk AND the fat structure_tick append (BT memory).
    # The snapshot is still on runtime.structure after generate.
    if runtime.structure is None:
        _fail("generate did not stamp runtime.structure")
    tick = runtime.structure.to_journal()
    for key in (
        "bias_1h",
        "swing_high_15m",
        "swing_low_15m",
        "pdh",
        "pdl",
        "sessions",
        "sweep",
    ):
        if key not in tick:
            _fail(f"structure_tick missing {key}")
    sweep = tick["sweep"]
    if "swept" not in sweep or "high" not in sweep or "close" not in sweep:
        _fail(f"sweep payload incomplete: {sweep}")
    if tick["pdh"] is None or tick["pdl"] is None:
        _fail(f"PDH/PDL missing: pdh={tick['pdh']} pdl={tick['pdl']}")
    if not isinstance(tick["sessions"], dict) or not tick["sessions"]:
        _fail(f"sessions missing: {tick['sessions']}")
    _ok("1. structure_tick has 1H bias, swings, PDH/PDL, sessions, sweep+prices")

    names = [c.strategy_name for c in (result.candidates if result else [])]
    banned = {
        "trend_pullback",
        "range_mean_reversion",
        "breakout",
        "volatility_expansion",
    }
    if any(n in banned for n in names):
        _fail(f"gold generate produced banned strategies: {names}")
    _ok("5. gold 15m close produced no TP/MR/BO/VE candidates")

    if probe.opens:
        _fail(f"structure path submitted {len(probe.opens)} opens")
    _ok("6. no MT5/execution opens from structure logging")


def check_gold_engine_empty() -> None:
    identity = (ROOT / "tradingagents/quant/config/symbols/XAUUSD.yaml").read_text(
        encoding="utf-8"
    )
    if "\nenabled:" in identity.replace("\r\n", "\n"):
        _fail("XAUUSD.yaml must stay identity-only (no strategy enabled flags)")
    params = ParameterManager(profile="ls_research").load("gold", symbol="XAUUSD")
    enabled = {
        name: bool((cfg or {}).get("enabled", True))
        for name, cfg in (params.get("strategies") or {}).items()
    }
    if not enabled.get("liquidity_sweep"):
        _fail("ls_research must enable liquidity_sweep")
    for name in (
        "trend_pullback",
        "range_mean_reversion",
        "breakout",
        "volatility_expansion",
    ):
        if enabled.get(name):
            _fail(f"ls_research {name} still enabled")
    feat = FeatureSnapshot(
        timeframe=Timeframe.M15,
        as_of="2026-08-28",
        values={
            "close": 2000.0,
            "atr": 5.0,
            "ema_mid": 1998.0,
            "adx": 40.0,
            "plus_di": 30.0,
            "minus_di": 10.0,
            "ema_bull_stack": 1.0,
            "ema_bear_stack": 0.0,
            "volume_ratio": 2.0,
            "atr_percentile": 50.0,
            "trend_direction": 1.0,
            "support": 1980.0,
            "resistance": 2020.0,
            "bb_lower": 1985.0,
            "bb_upper": 2015.0,
            "bb_mid": 2000.0,
            "bb_squeeze": 0.0,
            "swing_high": 1990.0,
            "swing_low": 1980.0,
            "volatility_regime": 0.0,
        },
    )
    ctx = MarketContext(asset="XAUUSD")
    out = StrategyEngine().generate(feat, ctx, params)
    if out:
        _fail(f"StrategyEngine still emitted {[c.strategy_name for c in out]}")
    _ok("5b. ls_research: TP/MR/BO/VE off; engine empty without a retrace setup")


def check_other_yaml_untouched() -> None:
    forex = (ROOT / "tradingagents/quant/config/assets/forex.yaml").read_text(encoding="utf-8")
    crypto = (ROOT / "tradingagents/quant/config/assets/crypto.yaml").read_text(encoding="utf-8")
    if "trend_pullback:\n    enabled: true" not in forex.replace("\r\n", "\n"):
        _fail("forex.yaml trend_pullback enabled flag changed")
    if "range_mean_reversion:\n    enabled: true" not in forex.replace("\r\n", "\n"):
        _fail("forex.yaml range_mean_reversion enabled flag changed")
    if "range_mean_reversion:\n    enabled: true" not in crypto.replace("\r\n", "\n"):
        _fail("crypto.yaml range_mean_reversion enabled flag changed")
    eurusd = ParameterManager().load("forex", symbol="EURUSD")
    if not (eurusd.get("strategies") or {}).get("range_mean_reversion", {}).get("enabled", True):
        _fail("EURUSD MR unexpectedly disabled")
    _ok("7. crypto/forex YAML still have TP/MR enabled as before")


def main() -> None:
    check_sweep_close_beyond()
    check_sweep_polarity()
    check_fvg_math()
    check_midrange_at_poi()
    check_gold_engine_empty()
    check_other_yaml_untouched()
    check_journal_and_no_orders()
    print("All Cycle 1 checklist items passed.")


if __name__ == "__main__":
    main()
