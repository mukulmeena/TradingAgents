"""Cycle 2 checklist — python scripts/verify_ls_cycle2.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.quant.entry_refinement import refine_entry_5m
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.strategies.engine import StrategyEngine
from tradingagents.quant.strategies.liquidity_sweep import LiquiditySweepStrategy
from tradingagents.quant.structure.setup import (
    PHASE_IDLE,
    PHASE_RETRACE,
    PHASE_SWEPT,
    PHASE_ZONE,
    SetupState,
    advance_setup,
)
from tradingagents.quant.structure.types import (
    DisplacementStats,
    FVGZone,
    LiquidityPool,
    StructureSnapshot,
    SweepEvent,
)
from tradingagents.quant.types import (
    FeatureSnapshot,
    MarketContext,
    Timeframe,
    TradeCandidate,
    TradeDirection,
)
from tradingagents.reflection.schema import ALLOWED_STRATEGIES


def _fail(msg: str) -> None:
    print(f"FAIL  {msg}")
    raise SystemExit(1)


def _ok(msg: str) -> None:
    print(f"PASS  {msg}")


def _snap(**kwargs: object) -> StructureSnapshot:
    data: dict = dict(
        as_of="t0",
        bias_1h="bullish",
        bias_15m="bullish",
        bias_aligned=True,
        atr_15m=10.0,
        at_poi=True,
        sweep=SweepEvent(swept=False, high=2005.0, low=1995.0, close=2000.0),
        displacement=DisplacementStats(
            closed_through_opposing=False,
            range_ratio=1.2,
            body_ratio=0.7,
        ),
        mss=False,
        mss_side="none",
        bar_open=2000.0,
        bar_high=2005.0,
        bar_low=1995.0,
        bar_close=2000.0,
        pools=[
            LiquidityPool(price=1990.0, kind="swing_low", tag="internal"),
            LiquidityPool(price=2040.0, kind="swing_high", tag="internal"),
        ],
    )
    data.update(kwargs)
    return StructureSnapshot(**data)


def _sell_side_impulse(*, as_of: str) -> StructureSnapshot:
    """Sell-side sweep + bullish displacement/MSS on one 15m bar (not an entry)."""
    return _snap(
        as_of=as_of,
        sweep=SweepEvent(
            swept=True,
            side="sell",
            pool_price=1990.0,
            pool_kind="pdl",
            high=2008.0,
            low=1985.0,
            close=2002.0,
        ),
        displacement=DisplacementStats(
            closed_through_opposing=True,
            range_ratio=1.8,
            body_ratio=0.75,
            disp_atr=1.2,
        ),
        mss=True,
        mss_side="bullish",
        mss_level=2000.0,
        fvg=FVGZone(top=1998.0, bottom=1992.0, direction="bull", index=3, timeframe="15m"),
        bar_open=1988.0,
        bar_high=2008.0,
        bar_low=1985.0,
        bar_close=2002.0,
    )


def _params() -> dict:
    params = ParameterManager(profile="ls_research").load("gold", symbol="XAUUSD")
    # Cycle 2 is same-bar ZONE wait, not LS17-GEO. Keep the original contract.
    ls = (params.get("strategies") or {}).get("liquidity_sweep") or {}
    ls["require_geometry_ready"] = False
    params["strategies"]["liquidity_sweep"] = ls
    return params


def check_sweep_not_entry() -> None:
    swept = _snap(
        sweep=SweepEvent(
            swept=True,
            side="sell",
            pool_price=1990.0,
            pool_kind="pdl",
            high=2005.0,
            low=1985.0,
            close=1996.0,
        ),
        displacement=DisplacementStats(closed_through_opposing=False),
        mss=False,
        bar_open=1998.0,
        bar_high=2005.0,
        bar_low=1985.0,
        bar_close=1996.0,
    )
    st, evs = advance_setup(SetupState(), swept, _params())
    if st.phase != PHASE_SWEPT:
        _fail(f"expected SWEPT after sweep-only, got {st.phase}")
    if not any(e.get("event") == "ls_aggressive_shadow" for e in evs):
        _fail("aggressive shadow not journalled on sweep")
    ctx = MarketContext(
        asset="XAUUSD",
        extras={"structure": swept.to_journal(), "setup": st.to_dict()},
    )
    cand = LiquiditySweepStrategy().generate(
        FeatureSnapshot(timeframe=Timeframe.M15, as_of="t0", values={"close": 1996.0, "atr": 10.0}),
        ctx,
        _params(),
    )
    if cand is not None:
        _fail("sweep bar emitted a trade candidate")
    _ok("sweep is watch-only (SWEPT + shadow log, no candidate)")


def check_no_chase_same_bar() -> None:
    st, _ = advance_setup(SetupState(), _sell_side_impulse(as_of="t0"), _params())
    if st.phase != PHASE_ZONE:
        _fail(f"same-bar cascade should land ZONE, got {st.phase}")
    ctx = MarketContext(
        asset="XAUUSD",
        extras={
            "structure": _sell_side_impulse(as_of="t0").to_journal(),
            "setup": st.to_dict(),
        },
    )
    cand = LiquiditySweepStrategy().generate(
        FeatureSnapshot(timeframe=Timeframe.M15, as_of="t0", values={"close": 2002.0, "atr": 10.0}),
        ctx,
        {"risk": {"min_risk_reward": 1.6}, "strategy": _params()["strategies"]["liquidity_sweep"]},
    )
    if cand is not None:
        _fail("displacement bar chased into a candidate")
    _ok("same-bar sweep+MSS waits in ZONE (no chase)")


def check_retrace_structural_trade() -> None:
    params = _params()
    st, _ = advance_setup(SetupState(), _sell_side_impulse(as_of="t0"), params)
    retrace = _snap(
        as_of="t1",
        sweep=SweepEvent(swept=False, high=1997.0, low=1992.0, close=1995.0),
        bar_open=1996.0,
        bar_high=1997.0,
        bar_low=1992.5,
        bar_close=1995.0,
        at_poi=True,
        fvg=FVGZone(top=1998.0, bottom=1992.0, direction="bull", index=4, timeframe="15m"),
    )
    st, _ = advance_setup(st, retrace, params)
    if st.phase != PHASE_RETRACE:
        _fail(f"expected RETRACE, got {st.phase} ({st.last_reason})")
    ctx = MarketContext(
        asset="XAUUSD",
        extras={"structure": retrace.to_journal(), "setup": st.to_dict()},
    )
    feat = FeatureSnapshot(
        timeframe=Timeframe.M15,
        as_of="t1",
        values={"close": 1995.0, "atr": 10.0},
    )
    cand = LiquiditySweepStrategy().generate(feat, ctx, params)
    if cand is None:
        _fail("RETRACE did not emit a candidate")
    if cand.direction != TradeDirection.LONG:
        _fail(f"direction {cand.direction}")
    if cand.stop_loss >= 1985.0:
        _fail(f"stop {cand.stop_loss} not beyond sweep low 1985")
    if cand.take_profit <= cand.entry:
        _fail(f"TP {cand.take_profit} not above entry")
    if cand.risk_reward < 1.6:
        _fail(f"RR {cand.risk_reward} < 1.6")
    _ok("conservative retrace emits Long with structural SL/TP")


def check_min_stop_bps_widens() -> None:
    """Tight wick: structural stop is beyond extreme but below 15 bps → widen."""
    params = _params()
    ls = (params.get("strategies") or {}).get("liquidity_sweep") or {}
    if float(ls.get("min_stop_bps") or 0.0) < 14.4:
        _fail("ls_research min_stop_bps should be 15 (mt5-cfd cost floor)")
    st = SetupState(
        phase=PHASE_RETRACE,
        direction="Long",
        sweep_extreme=1985.0,
        sweep_pool=1985.0,
        sweep_kind="pdl",
        atr=10.0,
        zone_top=1988.0,
        zone_bottom=1984.0,
        bars_in_zone=1,
    )
    snap = _snap(
        as_of="t1",
        bar_close=1986.0,
        bar_high=1987.0,
        bar_low=1985.2,
        bar_open=1986.2,
        atr_15m=10.0,
        at_poi=True,
        pools=[
            LiquidityPool(price=2000.0, kind="swing_high", tag="internal"),
            LiquidityPool(price=2040.0, kind="pdh", tag="external"),
        ],
    )
    ctx = MarketContext(
        asset="XAUUSD",
        extras={"structure": snap.to_journal(), "setup": st.to_dict()},
    )
    feat = FeatureSnapshot(
        timeframe=Timeframe.M15,
        as_of="t1",
        values={"close": 1986.0, "atr": 10.0},
    )
    cand = LiquiditySweepStrategy().generate(feat, ctx, params)
    if cand is None:
        _fail("min_stop_bps should still emit when RR to 15m pool is enough")
    if cand.stop_loss >= 1985.0:
        _fail(f"widened stop {cand.stop_loss} not beyond sweep extreme 1985")
    stop_bps = abs(cand.entry - cand.stop_loss) / cand.entry * 10_000.0
    if stop_bps < 14.4:
        _fail(f"stop_bps {stop_bps:.2f} still below cost-floor 14.4")
    if float(cand.supporting_features.get("min_stop_applied") or 0.0) < 1.0:
        _fail("min_stop_applied should be 1 when the floor binds")
    _ok("min_stop_bps widens stop beyond extreme to >=14.4 bps")


def check_edge_store_blocks_h1_swing_low() -> None:
    params = _params()
    ls = (params.get("strategies") or {}).get("liquidity_sweep") or {}
    ls = dict(ls)
    ls["use_edge_store"] = True
    params = dict(params)
    params["strategies"] = dict(params.get("strategies") or {})
    params["strategies"]["liquidity_sweep"] = ls
    st = SetupState(
        phase=PHASE_RETRACE,
        direction="Long",
        sweep_extreme=1985.0,
        sweep_pool=1985.0,
        sweep_kind="h1_swing_low",
        atr=10.0,
        zone_top=1988.0,
        zone_bottom=1984.0,
        bars_in_zone=1,
    )
    snap = _snap(
        as_of="t1",
        bar_close=1995.0,
        bar_high=1997.0,
        bar_low=1992.5,
        bar_open=1996.0,
        at_poi=True,
        pools=[
            LiquidityPool(price=1990.0, kind="swing_low", tag="internal"),
            LiquidityPool(price=2040.0, kind="swing_high", tag="internal"),
        ],
    )
    ctx = MarketContext(
        asset="XAUUSD",
        extras={"structure": snap.to_journal(), "setup": st.to_dict()},
    )
    feat = FeatureSnapshot(
        timeframe=Timeframe.M15,
        as_of="t1",
        values={"close": 1995.0, "atr": 10.0},
    )
    blocked = LiquiditySweepStrategy().generate(feat, ctx, params)
    if blocked is not None:
        _fail("h1_swing_low should not emit when Edge Store is on")
    st.sweep_kind = "pdl"
    ctx = MarketContext(
        asset="XAUUSD",
        extras={"structure": snap.to_journal(), "setup": st.to_dict()},
    )
    allowed = LiquiditySweepStrategy().generate(feat, ctx, params)
    if allowed is None:
        _fail("pdl should still emit (C5 validated edge)")
    _ok("Edge Store denies h1_swing_low and allows pdl")


def check_invalidation() -> None:
    params = _params()
    st, _ = advance_setup(SetupState(), _sell_side_impulse(as_of="t0"), params)
    broken = _snap(
        as_of="t1",
        bar_open=1990.0,
        bar_high=1992.0,
        bar_low=1970.0,
        bar_close=1975.0,
        sweep=SweepEvent(swept=False, high=1992.0, low=1970.0, close=1975.0),
    )
    st, _ = advance_setup(st, broken, params)
    if st.phase != PHASE_IDLE:
        _fail(f"close through sweep extreme should IDLE, got {st.phase}")
    _ok("close through sweep extreme expires the setup")


def check_5m_zone_not_ema() -> None:
    cand = TradeCandidate(
        strategy_name="liquidity_sweep",
        direction=TradeDirection.LONG,
        entry=1995.0,
        stop_loss=1984.0,
        take_profit=2040.0,
        risk_reward=4.0,
        supporting_features={
            "atr": 10.0,
            "zone_top": 1998.0,
            "zone_bottom": 1992.0,
        },
    )
    bars = pd.DataFrame(
        {
            "Date": pd.date_range("2026-08-28 12:00", periods=3, freq="5min"),
            "Open": [1994.0, 1994.0, 1993.0],
            "High": [1996.0, 1996.0, 1996.0],
            "Low": [1993.0, 1992.5, 1992.8],
            "Close": [1994.5, 1993.5, 1995.0],
            "Volume": [1.0, 1.0, 1.0],
        }
    )
    updated, confirmed, feat = refine_entry_5m(cand, bars, _params())
    if not confirmed:
        _fail("LS 5m zone retest + bullish close should confirm")
    ema = feat.get("ema_fast")
    last_close = feat.get("close")
    if ema and last_close < ema and not confirmed:
        _fail("zone retest failed only because close < EMA")
    _ok("5m refine is zone retest + directional close (not EMA)")


def check_yaml_and_engine() -> None:
    params = _params()
    ls = (params.get("strategies") or {}).get("liquidity_sweep") or {}
    if not ls.get("enabled"):
        _fail("ls_research must enable liquidity_sweep")
    if ls.get("use_edge_store"):
        _fail("ls_research must keep use_edge_store false until OOS family sizes")
    if int(ls.get("edge_min_n") or 0) < 5:
        _fail("edge_min_n should be 5")
    if not ls.get("require_structural_aligned"):
        _fail("ls_research should require structural alignment")
    if str(ls.get("confirm_timeframe") or "") not in ("5m", "m5"):
        _fail("ls_research confirm_timeframe should be 5m")
    for name in ("trend_pullback", "range_mean_reversion", "breakout", "volatility_expansion"):
        if (params.get("strategies") or {}).get(name, {}).get("enabled"):
            _fail(f"{name} still enabled on ls_research")
    if "liquidity_sweep" not in ALLOWED_STRATEGIES:
        _fail("liquidity_sweep missing from ALLOWED_STRATEGIES")
    names = {s.name for s in StrategyEngine()._strategies}
    if "liquidity_sweep" not in names:
        _fail("StrategyEngine did not register liquidity_sweep")
    _ok("ls_research profile LS-only + engine/reflection registration")


def check_hygiene_skips_tp_regime() -> None:
    from tradingagents.live.runtime.asset_state import AssetRuntime
    from tradingagents.live.runtime.signal_service import SignalGenerationService

    rt = AssetRuntime("XAUUSD", asset_class="gold")
    rt.journal.persist = False
    svc = SignalGenerationService({rt.asset: rt}, soak_log_enabled=False)
    svc.prop_risk_gate = type("G", (), {"enabled": True, "account_size": 50_000.0})()
    ls_reasons = svc._prop_xau_hygiene_reasons(
        symbol="XAUUSD",
        regime="trend_up__vol_high",
        when=None,
        strategy="liquidity_sweep",
    )
    if any("regime" in r for r in ls_reasons):
        _fail(f"LS inherited TP regime block: {ls_reasons}")
    tp_reasons = svc._prop_xau_hygiene_reasons(
        symbol="XAUUSD",
        regime="trend_up__vol_high",
        when=None,
        strategy="trend_pullback",
    )
    if not any("regime" in r for r in tp_reasons):
        _fail("TP regime block should still apply to trend_pullback")
    _ok("prop hygiene does not apply trend_up__vol_high to LS")


def main() -> None:
    check_sweep_not_entry()
    check_no_chase_same_bar()
    check_retrace_structural_trade()
    check_min_stop_bps_widens()
    check_edge_store_blocks_h1_swing_low()
    check_invalidation()
    check_5m_zone_not_ema()
    check_yaml_and_engine()
    check_hygiene_skips_tp_regime()
    print("All Cycle 2 checklist items passed.")


if __name__ == "__main__":
    main()
