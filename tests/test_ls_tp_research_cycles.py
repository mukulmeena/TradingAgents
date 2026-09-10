"""Unit tests for G1–G4, LS1–LS8, TP1–TP3, and OPS wiring.

Does not run walk-forward backtests. Cycle 1/2 checklists are executed via
``scripts/verify_ls_cycle*.py`` (imported below).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.exchange.mt5 import _broker_risk_usd, _units_to_lots
from tradingagents.ledger.schema import build_ledger_row
from tradingagents.ledger.prop_gates import PropRiskGate
from tradingagents.live.runtime.prop_inactivity import inactivity_status
from tradingagents.live.runtime.prop_news_gate import PropNewsGate
from tradingagents.quant.market_context.alignment import (
    apply_alignment_gate,
    compute_directional_alignment,
    strategy_alignment_mode,
)
from tradingagents.quant.parameters.manager import ParameterManager
from tradingagents.quant.strategies.liquidity_sweep import LiquiditySweepStrategy
from tradingagents.quant.structure.incremental import IncrementalStructureEngine
from tradingagents.quant.structure.liquidity import (
    apply_pool_lifecycle,
    consume_pool,
    detect_sweep_from_bar,
    nearest_opposing_pool,
    pool_visible_at,
    session_highs_lows_from_bars,
)
from tradingagents.quant.structure.setup import (
    PHASE_DISPLACEMENT,
    PHASE_IDLE,
    PHASE_RETRACE,
    PHASE_SWEPT,
    PHASE_ZONE,
    SetupBook,
    SetupState,
    advance_setup,
    annotate_sweep_telemetry,
    classify_ls_family,
    evaluate_reversal_geometry,
)
from tradingagents.quant.structure.swings import fractal_swings_from_arrays
from tradingagents.quant.structure.types import (
    DisplacementStats,
    LiquidityPool,
    StructureSnapshot,
    SweepEvent,
)
from tradingagents.quant.time_contract import holding_seconds, iso_utc, to_naive_utc
from tradingagents.quant.types import (
    FeatureSnapshot,
    MarketContext,
    Timeframe,
    TradeCandidate,
    TradeDirection,
)


def _load_script(filename: str):
    path = ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ls_params() -> dict:
    return ParameterManager(profile="ls_research").load("gold", symbol="XAUUSD")


def _tp_params() -> dict:
    return ParameterManager(profile="fundednext_tp_mr").load("gold", symbol="XAUUSD")


def _cand(**kwargs) -> TradeCandidate:
    data = dict(
        strategy_name="liquidity_sweep",
        direction=TradeDirection.LONG,
        entry=2000.0,
        stop_loss=1990.0,
        take_profit=2040.0,
        risk_reward=4.0,
        supporting_features={"mss_confirmed": 1.0},
    )
    data.update(kwargs)
    return TradeCandidate(**data)


@pytest.mark.unit
class TestG1Timestamps:
    def test_holding_seconds_negative_is_detectable(self):
        assert holding_seconds("2026-01-02T12:00:00Z", "2026-01-02T11:00:00Z") < 0

    def test_naive_utc_strips_tz(self):
        t = to_naive_utc("2026-01-02T12:00:00+00:00")
        assert t is not None
        assert t.tzinfo is None

    def test_iso_utc_uses_z_suffix(self):
        stamp = iso_utc("2026-01-02T12:00:00+00:00")
        assert stamp.endswith("Z")


@pytest.mark.unit
class TestG2PropEquity:
    def test_projected_dll_rejects_new_stop_risk(self):
        gate = PropRiskGate(
            enabled=True,
            account_size=100_000.0,
            swap_buffer_usd=0.0,
        )
        when = datetime(2026, 3, 2, 12, tzinfo=timezone.utc)
        first = gate.evaluate_open(
            entry=2000.0,
            stop_loss=1990.0,
            size=1.0,
            equity_usd=100_000.0,
            when=when,
        )
        assert first.action == "allow"
        second = gate.evaluate_open(
            entry=2000.0,
            stop_loss=1990.0,
            size=60.0,
            equity_usd=96_500.0,
            when=when,
        )
        assert second.action == "veto"
        assert any("prop_dll_projected" in r for r in second.reasons)

    def test_mark_equity_breach_on_dll(self):
        gate = PropRiskGate(
            enabled=True,
            account_size=100_000.0,
            swap_buffer_usd=0.0,
        )
        when = datetime(2026, 3, 2, 12, tzinfo=timezone.utc)
        gate.mark_equity_breach(equity_usd=100_000.0, when=when)
        result = gate.mark_equity_breach(equity_usd=95_500.0, when=when)
        assert result.action == "veto"
        assert any("prop_dll" in r for r in result.reasons)

    def test_mark_equity_accepts_candle_time_string(self):
        """Live M5 closes pass as_of as a naive ISO string — must not crash."""
        gate = PropRiskGate(
            enabled=True,
            account_size=100_000.0,
            swap_buffer_usd=25.0,
        )
        when = "2026-09-03 10:30:00"
        ok = gate.mark_equity_breach(equity_usd=50_000.0, when=when)
        assert ok.action == "allow"
        breached = gate.mark_equity_breach(equity_usd=45_000.0, when=when)
        assert breached.action == "veto"
        assert any("prop_dll" in r for r in breached.reasons)


@pytest.mark.unit
class TestG3BrokerLots:
    def test_floor_does_not_round_up(self):
        info = SimpleNamespace(
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        # 0.016 lots nearest-rounds to 0.02; floor must stay 0.01.
        assert _units_to_lots(1.6, info) == pytest.approx(0.01)

    def test_below_min_is_zero_not_bumped(self):
        info = SimpleNamespace(
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_max=100.0,
            volume_step=0.01,
        )
        assert _units_to_lots(0.4, info) == 0.0

    def test_broker_risk_matches_lots_times_distance(self):
        risk = _broker_risk_usd(lots=0.01, contract=100.0, entry=2000.0, stop=1990.0)
        assert risk == pytest.approx(10.0)


@pytest.mark.unit
class TestG4Profiles:
    def test_xauusd_yaml_is_identity_only(self):
        text = (ROOT / "tradingagents/quant/config/symbols/XAUUSD.yaml").read_text(
            encoding="utf-8"
        )
        assert "\nenabled:" not in text.replace("\r\n", "\n")

    def test_fundednext_tp_mr_matches_locked_sleeve(self):
        p = _tp_params()
        assert p["quant_profile"] == "fundednext_tp_mr"
        assert p["risk"]["atr_stop_multiplier"] == 2.5
        assert p["risk"]["atr_target_multiplier"] == 4.0
        strats = p["strategies"]
        assert strats["trend_pullback"]["enabled"] is True
        assert strats["trend_pullback"]["require_htf_ltf_aligned"] is True
        assert strats["range_mean_reversion"]["enabled"] is True
        assert strats["range_mean_reversion"]["reject_below"] == 55
        assert strats["breakout"]["enabled"] is False
        assert strats["volatility_expansion"]["enabled"] is False
        assert strats["liquidity_sweep"]["enabled"] is False

    def test_ls_research_is_ls_only(self):
        p = _ls_params()
        assert p["quant_profile"] == "ls_research"
        strats = p["strategies"]
        assert strats["liquidity_sweep"]["enabled"] is True
        assert strats["liquidity_sweep"]["confirm_timeframe"] == "5m"
        assert strats["liquidity_sweep"]["require_structural_aligned"] is True
        assert strats["liquidity_sweep"]["family_mode"] == "external_reversal"
        assert strats["liquidity_sweep"]["target_policy"] == "nearest_internal"
        assert strats["liquidity_sweep"]["require_geometry_ready"] is True
        assert strats["trend_pullback"]["enabled"] is False

    def test_unknown_profile_raises(self):
        with pytest.raises(FileNotFoundError):
            ParameterManager(profile="does_not_exist").load("gold", symbol="XAUUSD")

    def test_walkforward_prop_mode_requires_profile(self):
        wf = _load_script("backtest_walkforward.py")
        assert wf.main(["--prop-mode", "--symbol", "XAUUSD", "--no-llm"]) == 2


@pytest.mark.unit
class TestLS1Reasons:
    def test_retrace_without_target_is_reason_coded(self):
        st = SetupState(
            phase=PHASE_RETRACE,
            direction="Long",
            setup_id="Long:pdl:t1",
            sweep_extreme=1985.0,
            sweep_pool=1985.0,
            sweep_kind="pdl",
            atr=10.0,
            zone_top=1998.0,
            zone_bottom=1992.0,
            bars_in_zone=1,
        )
        struct = {
            "bar_close": 1995.0,
            "atr_15m": 10.0,
            "pools": [],
            "bias_aligned": True,
            "displacement": {},
            "at_poi": True,
        }
        ctx = MarketContext(asset="XAUUSD", extras={"structure": struct, "setup": st.to_dict()})
        feat = FeatureSnapshot(timeframe=Timeframe.M15, as_of="t1", values={"close": 1995.0, "atr": 10.0})
        cand = LiquiditySweepStrategy().generate(feat, ctx, _ls_params())
        assert cand is None
        ev = (ctx.extras or {}).get("ls_eval") or {}
        assert ev.get("reason") == "no_target"
        assert ev.get("setup_id") == "Long:pdl:t1"


@pytest.mark.unit
class TestLS2CausalPools:
    def test_forming_asia_is_omitted(self):
        times = [pd.Timestamp("2026-01-15 02:00:00")]  # 04:00 Athens winter
        out = session_highs_lows_from_bars(times, [2010.0], [1990.0])
        assert out["asia"]["complete"] is False
        assert out["asia"]["high"] is None

    def test_pool_not_visible_before_confirm(self):
        pool = LiquidityPool(
            price=2005.0,
            kind="pdh",
            tag="external",
            time="2026-01-15T08:00:00.000Z",
            confirmed_at="2026-01-15T08:00:00.000Z",
        )
        assert pool_visible_at(pool, "2026-01-15T07:59:00.000Z") is False
        assert pool_visible_at(pool, "2026-01-15T08:00:00.000Z") is True


@pytest.mark.unit
class TestLS3M5Confirm:
    def test_ls_research_confirm_timeframe_is_5m(self):
        ls = _ls_params()["strategies"]["liquidity_sweep"]
        assert str(ls["confirm_timeframe"]).lower() in ("5m", "m5")


@pytest.mark.unit
class TestLS4Families:
    def test_family_labels(self):
        assert classify_ls_family("pdl") == "external_reversal"
        assert classify_ls_family("asia_high") == "external_reversal"
        assert classify_ls_family("swing_low") == "continuation"

    def test_setup_book_keeps_both_sides(self):
        book = SetupBook()
        book.long = SetupState(phase=PHASE_RETRACE, direction="Long", setup_id="L")
        book.short = SetupState(phase=PHASE_RETRACE, direction="Short", setup_id="S")
        retraces = book.retraces()
        assert {s.direction for s in retraces} == {"Long", "Short"}


@pytest.mark.unit
class TestLS5Targets:
    def test_first_external_clears_min_rr_and_logs_internal(self):
        pools = [
            LiquidityPool(price=2010.0, kind="swing_high", tag="internal", confirmed_at="t0"),
            LiquidityPool(price=2050.0, kind="pdh", tag="external", confirmed_at="t0"),
        ]
        px, kind, diag = nearest_opposing_pool(
            2000.0,
            long=True,
            pools=pools,
            sweep_pool=1990.0,
            policy="first_external_min_rr",
            stop=1990.0,
            min_rr=1.6,
        )
        assert px == pytest.approx(2050.0)
        assert kind == "pdh"
        assert diag["internal_obstacles"]

    def test_nearest_internal_beats_farther_external(self):
        pools = [
            LiquidityPool(price=2010.0, kind="swing_high", tag="internal", confirmed_at="t0"),
            LiquidityPool(price=2050.0, kind="pdh", tag="external", confirmed_at="t0"),
        ]
        px, kind, diag = nearest_opposing_pool(
            2000.0,
            long=True,
            pools=pools,
            sweep_pool=1990.0,
            policy="nearest_internal",
            stop=1990.0,
            min_rr=1.6,
        )
        assert px == pytest.approx(2010.0)
        assert kind == "swing_high"
        assert diag["policy"] == "nearest_internal"


@pytest.mark.unit
class TestLS6Alignment:
    def test_structural_allows_when_ema_ltf_would_veto(self):
        cand = _cand()
        ctx = MarketContext(asset="XAUUSD", trend_direction_1h=1.0)
        feat_15 = FeatureSnapshot(
            timeframe=Timeframe.M15, as_of="t", values={"trend_direction": -1.0}
        )
        feat_5 = FeatureSnapshot(
            timeframe=Timeframe.M5, as_of="t", values={"trend_direction": -1.0}
        )
        align = compute_directional_alignment(ctx, cand, feat_15, feat_5, _ls_params())
        reason = apply_alignment_gate(align, "structural")
        assert reason == ""
        assert align["ema_ltf_would_veto"] is True
        assert strategy_alignment_mode("liquidity_sweep", _ls_params()) == "structural"
        assert strategy_alignment_mode("trend_pullback", _tp_params()) == "htf_ltf"


@pytest.mark.unit
class TestLS7Lifecycle:
    def test_consumed_id_does_not_freeze_next_pdh(self):
        first = LiquidityPool(
            price=2000.0, kind="pdh", tag="external", confirmed_at="day1"
        )
        nxt = LiquidityPool(
            price=2010.0, kind="pdh", tag="external", confirmed_at="day2"
        )
        life: dict[str, str] = {}
        consume_pool(life, first.pool_id, kind="pdh")
        applied = apply_pool_lifecycle([nxt], life)
        assert applied[0].state == "active"
        assert applied[0].pool_id != first.pool_id


@pytest.mark.unit
class TestLS8Incremental:
    def test_closed_15m_is_in_snapshot(self):
        eng = IncrementalStructureEngine()
        start = pd.Timestamp("2026-01-15 12:00:00")
        close = 2000.0
        for i in range(24):
            ts = start + pd.Timedelta(minutes=5 * i)
            o = close
            close = close + 0.2
            eng.ingest_closed_5m(ts, o, close + 0.3, close - 0.4, close)
        snap = eng.snapshot(_ls_params())
        assert snap.as_of
        assert snap.atr_15m >= 0.0

    def test_deque_default_lookback_is_800(self):
        eng = IncrementalStructureEngine()
        assert eng.m5.maxlen == 800
        start = pd.Timestamp("2026-01-15 00:00:00")
        close = 2000.0
        for i in range(900):
            ts = start + pd.Timedelta(minutes=5 * i)
            o = close
            close = close + 0.05
            eng.ingest_closed_5m(ts, o, close + 0.3, close - 0.4, close)
        assert len(eng.m5) == 800

    def test_deque_lookback_2880_keeps_900(self):
        eng = IncrementalStructureEngine(m5_max=2880)
        assert eng.m5.maxlen == 2880
        assert eng.m15.maxlen == 960
        assert eng.h1.maxlen == 240
        start = pd.Timestamp("2026-01-15 00:00:00")
        close = 2000.0
        for i in range(900):
            ts = start + pd.Timedelta(minutes=5 * i)
            o = close
            close = close + 0.05
            eng.ingest_closed_5m(ts, o, close + 0.3, close - 0.4, close)
        assert len(eng.m5) == 900
        eng.reset()
        assert eng.m5.maxlen == 2880

    def test_runtime_default_ls_m5_max_is_800(self):
        from tradingagents.live.runtime.asset_state import AssetRuntime

        rt = AssetRuntime("XAUUSD", asset_class="gold")
        assert rt.ls_m5_max == 800


@pytest.mark.unit
class TestTPProfiles:
    def test_tp2_ltf_profile_does_not_enforce_1h(self):
        p = ParameterManager(profile="fundednext_tp_mr_ltf").load("gold", symbol="XAUUSD")
        tp = p["strategies"]["trend_pullback"]
        assert tp["require_htf_ltf_aligned"] is False
        assert tp["require_ltf_aligned"] is True
        assert p["strategies"]["range_mean_reversion"]["reject_below"] == 55

    def test_be_and_trail_stay_locked(self):
        from tradingagents.live.config import (
            PROP_BREAKEVEN_MFE_R,
            PROP_TRAIL_ACTIVATE_MFE_R,
        )

        assert PROP_BREAKEVEN_MFE_R == 0.5
        assert PROP_TRAIL_ACTIVATE_MFE_R == 1.25


@pytest.mark.unit
class TestOPSWiring:
    def test_funded_news_fail_closed_on_stub(self):
        gate = PropNewsGate(
            calendar_path=ROOT / ".cursor" / "fundingNext" / "news_calendar.json",
            phase="funded",
        )
        ok, reasons, _ = gate.evaluate(symbol="XAUUSD", phase="funded")
        assert ok is False
        assert "prop_news_calendar_stale" in reasons

    def test_challenge_news_allows_stub(self):
        gate = PropNewsGate(
            calendar_path=ROOT / ".cursor" / "fundingNext" / "news_calendar.json",
            phase="challenge",
        )
        ok, reasons, _ = gate.evaluate(symbol="XAUUSD", phase="challenge")
        assert ok is True
        assert reasons == []

    def test_inactivity_warning_at_25_days(self):
        class _Idx:
            _by_id = {
                "a": {
                    "decision": "EXECUTED",
                    "ts": "2026-01-01T00:00:00Z",
                }
            }

        status = inactivity_status(
            _Idx(),
            now=datetime(2026, 1, 27, tzinfo=timezone.utc),
            warn_days=25.0,
            critical_days=30.0,
        )
        assert status["level"] == "warning"


@pytest.mark.unit
class TestLS9CausalAttribution:
    def test_fractal_confirm_is_right_hand_candle(self):
        times = [f"2026-01-15T{10+i:02d}:00:00.000Z" for i in range(7)]
        highs = [1.0, 2.0, 3.0, 10.0, 4.0, 5.0, 6.0]
        lows = [0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0]
        swings = fractal_swings_from_arrays(
            highs, lows, times, n=2, keep=8, timeframe="15m"
        )
        highs_only = [s for s in swings if s.kind == "high"]
        assert highs_only
        pivot = highs_only[0]
        assert pivot.time == times[3]
        assert pivot.confirmed_at == times[5]
        assert pivot.confirm_index == 5
        h1 = fractal_swings_from_arrays(
            highs, lows, times, n=1, keep=8, timeframe="1h"
        )
        h1_high = next(s for s in h1 if s.kind == "high" and s.price == 10.0)
        assert h1_high.time == times[3]
        assert h1_high.confirmed_at == times[4]
        assert h1_high.confirm_index == 4
        pool = LiquidityPool(
            price=pivot.price,
            kind="swing_high",
            tag="internal",
            time=pivot.time,
            confirmed_at=pivot.confirmed_at,
        )
        assert pool_visible_at(pool, times[3]) is False
        assert pool_visible_at(pool, times[4]) is False
        assert pool_visible_at(pool, times[5]) is True
        too_early = detect_sweep_from_bar(
            high=11.0, low=0.5, close=2.0, bar_ts=times[3], pools=[pool]
        )
        assert too_early.swept is False
        armed = detect_sweep_from_bar(
            high=11.0, low=0.5, close=2.0, bar_ts=times[5], pools=[pool]
        )
        assert armed.swept is True
        assert armed.pool_kind == "swing_high"

    def test_internal_innermost_beats_outer_h1(self):
        ts = "2026-01-15T12:00:00.000Z"
        inner = LiquidityPool(
            price=2000.0, kind="swing_high", tag="internal", confirmed_at=ts
        )
        outer = LiquidityPool(
            price=2008.0, kind="h1_swing_high", tag="external", confirmed_at=ts
        )
        ev = detect_sweep_from_bar(
            high=2010.0, low=1990.0, close=1995.0, bar_ts=ts, pools=[inner, outer]
        )
        assert ev.swept is True
        assert ev.pool_kind == "swing_high"
        assert ev.pool_tag == "internal"
        assert ev.select_reason == "prefer_internal_innermost"
        assert {c["kind"] for c in ev.candidates} == {"swing_high", "h1_swing_high"}
        snap = StructureSnapshot(
            as_of=ts,
            at_poi=True,
            bias_1h="bullish",
            bias_15m="bullish",
            bias_aligned=True,
            sweep=ev,
        )
        annotate_sweep_telemetry(snap, _ls_params())
        inner_c = next(c for c in snap.sweep.candidates if c["kind"] == "swing_high")
        outer_c = next(c for c in snap.sweep.candidates if c["kind"] == "h1_swing_high")
        assert inner_c["selected"] is True
        assert outer_c["selected"] is False
        assert inner_c["suppressed_by_outer"] is False
        assert snap.sweep.internal_suppressed is False

    def test_min_excess_among_externals_when_no_internal(self):
        ts = "2026-01-15T12:00:00.000Z"
        h1 = LiquidityPool(
            price=2008.0, kind="h1_swing_high", tag="external", confirmed_at=ts
        )
        pdh = LiquidityPool(
            price=2009.0, kind="pdh", tag="external", confirmed_at=ts
        )
        ev = detect_sweep_from_bar(
            high=2010.0, low=1990.0, close=1995.0, bar_ts=ts, pools=[h1, pdh]
        )
        assert ev.pool_kind == "pdh"
        assert ev.select_reason == "min_wick_excess"

    def test_innermost_internal_is_max_excess(self):
        ts = "2026-01-15T12:00:00.000Z"
        near = LiquidityPool(
            price=2000.0, kind="swing_high", tag="internal", confirmed_at=ts
        )
        farther = LiquidityPool(
            price=2005.0, kind="equal_high", tag="internal", confirmed_at=ts
        )
        outer = LiquidityPool(
            price=2008.0, kind="h1_swing_high", tag="external", confirmed_at=ts
        )
        ev = detect_sweep_from_bar(
            high=2010.0, low=1990.0, close=1995.0, bar_ts=ts, pools=[outer, farther, near]
        )
        assert ev.pool_kind == "swing_high"
        assert ev.pool_price == 2000.0
        assert ev.select_reason == "prefer_internal_innermost"

    def test_ledger_row_carries_direct_setup_fields(self):
        cand = _cand(
            diagnostics={
                "setup_id": "Long:pdl:t1",
                "family": "external_reversal",
                "sweep_pool_id": "pdl:1990:t0",
                "sweep_kind": "pdl",
                "sweep_pool_tag": "external",
                "sweep_as_of": "t0",
                "mss_as_of": "t1",
                "target_kind": "pdh",
                "target_policy": "first_external_min_rr",
                "geometry_ready": False,
                "geometry_fail_reason": "mss_not_after_sweep",
            }
        )
        row = build_ledger_row(
            symbol="XAUUSD",
            candidate=cand,
            regime="trend_up__vol_high",
            features={"close": 2000.0, "family_code": 2.0, "geometry_ready": 0.0, "extension_atr": 0.2},
            decision="EXECUTED",
            size=1.0,
            ts="2026-01-15T12:00:00.000Z",
        )
        assert row.setup_id == "Long:pdl:t1"
        assert row.family == "external_reversal"
        assert row.sweep_kind == "pdl"
        assert row.sweep_pool_id == "pdl:1990:t0"
        assert row.target_kind == "pdh"
        assert row.geometry_ready == "false"
        assert row.geometry_fail_reason == "mss_not_after_sweep"
        assert row.features.get("family_code") == 2.0
        assert row.features.get("geometry_ready") == 0.0
        assert "setup_id" not in row.features

    def test_analyzer_uses_feature_codes_not_nearest_retrace(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls9-attr"
        run.mkdir()
        occ = [
            {
                "event": "ls_setup",
                "phase": "RETRACE",
                "setup_id": "Long:swing_low:t1",
                "family": "continuation",
                "as_of": "2026-01-15T12:00:00.000Z",
                "session": "london",
            },
            {
                "event": "ls_setup",
                "phase": "RETRACE",
                "setup_id": "Short:h1_swing_high:t1",
                "family": "external_reversal",
                "as_of": "2026-01-15T12:00:00.000Z",
                "session": "london",
            },
        ]
        (run / "ls_occurrences.jsonl").write_text(
            "\n".join(json.dumps(r) for r in occ) + "\n", encoding="utf-8"
        )
        rows = [
            {
                "strategy": "liquidity_sweep",
                "decision": "EXECUTED",
                "pnl_r": 1.0,
                "ts": "2026-01-15T12:15:00.000Z",
                "side": "LONG",
                "regime": "trend_up__vol_high",
                "rr": 1.8,
                "mae_r": 0.2,
                "mfe_r": 1.5,
                "entry": 2000.0,
                "stop_loss": 1990.0,
                "features": json.dumps({"family_code": 1.0, "sweep_kind_code": 12.0, "bars_in_zone": 2.0}),
            },
            {
                "strategy": "liquidity_sweep",
                "decision": "EXECUTED",
                "pnl_r": -1.0,
                "ts": "2026-01-15T12:15:00.000Z",
                "side": "SHORT",
                "regime": "trend_up__vol_high",
                "rr": 2.0,
                "mae_r": 0.4,
                "mfe_r": 0.2,
                "entry": 2000.0,
                "stop_loss": 2010.0,
                "features": json.dumps({"family_code": 2.0, "sweep_kind_code": 9.0, "bars_in_zone": 1.0}),
            },
        ]
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        import inspect

        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        src = inspect.getsource(mod.analyze)
        assert "_nearest_retrace" not in src
        out = mod.analyze("bt-ls9-attr")
        assert out["outcome_by_family"]["continuation"]["n"] == 1
        assert out["outcome_by_family"]["external_reversal"]["n"] == 1
        assert out["outcome_by_kind"]["swing_low"]["n"] == 1
        assert out["outcome_by_kind"]["h1_swing_high"]["n"] == 1
        assert out["attribution_mode"].get("feature_code") == 2
        assert out["ls10_hypothesis"]["variable"] == "sweep_selection_prefer_internal"

    def test_analyzer_ls11_lookback_advances_next_variable(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls11-attr"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_sweep_scan",
                    "select_reason": "prefer_internal_innermost",
                    "as_of": "2026-01-15T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "run_config.json").write_text(
            json.dumps({"lookback": 2880}), encoding="utf-8"
        )
        pd.DataFrame(
            columns=["strategy", "decision", "pnl_r", "ts"]
        ).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls11-attr")
        assert out["ls10_hypothesis"]["variable"] == "continuation_without_at_poi"
        assert out["ls10_hypothesis"]["lookback"] == 2880
        assert "do not run LS12" in out["ls10_hypothesis"]["rationale"]


def _internal_sell_snap(
    *,
    as_of: str,
    at_poi: bool,
    bias_aligned: bool,
    bias_1h: str,
    bias_15m: str,
) -> StructureSnapshot:
    ev = SweepEvent(
        swept=True,
        side="sell",
        pool_price=1990.0,
        pool_kind="swing_low",
        pool_id="swing_low:1990.0:t0",
        pool_tag="internal",
        select_reason="prefer_internal_innermost",
        high=2000.0,
        low=1988.0,
        close=1995.0,
        candidates=[
            {
                "kind": "swing_low",
                "tag": "internal",
                "selected": True,
                "side": "sell",
            }
        ],
    )
    return StructureSnapshot(
        as_of=as_of,
        at_poi=at_poi,
        bias_aligned=bias_aligned,
        bias_1h=bias_1h,
        bias_15m=bias_15m,
        atr_15m=10.0,
        sweep=ev,
        bar_close=1995.0,
        bar_high=2000.0,
        bar_low=1988.0,
    )


@pytest.mark.unit
class TestLS12BiasShadow:
    def test_bias_failed_internal_is_shadow_not_armed(self):
        snap = _internal_sell_snap(
            as_of="t1",
            at_poi=True,
            bias_aligned=False,
            bias_1h="bearish",
            bias_15m="bearish",
        )
        st, evs = advance_setup(None, snap, _ls_params(), only_direction="Long")
        assert st.phase == PHASE_IDLE
        shadows = [e for e in evs if e.get("event") == "ls_internal_bias_shadow"]
        assert len(shadows) == 1
        assert shadows[0]["reason"] == "require_bias_aligned"
        assert shadows[0]["sweep_kind"] == "swing_low"
        assert not any(e.get("event") == "ls_setup" and e.get("phase") == PHASE_SWEPT for e in evs)

    def test_same_internal_sweep_shadows_once(self):
        snap = _internal_sell_snap(
            as_of="t1",
            at_poi=True,
            bias_aligned=False,
            bias_1h="bearish",
            bias_15m="bearish",
        )
        st, evs1 = advance_setup(None, snap, _ls_params(), only_direction="Long")
        snap2 = _internal_sell_snap(
            as_of="t2",
            at_poi=True,
            bias_aligned=False,
            bias_1h="bearish",
            bias_15m="bearish",
        )
        st, evs2 = advance_setup(st, snap2, _ls_params(), only_direction="Long")
        assert st.phase == PHASE_IDLE
        assert len([e for e in evs1 if e.get("event") == "ls_internal_bias_shadow"]) == 1
        assert [e for e in evs2 if e.get("event") == "ls_internal_bias_shadow"] == []

    def test_aligned_internal_still_arms_when_family_shadow(self):
        params = deepcopy(_ls_params())
        params["strategies"]["liquidity_sweep"]["family_mode"] = "shadow"
        snap = _internal_sell_snap(
            as_of="t1",
            at_poi=True,
            bias_aligned=True,
            bias_1h="bullish",
            bias_15m="bullish",
        )
        st, evs = advance_setup(None, snap, params, only_direction="Long")
        assert st.phase == PHASE_SWEPT
        assert st.family == "continuation"
        assert any(e.get("event") == "ls_aggressive_shadow" for e in evs)
        assert not any(e.get("event") == "ls_internal_bias_shadow" for e in evs)

    def test_family_gate_blocks_aligned_internal(self):
        snap = _internal_sell_snap(
            as_of="t1",
            at_poi=True,
            bias_aligned=True,
            bias_1h="bullish",
            bias_15m="bullish",
        )
        st, evs = advance_setup(None, snap, _ls_params(), only_direction="Long")
        assert st.phase == PHASE_IDLE
        assert not any(e.get("event") == "ls_setup" and e.get("phase") == PHASE_SWEPT for e in evs)
        assert not any(e.get("event") == "ls_aggressive_shadow" for e in evs)

    def test_external_still_arms_without_bias(self):
        ev = SweepEvent(
            swept=True,
            side="sell",
            pool_price=1990.0,
            pool_kind="h1_swing_low",
            pool_id="h1_swing_low:1990.0:t0",
            pool_tag="external",
            select_reason="min_wick_excess",
            high=2000.0,
            low=1988.0,
            close=1995.0,
        )
        snap = StructureSnapshot(
            as_of="t1",
            at_poi=False,
            bias_aligned=False,
            bias_1h="bearish",
            bias_15m="bearish",
            atr_15m=10.0,
            sweep=ev,
            bar_close=1995.0,
            bar_high=2000.0,
            bar_low=1988.0,
        )
        st, evs = advance_setup(None, snap, _ls_params(), only_direction="Long")
        assert st.phase == PHASE_SWEPT
        assert st.family == "external_reversal"
        assert not any(e.get("event") == "ls_internal_bias_shadow" for e in evs)

    def test_analyzer_bias_shadow_holds_ls10(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls12-attr"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_internal_bias_shadow",
                    "reason": "require_bias_aligned",
                    "sweep_kind": "swing_low",
                    "as_of": "2026-01-15T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "run_config.json").write_text(json.dumps({"lookback": 800}), encoding="utf-8")
        pd.DataFrame(columns=["strategy", "decision", "pnl_r", "ts"]).to_csv(
            run / "trades.csv", index=False
        )
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls12-attr")
        assert out["n_internal_bias_shadow"] == 1
        assert out["ls10_hypothesis"]["variable"] == "hold_ls10_lookback_800"
        assert out["ls10_hypothesis"]["n_bias_shadow"] == 1
        assert out["ls14_hypothesis"] is None


def _external_long_snap(
    *,
    as_of: str,
    mss: bool = False,
    mss_side: str = "none",
    closed_through: bool = False,
    low: float = 1988.0,
) -> StructureSnapshot:
    ev = SweepEvent(
        swept=True,
        side="sell",
        pool_price=1990.0,
        pool_kind="h1_swing_low",
        pool_id="h1_swing_low:1990.0:t0",
        pool_tag="external",
        select_reason="min_wick_excess",
        high=2000.0,
        low=low,
        close=1995.0,
    )
    return StructureSnapshot(
        as_of=as_of,
        at_poi=False,
        bias_aligned=False,
        bias_1h="bearish",
        bias_15m="bearish",
        atr_15m=10.0,
        sweep=ev,
        bar_close=1995.0,
        bar_high=2000.0,
        bar_low=low,
        mss=mss,
        mss_side=mss_side,
        mss_level=1992.0 if mss else None,
        displacement=DisplacementStats(closed_through_opposing=closed_through),
    )


@pytest.mark.unit
class TestLS14Geometry:
    def test_mss_not_later_is_not_ready(self):
        same = evaluate_reversal_geometry(
            family="external_reversal",
            sweep_side="sell",
            sweep_as_of="2026-01-15T12:05:00.000Z",
            mss_as_of="2026-01-15T12:05:00.000Z",
            mss_side="bullish",
            extension=2.0,
            atr=10.0,
        )
        assert same.geometry_ready is False
        assert same.fail_reason == "mss_not_after_sweep"
        earlier = evaluate_reversal_geometry(
            family="external_reversal",
            sweep_side="sell",
            sweep_as_of="2026-01-15T12:05:00.000Z",
            mss_as_of="2026-01-15T12:00:00.000Z",
            mss_side="bullish",
            extension=2.0,
            atr=10.0,
        )
        assert earlier.geometry_ready is False
        assert earlier.fail_reason == "mss_not_after_sweep"

    def test_later_opposing_mss_with_extension_is_ready(self):
        geo = evaluate_reversal_geometry(
            family="external_reversal",
            sweep_side="sell",
            sweep_as_of="2026-01-15T12:00:00.000Z",
            mss_as_of="2026-01-15T12:05:00.000Z",
            mss_side="bullish",
            extension=2.0,
            atr=10.0,
        )
        assert geo.geometry_ready is True
        assert geo.fail_reason == ""
        assert geo.extension_atr == pytest.approx(0.2)

    def test_continuation_is_not_geometry_ready(self):
        geo = evaluate_reversal_geometry(
            family="continuation",
            sweep_side="sell",
            sweep_as_of="2026-01-15T12:00:00.000Z",
            mss_as_of="2026-01-15T12:05:00.000Z",
            mss_side="bullish",
            extension=2.0,
            atr=10.0,
        )
        assert geo.geometry_ready is False
        assert geo.fail_reason == "not_external"

    def test_mss_not_opposing_is_not_ready(self):
        geo = evaluate_reversal_geometry(
            family="external_reversal",
            sweep_side="sell",
            sweep_as_of="2026-01-15T12:00:00.000Z",
            mss_as_of="2026-01-15T12:05:00.000Z",
            mss_side="bearish",
            extension=2.0,
            atr=10.0,
        )
        assert geo.geometry_ready is False
        assert geo.fail_reason == "mss_not_opposing"

    def test_same_bar_mss_journals_not_ready_and_keeps_family(self):
        ts = "2026-01-15T12:00:00.000Z"
        snap = _external_long_snap(as_of=ts, mss=True, mss_side="bullish")
        st, evs = advance_setup(None, snap, _ls_params(), only_direction="Long")
        assert st.family == "external_reversal"
        assert classify_ls_family(st.sweep_kind) == "external_reversal"
        assert st.phase == PHASE_DISPLACEMENT
        assert st.last_reason == "geometry_wait"
        assert st.geometry_ready is False
        assert st.geometry_fail_reason == "mss_not_after_sweep"
        geos = [e for e in evs if e.get("event") == "ls_geometry"]
        assert len(geos) == 1
        assert geos[0]["geometry_ready"] is False
        assert geos[0]["sweep_as_of"] == ts
        assert geos[0]["mss_as_of"] == ts
        assert geos[0]["note"] == "require_geometry_ready"

    def test_shadow_same_bar_mss_still_reaches_zone(self):
        ts = "2026-01-15T12:00:00.000Z"
        params = deepcopy(_ls_params())
        params["strategies"]["liquidity_sweep"]["require_geometry_ready"] = False
        snap = _external_long_snap(as_of=ts, mss=True, mss_side="bullish")
        st, evs = advance_setup(None, snap, params, only_direction="Long")
        assert st.phase == PHASE_ZONE
        assert st.geometry_ready is False
        geos = [e for e in evs if e.get("event") == "ls_geometry"]
        assert len(geos) == 1
        assert geos[0]["note"] == "counterfactual_not_a_gate"

    def test_require_geometry_later_mss_promotes(self):
        sweep_ts = "2026-01-15T12:00:00.000Z"
        wait_ts = "2026-01-15T12:05:00.000Z"
        mss_ts = "2026-01-15T12:10:00.000Z"
        params = _ls_params()
        st, evs1 = advance_setup(
            None,
            _external_long_snap(as_of=sweep_ts, mss=True, mss_side="bullish"),
            params,
            only_direction="Long",
        )
        assert st.phase == PHASE_DISPLACEMENT
        assert any(e.get("note") == "require_geometry_ready" for e in evs1)
        st, _ = advance_setup(
            st,
            _external_long_snap(as_of=wait_ts, closed_through=True),
            params,
            only_direction="Long",
        )
        assert st.phase == PHASE_DISPLACEMENT
        st, evs3 = advance_setup(
            st,
            _external_long_snap(
                as_of=mss_ts, mss=True, mss_side="bullish", closed_through=True
            ),
            params,
            only_direction="Long",
        )
        assert st.phase == PHASE_ZONE
        assert st.geometry_ready is True
        assert st.sweep_as_of == sweep_ts
        assert st.mss_as_of == mss_ts
        geos = [e for e in evs3 if e.get("event") == "ls_geometry"]
        assert len(geos) == 1
        assert geos[0]["note"] == "geometry_ready"

    def test_later_mss_marks_geometry_ready(self):
        sweep_ts = "2026-01-15T12:00:00.000Z"
        mss_ts = "2026-01-15T12:05:00.000Z"
        st, evs1 = advance_setup(
            None,
            _external_long_snap(as_of=sweep_ts, closed_through=True),
            _ls_params(),
            only_direction="Long",
        )
        assert st.phase == PHASE_DISPLACEMENT
        assert st.geometry_ready is False
        assert not any(e.get("event") == "ls_geometry" for e in evs1)
        st, evs2 = advance_setup(
            st,
            _external_long_snap(
                as_of=mss_ts, mss=True, mss_side="bullish", closed_through=True
            ),
            _ls_params(),
            only_direction="Long",
        )
        assert st.sweep_as_of == sweep_ts
        assert st.mss_as_of == mss_ts
        assert st.geometry_ready is True
        assert st.geometry_fail_reason == ""
        geos = [e for e in evs2 if e.get("event") == "ls_geometry"]
        assert len(geos) == 1
        assert geos[0]["geometry_ready"] is True
        assert geos[0]["mss_side"] == "bullish"

    def test_continuation_later_mss_is_not_ready(self):
        sweep_ts = "2026-01-15T12:00:00.000Z"
        mss_ts = "2026-01-15T12:05:00.000Z"
        snap0 = _internal_sell_snap(
            as_of=sweep_ts,
            at_poi=True,
            bias_aligned=True,
            bias_1h="bullish",
            bias_15m="bullish",
        )
        snap0.displacement = DisplacementStats(closed_through_opposing=True)
        params = deepcopy(_ls_params())
        params["strategies"]["liquidity_sweep"]["family_mode"] = "shadow"
        st, _ = advance_setup(None, snap0, params, only_direction="Long")
        assert st.phase == PHASE_DISPLACEMENT
        assert st.family == "continuation"
        snap1 = _internal_sell_snap(
            as_of=mss_ts,
            at_poi=True,
            bias_aligned=True,
            bias_1h="bullish",
            bias_15m="bullish",
        )
        snap1.mss = True
        snap1.mss_side = "bullish"
        snap1.displacement = DisplacementStats(closed_through_opposing=True)
        st, evs = advance_setup(st, snap1, params, only_direction="Long")
        assert st.family == "continuation"
        assert st.geometry_ready is False
        assert st.geometry_fail_reason == "not_external"
        geos = [e for e in evs if e.get("event") == "ls_geometry"]
        assert len(geos) == 1
        assert geos[0]["geometry_ready"] is False

    def test_false_geometry_does_not_suppress_candidate(self):
        st = SetupState(
            phase=PHASE_RETRACE,
            direction="Long",
            setup_id="Long:pdl:t1",
            family="external_reversal",
            sweep_extreme=1985.0,
            sweep_pool=1990.0,
            sweep_kind="pdl",
            atr=10.0,
            zone_top=1998.0,
            zone_bottom=1992.0,
            bars_in_zone=1,
            geometry_ready=False,
            geometry_fail_reason="mss_not_after_sweep",
            extension=5.0,
            extension_atr=0.5,
        )
        struct = {
            "bar_close": 1995.0,
            "atr_15m": 10.0,
            "pools": [{"price": 2050.0, "kind": "pdh", "tag": "external"}],
            "bias_aligned": True,
            "displacement": {},
            "at_poi": True,
        }
        ctx = MarketContext(asset="XAUUSD", extras={"structure": struct, "setup": st.to_dict()})
        feat = FeatureSnapshot(
            timeframe=Timeframe.M15, as_of="t1", values={"close": 1995.0, "atr": 10.0}
        )
        cand = LiquiditySweepStrategy().generate(feat, ctx, _ls_params())
        assert cand is not None
        assert cand.diagnostics.get("geometry_ready") is False
        assert cand.supporting_features.get("geometry_ready") == 0.0
        assert cand.supporting_features.get("extension_atr") == pytest.approx(0.5)

    def test_analyzer_geometry_holds_without_adequate_halves(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls14-hold"
        run.mkdir()
        occ = [
            {
                "event": "ls_geometry",
                "geometry_ready": False,
                "geometry_fail_reason": "mss_not_after_sweep",
                "family": "external_reversal",
                "as_of": "2026-01-05T12:00:00.000Z",
            }
        ]
        (run / "ls_occurrences.jsonl").write_text(
            "\n".join(json.dumps(r) for r in occ) + "\n", encoding="utf-8"
        )
        rows = [
            {
                "strategy": "liquidity_sweep",
                "decision": "EXECUTED",
                "pnl_r": 1.0,
                "ts": "2026-01-05T12:00:00.000Z",
                "family": "external_reversal",
                "geometry_ready": "true",
                "features": json.dumps({"geometry_ready": 1.0, "extension_atr": 0.2}),
            },
            {
                "strategy": "liquidity_sweep",
                "decision": "EXECUTED",
                "pnl_r": -1.0,
                "ts": "2026-01-20T12:00:00.000Z",
                "family": "external_reversal",
                "geometry_ready": "false",
                "features": json.dumps({"geometry_ready": 0.0, "extension_atr": 0.1}),
            },
            {
                "strategy": "liquidity_sweep",
                "decision": "EXECUTED",
                "pnl_r": 0.5,
                "ts": "2026-01-21T12:00:00.000Z",
                "family": "continuation",
                "geometry_ready": "false",
                "features": json.dumps({"family_code": 1.0}),
            },
        ]
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls14-hold")
        assert out["n_ls_geometry"] == 1
        assert out["outcome_by_geometry"]["confirmed"]["n"] == 1
        assert out["outcome_by_geometry"]["rejected"]["n"] == 1
        assert "continuation" not in out["outcome_by_geometry"]
        assert out["ls14_hypothesis"]["variable"] == "hold_ls10_do_not_enforce_geometry"
        assert out["ls14_hypothesis"]["adequate_n"] is False

    def test_analyzer_geometry_recommends_family_gate_when_halves_clear(
        self, tmp_path, monkeypatch
    ):
        run = tmp_path / "bt-ls14-gate"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_geometry",
                    "geometry_ready": True,
                    "family": "external_reversal",
                    "as_of": "2026-01-01T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rows = []
        for i in range(1, 21):
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": 0.2,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "family": "external_reversal",
                    "geometry_ready": "true",
                    "features": json.dumps({"geometry_ready": 1.0, "extension_atr": 0.3}),
                }
            )
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls14-gate")
        assert out["outcome_by_geometry_half"]["confirmed"]["early"]["n"] == 10
        assert out["outcome_by_geometry_half"]["confirmed"]["late"]["n"] == 10
        assert out["ls14_hypothesis"]["variable"] == "family_gate_external_reversal"
        assert out["ls14_hypothesis"]["adequate_n"] is True

    def test_analyzer_ls15_family_mode_advances_next_variable(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls15-gate"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_geometry",
                    "geometry_ready": True,
                    "family": "external_reversal",
                    "as_of": "2026-01-01T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "run_config.json").write_text(
            json.dumps(
                {
                    "lookback": 800,
                    "resolved_params": {
                        "XAUUSD": {
                            "strategies": {
                                "liquidity_sweep": {"family_mode": "external_reversal"}
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        rows = []
        for i in range(1, 21):
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": 0.2,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "family": "external_reversal",
                    "geometry_ready": "true",
                    "features": json.dumps({"geometry_ready": 1.0, "extension_atr": 0.3}),
                }
            )
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls15-gate")
        assert out["ls14_hypothesis"]["variable"] == "target_policy_nearest_vs_first_external"
        assert out["ls14_hypothesis"]["family_mode"] == "external_reversal"

    def test_analyzer_ls16_nearest_internal_holds_compare(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls16-near"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_geometry",
                    "geometry_ready": True,
                    "family": "external_reversal",
                    "as_of": "2026-01-01T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "run_config.json").write_text(
            json.dumps(
                {
                    "lookback": 800,
                    "resolved_params": {
                        "XAUUSD": {
                            "strategies": {
                                "liquidity_sweep": {
                                    "family_mode": "external_reversal",
                                    "target_policy": "nearest_internal",
                                }
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        rows = []
        for i in range(1, 21):
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": 0.2,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "family": "external_reversal",
                    "geometry_ready": "true",
                    "features": json.dumps({"geometry_ready": 1.0}),
                }
            )
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls16-near")
        assert out["ls14_hypothesis"]["variable"] == "geometry_wait_later_mss"
        assert out["ls14_hypothesis"]["target_policy"] == "nearest_internal"
        assert out["ls14_hypothesis"]["require_geometry_ready"] is False
        assert out["ls17_hypothesis"]["variable"] == "hold_no_session_or_regime_gate"
        assert out["ls17_hypothesis"]["next_cycle"]["id"] == "ls_geo"

    def test_analyzer_ls_geo_require_flag_advances_ls18(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls17-geo"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text(
            json.dumps(
                {
                    "event": "ls_geometry",
                    "geometry_ready": True,
                    "family": "external_reversal",
                    "as_of": "2026-01-01T12:00:00.000Z",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (run / "run_config.json").write_text(
            json.dumps(
                {
                    "lookback": 800,
                    "resolved_params": {
                        "XAUUSD": {
                            "strategies": {
                                "liquidity_sweep": {
                                    "family_mode": "external_reversal",
                                    "target_policy": "nearest_internal",
                                    "require_geometry_ready": True,
                                }
                            }
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        rows = []
        for i in range(1, 21):
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": 0.2,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "family": "external_reversal",
                    "geometry_ready": "true",
                    "features": json.dumps({"geometry_ready": 1.0}),
                }
            )
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls17-geo")
        assert out["ls14_hypothesis"]["variable"] == "lifecycle_exit_study_ls18"
        assert out["ls14_hypothesis"]["require_geometry_ready"] is True
        assert out["ls18_hypothesis"]["variable"] == "hold_locked_be_trail"
        assert out["ls18_hypothesis"]["decision"] == "hold"

    def test_ls17_hypothesis_holds_when_london_reverses(self):
        mod = _load_script("analyze_ls_research.py")
        pos = {"n": 12, "exp": 0.2, "pf": 1.5}
        late_neg = {"n": 12, "exp": -0.2, "pf": 0.8}
        out = mod._ls17_hypothesis(
            session_halves={
                "asia": {"early": pos, "late": pos},
                "london": {"early": pos, "late": late_neg},
            },
            regime_halves={},
        )
        assert out["decision"] == "hold"
        assert out["variable"] == "hold_no_session_or_regime_gate"
        assert "session:london" in out["reverses"]
        assert out["next_cycle"]["id"] == "ls_geo"
        assert "ls17" in out["next_cycle"]["not"]
        assert "ls18_exits" in out["next_cycle"]["not"]

    def test_ls17_hypothesis_blocks_single_both_neg_session(self):
        mod = _load_script("analyze_ls_research.py")
        neg = {"n": 12, "exp": -0.3, "pf": 0.5}
        out = mod._ls17_hypothesis(
            session_halves={"london": {"early": neg, "late": neg}},
            regime_halves={},
        )
        assert out["variable"] == "block_session_london"
        assert out["decision"] == "block"

    def test_ls17_hypothesis_holds_undersized_regime(self):
        """trend_up__vol_high both-neg at n=3 is not a freeze (LS16 pattern)."""
        mod = _load_script("analyze_ls_research.py")
        tiny = {"n": 3, "exp": -0.3, "pf": 0.4}
        out = mod._ls17_hypothesis(
            session_halves={},
            regime_halves={"trend_up__vol_high": {"early": tiny, "late": tiny}},
        )
        assert out["variable"] == "hold_no_session_or_regime_gate"
        assert out["both_neg"] == []

    def test_analyzer_ls17_session_halves(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls17-sess"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text("", encoding="utf-8")
        rows = []
        for i in range(1, 25):
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": 0.2 if i <= 12 else -0.1,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "session": "asia" if i <= 12 else "london",
                    "regime": "trend_up__vol_normal",
                    "family": "external_reversal",
                }
            )
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls17-sess")
        assert out["outcome_by_session_half"]["asia"]["early"]["n"] >= 1
        assert out["outcome_by_session_half"]["london"]["late"]["n"] >= 1
        assert out["ls17_hypothesis"]["variable"] == "hold_no_session_or_regime_gate"


class TestLS18Lifecycle:
    def test_ls18_hypothesis_holds_when_timeout_scarce(self):
        mod = _load_script("analyze_ls_research.py")
        out = mod._ls18_hypothesis(
            by_outcome={"TP": {"n": 18, "exp": 1.76, "pf": 99.0}, "TIMEOUT": {"n": 4, "exp": 0.1, "pf": 1.2}},
            never_be={"n": 19, "exp": -0.8, "pf": 0.1},
            be_then_lose={"n": 14, "exp": -0.05, "pf": 0.9},
            trail_scratch={"n": 3, "exp": 0.03, "pf": 1.1},
            timeout={"n": 4, "exp": 0.098, "pf": 1.2},
            timeout_halves={
                "early": {"n": 2, "exp": 0.1, "pf": 1.0},
                "late": {"n": 2, "exp": 0.09, "pf": 1.0},
            },
        )
        assert out["decision"] == "hold"
        assert out["variable"] == "hold_locked_be_trail"
        assert out["locked"]["breakeven_mfe_r"] == 0.5
        assert out["locked"]["trail_activate_mfe_r"] == 1.25
        assert out["next_cycle"]["id"] == "ops1_soak"
        assert "copy_ls_into_challenge" in out["next_cycle"]["not"]

    def test_ls18_hypothesis_notes_timeout_when_both_halves_negative(self):
        mod = _load_script("analyze_ls_research.py")
        neg = {"n": 12, "exp": -0.2, "pf": 0.4}
        out = mod._ls18_hypothesis(
            by_outcome={"TIMEOUT": {"n": 24, "exp": -0.2, "pf": 0.5}},
            never_be={"n": 0, "exp": None, "pf": None},
            be_then_lose={"n": 0, "exp": None, "pf": None},
            trail_scratch={"n": 0, "exp": None, "pf": None},
            timeout={"n": 24, "exp": -0.2, "pf": 0.5},
            timeout_halves={"early": neg, "late": neg},
        )
        assert out["variable"] == "hold_locked_exits_timeout_note"
        assert out["decision"] == "hold"

    def test_analyzer_ls18_exit_and_bars_sections(self, tmp_path, monkeypatch):
        run = tmp_path / "bt-ls18-exits"
        run.mkdir()
        (run / "ls_occurrences.jsonl").write_text("", encoding="utf-8")
        rows = []
        for i in range(1, 25):
            if i <= 8:
                outcome, pnl, mfe, held = "SL", -1.0, 0.3, 8
            elif i <= 14:
                outcome, pnl, mfe, held = "TP", 1.8, 2.0, 20
            elif i <= 18:
                outcome, pnl, mfe, held = "TRAIL", 0.6, 1.5, 30
            elif i <= 22:
                outcome, pnl, mfe, held = "TIMEOUT", 0.1, 0.4, 96
            else:
                outcome, pnl, mfe, held = "WEEKEND_FLAT", 0.4, 0.8, 50
            rows.append(
                {
                    "strategy": "liquidity_sweep",
                    "decision": "EXECUTED",
                    "pnl_r": pnl,
                    "ts": f"2026-01-{i:02d}T12:00:00.000Z",
                    "session": "london",
                    "family": "external_reversal",
                    "outcome": outcome,
                    "mfe_r": mfe,
                    "bars_held": held,
                }
            )
        # BE-then-lose: reached 0.5R then finished red.
        rows[0]["mfe_r"] = 0.7
        rows[0]["pnl_r"] = -0.2
        # Trail scratch: armed trail then finished under 0.5R.
        rows[14]["mfe_r"] = 1.4
        rows[14]["pnl_r"] = 0.2
        pd.DataFrame(rows).to_csv(run / "trades.csv", index=False)
        mod = _load_script("analyze_ls_research.py")
        monkeypatch.setattr(mod, "BT", tmp_path)
        out = mod.analyze("bt-ls18-exits")
        assert out["outcome_by_exit"]["SL"]["n"] == 8
        assert out["outcome_by_exit"]["TP"]["n"] == 6
        assert out["outcome_by_exit"]["TRAIL"]["n"] == 4
        assert out["outcome_by_exit"]["TIMEOUT"]["n"] == 4
        assert out["never_be"]["n"] >= 7
        assert out["be_then_lose"]["n"] >= 1
        assert out["trail_scratch"]["n"] >= 1
        assert out["timeout"]["n"] == 4
        assert "[0,12.0)" in out["outcome_by_bars_held"]
        assert ">=96" in out["outcome_by_bars_held"]
        assert out["ls18_hypothesis"]["variable"] == "hold_locked_be_trail"


@pytest.mark.unit
def test_ls1_terminal_reason_last_write_wins(tmp_path, monkeypatch):
    run = tmp_path / "bt-ls1"
    run.mkdir()
    rows = [
        {"event": "ls_setup", "phase": "RETRACE", "setup_id": "A", "family": "continuation"},
        {"event": "ls_eval", "setup_id": "A", "reason": "no_target"},
        {"event": "ls_eval", "setup_id": "A", "reason": "emitted"},
    ]
    (run / "ls_occurrences.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    mod = _load_script("analyze_ls_research.py")
    monkeypatch.setattr(mod, "BT", tmp_path)
    out = mod.analyze("bt-ls1")
    assert out["n_unique_retraces"] == 1
    assert out["terminal_reason_by_setup"] == {"emitted": 1}
    assert out["family_at_retrace"] == {"continuation": 1}


@pytest.mark.unit
def test_verify_ls_cycle1_checklist():
    _load_script("verify_ls_cycle1.py").main()


@pytest.mark.unit
def test_verify_ls_cycle2_checklist():
    _load_script("verify_ls_cycle2.py").main()


@pytest.mark.unit
def test_verify_trail_parity_checklist():
    assert _load_script("verify_trail_parity.py").main() == 0
