#!/usr/bin/env python3
"""Verify Live+BT trail parity checklist (offline / mock)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.exchange.mt5 import MT5ExchangeAdapter
from tradingagents.live.runtime.asset_state import AssetRuntime, OpenPosition
from tradingagents.live.runtime.position_service import PositionManagementService
from tradingagents.quant.types import FeatureSnapshot, Timeframe


def _pos(**kwargs) -> OpenPosition:
    defaults = dict(
        position_id="t1",
        asset="XAUUSD",
        direction="long",
        entry=2000.0,
        stop_loss=1990.0,
        take_profit=2030.0,
        size=1.0,
        strategy_name="test",
        opened_at="2026-08-05T00:00:00+00:00",
    )
    defaults.update(kwargs)
    return OpenPosition(**defaults)


def check_count_bar() -> None:
    rt = AssetRuntime(asset="XAUUSD", asset_class="commodities")
    rt.positions = [_pos()]
    svc = PositionManagementService({"XAUUSD": rt})
    for _ in range(10):
        svc.manage(rt, 2005.0, count_bar=False)
    assert rt.positions[0].bars_held_5m == 0, "ticks must not inflate bars_held"
    svc.manage(rt, 2005.0, count_bar=True)
    assert rt.positions[0].bars_held_5m == 1, "M5 close must credit one bar"
    print("PASS count_bar: ticks=0 credit, close=+1")


def check_ohlc_one_bar() -> None:
    rt = AssetRuntime(asset="XAUUSD", asset_class="commodities")
    rt.positions = [_pos()]
    # Disable BE so a mild H/L path does not flatten at entry.
    svc = PositionManagementService({"XAUUSD": rt}, breakeven_mfe_r=0.0)
    svc.manage_bar_ohlc(rt, 2000.0, 2005.0, 1995.0, 2002.0)
    assert rt.positions, "should still be open"
    assert rt.positions[0].bars_held_5m == 1, "OHLC walk credits once"
    print("PASS manage_bar_ohlc: bars_held=1 after O-H-L-C")


def check_trail_between_closes() -> None:
    rt = AssetRuntime(asset="XAUUSD", asset_class="commodities")
    pos = _pos(entry=100.0, stop_loss=90.0, take_profit=130.0)
    rt.positions = [pos]
    updates: list[float] = []
    svc = PositionManagementService(
        {"XAUUSD": rt},
        trail_activate_mfe_r=0.5,
        trail_atr_mult=1.0,
        breakeven_mfe_r=0.25,
    )
    svc.on_stop_updated = lambda p, sl: updates.append(float(sl))
    rt.set_features(
        Timeframe.M5,
        FeatureSnapshot(
            timeframe=Timeframe.M5,
            as_of="2026-08-05T00:00:00+00:00",
            values={"atr": 2.0},
        ),
    )
    svc.manage(rt, 110.0, count_bar=False)  # +1.0R MFE
    assert updates, f"expected trail SL update on tick, got {updates}"
    assert pos.bars_held_5m == 0
    print(f"PASS tick trail: SL updates={updates} bars_held={pos.bars_held_5m}")


def check_prop_no_tp() -> None:
    ad = MT5ExchangeAdapter(mock=True, require_sl=True)
    r = ad.place_order(
        "XAUUSD",
        side="BUY",
        quantity=0.01,
        stop_loss=1990.0,
        take_profit=None,
    )
    assert not r.ok and "prop_no_tp" in (r.error or ""), r
    r2 = ad.place_order(
        "XAUUSD",
        side="BUY",
        quantity=0.01,
        stop_loss=1990.0,
        take_profit=2010.0,
    )
    assert r2.ok, r2
    r3 = ad.modify_position_sl_tp(
        "XAUUSD", stop_loss=1995.0, take_profit=2010.0, ticket="1"
    )
    assert r3.ok and r3.status == "MODIFIED", r3
    print("PASS prop_no_tp + mock modify_sl")


def check_soak_analyzer() -> None:
    import scripts.analyze_prop_soak as aps

    assert hasattr(aps, "main")
    print("PASS soak analyzer import")


def main() -> int:
    check_count_bar()
    check_ohlc_one_bar()
    check_trail_between_closes()
    check_prop_no_tp()
    check_soak_analyzer()
    print("\nALL offline checklist checks PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
