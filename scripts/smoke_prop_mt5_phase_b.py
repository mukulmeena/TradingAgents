#!/usr/bin/env python3
"""Phase B smoke: MT5 open with SL+TP, ratchet SL, flat.

Uses the live MetaTrader5 terminal (FundedNext demo). Keeps size at broker min.
Does NOT wait for strategy signals — exercises the execution/trail modify path.

Usage:
    .\\.venv\\Scripts\\python.exe scripts/smoke_prop_mt5_phase_b.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from tradingagents.exchange.mt5 import MT5ExchangeAdapter, to_mt5_symbol  # noqa: E402


def _fail(msg: str) -> int:
    print(f"FAIL: {msg}")
    return 1


def main() -> int:
    ad = MT5ExchangeAdapter(mock=False, require_sl=True)
    if not ad.connect():
        return _fail("MT5 connect failed — is the FN terminal open and logged in?")

    bal = ad.get_balance()
    print(
        f"connected equity={bal.get('equity')} balance={bal.get('balance')} "
        f"mock={ad.mock}"
    )
    if ad.mock:
        ad.shutdown()
        return _fail("adapter fell into mock mode — MetaTrader5 package/terminal missing")

    # Guard: reject missing TP
    no_tp = ad.place_order(
        "XAUUSD", side="BUY", quantity=1.0, stop_loss=1000.0, take_profit=None
    )
    if no_tp.ok or "prop_no_tp" not in (no_tp.error or ""):
        ad.shutdown()
        return _fail(f"expected prop_no_tp reject, got {no_tp}")
    print("PASS prop_no_tp reject")

    import MetaTrader5 as mt5  # type: ignore

    sym = to_mt5_symbol("XAUUSD")
    mt5.symbol_select(sym, True)
    info = mt5.symbol_info(sym)
    tick = mt5.symbol_info_tick(sym)
    if info is None or tick is None:
        ad.shutdown()
        return _fail(f"no symbol/tick for {sym}")

    ask = float(tick.ask)
    point = float(info.point or 0.01)
    # ~$15 stop / ~$25 target on gold — well clear of min stop level if any
    sl = round(ask - max(15.0, point * 1500), 2)
    tp = round(ask + max(25.0, point * 2500), 2)
    # Min lot via units: contract_size * volume_min
    contract = float(getattr(info, "trade_contract_size", 100) or 100)
    vmin = float(getattr(info, "volume_min", 0.01) or 0.01)
    qty_units = contract * vmin  # → rounds to vmin lots

    print(f"open BUY {sym} ask={ask} sl={sl} tp={tp} qty_units={qty_units} (min lot)")
    opened = ad.place_order(
        "XAUUSD",
        side="BUY",
        quantity=qty_units,
        stop_loss=sl,
        take_profit=tp,
    )
    print(
        f"open ok={opened.ok} status={opened.status} order_id={opened.order_id} "
        f"err={opened.error!r} latency={opened.latency_ms:.0f}ms"
    )
    if not opened.ok:
        ad.shutdown()
        return _fail(f"open failed: {opened.error}")

    time.sleep(0.8)
    positions = ad.get_positions()
    ours = [p for p in positions if str(p.get("symbol", "")).startswith("XAU")]
    if not ours:
        ad.shutdown()
        return _fail("open claimed ok but no XAU position found")
    pos = ours[-1]
    ticket = int(pos["ticket"])
    print(f"position ticket={ticket} sl={pos['sl']} tp={pos['tp']} vol={pos['volume']}")
    if float(pos["sl"]) <= 0 or float(pos["tp"]) <= 0:
        # Still try to flatten
        _flatten(ad, mt5, sym, ticket, pos)
        ad.shutdown()
        return _fail(f"position missing SL/TP: {pos}")
    print("PASS open has SL+TP on broker")

    # Ratchet SL toward entry (still below market for long)
    new_sl = round(min(float(pos["sl"]) + 5.0, ask - 5.0), 2)
    if new_sl <= float(pos["sl"]):
        new_sl = round(float(pos["sl"]) + max(1.0, point * 100), 2)
    mod = ad.modify_position_sl_tp(
        "XAUUSD",
        stop_loss=new_sl,
        take_profit=float(pos["tp"]),
        ticket=ticket,
    )
    print(
        f"modify_sl ok={mod.ok} status={mod.status} err={mod.error!r} "
        f"new_sl={new_sl} latency={mod.latency_ms:.0f}ms"
    )
    time.sleep(0.5)
    positions = ad.get_positions()
    pos2 = next((p for p in positions if int(p["ticket"]) == ticket), None)
    if not mod.ok or pos2 is None:
        _flatten(ad, mt5, sym, ticket, pos)
        ad.shutdown()
        return _fail(f"modify failed or position gone: {mod.error}")
    print(f"after modify sl={pos2['sl']} (was {pos['sl']})")
    if abs(float(pos2["sl"]) - new_sl) > 0.05:
        _flatten(ad, mt5, sym, ticket, pos2)
        ad.shutdown()
        return _fail(f"broker SL did not move to {new_sl}, got {pos2['sl']}")
    print("PASS broker SL ratcheted")

    flat_ok = _flatten(ad, mt5, sym, ticket, pos2)
    ad.shutdown()
    if not flat_ok:
        return _fail("could not flatten — check MT5 for leftover XAU position")
    print("PASS flat")
    print("\nPHASE B SMOKE: PASS")
    return 0


def _flatten(ad: MT5ExchangeAdapter, mt5: object, sym: str, ticket: int, pos: dict) -> bool:
    """Close by opposite market deal on the ticket."""
    import MetaTrader5 as mt5_mod  # type: ignore

    side = "SELL" if str(pos.get("side", "long")).lower() == "long" else "BUY"
    # Close via order_send with POSITION ticket
    tick = mt5_mod.symbol_info_tick(sym)
    if tick is None:
        print("flatten: no tick")
        return False
    order_type = mt5_mod.ORDER_TYPE_SELL if side == "SELL" else mt5_mod.ORDER_TYPE_BUY
    price = float(tick.bid if side == "SELL" else tick.ask)
    req = {
        "action": mt5_mod.TRADE_ACTION_DEAL,
        "symbol": sym,
        "volume": float(pos["volume"]),
        "type": order_type,
        "position": int(ticket),
        "price": price,
        "deviation": 30,
        "magic": 260803,
        "comment": "PhaseB flat",
        "type_time": mt5_mod.ORDER_TIME_GTC,
        "type_filling": mt5_mod.ORDER_FILLING_IOC,
    }
    result = mt5_mod.order_send(req)
    if result is None:
        print("flatten: order_send None", mt5_mod.last_error())
        return False
    ok = result.retcode == mt5_mod.TRADE_RETCODE_DONE
    print(f"flatten ok={ok} retcode={result.retcode} comment={result.comment}")
    time.sleep(0.4)
    left = [p for p in ad.get_positions() if int(p["ticket"]) == ticket]
    return ok and not left


if __name__ == "__main__":
    raise SystemExit(main())
