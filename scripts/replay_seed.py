#!/usr/bin/env python3
"""Replay-seed the trade ledger from historical Binance 5m bars.

Walks closed 5m bars through the SAME SignalGenerationService + ShadowTracker
+ PositionManagementService path used live (memory gates in log-only mode so
they evaluate but never enforce). Writes ledger rows tagged ``source=replay``.

Usage:
    python scripts/replay_seed.py --symbol PAXG-USDT --days 30 --dry-run
    python scripts/replay_seed.py --symbol PAXG-USDT --days 30
    python scripts/replay_seed.py --all --days 14
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.dataflows.symbol_utils import normalize_symbol  # noqa: E402
from tradingagents.ledger.breakers import CircuitBreakers  # noqa: E402
from tradingagents.ledger.gates import MemoryGateEngine  # noqa: E402
from tradingagents.ledger.index import LedgerIndex  # noqa: E402
from tradingagents.ledger.playbook import Playbook  # noqa: E402
from tradingagents.ledger.shadow import ShadowTracker  # noqa: E402
from tradingagents.ledger.writer import TradeLedger  # noqa: E402
from tradingagents.live.config import (  # noqa: E402
    LEDGER_DIR,
    LIVE_UNIVERSE,
    MAX_HOLD_BARS_5M,
    PLAYBOOK_PATH,
    expand_live_universe,
)
from tradingagents.live.runtime.asset_state import AssetRuntime  # noqa: E402
from tradingagents.live.runtime.binance_feed import (  # noqa: E402
    BINANCE_REST,
    OHLCV_COLS,
    to_binance_symbol,
)
from tradingagents.live.runtime.position_service import (  # noqa: E402
    PositionManagementService,
)
from tradingagents.live.runtime.signal_service import SignalGenerationService  # noqa: E402
from tradingagents.quant.data import aggregate_ohlcv, last_candle_time  # noqa: E402
from tradingagents.quant.types import Timeframe  # noqa: E402

logger = logging.getLogger("replay_seed")


def _detect_asset_class(ticker: str) -> str:
    t = ticker.upper()
    if any(x in t for x in ("EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF")):
        return "forex"
    if "PAXG" in t or "XAU" in t:
        return "gold"
    return "crypto"


def fetch_klines_5m_paged(
    symbol: str,
    *,
    days: int,
    page_limit: int = 1000,
) -> pd.DataFrame:
    """Page Binance spot 5m klines covering approximately ``days`` of history."""
    binance_sym = to_binance_symbol(symbol)
    end_ms = int(time.time() * 1000)
    start_ms = end_ms - int(days * 86400 * 1000)
    url = f"{BINANCE_REST}/api/v3/klines"
    records: list[dict[str, Any]] = []
    cursor = start_ms
    while cursor < end_ms:
        resp = requests.get(
            url,
            params={
                "symbol": binance_sym,
                "interval": "5m",
                "startTime": cursor,
                "endTime": end_ms,
                "limit": min(1000, page_limit),
            },
            timeout=30,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not rows:
            break
        for k in rows:
            close_time_ms = int(k[6])
            if close_time_ms > end_ms:
                continue
            records.append(
                {
                    "Date": pd.to_datetime(int(k[0]), unit="ms", utc=True).tz_localize(
                        None
                    ),
                    "Open": float(k[1]),
                    "High": float(k[2]),
                    "Low": float(k[3]),
                    "Close": float(k[4]),
                    "Volume": float(k[5]),
                }
            )
        last_open = int(rows[-1][0])
        next_cursor = last_open + 5 * 60 * 1000
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if len(rows) < page_limit:
            break
        time.sleep(0.05)

    if not records:
        return pd.DataFrame(columns=["Date", *OHLCV_COLS])
    df = pd.DataFrame.from_records(records)
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    if not df.empty and df["Date"].iloc[-1] + pd.Timedelta(minutes=5) > now:
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def _is_15m_boundary(ts: pd.Timestamp) -> bool:
    total = int(ts.hour) * 60 + int(ts.minute) + 5
    return total % 15 == 0


def replay_symbol(
    ticker: str,
    *,
    days: int,
    dry_run: bool,
    ledger_root: Path,
) -> dict[str, Any]:
    asset_class = _detect_asset_class(ticker)
    try:
        sym = normalize_symbol(ticker)
    except Exception:
        sym = ticker.upper()

    print(f"\n=== Replay {ticker} -> {sym} [{asset_class}] days={days} dry_run={dry_run}")
    bars = fetch_klines_5m_paged(ticker, days=days)
    print(f"  fetched {len(bars)} closed 5m bars")
    if bars.empty or len(bars) < 200:
        print("  SKIP: insufficient history")
        return {"symbol": sym, "bars": len(bars), "signals": 0, "skipped": True}

    warmup = 250
    write_root = ledger_root
    if dry_run:
        write_root = ledger_root / "_replay_dry"
        if write_root.exists():
            shutil.rmtree(write_root)
        write_root.mkdir(parents=True, exist_ok=True)

    ledger = TradeLedger(write_root)
    # Index loads existing live rows so gates have context; replay writes go to write_root
    index = LedgerIndex(ledger_root)
    n_loaded = index.load()
    playbook = Playbook.load(PLAYBOOK_PATH)
    breakers = CircuitBreakers()
    gate = MemoryGateEngine(
        index=index,
        playbook=playbook,
        breakers=breakers,
        log_only=True,
    )
    print(
        f"  index={n_loaded} rows | playbook active={playbook.n_active} "
        f"probation={playbook.n_probation}"
    )

    shadow = ShadowTracker(
        ledger,
        max_hold_bars=MAX_HOLD_BARS_5M,
        ledger_index=index,
        breakers=breakers,
    )
    runtime = AssetRuntime(sym, asset_class=asset_class)
    # Replay must not pollute the live journal JSONL files; entries stay in memory.
    runtime.journal.persist = False
    assets = {runtime.asset.upper(): runtime}
    svc = SignalGenerationService(
        assets,
        ledger=ledger,
        shadow_tracker=shadow,
        memory_gate=gate,
        ledger_index=index,
        open_on_approve=True,
        source="replay",
    )
    positions = PositionManagementService(
        assets,
        ledger=ledger,
        ledger_index=index,
        breakers=breakers,
    )

    n_15m = 0
    n_open = 0
    n_close = 0
    last_gate = ""

    for i in range(warmup, len(bars)):
        window = bars.iloc[: i + 1].copy()
        ts = pd.Timestamp(window["Date"].iloc[-1])
        runtime.bars_5m = window
        runtime.last_candle_times["5m"] = last_candle_time(window) or ""
        price = float(window["Close"].iloc[-1])

        # Position + shadow management every 5m close (BT authority path)
        closed = positions.manage(runtime, price, count_bar=True)
        n_close += len(closed)
        shadow.tick(runtime.asset, price, count_bar=True)

        if not _is_15m_boundary(ts):
            continue

        n_15m += 1
        agg15 = aggregate_ohlcv(window, Timeframe.M15)
        runtime.last_candle_times["15m"] = last_candle_time(agg15) or ""
        before_pos = len(runtime.positions)
        svc.generate(runtime)
        if len(runtime.positions) > before_pos:
            n_open += 1
            for e in reversed(runtime.journal.entries()):
                if e.get("event") == "position_opened":
                    last_gate = str(e.get("gates") or "")
                    break

    time.sleep(1.5)
    ledger.shutdown(timeout=5.0)

    replay_rows = 0
    source_counts: dict[str, int] = {}
    for path in sorted(write_root.glob(f"{runtime.asset.upper()}/*.parquet")):
        try:
            df = pd.read_parquet(path)
            if "source" in df.columns:
                for src, cnt in df["source"].value_counts().items():
                    source_counts[str(src)] = source_counts.get(str(src), 0) + int(cnt)
                replay_rows += int((df["source"] == "replay").sum())
            else:
                replay_rows += len(df)
        except Exception:  # noqa: BLE001
            logger.exception("read failed %s", path)

    print(
        f"  15m_closes={n_15m} opens={n_open} closes={n_close} "
        f"replay_rows={replay_rows} sources={source_counts}"
    )
    if last_gate:
        print(f"  sample gates: {last_gate}")

    if dry_run:
        shutil.rmtree(write_root, ignore_errors=True)

    return {
        "symbol": sym,
        "bars": len(bars),
        "n_15m": n_15m,
        "opens": n_open,
        "closes": n_close,
        "replay_rows": replay_rows,
        "dry_run": dry_run,
        "last_gate": last_gate,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Replay-seed trade ledger from Binance 5m")
    p.add_argument("--symbol", "-s", help="Single symbol e.g. PAXG-USDT")
    p.add_argument("--all", action="store_true", help="Replay LIVE_UNIVERSE")
    p.add_argument("--days", type=int, default=30, help="Lookback days (default 30)")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate without persisting to the live ledger",
    )
    p.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.all:
        symbols = [t for t, _ in expand_live_universe(LIVE_UNIVERSE)]
    elif args.symbol:
        symbols = [args.symbol]
    else:
        print("ERROR: pass --symbol SYMBOL or --all", file=sys.stderr)
        return 2

    started = datetime.now(timezone.utc)
    results = [
        replay_symbol(
            sym,
            days=args.days,
            dry_run=args.dry_run,
            ledger_root=Path(args.ledger_dir),
        )
        for sym in symbols
    ]
    elapsed = datetime.now(timezone.utc) - started
    print("\n=== Summary ===")
    for r in results:
        print(
            f"  {r['symbol']}: bars={r.get('bars')} 15m={r.get('n_15m')} "
            f"opens={r.get('opens')} closes={r.get('closes')} "
            f"replay_rows={r.get('replay_rows')} dry={r.get('dry_run')}"
        )
    print(f"elapsed {elapsed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
