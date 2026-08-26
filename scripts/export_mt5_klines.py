"""Export FundedNext/MT5 M5 bars into the shared klines cache.

Writes ``klines_{SYM}_mt5_5m_{days}d.parquet`` under ``KLINES_CACHE_DIR`` plus
a ``.source.json`` sidecar with *actual* first/last/span (FundedNext M5 is
hard-capped ~2026-02-02 ≈ 6 months — requested days may exceed server depth).

Also writes the nearest honest bucket (e.g. 180d) when span ≪ request so
``--months 6`` prop BTs resolve cleanly.

Usage:
  python scripts/export_mt5_klines.py --symbol XAUUSD --days 180
  python scripts/export_mt5_klines.py --symbol XAUUSD --days 365
  python scripts/export_mt5_klines.py --symbol XAUUSD --days 180 --mock-check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    p = argparse.ArgumentParser(description="Export MT5 M5 bars to research cache")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--days", type=int, default=180, choices=[90, 180, 365, 730])
    p.add_argument(
        "--mock-check",
        action="store_true",
        help="Only verify adapter imports in mock mode (no terminal)",
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override KLINES_CACHE_DIR",
    )
    args = p.parse_args()

    from tradingagents.exchange.mt5 import MT5ExchangeAdapter, export_mt5_klines_to_cache
    from tradingagents.live.config import KLINES_CACHE_DIR

    if args.mock_check:
        ad = MT5ExchangeAdapter(mock=True)
        assert ad.configured
        print("MT5 adapter mock OK (no bars exported)")
        return 0

    cache = Path(args.cache_dir) if args.cache_dir else KLINES_CACHE_DIR
    ad = MT5ExchangeAdapter(mock=False)
    if not ad.connect():
        print("ERROR: MT5 connect failed. Check terminal + MT5_* env vars.", file=sys.stderr)
        return 1
    try:
        out = export_mt5_klines_to_cache(
            args.symbol,
            days=int(args.days),
            cache_dir=cache,
            adapter=ad,
        )
    finally:
        ad.shutdown()

    meta_path = out.with_suffix(".source.json")
    print(f"OK wrote {out}")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(
            f"span_days={meta.get('span_days')} "
            f"first={meta.get('first_bar')} last={meta.get('last_bar')} "
            f"rows={meta.get('rows')} hard_capped={meta.get('hard_capped')}"
        )
        if meta.get("hard_capped"):
            print(
                "NOTE: broker hard-capped history — run prop BT with "
                "--months 6 (not 12). PROP_PREFER_MT5_HISTORY must stay True."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
