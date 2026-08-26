"""Probe FundedNext/MT5 history depth across timeframes.

Prints available first/last bar and span for M5/M15/H1/D1. Use this to confirm
broker hard-caps (FundedNext XAUUSD.std M5 locked near 2026-02-02).

Usage:
  python scripts/probe_mt5_history_depth.py --symbol XAUUSD
  python scripts/probe_mt5_history_depth.py --symbol XAUUSD --lookback-days 730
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
    p = argparse.ArgumentParser(description="Probe MT5 history depth by TF")
    p.add_argument("--symbol", default="XAUUSD")
    p.add_argument("--lookback-days", type=int, default=730)
    args = p.parse_args()

    from tradingagents.exchange.mt5 import MT5ExchangeAdapter, probe_history_depth

    ad = MT5ExchangeAdapter(mock=False)
    if not ad.connect():
        print("ERROR: MT5 connect failed. Check terminal + MT5_* env.", file=sys.stderr)
        return 1
    try:
        rows = probe_history_depth(
            args.symbol,
            lookback_days=int(args.lookback_days),
            adapter=ad,
        )
    finally:
        ad.shutdown()

    print(json.dumps(rows, indent=2))
    m5 = next((r for r in rows if r["timeframe"] == "M5"), None)
    if m5 and float(m5.get("span_days") or 0) < 300:
        print(
            "\nNOTE: M5 span < 300d — treat available window as FN authority "
            "(do not label as 12m). Higher TFs are diagnostics only.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
