#!/usr/bin/env python3
"""Refresh FundedNext prop news calendar JSON (offline file for PropNewsGate).

Does not call live APIs by default — merges/validates a hand-maintained or
MCP-exported event list into ``.cursor/fundingNext/news_calendar.json``.

Usage:
  python scripts/refresh_prop_news_calendar.py
  python scripts/refresh_prop_news_calendar.py --from path/to/events.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / ".cursor" / "fundingNext" / "news_calendar.json"


def _normalize_events(raw: list) -> list[dict]:
    out: list[dict] = []
    for ev in raw:
        if not isinstance(ev, dict):
            continue
        ts = ev.get("ts_utc") or ev.get("ts") or ev.get("time")
        if not ts:
            continue
        try:
            datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except ValueError:
            continue
        impact = str(ev.get("impact") or "high").lower()
        if impact not in ("high", "hi", "red"):
            continue
        currencies = ev.get("currencies") or ev.get("tags") or []
        out.append(
            {
                "ts_utc": str(ts),
                "title": str(ev.get("title") or ev.get("name") or ""),
                "impact": "high",
                "currencies": [str(c).upper() for c in currencies if c],
            }
        )
    out.sort(key=lambda e: e["ts_utc"])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="src", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="Fail if calendar is stale/stub")
    parser.add_argument("--stale-days", type=float, default=7.0)
    args = parser.parse_args(argv)

    existing: list = []
    data: dict = {}
    if args.out.exists():
        try:
            data = json.loads(args.out.read_text(encoding="utf-8"))
            existing = list(data.get("events") or [])
        except Exception as exc:  # noqa: BLE001
            print(f"WARN: could not read existing calendar: {exc}", file=sys.stderr)

    if args.check:
        updated = str(data.get("updated_at") or "")
        source = str(data.get("source") or "")
        stub = "stub" in source.lower() or "example" in source.lower()
        stale = True
        if updated:
            try:
                ts = datetime.fromisoformat(updated.replace("Z", "+00:00"))
                age = (datetime.now(timezone.utc) - ts.astimezone(timezone.utc)).total_seconds() / 86400.0
                stale = age > float(args.stale_days)
            except ValueError:
                stale = True
        print(f"events={len(existing)} source={source!r} updated_at={updated} stub={stub} stale={stale}")
        if stub or stale or not existing:
            print("FAIL: refresh via --from MCP/export before funded phase", file=sys.stderr)
            return 1
        print("PASS")
        return 0

    incoming: list = []
    if args.src is not None:
        payload = json.loads(Path(args.src).read_text(encoding="utf-8"))
        incoming = list(payload.get("events", payload if isinstance(payload, list) else []))

    merged = _normalize_events(existing + incoming)
    # Dedupe by ts+title
    seen: set[str] = set()
    deduped: list[dict] = []
    for ev in merged:
        key = f"{ev['ts_utc']}|{ev['title']}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append(ev)

    doc = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "source": str(args.src) if args.src else "refresh_keep_existing",
        "notes": "High-impact only. Used by PropNewsGate when PROP_PHASE=funded.",
        "events": deduped,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(deduped)} events → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
