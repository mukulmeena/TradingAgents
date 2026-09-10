#!/usr/bin/env python3
"""P6 multi-day soak progress analyzer (FundedNext prop / XAUUSD).

Counts decision days from ``soak_decisions.jsonl`` (preferred) and optionally
ledger parquet. Decision day = distinct PROP_SERVER_TZ day with ≥1 EXECUTED
or VETOED (excludes pure \"no candidate\").

Trading day = distinct server day with ≥1 EXECUTED open (OPEN_FAILED voids it).

Exit 0 = soak criterion #4 PASS, 1 = in progress / FAIL, 2 = load error.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tradingagents.live.config import (  # noqa: E402
    LEDGER_DIR,
    LIVE_ROOT,
    PROP_ACCOUNT_SIZE,
    PROP_SERVER_TZ,
)
from tradingagents.live.runtime.soak_log import (  # noqa: E402
    SOAK_DECISIONS_PATH,
    load_soak_decisions,
    server_day_key,
)
from tradingagents.ledger.prop_progress import (  # noqa: E402
    SOAK_DECISION_DAYS_TARGET,
    SOAK_TRADING_DAYS_TARGET,
    summarize_soak_progress,
)

PROP_SYMBOLS = {"XAUUSD", "GC=F", "XAUUSD.STD", "GOLD"}


def _from_ledger(ledger_dir: Path) -> list[dict]:
    """Best-effort extract EXECUTED/VETOED from parquet (skip corrupt files)."""
    rows: list[dict] = []
    try:
        import pandas as pd
    except ImportError:
        return rows
    for path in sorted(ledger_dir.rglob("*.parquet")):
        # Skip archive / sandbox dirs (_archive, _tmp, …)
        if any(part.startswith("_") for part in path.parts):
            continue
        try:
            df = pd.read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
        if df.empty:
            continue
        sym_col = "symbol" if "symbol" in df.columns else None
        dec_col = "decision" if "decision" in df.columns else None
        if not sym_col or not dec_col:
            continue
        for _, r in df.iterrows():
            sym = str(r.get(sym_col, "")).upper().replace("/", "-")
            compact = sym.replace("-", "").replace("_", "").replace(".STD", "")
            if compact not in PROP_SYMBOLS and "XAU" not in compact:
                continue
            dec = str(r.get(dec_col, "")).upper()
            if dec not in ("EXECUTED", "VETOED"):
                continue
            ts = r.get("ts") or r.get("entry_ts") or ""
            rows.append(
                {
                    "ts": str(ts),
                    "server_day": "",  # filled by summarize if missing
                    "symbol": sym,
                    "decision": dec,
                    "reasons": [],
                    "strategy": str(r.get("strategy_name") or r.get("strategy") or ""),
                    "signal_id": str(r.get("signal_id") or ""),
                    "stop_loss": r.get("stop_loss"),
                }
            )
    for row in rows:
        if row.get("server_day"):
            continue
        when = None
        raw = str(row.get("ts") or "")
        if raw:
            try:
                when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                when = None
        row["server_day"] = server_day_key(when)
    return rows


def _is_prop_symbol(sym: str) -> bool:
    s = str(sym or "").upper().replace("/", "-")
    compact = s.replace("-", "").replace("_", "").replace(".STD", "")
    return compact in PROP_SYMBOLS or "XAU" in compact


def _parse_ts(raw: Any) -> datetime | None:
    if raw is None or (isinstance(raw, float) and raw != raw):
        return None
    text = str(raw).strip()
    if not text or text.lower() == "nan":
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def _realized_pnl_usd(row: dict[str, Any]) -> float | None:
    """Dollar PnL from R-multiple × risk dollars (EXECUTED closes only)."""
    try:
        pnl_r = float(row.get("pnl_r"))
    except (TypeError, ValueError):
        return None
    try:
        entry = float(row["entry"])
        stop = float(row["stop_loss"])
        size = abs(float(row.get("size") or 0.0))
    except (TypeError, ValueError, KeyError):
        return None
    risk = abs(entry - stop) * size
    if risk <= 0:
        return None
    return round(pnl_r * risk, 4)


def _load_prop_ledger_frames(ledger_dir: Path) -> list[dict[str, Any]]:
    """All prop-symbol ledger rows (incl. outcomes) for PnL / equity."""
    rows: list[dict[str, Any]] = []
    try:
        import pandas as pd
    except ImportError:
        return rows
    for path in sorted(Path(ledger_dir).rglob("*.parquet")):
        if any(part.startswith("_") for part in path.parts):
            continue
        try:
            df = pd.read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
        if df.empty or "symbol" not in df.columns:
            continue
        for _, r in df.iterrows():
            if not _is_prop_symbol(str(r.get("symbol", ""))):
                continue
            rows.append({k: r.get(k) for k in df.columns})
    return rows


def _equity_and_pnl(
    ledger_dir: Path,
    *,
    starting_equity: float = PROP_ACCOUNT_SIZE,
    since_day: str | None = None,
) -> dict[str, Any]:
    """Today's realized PnL + overall paper equity from XAU ledger.

    ``since_day`` (YYYY-MM-DD, PROP_SERVER_TZ): only count closes with
    exit/entry day >= this (soak restart sessions).
    """
    today = server_day_key()
    frames = _load_prop_ledger_frames(ledger_dir)
    closed: list[dict[str, Any]] = []
    latest_equity_before: float | None = None
    open_executed = 0
    since = (since_day or "").strip() or None

    for r in frames:
        ts_when = _parse_ts(r.get("ts"))
        ts_day = server_day_key(ts_when) if ts_when else ""
        if since and ts_day and ts_day < since:
            continue

        eq_b = r.get("equity_before")
        try:
            if eq_b is not None and float(eq_b) == float(eq_b):
                latest_equity_before = float(eq_b)
        except (TypeError, ValueError):
            pass

        dec = str(r.get("decision") or "").upper()
        if dec != "EXECUTED":
            continue
        outcome = r.get("outcome")
        if outcome is None or (isinstance(outcome, float) and outcome != outcome):
            open_executed += 1
            continue
        if str(outcome).strip() == "" or str(outcome).lower() == "nan":
            open_executed += 1
            continue

        pnl = _realized_pnl_usd(r)
        if pnl is None:
            continue
        exit_when = _parse_ts(r.get("exit_ts")) or _parse_ts(r.get("ts"))
        exit_day = server_day_key(exit_when) if exit_when else ""
        if since and exit_day and exit_day < since:
            continue
        closed.append(
            {
                "signal_id": str(r.get("signal_id") or ""),
                "exit_day": exit_day,
                "pnl_usd": pnl,
                "pnl_r": float(r.get("pnl_r")),
                "outcome": str(outcome),
            }
        )

    total_pnl = round(sum(c["pnl_usd"] for c in closed), 2)
    today_pnl = round(
        sum(c["pnl_usd"] for c in closed if c["exit_day"] == today), 2
    )
    today_n = sum(1 for c in closed if c["exit_day"] == today)
    equity_now = round(float(starting_equity) + total_pnl, 2)

    return {
        "server_day_today": today,
        "since_day": since,
        "starting_equity": float(starting_equity),
        "equity_now": equity_now,
        "last_signal_equity_before": (
            round(latest_equity_before, 2)
            if latest_equity_before is not None
            else None
        ),
        "overall_pnl_usd": total_pnl,
        "today_pnl_usd": today_pnl,
        "today_closed_trades": today_n,
        "overall_closed_trades": len(closed),
        "open_executed_unresolved": open_executed,
        "today_closes": [
            {
                "signal_id": c["signal_id"],
                "outcome": c["outcome"],
                "pnl_usd": c["pnl_usd"],
                "pnl_r": c["pnl_r"],
            }
            for c in closed
            if c["exit_day"] == today
        ],
    }


def _naked_flags(rows: list[dict]) -> list[str]:
    flags: list[str] = []
    for r in rows:
        if str(r.get("decision", "")).upper() != "EXECUTED":
            continue
        sl = r.get("stop_loss")
        try:
            sl_f = float(sl) if sl is not None else 0.0
        except (TypeError, ValueError):
            sl_f = 0.0
        # soak JSONL may not carry SL; only flag when field present and bad
        if "stop_loss" in r and sl_f <= 0:
            flags.append(f"naked_or_missing_sl signal={r.get('signal_id')}")
    return flags


def _holding_integrity(ledger_dir: Path) -> dict[str, Any]:
    """FAIL when any resolved trade has exit before entry (G1)."""
    from tradingagents.quant.time_contract import holding_seconds

    frames = _load_prop_ledger_frames(ledger_dir)
    negative: list[dict[str, Any]] = []
    checked = 0
    for r in frames:
        if str(r.get("decision") or "").upper() != "EXECUTED":
            continue
        entry = r.get("ts") or r.get("entry_ts")
        exit_ts = r.get("exit_ts")
        if not exit_ts:
            continue
        checked += 1
        secs = holding_seconds(entry, exit_ts)
        if secs is None:
            continue
        if secs < 0:
            negative.append(
                {
                    "signal_id": str(r.get("signal_id") or ""),
                    "entry_ts": str(entry),
                    "exit_ts": str(exit_ts),
                    "holding_seconds": round(secs, 3),
                }
            )
    return {
        "checked": checked,
        "negative_n": len(negative),
        "negative": negative[:20],
        "pass": len(negative) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P6 prop soak progress")
    parser.add_argument(
        "--soak-log",
        type=Path,
        default=SOAK_DECISIONS_PATH,
        help=f"JSONL path (default {SOAK_DECISIONS_PATH})",
    )
    parser.add_argument(
        "--ledger-dir",
        type=Path,
        default=LEDGER_DIR,
        help="Also merge ledger parquet for XAU (skips corrupt files)",
    )
    parser.add_argument(
        "--since",
        default=None,
        metavar="YYYY-MM-DD",
        help=(
            "Only count soak decisions + ledger PnL with server_day >= this "
            "(PROP_SERVER_TZ). Use on soak restarts if old parquet remains."
        ),
    )
    parser.add_argument("--json", action="store_true", help="Machine-readable dump")
    args = parser.parse_args(argv)

    since = (args.since or "").strip() or None
    rows = load_soak_decisions(args.soak_log)
    if since:
        kept: list[dict] = []
        for r in rows:
            day = str(r.get("server_day") or "").strip()
            if not day:
                day = server_day_key(_parse_ts(r.get("ts"))) or ""
            if day >= since:
                kept.append(r)
        rows = kept
    source = "soak_decisions.jsonl"
    if args.ledger_dir and Path(args.ledger_dir).exists():
        ledger_rows = _from_ledger(Path(args.ledger_dir))
        if since:
            ledger_rows = [
                r
                for r in ledger_rows
                if str(r.get("server_day") or "") >= since
            ]
        # Prefer soak log; append ledger rows not already by signal_id
        seen = {str(r.get("signal_id") or "") for r in rows if r.get("signal_id")}
        for lr in ledger_rows:
            sid = str(lr.get("signal_id") or "")
            if sid and sid in seen:
                continue
            rows.append(lr)
        if ledger_rows:
            source = f"{source}+ledger"

    summary = summarize_soak_progress(rows)
    summary["source"] = source
    summary["soak_log"] = str(args.soak_log)
    summary["server_tz"] = PROP_SERVER_TZ
    summary["since"] = since
    summary["naked_flags"] = _naked_flags(rows)
    summary["live_root"] = str(LIVE_ROOT)
    pnl_block = _equity_and_pnl(Path(args.ledger_dir), since_day=since)
    summary["pnl"] = pnl_block
    hold = _holding_integrity(Path(args.ledger_dir))
    summary["holding_integrity"] = hold
    if not hold["pass"]:
        summary["pass"] = False
        summary["criterion_4"] = "FAIL_negative_hold"

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print("=== P6 prop soak progress ===")
        print(f"source: {source}")
        print(f"tz: {PROP_SERVER_TZ}")
        if since:
            print(f"since: {since} (server day filter)")
        print(
            f"decision_days: {summary['decision_days']} / {SOAK_DECISION_DAYS_TARGET} "
            f"(target >={SOAK_DECISION_DAYS_TARGET})"
        )
        print(
            f"trading_days:  {summary['trading_days']} / {SOAK_TRADING_DAYS_TARGET} "
            f"(target >={SOAK_TRADING_DAYS_TARGET} with >=1 EXECUTED/day)"
        )
        print(f"executed: {summary['n_executed']}  vetoed: {summary['n_vetoed']}")
        print(f"decision_day_list: {summary['decision_day_list']}")
        print(f"trading_day_list:  {summary['trading_day_list']}")
        print(f"criterion_4: {summary['criterion_4']}")
        print("--- equity / pnl (paper ledger XAU) ---")
        print(f"server_day_today: {pnl_block['server_day_today']}")
        print(
            f"equity_now: ${pnl_block['equity_now']:,.2f}  "
            f"(start ${pnl_block['starting_equity']:,.2f})"
        )
        if pnl_block.get("last_signal_equity_before") is not None:
            print(
                f"last_signal_equity_before: "
                f"${pnl_block['last_signal_equity_before']:,.2f}  "
                f"(pre-trade snapshot; not overall equity)"
            )
        print(
            f"today_pnl: ${pnl_block['today_pnl_usd']:,.2f}  "
            f"({pnl_block['today_closed_trades']} closes)"
        )
        print(
            f"overall_pnl: ${pnl_block['overall_pnl_usd']:,.2f}  "
            f"({pnl_block['overall_closed_trades']} closes, "
            f"{pnl_block['open_executed_unresolved']} open/unresolved)"
        )
        if pnl_block["today_closes"]:
            for c in pnl_block["today_closes"]:
                print(
                    f"  {c['outcome']} {c['signal_id'][:8]}...  "
                    f"${c['pnl_usd']:+.2f} ({c['pnl_r']:+.2f}R)"
                )
        if summary["naked_flags"]:
            print(f"FLAGS: {summary['naked_flags']}")
        hold = summary.get("holding_integrity") or {}
        print("--- holding integrity ---")
        print(
            f"checked={hold.get('checked')} negative={hold.get('negative_n')} "
            f"pass={hold.get('pass')}"
        )
        if hold.get("negative"):
            for row in hold["negative"][:5]:
                print(
                    f"  NEG {row.get('signal_id')} "
                    f"entry={row.get('entry_ts')} exit={row.get('exit_ts')} "
                    f"secs={row.get('holding_seconds')}"
                )
        print(f"RESULT: {'PASS' if summary['pass'] else 'IN_PROGRESS/FAIL'}")

    if not rows and not args.soak_log.exists():
        return 2
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
