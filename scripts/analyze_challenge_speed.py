#!/usr/bin/env python3
"""Estimate challenge clear-speed from a prop backtest equity path.

Reports rolling windows to +8% (Phase 1) and +5% (Phase 2) under internal
DLL/MLL, plus trade-day counts. Firm floor remains 5 trading days/phase.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BT = ROOT / "tradingagents" / "live" / "backtest"
PHASE1_PCT = 0.08
PHASE2_PCT = 0.05
DLL_INTERNAL = 0.04
MLL_INTERNAL = 0.08
MIN_TRADING_DAYS = 5
# Soft speed — flexible calendar; flag only if clears drag on too long.
SOFT_PHASE1_HIT_RATE_MIN = 0.35
SOFT_PHASE1_MEDIAN_MAX_TD = 45
SOFT_PHASE1_TOO_SLOW_TD = 60


def _naive(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)


def analyze(run_id: str) -> dict:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    if not pq.exists() and not csv.exists():
        raise FileNotFoundError(f"no trades in {run}")
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    meta = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    starting = float(meta.get("meta", {}).get("starting_equity") or 100_000)
    ex = df[(df["decision"] == "EXECUTED") & df["pnl_r"].notna()].copy()
    if ex.empty:
        return {"run_id": run_id, "error": "no executed trades"}
    ex["exit_ts"] = _naive(ex["exit_ts"])
    ex = ex.sort_values("exit_ts")
    eq = pd.to_numeric(ex["equity_after"], errors="coerce")
    days = ex["exit_ts"].dt.floor("D")

    # Build day-end equity series
    day_end = (
        ex.assign(_day=days, _eq=eq)
        .groupby("_day", sort=True)["_eq"]
        .last()
        .dropna()
    )
    # Simulate challenge starts on each trading day: find first day hitting +pct
    # without breaching internal DLL (day loss) or MLL (from start equity).
    def windows(target_pct: float) -> dict:
        hits: list[dict] = []
        keys = list(day_end.index)
        vals = [float(v) for v in day_end.values]
        for i, start_day in enumerate(keys):
            start_eq = vals[i - 1] if i > 0 else starting
            # restart from prior day-end as "account start" approx
            # Better: use starting for first; for rolling use equity at start of day i
            # Reconstruct intra-window from trade list
            start_mask = ex["exit_ts"] >= start_day
            sub = ex.loc[start_mask]
            if sub.empty:
                continue
            peak = float(start_eq)
            day_start = float(start_eq)
            cur_day = None
            breached = False
            trading_days = set()
            hit_day = None
            hit_eq = None
            for _, row in sub.iterrows():
                d = row["exit_ts"].floor("D")
                if cur_day is None:
                    cur_day = d
                    day_start = float(start_eq) if d == start_day else float(start_eq)
                if d != cur_day:
                    cur_day = d
                    day_start = float(prev_eq)  # noqa: F821 — set below
                trading_days.add(d)
                prev_eq = float(row["equity_after"])
                if prev_eq > peak:
                    peak = prev_eq
                day_loss = max(0.0, day_start - prev_eq) / starting
                mll = (starting - prev_eq) / starting if prev_eq < starting else 0.0
                # MLL is static from challenge start equity for this window
                mll_from_start = (start_eq - prev_eq) / start_eq if prev_eq < start_eq else 0.0
                if day_loss > DLL_INTERNAL + 1e-9 or mll_from_start > MLL_INTERNAL + 1e-9:
                    breached = True
                    break
                gain = (prev_eq - start_eq) / start_eq
                if gain >= target_pct - 1e-12:
                    hit_day = d
                    hit_eq = prev_eq
                    break
            if hit_day is not None and not breached:
                n_days = len({d for d in trading_days if d <= hit_day})
                cal = int((hit_day - start_day).days) + 1
                hits.append(
                    {
                        "start": str(start_day.date()),
                        "hit": str(hit_day.date()),
                        "trading_days": n_days,
                        "calendar_days": cal,
                        "meets_min_5": n_days >= MIN_TRADING_DAYS,
                        "end_equity": round(float(hit_eq), 2),
                        "gain_pct": round((float(hit_eq) - start_eq) / start_eq, 4),
                    }
                )
        if not hits:
            return {
                "n_windows_hit": 0,
                "hit_rate": 0.0,
                "median_trading_days": None,
                "p25_trading_days": None,
                "p75_trading_days": None,
                "fastest_trading_days": None,
                "share_within_7_td": 0.0,
                "share_min5_and_le7": 0.0,
                "share_min5_and_le45": 0.0,
                "soft_speed_ok": False,
            }
        td = pd.Series([h["trading_days"] for h in hits])
        within_7 = [h for h in hits if h["meets_min_5"] and h["trading_days"] <= 7]
        within_45 = [h for h in hits if h["meets_min_5"] and h["trading_days"] <= 45]
        median_td = float(td.median())
        hit_rate = round(len(hits) / max(1, len(keys)), 4)
        soft_ok = (
            hit_rate >= SOFT_PHASE1_HIT_RATE_MIN
            and median_td <= SOFT_PHASE1_MEDIAN_MAX_TD
            and median_td <= SOFT_PHASE1_TOO_SLOW_TD
        )
        return {
            "n_windows_hit": len(hits),
            "n_start_days": len(keys),
            "hit_rate": hit_rate,
            "median_trading_days": median_td,
            "p25_trading_days": float(td.quantile(0.25)),
            "p75_trading_days": float(td.quantile(0.75)),
            "fastest_trading_days": int(td.min()),
            "share_within_7_td": round(float((td <= 7).mean()), 4),
            "share_min5_and_le7": round(len(within_7) / len(hits), 4),
            "share_min5_and_le45": round(len(within_45) / len(hits), 4),
            "soft_speed_ok": soft_ok,
            "soft_bars": {
                "hit_rate_min": SOFT_PHASE1_HIT_RATE_MIN,
                "median_max_td": SOFT_PHASE1_MEDIAN_MAX_TD,
                "too_slow_td": SOFT_PHASE1_TOO_SLOW_TD,
                "note": "No hard ≤7 TD rule; soft median≤45 + hit_rate≥35%.",
            },
            "examples": hits[:5],
        }

    # Simpler equity-curve scan from account start (full sample as one challenge)
    def first_hit(target_pct: float) -> dict | None:
        start_eq = starting
        peak = start_eq
        day_start = start_eq
        cur_day = None
        trading_days: set = set()
        for _, row in ex.iterrows():
            d = row["exit_ts"].floor("D")
            if cur_day is None or d != cur_day:
                if cur_day is not None:
                    day_start = float(prev_eq)  # type: ignore[name-defined]
                cur_day = d
            trading_days.add(d)
            prev_eq = float(row["equity_after"])
            day_loss_pct = max(0.0, day_start - prev_eq) / starting
            mll_pct = max(0.0, start_eq - prev_eq) / start_eq
            if day_loss_pct > DLL_INTERNAL or mll_pct > MLL_INTERNAL:
                return {
                    "hit": False,
                    "breached": True,
                    "day_loss_pct": round(day_loss_pct, 4),
                    "mll_pct": round(mll_pct, 4),
                    "trading_days_before_breach": len(trading_days),
                }
            gain = (prev_eq - start_eq) / start_eq
            if gain >= target_pct:
                return {
                    "hit": True,
                    "breached": False,
                    "trading_days": len(trading_days),
                    "calendar_days": int((d - ex["exit_ts"].iloc[0].floor("D")).days) + 1,
                    "equity": round(prev_eq, 2),
                    "gain_pct": round(gain, 4),
                    "meets_min_5": len(trading_days) >= MIN_TRADING_DAYS,
                }
        final = float(eq.iloc[-1])
        return {
            "hit": False,
            "breached": False,
            "trading_days": len(trading_days),
            "final_gain_pct": round((final - start_eq) / start_eq, 4),
            "final_equity": round(final, 2),
        }

    return {
        "run_id": run_id,
        "starting_equity": starting,
        "n_executed": int(len(ex)),
        "firm_note": "Full Stellar 2-Step needs ≥5 TD Phase1 + ≥5 TD Phase2 (≥10 trading days).",
        "from_account_start": {
            "phase1_8pct": first_hit(PHASE1_PCT),
            "phase2_5pct_if_reset": first_hit(PHASE2_PCT),
        },
        "rolling_starts": {
            "phase1_8pct": windows(PHASE1_PCT),
            "phase2_5pct": windows(PHASE2_PCT),
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    args = p.parse_args(argv)
    try:
        out = analyze(args.run_id)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
