"""Evaluate gated-goal success metrics for a backtest run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _metrics(ex: pd.DataFrame) -> dict:
    if len(ex) == 0:
        return {"n": 0}
    wins = ex[ex["pnl_r"] > 0]
    losses = ex[ex["pnl_r"] <= 0]
    wr = len(wins) / len(ex)
    avg_win = float(wins["pnl_r"].mean()) if len(wins) else 0.0
    avg_loss = float(losses["pnl_r"].mean()) if len(losses) else 0.0
    gains = float(wins["pnl_r"].sum())
    loss_abs = float((-losses["pnl_r"]).sum())
    pf = gains / loss_abs if loss_abs > 0 else None
    curve = ex.sort_values("ts_dt")["pnl_r"].cumsum()
    max_dd_r = float((curve - curve.cummax()).min()) if len(curve) else 0.0
    return {
        "n": int(len(ex)),
        "wr": round(wr, 4),
        "exp": round(float(ex["pnl_r"].mean()), 4),
        "tot_r": round(float(ex["pnl_r"].sum()), 3),
        "pf": round(pf, 3) if pf is not None else None,
        "avg_win_r": round(avg_win, 3),
        "avg_loss_r": round(avg_loss, 3),
        "max_dd_r": round(max_dd_r, 3),
    }


def evaluate(run_dir: Path, gate: str) -> dict:
    trades = run_dir / "trades.parquet"
    df = pd.read_parquet(trades)
    ex = df[df["decision"] == "EXECUTED"].copy()
    ex["ts_dt"] = pd.to_datetime(ex["ts"], utc=True)
    m = _metrics(ex)

    # strategy/symbol sanity
    by = (
        ex.groupby(["symbol", "strategy"])
        .size()
        .reset_index(name="n")
        .to_dict(orient="records")
        if len(ex)
        else []
    )
    pb_path = run_dir / "playbook.json"
    probation = active = 0
    if pb_path.exists():
        pb = json.loads(pb_path.read_text(encoding="utf-8"))
        rules = pb.get("rules", [])
        probation = sum(1 for r in rules if r.get("status") == "probation")
        active = sum(1 for r in rules if r.get("status") == "active")

    checks: dict[str, bool] = {}
    if gate == "B":
        checks = {
            "wr>=0.45": (m.get("wr") or 0) >= 0.45,
            "pf>=1.3": (m.get("pf") or 0) >= 1.3,
            "exp>=0.08": (m.get("exp") or 0) >= 0.08,
            "max_dd_r_better_than_-23": (m.get("max_dd_r") or 0) > -23.0,
        }
    elif gate == "C":
        checks = {
            "avg_win>=1.0": (m.get("avg_win_r") or 0) >= 1.0,
            "avg_loss>=-1.1": (m.get("avg_loss_r") or -9) >= -1.1,
            "exp>=0.20": (m.get("exp") or 0) >= 0.20,
            "pf>=1.3": (m.get("pf") or 0) >= 1.3,
            "wr>=0.42": (m.get("wr") or 0) >= 0.42,
        }
    elif gate == "D":
        eq = ex.sort_values("ts_dt").dropna(subset=["equity_after"])
        max_eq_dd = None
        worst_day = None
        if len(eq):
            eq = eq.copy()
            eq["day"] = eq["ts_dt"].dt.floor("D")
            daily = eq.groupby("day").agg(eq=("equity_after", "last"))
            peak = daily["eq"].cummax()
            max_eq_dd = float((daily["eq"] / peak - 1).min())
            day_usd = eq.groupby("day")["pnl_usd"].sum()
            day_eq = eq.groupby("day")["equity_before"].first()
            worst_day = float((day_usd / day_eq).min())
        m["max_equity_dd_pct"] = round(max_eq_dd * 100, 3) if max_eq_dd is not None else None
        m["worst_daily_ret_pct"] = round(worst_day * 100, 3) if worst_day is not None else None
        checks = {
            "pf>=1.3": (m.get("pf") or 0) >= 1.3,
            "equity_dd<8%": (max_eq_dd is not None) and (max_eq_dd > -0.08),
            "daily_dd<2%": (worst_day is not None) and (worst_day > -0.02),
        }
    elif gate == "E":
        checks = {
            "probation<=25": probation <= 25,
            "pf>=1.3": (m.get("pf") or 0) >= 1.3,
        }
    else:
        checks = {}

    passed = all(checks.values()) if checks else False
    return {
        "run": str(run_dir),
        "gate": gate,
        "passed": passed,
        "metrics": m,
        "playbook": {"probation": probation, "active": active},
        "symbol_strategy": by,
        "checks": checks,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dir", type=Path)
    p.add_argument("--gate", required=True, choices=["B", "C", "D", "E", "F"])
    args = p.parse_args()
    out = evaluate(args.run_dir, args.gate)
    print(json.dumps(out, indent=2))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
