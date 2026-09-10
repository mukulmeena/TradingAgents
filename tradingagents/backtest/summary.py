"""Aggregate backtest ledger into summary metrics + terminal report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.reflection.stats import load_ledger_frame


def build_summary(
    run_dir: Path,
    *,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ledger_dir = Path(run_dir) / "ledger"
    df = load_ledger_frame(ledger_dir)
    meta = dict(meta or {})

    empty = {
        "meta": meta,
        "total_rows": 0,
        "executed": {},
        "vetoed_shadow": {},
        "by_symbol": {},
        "by_strategy": {},
        "gate_actions": {},
        "playbook": {},
        "max_drawdown_r": 0.0,
        "profit_factor": None,
    }
    if df.empty:
        return empty

    resolved = df[df["pnl_r"].notna()].copy()
    executed = resolved[resolved["decision"] == "EXECUTED"]
    vetoed = resolved[resolved["decision"] == "VETOED"]

    def _block(part: pd.DataFrame) -> dict[str, Any]:
        if part.empty:
            return {"n": 0, "win_rate": None, "expectancy_r": None, "total_r": 0.0}
        wins = int((part["pnl_r"] > 0).sum())
        return {
            "n": int(len(part)),
            "wins": wins,
            "losses": int(len(part) - wins),
            "win_rate": round(wins / len(part), 4),
            "expectancy_r": round(float(part["pnl_r"].mean()), 4),
            "total_r": round(float(part["pnl_r"].sum()), 3),
        }

    by_symbol: dict[str, Any] = {}
    for sym, grp in executed.groupby("symbol") if not executed.empty else []:
        by_symbol[str(sym)] = _block(grp)

    by_strategy: dict[str, Any] = {}
    for strat, grp in executed.groupby("strategy") if not executed.empty else []:
        by_strategy[str(strat)] = _block(grp)

    # Max drawdown on executed equity curve in R
    max_dd = 0.0
    if not executed.empty:
        ordered = executed.sort_values("ts_dt") if "ts_dt" in executed.columns else executed
        curve = ordered["pnl_r"].cumsum()
        peak = curve.cummax()
        dd = curve - peak
        max_dd = float(dd.min()) if len(dd) else 0.0

    # Profit factor
    profit_factor = None
    if not executed.empty:
        gains = float(executed.loc[executed["pnl_r"] > 0, "pnl_r"].sum())
        losses = float((-executed.loc[executed["pnl_r"] <= 0, "pnl_r"]).sum())
        profit_factor = round(gains / losses, 3) if losses > 0 else None

    gate_actions = {"allow": 0, "soft": 0, "hard_veto": 0, "other": 0}
    if "gate_results" in df.columns:
        for g in df["gate_results"].fillna("").astype(str):
            gl = g.lower()
            if any(
                x in gl
                for x in (
                    " hard",
                    "fp bad",
                    "fp repeat",
                    "circuit_breaker",
                    "playbook veto",
                )
            ):
                gate_actions["hard_veto"] += 1
            elif " soft" in gl or "size_down" in gl:
                gate_actions["soft"] += 1
            elif g.strip():
                gate_actions["allow"] += 1
            else:
                gate_actions["other"] += 1

    playbook_path = Path(run_dir) / "playbook.json"
    playbook_info: dict[str, Any] = {}
    if playbook_path.exists():
        try:
            pb = json.loads(playbook_path.read_text(encoding="utf-8"))
            rules = pb.get("rules", [])
            playbook_info = {
                "n_rules": len(rules),
                "active": sum(1 for r in rules if r.get("status") == "active"),
                "probation": sum(1 for r in rules if r.get("status") == "probation"),
                "retired": sum(1 for r in rules if r.get("status") == "retired"),
                "rule_ids": [r.get("rule_id") for r in rules],
            }
        except Exception:  # noqa: BLE001
            playbook_info = {"error": "parse_failed"}

    digests = sorted((Path(run_dir) / "digests").glob("*.md")) if (Path(run_dir) / "digests").exists() else []

    starting = float(meta.get("starting_equity") or 10_000.0)
    ending = meta.get("ending_equity")
    overall_pnl = meta.get("overall_pnl_usd")
    if ending is None and "equity_after" in df.columns:
        closed_eq = df[(df["decision"] == "EXECUTED") & df["equity_after"].notna()]
        if not closed_eq.empty:
            ending = float(closed_eq.sort_values("exit_ts")["equity_after"].iloc[-1])
            overall_pnl = ending - starting

    return {
        "meta": meta,
        "total_rows": int(len(df)),
        "resolved_rows": int(len(resolved)),
        "executed": _block(executed),
        "vetoed_shadow": _block(vetoed),
        "by_symbol": by_symbol,
        "by_strategy": by_strategy,
        "gate_actions": gate_actions,
        "playbook": playbook_info,
        "max_drawdown_r": round(max_dd, 3),
        "profit_factor": profit_factor,
        "n_digests": len(digests),
        "starting_equity": starting,
        "ending_equity": ending,
        "overall_pnl_usd": overall_pnl,
        "base_risk_pct": meta.get("base_risk_pct"),
    }


def enrich_equity_columns(
    df: pd.DataFrame,
    *,
    starting_equity: float,
    base_risk_pct: float,
    fee_taker_bps: float = 0.0,
) -> pd.DataFrame:
    """Add pnl_usd / overall_pnl_usd / equity_after for EXECUTED resolved trades.

    Uses stamped ``equity_before`` when present; otherwise reconstructs a
    chronological equity curve from ``starting_equity``. When
    ``fee_taker_bps`` > 0, round-trip taker fees (2 legs, approximated on
    entry notional) are deducted so pnl_usd/equity_after are net of costs;
    pnl_r already reflects slippage from the fill prices.
    """
    out = df.copy()
    for col in ("pnl_usd", "fees_usd", "overall_pnl_usd", "equity_after"):
        if col not in out.columns:
            out[col] = pd.NA

    if out.empty or "pnl_r" not in out.columns:
        return out

    mask = (out["decision"] == "EXECUTED") & out["pnl_r"].notna()
    if not mask.any():
        return out

    # Sort closed executed trades by exit time for cumulative PnL
    idx = out.loc[mask].sort_values(
        by="exit_ts" if "exit_ts" in out.columns else "ts"
    ).index

    running_equity = float(starting_equity)
    for i in idx:
        row = out.loc[i]
        stamped = row.get("equity_before")
        try:
            equity_before = float(stamped) if pd.notna(stamped) else running_equity
        except (TypeError, ValueError):
            equity_before = running_equity
        if "equity_before" not in out.columns or pd.isna(out.at[i, "equity_before"]):
            out.at[i, "equity_before"] = equity_before

        # Prefer sized risk: pnl_usd = pnl_r × |entry−stop| × size
        pnl_usd = None
        try:
            size = float(row["size"]) if pd.notna(row.get("size")) else None
            entry = float(row["entry"]) if pd.notna(row.get("entry")) else None
            stop = float(row["stop_loss"]) if pd.notna(row.get("stop_loss")) else None
            if size is not None and entry is not None and stop is not None:
                risk_dollars = abs(entry - stop) * abs(size)
                pnl_usd = float(row["pnl_r"]) * risk_dollars
        except (TypeError, ValueError, KeyError):
            pnl_usd = None
        if pnl_usd is None:
            # Legacy fallback (pre-allocation sizing)
            risk_dollars = equity_before * float(base_risk_pct)
            pnl_usd = float(row["pnl_r"]) * risk_dollars

        fees_usd = 0.0
        if fee_taker_bps > 0:
            try:
                size = float(row["size"]) if pd.notna(row.get("size")) else 0.0
                entry = float(row["entry"]) if pd.notna(row.get("entry")) else 0.0
                fees_usd = 2.0 * (fee_taker_bps / 10_000.0) * abs(size * entry)
            except (TypeError, ValueError, KeyError):
                fees_usd = 0.0
            pnl_usd -= fees_usd

        running_equity = running_equity + pnl_usd
        overall = running_equity - float(starting_equity)

        out.at[i, "fees_usd"] = round(fees_usd, 4)
        out.at[i, "pnl_usd"] = round(pnl_usd, 4)
        out.at[i, "overall_pnl_usd"] = round(overall, 4)
        out.at[i, "equity_after"] = round(running_equity, 4)

    return out


def export_trades(
    run_dir: Path,
    *,
    starting_equity: float = 10_000.0,
    base_risk_pct: float = 0.1,
    fee_taker_bps: float = 0.0,
) -> tuple[Path, Path]:
    """Write trades.parquet + trades.csv from the sandbox ledger."""
    df = load_ledger_frame(Path(run_dir) / "ledger")
    out_parquet = Path(run_dir) / "trades.parquet"
    out_csv = Path(run_dir) / "trades.csv"
    if df.empty:
        empty = pd.DataFrame()
        empty.to_parquet(out_parquet, index=False)
        empty.to_csv(out_csv, index=False)
        return out_parquet, out_csv

    df = enrich_equity_columns(
        df,
        starting_equity=starting_equity,
        base_risk_pct=base_risk_pct,
        fee_taker_bps=fee_taker_bps,
    )
    # Readable order: executed closed first by exit, then rest
    if "decision" in df.columns:
        df["_sort_ex"] = (df["decision"] != "EXECUTED").astype(int)
        sort_cols = ["_sort_ex"]
        if "exit_ts" in df.columns:
            sort_cols.append("exit_ts")
        elif "ts" in df.columns:
            sort_cols.append("ts")
        df = df.sort_values(by=sort_cols).drop(columns=["_sort_ex"])

    # Put key analysis columns first (pnl / equity / p_win)
    preferred = [
        "signal_id",
        "ts",
        "exit_ts",
        "symbol",
        "strategy",
        "side",
        "regime",
        "decision",
        "outcome",
        "p_win",
        "pnl_r",
        "pnl_usd",
        "fees_usd",
        "equity_before",
        "equity_after",
        "overall_pnl_usd",
        "quality_score",
        "rr",
        "size",
        "entry",
        "stop_loss",
        "take_profit",
        "mae_r",
        "mfe_r",
        "bars_held",
        "gate_results",
        "veto_reasons",
        "source",
        "setup_id",
        "family",
        "sweep_kind",
        "sweep_pool_id",
        "sweep_pool_tag",
        "target_kind",
        "target_policy",
        "geometry_ready",
        "geometry_fail_reason",
    ]
    front = [c for c in preferred if c in df.columns]
    rest = [c for c in df.columns if c not in front]
    df = df[front + rest]

    df.to_parquet(out_parquet, index=False)
    df.to_csv(out_csv, index=False)
    return out_parquet, out_csv


def write_summary_files(run_dir: Path, summary: dict[str, Any]) -> tuple[Path, Path]:
    run_dir = Path(run_dir)
    json_path = run_dir / "summary.json"
    md_path = run_dir / "summary.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    md_path.write_text(_summary_markdown(summary), encoding="utf-8")
    return json_path, md_path


def print_summary(summary: dict[str, Any]) -> None:
    print(_summary_text(summary))


def _summary_text(summary: dict[str, Any]) -> str:
    meta = summary.get("meta") or {}
    ex = summary.get("executed") or {}
    ve = summary.get("vetoed_shadow") or {}
    risk = summary.get("base_risk_pct") or meta.get("base_risk_pct")
    risk_s = f"{float(risk):.0%}" if risk is not None else "?"
    start_eq = summary.get("starting_equity") or meta.get("starting_equity")
    end_eq = summary.get("ending_equity") or meta.get("ending_equity")
    pnl_usd = summary.get("overall_pnl_usd") or meta.get("overall_pnl_usd")
    lines = [
        "",
        "=" * 64,
        " BACKTEST SUMMARY",
        "=" * 64,
        f" run_id:        {meta.get('run_id', '?')}",
        f" range:         {meta.get('start', '?')} -> {meta.get('end', '?')}",
        f" symbols:       {', '.join(meta.get('symbols') or [])}",
        f" months:        {meta.get('months', '?')}  llm={meta.get('use_llm')}  "
        f"reflect_every={meta.get('reflect_every', 1)}d",
        f" risk:          {risk_s} of equity to stop",
        f" costs:         {meta.get('exchange_profile', 'frictionless')} "
        f"taker={meta.get('fee_taker_bps', 0)}bps "
        f"slippage={meta.get('slippage_bps', 0)}bps",
        f" equity:        ${start_eq} -> ${end_eq}  overall_pnl=${pnl_usd}",
        f" rows:          {summary.get('total_rows', 0)} total / "
        f"{summary.get('resolved_rows', 0)} resolved",
        "-" * 64,
        " EXECUTED",
        f"  n={ex.get('n', 0)}  win_rate={ex.get('win_rate')}  "
        f"expectancy={ex.get('expectancy_r')}R  total={ex.get('total_r')}R",
        f"  profit_factor={summary.get('profit_factor')}  "
        f"max_drawdown={summary.get('max_drawdown_r')}R",
        " VETOED (shadow)",
        f"  n={ve.get('n', 0)}  expectancy={ve.get('expectancy_r')}R  "
        f"total={ve.get('total_r')}R",
        "-" * 64,
        " BY SYMBOL",
    ]
    for sym, blk in (summary.get("by_symbol") or {}).items():
        lines.append(
            f"  {sym}: n={blk.get('n')} wr={blk.get('win_rate')} "
            f"exp={blk.get('expectancy_r')}R tot={blk.get('total_r')}R"
        )
    lines.append(" BY STRATEGY")
    for strat, blk in (summary.get("by_strategy") or {}).items():
        lines.append(
            f"  {strat}: n={blk.get('n')} wr={blk.get('win_rate')} "
            f"exp={blk.get('expectancy_r')}R tot={blk.get('total_r')}R"
        )
    pb = summary.get("playbook") or {}
    lines.extend(
        [
            "-" * 64,
            f" playbook end: {pb.get('active', 0)} active / "
            f"{pb.get('probation', 0)} probation / {pb.get('retired', 0)} retired "
            f"({pb.get('n_rules', 0)} total)",
            f" digests:      {summary.get('n_digests', 0)}",
            f" out_dir:      {meta.get('out_dir', '')}",
            "=" * 64,
            "",
        ]
    )
    return "\n".join(lines)


def _summary_markdown(summary: dict[str, Any]) -> str:
    return "```\n" + _summary_text(summary) + "\n```\n"
