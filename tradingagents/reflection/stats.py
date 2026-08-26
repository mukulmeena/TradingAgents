"""Deterministic pre-analysis over the parquet ledger.

Offline batch code — pandas is fine here (this never runs in the live loop).
Everything the LLM sees is built from these aggregates, so the prompt stays
small and the numbers are always verifiable against the ledger.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.ledger.symbols import is_gold_symbol

# Matches reasons like "playbook_probation:R-004" / "playbook_active:R-001"
# in either the gate_results summary or the veto_reasons pipe-list.
_RULE_HIT_RE = re.compile(r"playbook_(?:probation|active):([A-Za-z0-9_-]+)")

MIN_CLUSTER_N = 5  # don't surface clusters below this sample size

logger = logging.getLogger(__name__)


def _path_matches_symbols(
    path: Path, symbols: list[str] | tuple[str, ...] | None
) -> bool:
    """Skip parquet dirs that cannot be gold when a gold universe is set."""
    if not symbols:
        return True
    folder = path.parent.name
    wanted = {str(s).strip().upper() for s in symbols if str(s).strip()}
    gold_wanted = any(is_gold_symbol(s) for s in wanted)
    upper = folder.upper()
    if upper in wanted:
        return True
    if gold_wanted and is_gold_symbol(folder):
        return True
    return False

def filter_ledger_symbols(
    df: pd.DataFrame, symbols: list[str] | tuple[str, ...] | None
) -> pd.DataFrame:
    """Keep rows whose symbol is in ``symbols`` (gold aliases always match XAUUSD)."""
    if df.empty or not symbols or "symbol" not in df.columns:
        return df
    wanted = {str(s).strip().upper() for s in symbols if str(s).strip()}
    gold_wanted = any(is_gold_symbol(s) for s in wanted)

    def _keep(val: Any) -> bool:
        text = str(val or "").strip().upper()
        if text in wanted:
            return True
        return gold_wanted and is_gold_symbol(text)

    return df.loc[df["symbol"].map(_keep)].copy()


def load_ledger_frame(
    ledger_root: Path | str,
    *,
    symbols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """All ledger rows across symbols/months as one DataFrame.

    ``symbols`` restricts to that universe (live gold soak). Backtests omit it.
    """
    root = Path(ledger_root)
    frames: list[pd.DataFrame] = []
    if not root.exists():
        return pd.DataFrame()
    for path in sorted(root.rglob("*.parquet")):
        if any(part.startswith("_") for part in path.parts):
            continue  # verification/dry-run sandboxes
        if not _path_matches_symbols(path, symbols):
            continue
        try:
            frames.append(pd.read_parquet(path))
        except Exception:  # noqa: BLE001
            logger.exception("ledger read failed path=%s", path)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["pnl_r"] = pd.to_numeric(df.get("pnl_r"), errors="coerce")
    df["ts_dt"] = pd.to_datetime(df.get("ts"), errors="coerce", utc=True)
    for col in ("gate_results", "veto_reasons", "decision", "outcome", "source"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)
    return filter_ledger_symbols(df, symbols)


def rule_hits(df: pd.DataFrame) -> pd.DataFrame:
    """Explode rows into (rule_id, row) pairs wherever a playbook rule fired."""
    if df.empty:
        return pd.DataFrame(columns=["rule_id"])
    text = df["gate_results"].str.cat(df["veto_reasons"], sep=" ")
    records: list[dict[str, Any]] = []
    for idx, blob in text.items():
        for rule_id in set(_RULE_HIT_RE.findall(blob)):
            rec = df.loc[idx].to_dict()
            rec["rule_id"] = rule_id
            records.append(rec)
    return pd.DataFrame(records) if records else pd.DataFrame(columns=["rule_id"])


def _cluster_table(resolved: pd.DataFrame, keys: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if resolved.empty:
        return out
    for group_keys, grp in resolved.groupby(keys):
        if len(grp) < MIN_CLUSTER_N:
            continue
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        pnls = grp["pnl_r"]
        out.append(
            {
                **dict(zip(keys, [str(k) for k in group_keys], strict=True)),
                "n": int(len(grp)),
                "win_rate": round(float((pnls > 0).mean()), 3),
                "expectancy_r": round(float(pnls.mean()), 3),
                "total_r": round(float(pnls.sum()), 2),
            }
        )
    out.sort(key=lambda d: d["expectancy_r"])
    return out


def build_reflection_stats(
    df: pd.DataFrame,
    *,
    window_days: int = 1,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate view of the ledger for the digest + LLM prompt."""
    now = now or datetime.now(timezone.utc)
    empty = {
        "generated_at": now.isoformat(),
        "total_rows": 0,
        "resolved_rows": 0,
    }
    if df.empty:
        return empty

    resolved = df[df["pnl_r"].notna()].copy()
    executed = resolved[resolved["decision"] == "EXECUTED"]
    vetoed = resolved[resolved["decision"] == "VETOED"]

    stats: dict[str, Any] = {
        "generated_at": now.isoformat(),
        "total_rows": int(len(df)),
        "resolved_rows": int(len(resolved)),
        "executed": {
            "n": int(len(executed)),
            "expectancy_r": round(float(executed["pnl_r"].mean()), 3) if len(executed) else None,
            "total_r": round(float(executed["pnl_r"].sum()), 2) if len(executed) else 0.0,
        },
        "vetoed_shadow": {
            "n": int(len(vetoed)),
            "expectancy_r": round(float(vetoed["pnl_r"].mean()), 3) if len(vetoed) else None,
            "total_r": round(float(vetoed["pnl_r"].sum()), 2) if len(vetoed) else 0.0,
        },
        "clusters_symbol_strategy_regime": _cluster_table(
            resolved, ["symbol", "strategy", "regime"]
        )[:15],
        "clusters_strategy_side": _cluster_table(resolved, ["strategy", "side"])[:10],
        "worst_fingerprints": _worst_fingerprints(resolved),
        "rule_performance": _rule_performance(df),
        "drift_flags": _drift_flags(resolved),
        # period_window = current review cadence (e.g. 7d when reflecting weekly).
        # last_24h kept as alias for older digest/prompt consumers.
        "period_window": _window_summary(resolved, now=now, days=window_days),
    }
    stats["last_24h"] = stats["period_window"]
    return stats


def _worst_fingerprints(resolved: pd.DataFrame, top: int = 8) -> list[dict[str, Any]]:
    if resolved.empty or "setup_fingerprint" not in resolved.columns:
        return []
    out = []
    for fp, grp in resolved.groupby("setup_fingerprint"):
        if not str(fp) or len(grp) < 3:
            continue
        pnls = grp["pnl_r"]
        out.append(
            {
                "fingerprint": str(fp),
                "n": int(len(grp)),
                "loss_rate": round(float((pnls <= 0).mean()), 3),
                "expectancy_r": round(float(pnls.mean()), 3),
                "symbol": str(grp["symbol"].iloc[0]),
                "strategy": str(grp["strategy"].iloc[0]),
            }
        )
    out.sort(key=lambda d: (d["expectancy_r"], -d["n"]))
    return out[:top]


def _rule_performance(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Per-rule outcome stats over all resolved rows the rule fired on.

    For probation rules this measures what the rule WOULD have saved (trades
    proceeded); for active VETO rules the fired rows are vetoed and the pnl_r
    is the shadow (virtual) outcome, i.e. what the rule cost/saved.
    """
    hits = rule_hits(df)
    if hits.empty:
        return []
    hits["pnl_r"] = pd.to_numeric(hits["pnl_r"], errors="coerce")
    resolved = hits[hits["pnl_r"].notna()]
    out = []
    for rule_id, grp in resolved.groupby("rule_id"):
        pnls = grp["pnl_r"]
        out.append(
            {
                "rule_id": str(rule_id),
                "fired_resolved_n": int(len(grp)),
                "fired_total_n": int((hits["rule_id"] == rule_id).sum()),
                "expectancy_r": round(float(pnls.mean()), 3),
                "win_rate": round(float((pnls > 0).mean()), 3),
            }
        )
    out.sort(key=lambda d: d["expectancy_r"])
    return out


def _drift_flags(resolved: pd.DataFrame, window: int = 30) -> list[str]:
    """Strategy decay: rolling expectancy of the last `window` trades vs prior."""
    flags: list[str] = []
    if resolved.empty:
        return flags
    for (symbol, strategy), grp in resolved.groupby(["symbol", "strategy"]):
        grp = grp.sort_values("ts_dt")
        if len(grp) < window * 2:
            continue
        recent = float(grp["pnl_r"].tail(window).mean())
        prior = float(grp["pnl_r"].iloc[:-window].tail(window).mean())
        if prior > 0 and recent < 0:
            flags.append(
                f"{symbol}/{strategy}: expectancy flipped "
                f"{prior:+.2f}R -> {recent:+.2f}R over last {window} trades"
            )
    return flags


def _window_summary(
    resolved: pd.DataFrame, *, now: datetime, days: int
) -> dict[str, Any]:
    cutoff = now - timedelta(days=days)
    recent = resolved[resolved["ts_dt"] >= cutoff]
    if recent.empty:
        return {"n": 0}
    pnls = recent["pnl_r"]
    return {
        "n": int(len(recent)),
        "expectancy_r": round(float(pnls.mean()), 3),
        "total_r": round(float(pnls.sum()), 2),
        "by_symbol": {
            str(sym): round(float(g["pnl_r"].sum()), 2)
            for sym, g in recent.groupby("symbol")
        },
    }
