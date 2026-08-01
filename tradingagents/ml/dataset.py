"""Build X/y from cached backtest (and optional live) ledger rows.

Label leakage guard: outcome / pnl / equity columns are NEVER features.
``decision`` is also excluded (would encode the filters we're trying to learn).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tradingagents.live.config import (
    BACKTEST_ROOT,
    LEDGER_DIR,
    META_FEATURE_KEYS,
    META_TRAIN_ALLOWLIST,
)
from tradingagents.reflection.stats import load_ledger_frame

logger = logging.getLogger(__name__)

# Columns that must never enter X
_LEAK_COLS = frozenset(
    {
        "outcome",
        "pnl_r",
        "mae_r",
        "mfe_r",
        "bars_held",
        "exit_ts",
        "pnl_usd",
        "overall_pnl_usd",
        "equity_after",
        "equity_before",
        "decision",
        "veto_reasons",
        "gate_results",
        "p_win",
        "signal_id",
        "ts",
        "ts_dt",
        "source",
        "setup_fingerprint",
        "entry",
        "stop_loss",
        "take_profit",
        "size",
    }
)


@dataclass
class FeatureSpec:
    """Frozen feature layout saved with the model for identical live inference."""

    numeric_keys: list[str]
    strategies: list[str]
    regimes: list[str]
    sides: list[str]
    symbols: list[str]
    include_quality: bool = True
    include_rr: bool = True

    @property
    def n_features(self) -> int:
        n = len(self.numeric_keys)
        n += len(self.strategies) + len(self.regimes) + len(self.sides) + len(self.symbols)
        if self.include_quality:
            n += 1
        if self.include_rr:
            n += 1
        return n

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_keys": self.numeric_keys,
            "strategies": self.strategies,
            "regimes": self.regimes,
            "sides": self.sides,
            "symbols": self.symbols,
            "include_quality": self.include_quality,
            "include_rr": self.include_rr,
            "n_features": self.n_features,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSpec:
        return cls(
            numeric_keys=list(data["numeric_keys"]),
            strategies=list(data["strategies"]),
            regimes=list(data["regimes"]),
            sides=list(data["sides"]),
            symbols=list(data["symbols"]),
            include_quality=bool(data.get("include_quality", True)),
            include_rr=bool(data.get("include_rr", True)),
        )


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    timestamps: np.ndarray  # datetime64[ns] UTC, sorted
    pnl_r: np.ndarray
    spec: FeatureSpec
    n_rows: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.n_rows = int(len(self.y))


def latest_backtest_run(root: Path | None = None) -> Path | None:
    """Most recent backtest dir that has trades.parquet or a ledger."""
    base = Path(root) if root is not None else BACKTEST_ROOT
    if not base.exists():
        return None
    candidates = sorted(
        [p for p in base.iterdir() if p.is_dir() and not p.name.startswith("_")],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for p in candidates:
        if (p / "trades.parquet").exists() or (p / "ledger").exists():
            return p
    return None


def load_training_frame(
    *,
    run: str | Path | None = None,
    include_live: bool = False,
) -> pd.DataFrame:
    """Load resolved rows from a backtest run (+ optional live ledger)."""
    frames: list[pd.DataFrame] = []

    if run is None:
        run_path = latest_backtest_run()
    else:
        run_path = Path(run)
        if not run_path.is_absolute() and not run_path.exists():
            # treat as run_id under BACKTEST_ROOT
            run_path = BACKTEST_ROOT / str(run)

    if run_path is None or not run_path.exists():
        raise FileNotFoundError(
            f"No backtest run found (looked for {run!r} under {BACKTEST_ROOT})"
        )

    trades = run_path / "trades.parquet"
    if trades.exists():
        df = pd.read_parquet(trades)
        frames.append(df)
        logger.info("Loaded %d rows from %s", len(df), trades)
    else:
        df = load_ledger_frame(run_path / "ledger")
        if not df.empty:
            frames.append(df)
            logger.info("Loaded %d rows from ledger under %s", len(df), run_path)

    if include_live and LEDGER_DIR.exists():
        live = load_ledger_frame(LEDGER_DIR)
        if not live.empty:
            frames.append(live)
            logger.info("Loaded %d live ledger rows", len(live))

    if not frames:
        raise ValueError("No training rows found")

    out = pd.concat(frames, ignore_index=True)
    if "ts_dt" not in out.columns:
        out["ts_dt"] = pd.to_datetime(out.get("ts"), errors="coerce", utc=True)
    else:
        out["ts_dt"] = pd.to_datetime(out["ts_dt"], errors="coerce", utc=True)
    out["pnl_r"] = pd.to_numeric(out.get("pnl_r"), errors="coerce")
    # Deduplicate by signal_id keeping last
    if "signal_id" in out.columns:
        out = out.drop_duplicates(subset=["signal_id"], keep="last")
    return out.reset_index(drop=True)


def _parse_features(raw: Any) -> dict[str, float]:
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items() if _is_num(v)}
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items() if _is_num(v)}
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _is_num(v: Any) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def vectorize_row(
    *,
    features: dict[str, float],
    strategy: str,
    regime: str,
    side: str,
    symbol: str,
    quality_score: float,
    rr: float,
    spec: FeatureSpec,
) -> np.ndarray:
    """Build one feature vector matching ``spec`` (live inference path)."""
    vals: list[float] = []
    for k in spec.numeric_keys:
        try:
            vals.append(float(features.get(k, 0.0)))
        except (TypeError, ValueError):
            vals.append(0.0)
    for s in spec.strategies:
        vals.append(1.0 if strategy == s else 0.0)
    for r in spec.regimes:
        vals.append(1.0 if regime == r else 0.0)
    for sd in spec.sides:
        vals.append(1.0 if side.upper() == sd.upper() else 0.0)
    for sym in spec.symbols:
        vals.append(1.0 if symbol.upper() == sym.upper() else 0.0)
    if spec.include_quality:
        vals.append(float(quality_score))
    if spec.include_rr:
        vals.append(float(rr))
    arr = np.asarray(vals, dtype=np.float64)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def build_dataset(
    *,
    run: str | Path | None = None,
    include_live: bool = False,
    numeric_keys: tuple[str, ...] | None = None,
    min_rows: int = 50,
    allowlist: frozenset[tuple[str, str]] | None = META_TRAIN_ALLOWLIST,
    end_before: str | pd.Timestamp | None = None,
    executed_only: bool = False,
    strategy_filter: str | None = None,
    include_time_features: bool = True,
) -> Dataset:
    """Resolved rows → X, y=1[pnl_r>0], sorted by time.

    When ``allowlist`` is set, keep only (symbol, strategy) pairs in it
    (Step F cleaned matrix). Pass ``allowlist=None`` to train on all rows.
    ``end_before`` keeps rows with ts < cutoff (Year-1 train window).
    """
    df = load_training_frame(run=run, include_live=include_live)
    resolved = df[df["pnl_r"].notna()].copy()
    if executed_only and "decision" in resolved.columns:
        before = len(resolved)
        resolved = resolved[resolved["decision"].astype(str).str.upper() == "EXECUTED"].copy()
        logger.info("META executed_only filter: %d -> %d", before, len(resolved))
    if strategy_filter:
        before = len(resolved)
        resolved = resolved[
            resolved["strategy"].astype(str) == str(strategy_filter)
        ].copy()
        logger.info(
            "META strategy_filter=%s: %d -> %d", strategy_filter, before, len(resolved)
        )
    if end_before is not None:
        cut = pd.Timestamp(end_before)
        if cut.tzinfo is not None:
            cut = cut.tz_convert("UTC").tz_localize(None)
        before = len(resolved)
        ts = pd.to_datetime(resolved["ts_dt"], utc=True, errors="coerce").dt.tz_localize(
            None
        )
        resolved = resolved.loc[ts < cut].copy()
        logger.info("META end_before=%s: %d -> %d", cut, before, len(resolved))
    if allowlist is not None:
        before = len(resolved)
        sym_u = resolved["symbol"].astype(str).str.upper()
        strat_s = resolved["strategy"].astype(str)
        pairs = list(zip(sym_u, strat_s, strict=False))
        resolved = resolved[[p in allowlist for p in pairs]].copy()
        logger.info(
            "META allowlist filter: %d -> %d rows (kept %s)",
            before,
            len(resolved),
            sorted(allowlist),
        )
    if len(resolved) < min_rows:
        raise ValueError(f"Need >= {min_rows} resolved rows, got {len(resolved)}")

    resolved = resolved.sort_values("ts_dt").reset_index(drop=True)
    keys = list(numeric_keys or META_FEATURE_KEYS)
    if include_time_features:
        for extra in ("utc_hour", "utc_dow"):
            if extra not in keys:
                keys.append(extra)

    # Fit categoricals on full training universe (deterministic sorted)
    strategies = sorted({str(s) for s in resolved["strategy"].dropna().unique() if str(s)})
    regimes = sorted({str(r) for r in resolved["regime"].dropna().unique() if str(r)})
    sides = sorted({str(s).upper() for s in resolved["side"].dropna().unique() if str(s)})
    symbols = sorted({str(s).upper() for s in resolved["symbol"].dropna().unique() if str(s)})

    spec = FeatureSpec(
        numeric_keys=keys,
        strategies=strategies,
        regimes=regimes,
        sides=sides,
        symbols=symbols,
    )

    rows: list[np.ndarray] = []
    labels: list[int] = []
    pnls: list[float] = []
    stamps: list[pd.Timestamp] = []

    for _, rec in resolved.iterrows():
        feats = _parse_features(rec.get("features"))
        # Drop any leak keys if they somehow appear inside features JSON
        feats = {k: v for k, v in feats.items() if k not in _LEAK_COLS}
        t = pd.Timestamp(rec["ts_dt"])
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        if include_time_features:
            feats = dict(feats)
            feats["utc_hour"] = float(t.hour)
            feats["utc_dow"] = float(t.dayofweek)
        vec = vectorize_row(
            features=feats,
            strategy=str(rec.get("strategy") or ""),
            regime=str(rec.get("regime") or ""),
            side=str(rec.get("side") or ""),
            symbol=str(rec.get("symbol") or ""),
            quality_score=float(rec.get("quality_score") or 0.0),
            rr=float(rec.get("rr") or 0.0),
            spec=spec,
        )
        rows.append(vec)
        pnl = float(rec["pnl_r"])
        labels.append(1 if pnl > 0 else 0)
        pnls.append(pnl)
        stamps.append(t)

    X = np.vstack(rows)
    y = np.asarray(labels, dtype=np.int32)
    ts_arr = np.asarray([t.to_datetime64() for t in stamps], dtype="datetime64[ns]")
    return Dataset(
        X=X,
        y=y,
        timestamps=ts_arr,
        pnl_r=np.asarray(pnls, dtype=np.float64),
        spec=spec,
        meta={
            "run": str(run) if run is not None else str(latest_backtest_run()),
            "include_live": include_live,
            "n_resolved": int(len(resolved)),
            "win_rate": float(y.mean()),
            "leak_guard": sorted(_LEAK_COLS),
            "allowlist": sorted(allowlist) if allowlist is not None else None,
        },
    )
