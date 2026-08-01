"""Append-only Parquet trade ledger with background writer thread."""

from __future__ import annotations

import contextlib
import logging
import os
import queue
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.ledger.schema import LedgerRow

logger = logging.getLogger(__name__)


class TradeLedger:
    """Queue → background thread → monthly Parquet per symbol.

    Hot path only enqueues; disk I/O never blocks candle-close handlers.
    Writer failures are logged and swallowed so trading continues.
    """

    def __init__(self, root: Path, *, flush_interval_s: float = 0.25) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._flush_interval_s = flush_interval_s
        self._thread = threading.Thread(
            target=self._run, name="trade-ledger-writer", daemon=True
        )
        self._thread.start()

    def log_signal(self, row: LedgerRow) -> None:
        try:
            self._q.put(("append", row.to_dict()))
        except Exception:  # noqa: BLE001 — never break live loop
            logger.exception("ledger log_signal enqueue failed")

    def update_outcome(
        self,
        signal_id: str,
        *,
        symbol: str,
        outcome: str,
        pnl_r: float,
        mae_r: float,
        mfe_r: float,
        bars_held: int,
        exit_ts: str,
        ts_hint: str | None = None,
    ) -> None:
        try:
            self._q.put(
                (
                    "outcome",
                    {
                        "signal_id": signal_id,
                        "symbol": symbol.upper(),
                        "outcome": outcome,
                        "pnl_r": float(pnl_r),
                        "mae_r": float(mae_r),
                        "mfe_r": float(mfe_r),
                        "bars_held": int(bars_held),
                        "exit_ts": exit_ts,
                        "ts_hint": ts_hint,
                    },
                )
            )
        except Exception:  # noqa: BLE001
            logger.exception("ledger update_outcome enqueue failed signal_id=%s", signal_id)

    def load_recent(
        self,
        symbol: str | None = None,
        *,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Best-effort read for later phases / inspection (not used in hot path)."""
        rows: list[dict[str, Any]] = []
        try:
            symbols = [symbol.upper()] if symbol else [
                p.name for p in self.root.iterdir() if p.is_dir()
            ]
            for sym in symbols:
                sym_dir = self.root / sym
                if not sym_dir.is_dir():
                    continue
                files = sorted(sym_dir.glob("*.parquet"), reverse=True)
                for path in files:
                    try:
                        df = pd.read_parquet(path)
                    except Exception:  # noqa: BLE001
                        logger.exception("ledger read failed path=%s", path)
                        continue
                    for rec in df.to_dict(orient="records"):
                        rows.append(rec)
                        if len(rows) >= limit:
                            return rows[:limit]
        except Exception:  # noqa: BLE001
            logger.exception("ledger load_recent failed")
        return rows[:limit]

    def flush(self, timeout: float = 30.0) -> bool:
        """Block until every op queued before this call is on disk.

        Used by walk-forward reflection / retrain so readers never open a
        half-written monthly parquet (Arrow 'Invalid column metadata').
        """
        if self._stop.is_set():
            return not self._thread.is_alive()
        done = threading.Event()
        try:
            self._q.put(("flush", done))
        except Exception:  # noqa: BLE001
            logger.exception("ledger flush enqueue failed")
            return False
        if not done.wait(timeout=timeout):
            logger.warning("ledger flush timed out after %.1fs", timeout)
            return False
        return True

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._q.put(("stop", None))
        self._thread.join(timeout=timeout)

    # --- background worker ---

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                kind, payload = self._q.get(timeout=self._flush_interval_s)
            except queue.Empty:
                continue
            if kind == "stop":
                break
            self._handle(kind, payload)

        # Drain remaining (including any late flush waiters)
        while True:
            try:
                kind, payload = self._q.get_nowait()
            except queue.Empty:
                break
            if kind == "stop":
                continue
            self._handle(kind, payload, drain=True)

    def _handle(self, kind: str, payload: Any, *, drain: bool = False) -> None:
        try:
            if kind == "flush":
                if isinstance(payload, threading.Event):
                    payload.set()
                return
            if kind == "append":
                self._append_row(payload)
            elif kind == "outcome":
                self._apply_outcome(payload)
        except Exception:  # noqa: BLE001 — isolate write failures
            label = "drain" if drain else "writer op"
            logger.exception("ledger %s failed kind=%s", label, kind)
            if kind == "flush" and isinstance(payload, threading.Event):
                payload.set()

    def _month_path(self, symbol: str, ts: str) -> Path:
        # ts is ISO; take YYYY-MM
        month = (ts or "")[:7]
        if len(month) < 7:
            month = pd.Timestamp.utcnow().strftime("%Y-%m")
        sym_dir = self.root / symbol.upper()
        sym_dir.mkdir(parents=True, exist_ok=True)
        return sym_dir / f"{month}.parquet"

    def _append_row(self, row: dict[str, Any]) -> None:
        path = self._month_path(str(row.get("symbol", "UNKNOWN")), str(row.get("ts", "")))
        df_new = pd.DataFrame([_normalize_row(row)])
        if path.exists():
            try:
                existing = pd.read_parquet(path)
                df = _concat_ledger_frames(existing, df_new)
            except Exception:  # noqa: BLE001
                logger.exception("ledger concat failed; writing new only path=%s", path)
                df = df_new
        else:
            df = df_new
        _atomic_to_parquet(df, path)

    def _apply_outcome(self, payload: dict[str, Any]) -> None:
        signal_id = payload["signal_id"]
        symbol = payload["symbol"]
        ts_hint = payload.get("ts_hint") or ""
        paths: list[Path] = []
        if ts_hint:
            paths.append(self._month_path(symbol, ts_hint))
        sym_dir = self.root / symbol
        if sym_dir.is_dir():
            for p in sorted(sym_dir.glob("*.parquet"), reverse=True):
                if p not in paths:
                    paths.append(p)

        for path in paths:
            if not path.exists():
                continue
            try:
                df = pd.read_parquet(path)
            except Exception:  # noqa: BLE001
                logger.exception("ledger outcome read failed path=%s", path)
                continue
            if "signal_id" not in df.columns:
                continue
            mask = df["signal_id"] == signal_id
            if not mask.any():
                continue
            for col, key in (
                ("outcome", "outcome"),
                ("pnl_r", "pnl_r"),
                ("mae_r", "mae_r"),
                ("mfe_r", "mfe_r"),
                ("bars_held", "bars_held"),
                ("exit_ts", "exit_ts"),
            ):
                if col not in df.columns:
                    df[col] = None
                df.loc[mask, col] = payload[key]
            _atomic_to_parquet(df, path)
            return
        logger.warning(
            "ledger outcome: signal_id=%s not found under %s", signal_id, symbol
        )


def _atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write via temp + replace so concurrent readers never see a torn file."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False)
        last_err: Exception | None = None
        for attempt in range(8):
            try:
                os.replace(tmp, path)
                return
            except PermissionError as exc:  # Windows: reader may hold destination
                last_err = exc
                time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except Exception:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()
        raise


def _concat_ledger_frames(existing: pd.DataFrame, df_new: pd.DataFrame) -> pd.DataFrame:
    """Concat without pandas FutureWarning on all-NA outcome columns.

    Open signal rows have outcome/pnl_r/… as None; dropping all-NA columns
    before concat retains prior dtype inference behavior.
    """
    left = existing.dropna(axis=1, how="all") if not existing.empty else existing
    right = df_new.dropna(axis=1, how="all") if not df_new.empty else df_new
    return pd.concat([left, right], ignore_index=True)


def _normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Flatten list fields for Parquet friendliness."""
    out = dict(row)
    reasons = out.get("veto_reasons")
    if isinstance(reasons, list):
        out["veto_reasons"] = "|".join(str(r) for r in reasons)
    feats = out.get("features")
    if isinstance(feats, dict):
        # Keep as JSON string so schema stays stable across feature sets
        import json

        out["features"] = json.dumps(feats, sort_keys=True, default=str)
    return out
