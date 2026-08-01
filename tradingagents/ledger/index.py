"""In-memory ledger index for O(1)/fast similar-setup and fingerprint stats."""

from __future__ import annotations

import json
import logging
import math
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tradingagents.live.config import GATE_FEATURE_KEYS, GATE_KNN_K

logger = logging.getLogger(__name__)


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            return ts.to_pydatetime().replace(tzinfo=timezone.utc)
        return ts.tz_convert("UTC").to_pydatetime()
    except Exception:  # noqa: BLE001
        return None


def _parse_features(raw: Any) -> dict[str, float]:
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items() if v is not None}
    if isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return {str(k): float(v) for k, v in data.items() if v is not None}
        except Exception:  # noqa: BLE001
            return {}
    return {}


@dataclass
class IndexRow:
    signal_id: str
    ts: str
    symbol: str
    strategy: str
    side: str
    regime: str
    setup_fingerprint: str
    features: dict[str, float]
    decision: str
    outcome: str | None = None
    pnl_r: float | None = None
    source: str = "live"
    ts_dt: datetime | None = None

    @property
    def resolved(self) -> bool:
        return self.pnl_r is not None

    @property
    def won(self) -> bool:
        return self.pnl_r is not None and float(self.pnl_r) > 0


@dataclass
class SimilarStats:
    n: int = 0
    wins: int = 0
    win_rate: float = 0.0
    expectancy: float = 0.0  # recency-weighted mean pnl_r
    raw_expectancy: float = 0.0
    recent_loss_ts: str | None = None


@dataclass
class FingerprintStats:
    n: int = 0
    losses: int = 0
    loss_rate: float = 0.0
    expectancy: float = 0.0
    last_loss_ts: str | None = None


@dataclass
class LedgerIndex:
    """Startup-loaded memory over ledger parquet rows."""

    root: Path
    feature_keys: tuple[str, ...] = GATE_FEATURE_KEYS
    knn_k: int = GATE_KNN_K
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    _by_id: dict[str, IndexRow] = field(default_factory=dict, repr=False)
    _by_key: dict[tuple[str, str, str, str], list[str]] = field(
        default_factory=lambda: defaultdict(list), repr=False
    )
    _by_fp: dict[str, list[str]] = field(
        default_factory=lambda: defaultdict(list), repr=False
    )

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    @property
    def n_rows(self) -> int:
        with self._lock:
            return len(self._by_id)

    def load(self) -> int:
        """Load all parquet rows under root. Returns row count."""
        loaded = 0
        if not self.root.exists():
            return 0
        for path in sorted(self.root.rglob("*.parquet")):
            # Skip verification/test subdirs
            if any(p.startswith("_") for p in path.parts):
                continue
            try:
                df = pd.read_parquet(path)
            except Exception:  # noqa: BLE001
                logger.exception("LedgerIndex load failed path=%s", path)
                continue
            for rec in df.to_dict(orient="records"):
                row = self._row_from_record(rec)
                if row is None:
                    continue
                self._upsert(row)
                loaded += 1
        logger.info("LedgerIndex loaded %d rows from %s", loaded, self.root)
        return loaded

    def add_row(self, row: IndexRow | dict[str, Any]) -> None:
        if isinstance(row, dict):
            parsed = self._row_from_record(row)
            if parsed is None:
                return
            row = parsed
        self._upsert(row)

    def resolve_outcome(
        self,
        signal_id: str,
        *,
        outcome: str,
        pnl_r: float,
    ) -> None:
        with self._lock:
            existing = self._by_id.get(signal_id)
            if existing is None:
                return
            existing.outcome = outcome
            existing.pnl_r = float(pnl_r)

    def similar_stats(
        self,
        *,
        symbol: str,
        strategy: str,
        side: str,
        regime: str,
        features: dict[str, float] | None = None,
        now: datetime | None = None,
        half_life_days: float = 14.0,
    ) -> SimilarStats:
        """Exact bucket stats + optional kNN blend within same strategy/side."""
        now = now or datetime.now(timezone.utc)
        with self._lock:
            key = (symbol.upper(), strategy, side.upper(), regime)
            ids = list(self._by_key.get(key, []))
            rows = [self._by_id[i] for i in ids if i in self._by_id]
            resolved = [r for r in rows if r.resolved]

            # Augment with kNN neighbors from same strategy+side (any regime)
            if features and self.knn_k > 0:
                knn = self._knn_neighbors(
                    strategy=strategy,
                    side=side,
                    features=features,
                    exclude_ids={r.signal_id for r in resolved},
                )
                for r in knn:
                    if r.resolved and r not in resolved:
                        resolved.append(r)

            if not resolved:
                return SimilarStats()

            weights: list[float] = []
            pnls: list[float] = []
            wins = 0
            recent_loss_ts: str | None = None
            for r in resolved:
                pnl = float(r.pnl_r or 0.0)
                pnls.append(pnl)
                if pnl > 0:
                    wins += 1
                else:
                    if recent_loss_ts is None or (r.ts and r.ts > recent_loss_ts):
                        recent_loss_ts = r.ts
                age_days = 0.0
                if r.ts_dt is not None:
                    age_days = max(0.0, (now - r.ts_dt).total_seconds() / 86400.0)
                w = math.exp(-math.log(2) * age_days / max(half_life_days, 1e-6))
                weights.append(w)

            wsum = sum(weights) or 1.0
            expectancy = sum(w * p for w, p in zip(weights, pnls, strict=True)) / wsum
            raw_exp = sum(pnls) / len(pnls)
            return SimilarStats(
                n=len(resolved),
                wins=wins,
                win_rate=wins / len(resolved),
                expectancy=float(expectancy),
                raw_expectancy=float(raw_exp),
                recent_loss_ts=recent_loss_ts,
            )

    def fingerprint_stats(self, fingerprint: str) -> FingerprintStats:
        with self._lock:
            ids = list(self._by_fp.get(fingerprint, []))
            rows = [self._by_id[i] for i in ids if i in self._by_id and self._by_id[i].resolved]
            if not rows:
                return FingerprintStats()
            losses = sum(1 for r in rows if float(r.pnl_r or 0.0) <= 0)
            pnls = [float(r.pnl_r or 0.0) for r in rows]
            last_loss = None
            for r in sorted(rows, key=lambda x: x.ts or "", reverse=True):
                if float(r.pnl_r or 0.0) <= 0:
                    last_loss = r.ts
                    break
            return FingerprintStats(
                n=len(rows),
                losses=losses,
                loss_rate=losses / len(rows),
                expectancy=sum(pnls) / len(pnls),
                last_loss_ts=last_loss,
            )

    def last_loss_for_fingerprint(self, fingerprint: str) -> IndexRow | None:
        with self._lock:
            ids = list(self._by_fp.get(fingerprint, []))
            best: IndexRow | None = None
            for sid in ids:
                r = self._by_id.get(sid)
                if r is None or not r.resolved or float(r.pnl_r or 0.0) > 0:
                    continue
                if best is None or (r.ts or "") > (best.ts or ""):
                    best = r
            return best

    def _knn_neighbors(
        self,
        *,
        strategy: str,
        side: str,
        features: dict[str, float],
        exclude_ids: set[str],
    ) -> list[IndexRow]:
        query = self._feature_vec(features)
        if query is None:
            return []
        candidates: list[tuple[float, IndexRow]] = []
        for row in self._by_id.values():
            if row.signal_id in exclude_ids:
                continue
            if row.strategy != strategy or row.side.upper() != side.upper():
                continue
            if not row.resolved:
                continue
            vec = self._feature_vec(row.features)
            if vec is None:
                continue
            # Cosine distance
            denom = float(np.linalg.norm(query) * np.linalg.norm(vec)) or 1e-12
            dist = 1.0 - float(np.dot(query, vec) / denom)
            candidates.append((dist, row))
        candidates.sort(key=lambda x: x[0])
        return [r for _, r in candidates[: self.knn_k]]

    def _feature_vec(self, features: dict[str, float]) -> np.ndarray | None:
        vals = [float(features.get(k, 0.0)) for k in self.feature_keys]
        arr = np.asarray(vals, dtype=float)
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def _upsert(self, row: IndexRow) -> None:
        with self._lock:
            prev = self._by_id.get(row.signal_id)
            if prev is not None:
                # Keep outcome if new write hasn't resolved yet
                if row.pnl_r is None and prev.pnl_r is not None:
                    row.outcome = prev.outcome
                    row.pnl_r = prev.pnl_r
            self._by_id[row.signal_id] = row
            key = (row.symbol.upper(), row.strategy, row.side.upper(), row.regime)
            if row.signal_id not in self._by_key[key]:
                self._by_key[key].append(row.signal_id)
            if row.signal_id not in self._by_fp[row.setup_fingerprint]:
                self._by_fp[row.setup_fingerprint].append(row.signal_id)

    @staticmethod
    def _row_from_record(rec: dict[str, Any]) -> IndexRow | None:
        sid = str(rec.get("signal_id") or "").strip()
        if not sid:
            return None
        ts = str(rec.get("ts") or "")
        pnl = rec.get("pnl_r")
        try:
            pnl_f = float(pnl) if pnl is not None and str(pnl) not in ("", "None", "nan") else None
        except (TypeError, ValueError):
            pnl_f = None
        return IndexRow(
            signal_id=sid,
            ts=ts,
            symbol=str(rec.get("symbol") or "").upper(),
            strategy=str(rec.get("strategy") or ""),
            side=str(rec.get("side") or "").upper(),
            regime=str(rec.get("regime") or ""),
            setup_fingerprint=str(rec.get("setup_fingerprint") or ""),
            features=_parse_features(rec.get("features")),
            decision=str(rec.get("decision") or ""),
            outcome=(str(rec["outcome"]) if rec.get("outcome") not in (None, "", "None") else None),
            pnl_r=pnl_f,
            source=str(rec.get("source") or "live"),
            ts_dt=_parse_ts(ts),
        )
