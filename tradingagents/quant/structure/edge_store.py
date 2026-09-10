"""LS Edge Store — validated sweep_kind tuples from FN C5 (offline).

Live path: dict lookup only. Rebuild JSON with scripts/build_ls_edge_store.py
from a sandbox trades parquet. Do not compute expectancy in the live loop.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

_DEFAULT_STORE = Path(__file__).resolve().parents[1] / "config" / "ls_edge_store.json"


_KIND_ALIASES = {
    "eqh": "equal_high",
    "eql": "equal_low",
}


def normalize_kind(kind: str | None) -> str:
    k = str(kind or "").strip().lower()
    if not k:
        return "unknown"
    return _KIND_ALIASES.get(k, k)


@lru_cache(maxsize=4)
def load_edge_store(path: str | None = None) -> dict[str, Any]:
    dest = Path(path) if path else _DEFAULT_STORE
    if not dest.is_file():
        return {"source_run": "", "key": "sweep_kind", "edges": []}
    return json.loads(dest.read_text(encoding="utf-8"))


def edge_allows(
    kind: str | None,
    *,
    params: dict[str, Any] | None = None,
    store: dict[str, Any] | None = None,
) -> bool:
    """True if this sweep_kind is a validated edge (min_n / min_exp)."""
    cfg = params or {}
    strat = cfg.get("strategy") or (cfg.get("strategies") or {}).get("liquidity_sweep") or {}
    if not bool(strat.get("use_edge_store", False)):
        return True
    min_n = int(strat.get("edge_min_n", 5))
    min_exp = float(strat.get("edge_min_exp", 0.0))
    payload = store if store is not None else load_edge_store()
    key = normalize_kind(kind)
    for row in payload.get("edges") or []:
        if str(row.get("kind") or "") != key:
            continue
        n = int(row.get("n") or 0)
        exp = float(row.get("exp") or 0.0)
        return n >= min_n and exp > min_exp
    return False
