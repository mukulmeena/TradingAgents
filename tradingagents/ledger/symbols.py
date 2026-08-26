"""Symbol helpers shared by ledger, playbook, and offline reflection."""

from __future__ import annotations

_GOLD_COMPACT = frozenset({"XAUUSD", "GCF", "GOLD", "XAUUSDSTD", "XAUUSDT"})


def is_gold_symbol(symbol: str | None) -> bool:
    raw = str(symbol or "").upper().replace("/", "").replace("-", "").replace("_", "")
    compact = raw.replace(".", "")
    if compact in _GOLD_COMPACT:
        return True
    return "XAU" in compact
