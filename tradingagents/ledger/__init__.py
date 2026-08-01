"""Episodic trade ledger — Parquet store + shadow outcome tracking + memory gates."""

from tradingagents.ledger.schema import (
    LedgerRow,
    allocation_size,
    build_ledger_row,
    compute_fingerprint,
    effective_risk_dollars,
    risk_based_size,
)
from tradingagents.ledger.writer import TradeLedger

__all__ = [
    "LedgerRow",
    "TradeLedger",
    "ShadowTracker",
    "LedgerIndex",
    "MemoryGateEngine",
    "Playbook",
    "CircuitBreakers",
    "build_ledger_row",
    "compute_fingerprint",
    "allocation_size",
    "effective_risk_dollars",
    "risk_based_size",
]


def __getattr__(name: str):
    if name == "ShadowTracker":
        from tradingagents.ledger.shadow import ShadowTracker

        return ShadowTracker
    if name == "LedgerIndex":
        from tradingagents.ledger.index import LedgerIndex

        return LedgerIndex
    if name == "MemoryGateEngine":
        from tradingagents.ledger.gates import MemoryGateEngine

        return MemoryGateEngine
    if name == "Playbook":
        from tradingagents.ledger.playbook import Playbook

        return Playbook
    if name == "CircuitBreakers":
        from tradingagents.ledger.breakers import CircuitBreakers

        return CircuitBreakers
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
