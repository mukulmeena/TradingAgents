"""Episodic trade ledger — Parquet store + shadow outcome tracking + memory gates."""

from tradingagents.ledger.schema import (
    LedgerRow,
    allocation_size,
    build_ledger_row,
    compute_fingerprint,
    effective_risk_dollars,
    risk_based_size,
    risk_to_stop_size,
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
    "PropRiskGate",
    "PropGateResult",
    "build_ledger_row",
    "compute_fingerprint",
    "allocation_size",
    "effective_risk_dollars",
    "risk_based_size",
    "risk_to_stop_size",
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
    if name == "PropRiskGate":
        from tradingagents.ledger.prop_gates import PropRiskGate

        return PropRiskGate
    if name == "PropGateResult":
        from tradingagents.ledger.prop_gates import PropGateResult

        return PropGateResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
