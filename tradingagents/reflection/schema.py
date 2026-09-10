"""Validation for LLM-proposed playbook rules.

The LLM's output is untrusted. A proposed rule is only accepted if it passes
every check here, and it always enters as *probation* regardless of what the
LLM claims.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from tradingagents.ledger.playbook import PlaybookRule
from tradingagents.ledger.symbols import is_gold_symbol
from tradingagents.live.config import GATE_FEATURE_KEYS, REFLECTION_MIN_EVIDENCE

logger = logging.getLogger(__name__)

ALLOWED_OPS = {"<", "<=", ">", ">=", "==", "!="}
ALLOWED_ACTIONS = {"VETO", "SIZE_DOWN_50", "LOG"}
ALLOWED_SCOPE_KEYS = {"symbol", "strategy", "side", "regime"}
ALLOWED_FEATURES = set(GATE_FEATURE_KEYS) | {
    "atr",
    "rsi",
    "bb_width",
    "volume_zscore",
}
ALLOWED_STRATEGIES = {
    "breakout",
    "trend_pullback",
    "range_mean_reversion",
    "volatility_expansion",
    "liquidity_sweep",
    "*",
    "ANY",
}


@dataclass
class ValidationResult:
    ok: bool
    rule: PlaybookRule | None = None
    errors: list[str] = field(default_factory=list)


def validate_proposed_rule(
    proposal: dict[str, Any],
    ledger_df: pd.DataFrame,
    *,
    rule_id: str,
    created: str,
    min_evidence: int = REFLECTION_MIN_EVIDENCE,
    allowed_symbols: list[str] | tuple[str, ...] | None = None,
) -> ValidationResult:
    errors: list[str] = []

    scope = proposal.get("scope")
    if not isinstance(scope, dict) or not scope:
        errors.append("scope missing or not an object")
        scope = {}
    for key in scope:
        if key not in ALLOWED_SCOPE_KEYS:
            errors.append(f"scope key {key!r} not allowed")
    if allowed_symbols:
        raw_sym = str(scope.get("symbol") or "").strip()
        if raw_sym and raw_sym.upper() not in {"*", "ANY"}:
            wanted = {str(s).strip().upper() for s in allowed_symbols}
            gold_only = all(is_gold_symbol(s) for s in wanted)
            ok = raw_sym.upper() in wanted or (gold_only and is_gold_symbol(raw_sym))
            if not ok:
                errors.append(
                    f"scope.symbol {raw_sym!r} outside reflection universe {sorted(wanted)}"
                )
    strat = scope.get("strategy")
    strat_values = strat if isinstance(strat, list) else [strat] if strat else []
    for s in strat_values:
        if str(s) not in ALLOWED_STRATEGIES:
            errors.append(f"unknown strategy {s!r}")

    condition = proposal.get("condition")
    if not isinstance(condition, dict) or not condition:
        errors.append("condition missing or not an object")
        condition = {}
    else:
        feature = str(condition.get("feature") or "")
        op = str(condition.get("op") or "")
        if feature not in ALLOWED_FEATURES:
            errors.append(f"feature {feature!r} not in whitelist")
        if op not in ALLOWED_OPS:
            errors.append(f"op {op!r} not allowed")
        try:
            float(condition.get("value"))
        except (TypeError, ValueError):
            errors.append("condition.value is not numeric")

    action = str(proposal.get("action") or "").upper()
    if action not in ALLOWED_ACTIONS:
        errors.append(f"action {action!r} not allowed")

    evidence_ids = proposal.get("evidence_signal_ids")
    if not isinstance(evidence_ids, list):
        evidence_ids = []
    evidence_ids = [str(e) for e in evidence_ids if str(e).strip()]
    verified = _verify_evidence(evidence_ids, ledger_df)
    if len(verified) < min_evidence:
        errors.append(
            f"evidence: {len(verified)} verified cited trades "
            f"(need >= {min_evidence})"
        )

    if errors:
        return ValidationResult(ok=False, errors=errors)

    rule = PlaybookRule(
        rule_id=rule_id,
        scope=dict(scope),
        condition=dict(condition),
        action=action,
        evidence={
            "signal_ids": verified,
            "n_cited": len(verified),
            "llm_rationale": str(proposal.get("rationale") or "")[:500],
        },
        status="probation",  # LLM proposals never start active
        created=created,
        last_confirmed=created,
    )
    return ValidationResult(ok=True, rule=rule)


def _verify_evidence(signal_ids: list[str], ledger_df: pd.DataFrame) -> list[str]:
    """Keep only cited signal_ids that exist in the ledger with resolved outcomes."""
    if ledger_df.empty or "signal_id" not in ledger_df.columns:
        return []
    resolved = ledger_df[ledger_df["pnl_r"].notna()]
    known = set(resolved["signal_id"].astype(str))
    return [sid for sid in signal_ids if sid in known]
