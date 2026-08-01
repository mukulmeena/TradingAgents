"""Deterministic playbook rule lifecycle: promote / retire from ledger evidence.

No LLM involvement — every decision cites fired-trade counts and expectancy so
it can be audited straight from the ledger.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

from tradingagents.ledger.playbook import Playbook
from tradingagents.live.config import (
    MAX_PROBATION_RULES,
    RULE_PROMOTE_MAX_EXPECTANCY,
    RULE_PROMOTE_MIN_HITS,
    RULE_RETIRE_MIN_EXPECTANCY,
    RULE_RETIRE_MIN_HITS,
)
from tradingagents.reflection.stats import rule_hits

logger = logging.getLogger(__name__)


@dataclass
class LifecycleChange:
    rule_id: str
    old_status: str
    new_status: str
    reason: str


def enforce_probation_ceiling(
    playbook: Playbook,
    *,
    max_probation: int = MAX_PROBATION_RULES,
    now: datetime | None = None,
) -> list[LifecycleChange]:
    """Retire oldest weak probation rules when over the hard ceiling.

    Prefer retiring rules with no/weak evidence first (fewest lifecycle_n,
    then least-negative expectancy, then oldest created).
    """
    now = now or datetime.now(timezone.utc)
    stamp = now.isoformat()
    changes: list[LifecycleChange] = []
    probation = [r for r in playbook.rules if r.status == "probation"]
    overflow = len(probation) - int(max_probation)
    if overflow <= 0:
        return changes

    def _rank(rule) -> tuple:
        ev = rule.evidence or {}
        n = int(ev.get("lifecycle_n") or 0)
        exp = float(ev.get("lifecycle_expectancy_r") or 0.0)
        # Retire first: low n, high (worse for veto) expectancy, oldest created
        return (n, exp, str(rule.created or ""))

    to_retire = sorted(probation, key=_rank)[:overflow]
    for rule in to_retire:
        changes.append(
            LifecycleChange(
                rule_id=rule.rule_id,
                old_status="probation",
                new_status="retired",
                reason=(
                    f"probation ceiling {max_probation}: retired oldest/weak "
                    f"(n={int((rule.evidence or {}).get('lifecycle_n') or 0)})"
                ),
            )
        )
        rule.status = "retired"
        rule.last_confirmed = stamp
    return changes


def evaluate_lifecycle(
    playbook: Playbook,
    ledger_df: pd.DataFrame,
    *,
    now: datetime | None = None,
    promote_min_hits: int = RULE_PROMOTE_MIN_HITS,
    promote_max_expectancy: float = RULE_PROMOTE_MAX_EXPECTANCY,
    retire_min_hits: int = RULE_RETIRE_MIN_HITS,
    retire_min_expectancy: float = RULE_RETIRE_MIN_EXPECTANCY,
    max_probation: int = MAX_PROBATION_RULES,
) -> list[LifecycleChange]:
    """Compute status changes; mutates `playbook` in memory (caller saves).

    Semantics of fired-trade pnl_r:
    - probation rule: trades proceeded, so expectancy is what the rule would
      have prevented. Negative expectancy => the rule earns promotion.
    - active VETO rule: fired rows were vetoed; pnl_r is the shadow outcome,
      i.e. what the veto cost (positive) or saved (negative).
    Either way: expectancy <= promote threshold => rule is right;
    expectancy >= retire threshold => rule blocks winners => retire.
    """
    now = now or datetime.now(timezone.utc)
    stamp = now.isoformat()
    changes: list[LifecycleChange] = []
    if ledger_df.empty:
        changes.extend(enforce_probation_ceiling(playbook, max_probation=max_probation, now=now))
        return changes

    hits = rule_hits(ledger_df)
    if hits.empty:
        changes.extend(enforce_probation_ceiling(playbook, max_probation=max_probation, now=now))
        return changes
    hits["pnl_r"] = pd.to_numeric(hits["pnl_r"], errors="coerce")
    resolved = hits[hits["pnl_r"].notna()]

    for rule in playbook.rules:
        if rule.status == "retired":
            continue
        fired = resolved[resolved["rule_id"] == rule.rule_id]
        n = int(len(fired))
        if n == 0:
            continue
        expectancy = float(fired["pnl_r"].mean())

        if (
            rule.status == "probation"
            and n >= promote_min_hits
            and expectancy <= promote_max_expectancy
        ):
            changes.append(
                LifecycleChange(
                    rule_id=rule.rule_id,
                    old_status="probation",
                    new_status="active",
                    reason=(
                        f"fired on {n} resolved trades with expectancy "
                        f"{expectancy:+.3f}R <= {promote_max_expectancy:+.2f}R"
                    ),
                )
            )
            rule.status = "active"
            rule.last_confirmed = stamp
            rule.evidence = {
                **(rule.evidence or {}),
                "lifecycle_n": n,
                "lifecycle_expectancy_r": round(expectancy, 3),
            }
            continue

        if n >= retire_min_hits and expectancy >= retire_min_expectancy:
            changes.append(
                LifecycleChange(
                    rule_id=rule.rule_id,
                    old_status=rule.status,
                    new_status="retired",
                    reason=(
                        f"fired on {n} resolved trades with expectancy "
                        f"{expectancy:+.3f}R >= {retire_min_expectancy:+.2f}R "
                        "(rule blocks winners)"
                    ),
                )
            )
            rule.status = "retired"
            rule.last_confirmed = stamp
            rule.evidence = {
                **(rule.evidence or {}),
                "lifecycle_n": n,
                "lifecycle_expectancy_r": round(expectancy, 3),
            }

    changes.extend(enforce_probation_ceiling(playbook, max_probation=max_probation, now=now))

    for c in changes:
        logger.info(
            "lifecycle %s: %s -> %s (%s)", c.rule_id, c.old_status, c.new_status, c.reason
        )
    return changes
