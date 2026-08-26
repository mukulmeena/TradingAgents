"""Prompt builders for the nightly reflection LLM call.

The system prompt is a stable string (cache-friendly prefix); only the user
message changes night to night.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """\
You are the nightly reflection engine of a gold (XAUUSD) prop-trading bot. You receive
aggregated, pre-verified statistics from its GOLD-ONLY trade ledger (executed trades and
shadow-tracked vetoed signals, outcomes in R multiples where 1R = risk to stop).
Do not mention, analyze, or propose rules for any other symbol (no PAXG, EUR, crypto).

In ledger_stats: period_window (also aliased as last_24h) is the CURRENT REVIEW
PERIOD only (e.g. last 7 days when reflecting weekly). Cluster tables, rule
performance, and drift flags are ALL-TIME aggregates — do not confuse the two.

Your job:
1. LESSONS — distill at most 5 short, concrete lessons from the loss/win
   clusters. Each lesson must reference the numbers given (n, expectancy).
   Never invent statistics.
2. PROPOSED RULES — propose at most {max_rules} new machine-checkable veto or
   size-down rules, ONLY where a cluster shows n >= {min_evidence} resolved
   trades with clearly negative expectancy. If nothing qualifies, propose none.
3. DIGEST — 3-6 sentences for the human operator: overall health, notable
   drift, anything needing attention.

Output STRICT JSON only (no markdown fences, no commentary):
{{
  "lessons": ["..."],
  "proposed_rules": [
    {{
      "scope": {{"symbol": "XAUUSD", "strategy": "trend_pullback", "side": "SHORT", "regime": "trend_up__vol_high"}},
      "condition": {{"feature": "adx", "op": "<", "value": 18}},
      "action": "VETO",
      "rationale": "...",
      "evidence_signal_ids": ["..."]
    }}
  ],
  "digest": "..."
}}

Constraints:
- scope.symbol must be XAUUSD (or "*" for the gold sleeve). Never PAXG/EUR/crypto.
- scope keys: symbol/strategy/side/regime, "*" as wildcard. regime may use a
  prefix wildcard like "range__*".
- condition.feature must be one of: {features}.
- condition.op one of: < <= > >= == !=
- action one of: VETO, SIZE_DOWN_50, LOG.
- evidence_signal_ids must be copied verbatim from the evidence lists supplied
  in the input; rules with fewer than {min_evidence} valid ids are discarded.
"""


def build_system_prompt(
    *, max_rules: int, min_evidence: int, features: tuple[str, ...]
) -> str:
    return SYSTEM_PROMPT.format(
        max_rules=max_rules,
        min_evidence=min_evidence,
        features=", ".join(features),
    )


def build_user_prompt(
    stats: dict[str, Any],
    *,
    playbook_rules: list[dict[str, Any]],
    lifecycle_changes: list[dict[str, Any]],
    evidence_pool: dict[str, list[str]],
    learnings_md: str,
) -> str:
    payload = {
        "ledger_stats": stats,
        "current_playbook": playbook_rules,
        "lifecycle_changes_tonight": lifecycle_changes,
        "evidence_signal_ids_by_cluster": evidence_pool,
        "current_learnings_md": learnings_md[-4000:],
    }
    return json.dumps(payload, indent=1, default=str)
