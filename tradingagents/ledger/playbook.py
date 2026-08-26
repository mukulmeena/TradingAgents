"""Machine-readable playbook rules compiled from learnings (Phase 2 seed = hand-written)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tradingagents.ledger.symbols import is_gold_symbol
from tradingagents.quant.types import FeatureSnapshot, TradeCandidate

logger = logging.getLogger(__name__)


@dataclass
class PlaybookHit:
    rule_id: str
    action: str  # VETO | SIZE_DOWN_50 | LOG
    status: str  # active | probation | retired
    reason: str


@dataclass
class PlaybookRule:
    rule_id: str
    scope: dict[str, Any] = field(default_factory=dict)
    condition: dict[str, Any] = field(default_factory=dict)
    action: str = "VETO"
    evidence: dict[str, Any] = field(default_factory=dict)
    status: str = "probation"  # active | probation | retired
    created: str = ""
    last_confirmed: str = ""

    def matches_scope(
        self,
        *,
        symbol: str,
        strategy: str,
        side: str,
        regime: str,
    ) -> bool:
        if self.status == "retired":
            return False
        scope = self.scope or {}
        if "symbol" in scope and str(scope["symbol"]).upper() not in {
            symbol.upper(),
            "*",
            "ANY",
        }:
            return False
        if "strategy" in scope:
            strat = scope["strategy"]
            if isinstance(strat, list):
                if strategy not in strat and "*" not in strat and "ANY" not in strat:
                    return False
            else:
                s = str(strat)
                if s not in {strategy, "*", "ANY"}:
                    return False
        if "side" in scope and str(scope["side"]).upper() not in {
            side.upper(),
            "*",
            "ANY",
        }:
            return False
        if "regime" in scope and str(scope["regime"]) not in {regime, "*", "ANY"}:
            # prefix match for regime families e.g. "range__*"
            reg = str(scope["regime"])
            if reg.endswith("*"):
                if not regime.startswith(reg[:-1]):
                    return False
            else:
                return False
        return True

    def condition_holds(self, features: dict[str, float]) -> bool:
        cond = self.condition or {}
        if not cond:
            return True
        feature = str(cond.get("feature") or "")
        op = str(cond.get("op") or "")
        try:
            threshold = float(cond.get("value"))
        except (TypeError, ValueError):
            return False
        raw = float(features.get(feature, 0.0))
        if op == "<":
            return raw < threshold
        if op == "<=":
            return raw <= threshold
        if op == ">":
            return raw > threshold
        if op == ">=":
            return raw >= threshold
        if op == "==":
            return abs(raw - threshold) < 1e-12
        if op == "!=":
            return abs(raw - threshold) >= 1e-12
        return False


class Playbook:
    def __init__(self, rules: list[PlaybookRule] | None = None, *, path: Path | None = None):
        self.rules = list(rules or [])
        self.path = path

    @classmethod
    def load(cls, path: Path | str) -> Playbook:
        p = Path(path)
        if not p.exists():
            logger.warning("Playbook missing at %s — empty playbook", p)
            return cls(path=p)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            logger.exception("Playbook parse failed path=%s", p)
            return cls(path=p)
        raw_rules = data.get("rules", data if isinstance(data, list) else [])
        rules: list[PlaybookRule] = []
        for item in raw_rules:
            if not isinstance(item, dict) or not item.get("rule_id"):
                continue
            rules.append(
                PlaybookRule(
                    rule_id=str(item["rule_id"]),
                    scope=dict(item.get("scope") or {}),
                    condition=dict(item.get("condition") or {}),
                    action=str(item.get("action") or "VETO").upper(),
                    evidence=dict(item.get("evidence") or {}),
                    status=str(item.get("status") or "probation").lower(),
                    created=str(item.get("created") or ""),
                    last_confirmed=str(item.get("last_confirmed") or ""),
                )
            )
        return cls(rules, path=p)

    def save(self, path: Path | str | None = None) -> Path:
        """Persist rules as JSON. Writes atomically (tmp file + replace)."""
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("Playbook.save: no path given and none stored")
        payload = {
            "version": 1,
            "rules": [
                {
                    "rule_id": r.rule_id,
                    "scope": r.scope,
                    "condition": r.condition,
                    "action": r.action,
                    "evidence": r.evidence,
                    "status": r.status,
                    "created": r.created,
                    "last_confirmed": r.last_confirmed,
                }
                for r in self.rules
            ],
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)
        self.path = target
        return target

    def get(self, rule_id: str) -> PlaybookRule | None:
        for r in self.rules:
            if r.rule_id == rule_id:
                return r
        return None

    def upsert_rule(self, rule: PlaybookRule) -> None:
        existing = self.get(rule.rule_id)
        if existing is None:
            self.rules.append(rule)
        else:
            self.rules[self.rules.index(existing)] = rule

    def drop_rules_outside_symbols(
        self, symbols: list[str] | tuple[str, ...]
    ) -> list[str]:
        """Remove rules pinned to a symbol outside ``symbols`` (wildcards kept)."""
        wanted = {str(s).strip().upper() for s in symbols if str(s).strip()}
        gold_wanted = any(is_gold_symbol(s) for s in wanted)
        dropped: list[str] = []
        kept: list[PlaybookRule] = []
        for rule in self.rules:
            raw = str((rule.scope or {}).get("symbol") or "*").strip()
            if not raw or raw.upper() in {"*", "ANY"}:
                kept.append(rule)
                continue
            if raw.upper() in wanted or (gold_wanted and is_gold_symbol(raw)):
                kept.append(rule)
                continue
            dropped.append(rule.rule_id)
        self.rules = kept
        return dropped

    def set_status(self, rule_id: str, status: str, *, stamp: str = "") -> bool:
        rule = self.get(rule_id)
        if rule is None:
            return False
        rule.status = status.lower()
        if stamp:
            rule.last_confirmed = stamp
        return True

    def next_rule_id(self) -> str:
        best = 0
        for r in self.rules:
            m = re.match(r"^R-(\d+)$", r.rule_id)
            if m:
                best = max(best, int(m.group(1)))
        return f"R-{best + 1:03d}"

    @property
    def n_active(self) -> int:
        return sum(1 for r in self.rules if r.status == "active")

    @property
    def n_probation(self) -> int:
        return sum(1 for r in self.rules if r.status == "probation")

    def evaluate(
        self,
        *,
        symbol: str,
        candidate: TradeCandidate,
        regime: str,
        features: dict[str, float] | FeatureSnapshot,
    ) -> list[PlaybookHit]:
        feats = features.values if isinstance(features, FeatureSnapshot) else features
        side = candidate.direction.value
        hits: list[PlaybookHit] = []
        for rule in self.rules:
            if not rule.matches_scope(
                symbol=symbol,
                strategy=candidate.strategy_name,
                side=side,
                regime=regime,
            ):
                continue
            if not rule.condition_holds(feats):
                continue
            action = rule.action if rule.status == "active" else "LOG"
            hits.append(
                PlaybookHit(
                    rule_id=rule.rule_id,
                    action=action,
                    status=rule.status,
                    reason=f"playbook_{rule.status}:{rule.rule_id}",
                )
            )
        return hits
