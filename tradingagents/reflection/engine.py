"""Nightly reflection engine orchestration.

Pipeline (offline, one LLM call max):
  ledger parquet -> stats -> deterministic rule lifecycle -> optional LLM
  (lessons + proposed rules + digest) -> schema validation -> playbook diff
  (backed up) -> LEARNINGS.md + daily digest.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.ledger.playbook import Playbook
from tradingagents.live.config import (
    DIGESTS_DIR,
    GATE_FEATURE_KEYS,
    LEARNINGS_PATH,
    LEDGER_DIR,
    MAX_PROBATION_RULES,
    PLAYBOOK_PATH,
    REFLECTION_MAX_NEW_RULES,
    REFLECTION_MIN_EVIDENCE,
    REFLECTION_WINDOW_DAYS,
)
from tradingagents.reflection.lifecycle import LifecycleChange, evaluate_lifecycle
from tradingagents.reflection.prompts import build_system_prompt, build_user_prompt
from tradingagents.reflection.schema import validate_proposed_rule
from tradingagents.reflection.stats import build_reflection_stats, load_ledger_frame

logger = logging.getLogger(__name__)

LESSON_LOG_HEADER = "## Lesson log"
_FOREIGN_ASSET_RE = re.compile(
    r"PAXG|EUR-USDT|EURUSD|BTC-USDT|ETH-USDT|BNB-|SOL-USDT|DOGE|crypto book",
    re.IGNORECASE,
)


@dataclass
class ReflectionResult:
    ran_llm: bool = False
    llm_error: str = ""
    stats: dict[str, Any] = field(default_factory=dict)
    lifecycle_changes: list[LifecycleChange] = field(default_factory=list)
    lessons: list[str] = field(default_factory=list)
    accepted_rules: list[str] = field(default_factory=list)
    rejected_rules: list[str] = field(default_factory=list)
    dropped_rules: list[str] = field(default_factory=list)
    digest_text: str = ""
    digest_path: Path | None = None
    learnings_path: Path | None = None
    dry_run: bool = False


class ReflectionEngine:
    def __init__(
        self,
        *,
        ledger_dir: Path = LEDGER_DIR,
        playbook_path: Path = PLAYBOOK_PATH,
        learnings_path: Path = LEARNINGS_PATH,
        digests_dir: Path = DIGESTS_DIR,
        window_days: int = REFLECTION_WINDOW_DAYS,
        max_new_rules: int = REFLECTION_MAX_NEW_RULES,
        min_evidence: int = REFLECTION_MIN_EVIDENCE,
        max_probation: int = MAX_PROBATION_RULES,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        symbols: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.ledger_dir = Path(ledger_dir)
        self.playbook_path = Path(playbook_path)
        self.learnings_path = Path(learnings_path)
        self.digests_dir = Path(digests_dir)
        self.window_days = window_days
        self.max_new_rules = max_new_rules
        self.min_evidence = min_evidence
        self.max_probation = max_probation
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.symbols = tuple(symbols) if symbols else None

    def run(
        self,
        *,
        use_llm: bool = True,
        dry_run: bool = False,
        as_of: datetime | None = None,
    ) -> ReflectionResult:
        now = as_of or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        result = ReflectionResult(dry_run=dry_run)

        df = load_ledger_frame(self.ledger_dir, symbols=self.symbols)
        result.stats = build_reflection_stats(df, window_days=self.window_days, now=now)
        playbook = Playbook.load(self.playbook_path)
        if self.symbols:
            result.dropped_rules = playbook.drop_rules_outside_symbols(self.symbols)
            if result.dropped_rules:
                logger.info(
                    "dropped non-universe playbook rules: %s",
                    ",".join(result.dropped_rules),
                )

        result.lifecycle_changes = evaluate_lifecycle(
            playbook, df, now=now, max_probation=self.max_probation
        )

        llm_payload: dict[str, Any] = {}
        if use_llm:
            try:
                llm_payload = self._call_llm(df, playbook, result, now)
                result.ran_llm = True
            except Exception as exc:  # noqa: BLE001 — LLM failure must not kill the job
                result.llm_error = f"{type(exc).__name__}: {exc}"
                logger.exception("reflection LLM call failed — deterministic parts continue")

        result.lessons = [
            str(x) for x in (llm_payload.get("lessons") or []) if str(x).strip()
        ][:5]
        result.digest_text = str(llm_payload.get("digest") or "").strip()
        if self.symbols:
            result.lessons = [x for x in result.lessons if not _FOREIGN_ASSET_RE.search(x)]
            if _FOREIGN_ASSET_RE.search(result.digest_text):
                result.digest_text = _strip_foreign_sentences(result.digest_text)

        self._apply_proposed_rules(
            llm_payload.get("proposed_rules") or [], df, playbook, result, now
        )

        playbook_dirty = bool(
            result.lifecycle_changes or result.accepted_rules or result.dropped_rules
        )
        if not dry_run:
            if playbook_dirty:
                self._backup_playbook(now)
                playbook.save(self.playbook_path)
            result.learnings_path = self._write_learnings(playbook, result, now)
            result.digest_path = self._write_digest(playbook, result, now)
        return result

    # --- LLM ---

    def _call_llm(
        self,
        df: pd.DataFrame,
        playbook: Playbook,
        result: ReflectionResult,
        now: datetime,
    ) -> dict[str, Any]:
        from tradingagents.default_config import DEFAULT_CONFIG
        from tradingagents.llm_clients.factory import create_llm_client

        provider = self.llm_provider or DEFAULT_CONFIG.get("llm_provider", "openai")
        model = self.llm_model or DEFAULT_CONFIG.get("quick_think_llm", "gpt-5.4-mini")
        client = create_llm_client(provider, model)
        llm = client.get_llm()

        system = build_system_prompt(
            max_rules=self.max_new_rules,
            min_evidence=self.min_evidence,
            features=GATE_FEATURE_KEYS,
        )
        user = build_user_prompt(
            result.stats,
            playbook_rules=[
                {
                    "rule_id": r.rule_id,
                    "scope": r.scope,
                    "condition": r.condition,
                    "action": r.action,
                    "status": r.status,
                }
                for r in playbook.rules
            ],
            lifecycle_changes=[
                {"rule_id": c.rule_id, "change": f"{c.old_status}->{c.new_status}", "reason": c.reason}
                for c in result.lifecycle_changes
            ],
            evidence_pool=_evidence_pool(df, min_n=self.min_evidence),
            learnings_md=_gold_only_learnings_excerpt(self._read_learnings()),
        )
        response = llm.invoke([("system", system), ("user", user)])
        content = getattr(response, "content", response)
        if isinstance(content, list):  # some providers return content blocks
            content = " ".join(
                str(b.get("text", b)) if isinstance(b, dict) else str(b) for b in content
            )
        return _parse_json_reply(str(content))

    def _apply_proposed_rules(
        self,
        proposals: list[Any],
        df: pd.DataFrame,
        playbook: Playbook,
        result: ReflectionResult,
        now: datetime,
    ) -> None:
        stamp = now.isoformat()
        slots = max(0, int(self.max_probation) - playbook.n_probation)
        budget = min(int(self.max_new_rules), slots)
        if budget <= 0 and proposals:
            result.rejected_rules.append(
                f"probation ceiling {self.max_probation}: no new rules accepted"
            )
            return
        for proposal in proposals[:budget]:
            if not isinstance(proposal, dict):
                result.rejected_rules.append("proposal not an object")
                continue
            check = validate_proposed_rule(
                proposal,
                df,
                rule_id=playbook.next_rule_id(),
                created=stamp,
                min_evidence=self.min_evidence,
                allowed_symbols=self.symbols,
            )
            if check.ok and check.rule is not None:
                playbook.upsert_rule(check.rule)
                result.accepted_rules.append(check.rule.rule_id)
            else:
                result.rejected_rules.append(
                    f"{proposal.get('condition')}: {'; '.join(check.errors)}"
                )

    # --- outputs ---

    def _backup_playbook(self, now: datetime) -> None:
        if self.playbook_path.exists():
            backup = self.playbook_path.with_name(
                f"{self.playbook_path.name}.bak-{now.strftime('%Y%m%d-%H%M%S')}"
            )
            shutil.copy2(self.playbook_path, backup)

    def _read_learnings(self) -> str:
        if self.learnings_path.exists():
            return self.learnings_path.read_text(encoding="utf-8")
        return ""

    def _write_learnings(
        self, playbook: Playbook, result: ReflectionResult, now: datetime
    ) -> Path:
        prior_log = _gold_only_lesson_log(_extract_lesson_log(self._read_learnings()))
        date = now.strftime("%Y-%m-%d")

        new_entries = ""
        if result.lessons:
            bullets = "\n".join(f"- {lesson}" for lesson in result.lessons)
            new_entries = f"### {date}\n\n{bullets}\n\n"

        stats = result.stats
        executed = stats.get("executed", {})
        vetoed = stats.get("vetoed_shadow", {})
        rules_lines = "\n".join(
            f"| {r.rule_id} | {r.status} | {r.action} | "
            f"`{json.dumps(r.scope, default=str)}` | "
            f"`{json.dumps(r.condition, default=str)}` |"
            for r in playbook.rules
        ) or "| — | — | — | — | — |"

        content = f"""# LEARNINGS — gold sleeve memory (XAUUSD only, auto-generated nightly)

_Last reflection: {now.isoformat()} — gold only; do not hand-edit above the lesson log;
this section is regenerated. The lesson log below is append-only._

## Ledger snapshot

- Total rows: {stats.get('total_rows', 0)} | resolved: {stats.get('resolved_rows', 0)}
- Executed: n={executed.get('n', 0)}, expectancy={executed.get('expectancy_r')}R, total={executed.get('total_r')}R
- Vetoed (shadow): n={vetoed.get('n', 0)}, expectancy={vetoed.get('expectancy_r')}R, total={vetoed.get('total_r')}R
- Drift flags: {'; '.join(stats.get('drift_flags') or []) or 'none'}

## Playbook

| rule | status | action | scope | condition |
|---|---|---|---|---|
{rules_lines}

{LESSON_LOG_HEADER}

{new_entries}{prior_log}"""
        self.learnings_path.parent.mkdir(parents=True, exist_ok=True)
        self.learnings_path.write_text(content, encoding="utf-8")
        return self.learnings_path

    def _write_digest(
        self, playbook: Playbook, result: ReflectionResult, now: datetime
    ) -> Path:
        self.digests_dir.mkdir(parents=True, exist_ok=True)
        path = self.digests_dir / f"{now.strftime('%Y-%m-%d')}.md"
        stats = result.stats
        window = stats.get("period_window") or stats.get("last_24h") or {}
        title = (
            f"# Gold reflection digest — {now.strftime('%Y-%m-%d')} (XAUUSD)"
            if self.window_days > 1
            else f"# Gold daily digest — {now.strftime('%Y-%m-%d')} (XAUUSD)"
        )

        lines = [
            title,
            "",
            f"- Window ({self.window_days}d): n={window.get('n', 0)}, "
            f"expectancy={window.get('expectancy_r')}R, total={window.get('total_r')}R",
            f"- By symbol: {json.dumps(window.get('by_symbol', {}), default=str)}",
            f"- Playbook: {playbook.n_active} active / {playbook.n_probation} probation "
            f"/ {sum(1 for r in playbook.rules if r.status == 'retired')} retired",
            "",
        ]
        if result.lifecycle_changes:
            lines.append("## Lifecycle changes")
            lines.extend(
                f"- **{c.rule_id}** {c.old_status} → {c.new_status}: {c.reason}"
                for c in result.lifecycle_changes
            )
            lines.append("")
        if result.accepted_rules:
            lines.append(
                f"## New probation rules (LLM): {', '.join(result.accepted_rules)}"
            )
            lines.append("")
        if result.rejected_rules:
            lines.append("## Rejected LLM proposals")
            lines.extend(f"- {r}" for r in result.rejected_rules)
            lines.append("")
        if stats.get("drift_flags"):
            lines.append("## Drift flags")
            lines.extend(f"- {f}" for f in stats["drift_flags"])
            lines.append("")
        if result.digest_text:
            lines.append("## LLM summary")
            lines.append(result.digest_text)
            lines.append("")
        if result.llm_error:
            lines.append(f"_LLM call failed ({result.llm_error}); deterministic outputs only._")
            lines.append("")

        path.write_text("\n".join(lines), encoding="utf-8")
        return path


def _evidence_pool(
    df: pd.DataFrame, *, min_n: int, cap_per_cluster: int = 15
) -> dict[str, list[str]]:
    """Resolved signal_ids for negative-expectancy clusters, so the LLM can cite them."""
    pool: dict[str, list[str]] = {}
    if df.empty:
        return pool
    resolved = df[df["pnl_r"].notna()]
    for (symbol, strategy, regime), grp in resolved.groupby(
        ["symbol", "strategy", "regime"]
    ):
        if len(grp) < min_n or float(grp["pnl_r"].mean()) >= 0:
            continue
        key = f"{symbol}|{strategy}|{regime}"
        pool[key] = [str(s) for s in grp["signal_id"].head(cap_per_cluster)]
    return pool


def _parse_json_reply(text: str) -> dict[str, Any]:
    """Parse strict-JSON reply, tolerating markdown fences."""
    cleaned = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in LLM reply")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM reply is not a JSON object")
    return data


def _extract_lesson_log(existing: str) -> str:
    """Everything after the lesson-log header in the previous LEARNINGS.md."""
    if LESSON_LOG_HEADER not in existing:
        return ""
    return existing.split(LESSON_LOG_HEADER, 1)[1].lstrip("\n")


def _strip_foreign_sentences(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    kept = [p for p in parts if p and not _FOREIGN_ASSET_RE.search(p)]
    return " ".join(kept).strip()


def _gold_only_lesson_log(prior: str) -> str:
    """Keep historical lesson bullets that are about gold; drop PAXG/EUR/crypto."""
    if not prior.strip():
        return ""
    chunks = re.split(r"(?=^### )", prior, flags=re.MULTILINE)
    kept: list[str] = []
    for chunk in chunks:
        text = chunk.strip()
        if not text:
            continue
        lines = text.splitlines()
        header = lines[0] if lines[0].startswith("### ") else None
        bullets = [
            ln
            for ln in lines
            if ln.startswith("- ") and not _FOREIGN_ASSET_RE.search(ln)
        ]
        if not bullets:
            continue
        if header:
            kept.append(header + "\n\n" + "\n".join(bullets) + "\n")
        else:
            kept.append("\n".join(bullets) + "\n")
    return "\n".join(kept).rstrip() + ("\n" if kept else "")


def _gold_only_learnings_excerpt(existing: str, *, cap: int = 4000) -> str:
    if not existing:
        return ""
    log = _gold_only_lesson_log(_extract_lesson_log(existing))
    head, _, _ = existing.partition(LESSON_LOG_HEADER)
    if _FOREIGN_ASSET_RE.search(head):
        head = "# LEARNINGS — gold sleeve (XAUUSD)\n\n"
    combined = head + LESSON_LOG_HEADER + "\n\n" + log
    return combined[-cap:]
