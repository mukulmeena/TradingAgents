#!/usr/bin/env python3
"""Nightly reflection job: ledger -> lifecycle -> LLM lessons -> playbook + LEARNINGS.md.

Usage:
    python scripts/reflect_nightly.py                 # gold sleeve (XAUUSD), one LLM call
    python scripts/reflect_nightly.py --no-llm        # deterministic only
    python scripts/reflect_nightly.py --dry-run       # compute + print, write nothing
    python scripts/reflect_nightly.py --model gpt-5.5 # override reflection model
    python scripts/reflect_nightly.py --all-symbols   # entire ledger (not used for live gold)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.live.config import LEDGER_DIR, REFLECTION_SYMBOLS, REFLECTION_WINDOW_DAYS  # noqa: E402
from tradingagents.reflection.engine import ReflectionEngine  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Nightly reflection over the trade ledger")
    p.add_argument("--no-llm", action="store_true", help="Skip the LLM call (deterministic only)")
    p.add_argument("--dry-run", action="store_true", help="Compute and print; write nothing")
    p.add_argument("--window-days", type=int, default=REFLECTION_WINDOW_DAYS)
    p.add_argument("--ledger-dir", type=Path, default=LEDGER_DIR)
    p.add_argument("--provider", help="LLM provider override (default: config llm_provider)")
    p.add_argument("--model", help="LLM model override (default: config quick_think_llm)")
    p.add_argument(
        "--symbols",
        default=",".join(REFLECTION_SYMBOLS),
        help="Comma-separated symbols (default: gold XAUUSD,GC=F)",
    )
    p.add_argument(
        "--all-symbols",
        action="store_true",
        help="Reflect over the entire mixed ledger (do not use for live gold soak)",
    )
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    symbols = None
    if not args.all_symbols:
        symbols = [s.strip() for s in str(args.symbols).split(",") if s.strip()]

    engine = ReflectionEngine(
        ledger_dir=args.ledger_dir,
        window_days=args.window_days,
        llm_provider=args.provider,
        llm_model=args.model,
        symbols=symbols,
    )
    result = engine.run(use_llm=not args.no_llm, dry_run=args.dry_run)

    stats = result.stats
    print("\n=== Reflection summary ===")
    print(f"ledger rows={stats.get('total_rows', 0)} resolved={stats.get('resolved_rows', 0)}")
    print(f"executed: {json.dumps(stats.get('executed', {}), default=str)}")
    print(f"vetoed_shadow: {json.dumps(stats.get('vetoed_shadow', {}), default=str)}")

    if result.lifecycle_changes:
        print("\nlifecycle changes:")
        for c in result.lifecycle_changes:
            print(f"  {c.rule_id}: {c.old_status} -> {c.new_status} ({c.reason})")
    else:
        print("\nlifecycle changes: none")

    if result.dropped_rules:
        print(f"\ndropped non-gold playbook rules: {', '.join(result.dropped_rules)}")

    if result.ran_llm:
        print(f"\nLLM: ok — {len(result.lessons)} lessons, "
              f"{len(result.accepted_rules)} rules accepted, "
              f"{len(result.rejected_rules)} rejected")
        for lesson in result.lessons:
            print(f"  - {lesson}")
        for r in result.rejected_rules:
            print(f"  REJECTED: {r}")
    elif result.llm_error:
        print(f"\nLLM: FAILED ({result.llm_error}) — deterministic outputs only")
    else:
        print("\nLLM: skipped (--no-llm)")

    if result.dry_run:
        print("\nDRY RUN — nothing written")
    else:
        print(f"\nwrote: {result.learnings_path}")
        print(f"wrote: {result.digest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
