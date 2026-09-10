#!/usr/bin/env python3
"""End-to-end Phase 1–3 backtest (isolated from live).

Walks historical Binance 5m bars through the same signal / gate / position /
shadow / nightly-reflection stack used live. All outputs go under
``tradingagents/live/backtest/<run_id>/``.

Usage:
    python scripts/backtest_walkforward.py --months 6
    python scripts/backtest_walkforward.py --months 6 --no-llm
    python scripts/backtest_walkforward.py --symbol PAXG-USDT --months 1 --no-llm
    python scripts/backtest_walkforward.py --months 6 --reflect-every 7
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.backtest.runner import (  # noqa: E402
    BacktestRunner,
    DEFAULT_LOOKBACK,
    parse_enable_strategies,
)
from tradingagents.live.config import (  # noqa: E402
    BACKTEST_ROOT,
    BASE_RISK_PCT,
    EQUITY_USD,
    LEVERAGE_ENABLED,
    LIVE_UNIVERSE,
    MAX_CONCURRENT_POSITIONS,
    MAX_LEVERAGE,
    MAX_PORTFOLIO_HEAT_PCT,
    PROP_ACCOUNT_SIZE,
    PROP_UNIVERSE,
    expand_live_universe,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Isolated Phase 1–3 walk-forward backtest with daily reflection"
    )
    p.add_argument("--months", type=float, default=6.0, help="Lookback months (default 6)")
    p.add_argument("--symbol", "-s", help="Single symbol (default: full LIVE_UNIVERSE)")
    p.add_argument(
        "--universe",
        choices=["live", "prop"],
        default="live",
        help="Symbol book when --symbol omitted: live=LIVE_UNIVERSE, prop=PROP_UNIVERSE",
    )
    p.add_argument(
        "--all",
        action="store_true",
        help="Explicitly use full selected universe (default when --symbol omitted)",
    )
    p.add_argument(
        "--prop-mode",
        action="store_true",
        help="Enable PropRiskGate + risk-to-stop sizing (Stellar 2-Step research)",
    )
    p.add_argument("--no-llm", action="store_true", help="Skip LLM; deterministic reflection only")
    p.add_argument(
        "--reflect-every",
        type=int,
        default=1,
        help="Run reflection every N UTC days (default 1 = like live nightly)",
    )
    p.add_argument("--run-id", help="Sandbox folder name under backtest/")
    p.add_argument(
        "--lookback",
        type=int,
        default=None,
        help="Rolling 5m window for features/structure (default: runner 800; LS research uses 2880)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        help=f"Override output dir (default: {BACKTEST_ROOT}/<run_id>)",
    )
    p.add_argument(
        "--seed-playbook",
        type=Path,
        help="Playbook JSON to seed (default: frozen Phase-2 seed, NOT live playbook)",
    )
    p.add_argument(
        "--equity",
        type=float,
        default=None,
        help="Starting equity USD (default: config EQUITY_USD)",
    )
    p.add_argument(
        "--risk-pct",
        type=float,
        default=None,
        help="Fraction of *available* equity allocated as notional (default: BASE_RISK_PCT)",
    )
    p.add_argument(
        "--leverage",
        action="store_true",
        help="Enable leverage multiplier on allocation notional (default: off)",
    )
    p.add_argument(
        "--max-leverage",
        type=float,
        default=None,
        help="Max leverage when --leverage is set (default: config MAX_LEVERAGE)",
    )
    p.add_argument(
        "--exchange-profile",
        default="binance",
        choices=["frictionless", "binance", "binance-testnet", "lighter", "mt5-cfd"],
        help="Fee/slippage profile applied to fills (default: binance)",
    )
    p.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Max open positions across the book (default: config MAX_CONCURRENT_POSITIONS)",
    )
    p.add_argument(
        "--max-heat-pct",
        type=float,
        default=None,
        help="Max portfolio notional/equity (default: config MAX_PORTFOLIO_HEAT_PCT)",
    )
    p.add_argument(
        "--meta-model",
        default=None,
        help="Meta-model path or 'latest' (stamps p_win; optional enforce)",
    )
    p.add_argument(
        "--pwin-threshold",
        type=float,
        default=None,
        help="P(win) veto threshold when --pwin-enforce (default: model recommended)",
    )
    p.add_argument(
        "--pwin-enforce",
        action="store_true",
        help="Veto trades with p_win below threshold (sandbox validation)",
    )
    p.add_argument(
        "--retrain-every",
        type=int,
        default=None,
        help="Retrain meta-model every N UTC days (default: same as --reflect-every when --meta-model set)",
    )
    p.add_argument(
        "--bt-ohlc",
        action="store_true",
        help=(
            "Experimental: intrabar OHLC manage path (default off). "
            "Collapses prop TP+MR PF vs close-only — not for floor runs."
        ),
    )
    p.add_argument(
        "--no-mt5-history",
        action="store_true",
        help=(
            "Skip native MT5 cache (FN M5 is ~6m). Use Binance/PAXG 5m for "
            "XAUUSD 12m research. Does not change PROP_PREFER_MT5_HISTORY."
        ),
    )
    p.add_argument(
        "--strategies",
        default=None,
        help=(
            "Comma-separated strategies to enable (others off). "
            "Aliases: tp, ls, mr, bo, ve. Default: YAML as written."
        ),
    )
    p.add_argument(
        "--profile",
        default=None,
        help=(
            "Quant profile overlay under quant/config/profiles/ "
            "(fundednext_tp_mr, ls_research, fundednext_tp_mr_ltf). "
            "Required to reproduce a sleeve without editing XAUUSD.yaml."
        ),
    )
    p.add_argument("--provider", help="LLM provider override")
    p.add_argument("--model", help="LLM model override")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.symbol:
        symbols = [args.symbol]
    else:
        book = PROP_UNIVERSE if args.universe == "prop" else LIVE_UNIVERSE
        symbols = [t for t, _ in expand_live_universe(book)]
        if args.all:
            pass  # already full universe

    if not symbols:
        print(
            f"ERROR: no symbols resolved from {'PROP_UNIVERSE' if args.universe == 'prop' else 'LIVE_UNIVERSE'}",
            file=sys.stderr,
        )
        return 2

    if args.prop_mode and not args.profile:
        print(
            "ERROR: --prop-mode requires --profile "
            "(fundednext_tp_mr | ls_research | fundednext_tp_mr_ltf). "
            "Do not edit XAUUSD.yaml for sleeves.",
            file=sys.stderr,
        )
        return 2

    equity = float(args.equity) if args.equity is not None else EQUITY_USD
    if args.prop_mode and args.equity is None:
        equity = float(PROP_ACCOUNT_SIZE)
    if args.prop_mode and args.exchange_profile == "binance":
        # Default research friction for prop when caller left binance default.
        args.exchange_profile = "mt5-cfd"

    try:
        enable_strategies = parse_enable_strategies(args.strategies)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Guard: refuse out-dir that points at live ledger/playbook
    if args.out_dir is not None:
        live = BACKTEST_ROOT.parent
        resolved = args.out_dir.resolve()
        blocked = [
            (live / "ledger").resolve(),
            (live / "journals").resolve(),
        ]
        for b in blocked:
            try:
                if resolved == b or b in resolved.parents or resolved in b.parents:
                    # only block exact live ledger/journals; allow backtest children
                    if "backtest" not in resolved.parts:
                        print(
                            f"ERROR: refusing out-dir that touches live paths: {resolved}",
                            file=sys.stderr,
                        )
                        return 2
            except Exception:
                pass

    runner = BacktestRunner(
        symbols=symbols,
        months=args.months,
        use_llm=not args.no_llm,
        reflect_every=args.reflect_every,
        out_dir=args.out_dir,
        run_id=args.run_id,
        seed_playbook=args.seed_playbook,
        lookback=int(args.lookback) if args.lookback is not None else DEFAULT_LOOKBACK,
        llm_provider=args.provider,
        llm_model=args.model,
        equity_usd=equity,
        base_risk_pct=float(args.risk_pct) if args.risk_pct is not None else BASE_RISK_PCT,
        leverage_enabled=bool(args.leverage) if args.leverage else LEVERAGE_ENABLED,
        max_leverage=float(args.max_leverage) if args.max_leverage is not None else MAX_LEVERAGE,
        meta_model_path=args.meta_model,
        pwin_threshold=args.pwin_threshold,
        pwin_enforce=bool(args.pwin_enforce),
        retrain_every=args.retrain_every,
        exchange_profile=args.exchange_profile,
        max_concurrent_positions=(
            int(args.max_concurrent)
            if args.max_concurrent is not None
            else MAX_CONCURRENT_POSITIONS
        ),
        max_portfolio_heat_pct=(
            float(args.max_heat_pct)
            if args.max_heat_pct is not None
            else MAX_PORTFOLIO_HEAT_PCT
        ),
        prop_mode=bool(args.prop_mode),
        bt_ohlc=bool(args.bt_ohlc),
        prefer_mt5=False if args.no_mt5_history else None,
        enable_strategies=enable_strategies,
        quant_profile=args.profile,
    )
    try:
        result = runner.run()
    except FileExistsError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        logging.exception("backtest failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Done. Sandbox: {result.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
