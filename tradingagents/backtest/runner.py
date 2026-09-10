"""Walk historical 5m bars through the live Phase 1–3 stack in a sandbox."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.backtest.data import fetch_klines_5m
from tradingagents.backtest.summary import (
    build_summary,
    export_trades,
    print_summary,
    write_summary_files,
)
from tradingagents.exchange.base import fee_model_for_profile
from tradingagents.ledger.breakers import CircuitBreakers
from tradingagents.ledger.gates import MemoryGateEngine
from tradingagents.ledger.index import LedgerIndex
from tradingagents.ledger.playbook import Playbook
from tradingagents.ledger.shadow import ShadowTracker
from tradingagents.ledger.writer import TradeLedger
from tradingagents.live.config import (
    BACKTEST_ROOT,
    BASE_RISK_PCT,
    EQUITY_USD,
    KLINES_CACHE_DIR,
    LEVERAGE_ENABLED,
    LIVE_UNIVERSE,
    MAX_CONCURRENT_POSITIONS,
    MAX_HOLD_BARS_5M,
    MAX_LEVERAGE,
    MAX_PORTFOLIO_HEAT_PCT,
    PROP_ACCOUNT_SIZE,
    expand_live_universe,
)
from tradingagents.live.runtime.asset_state import AssetRuntime
from tradingagents.live.runtime.console import set_console_echo
from tradingagents.live.runtime.position_service import PositionManagementService
from tradingagents.live.runtime.signal_service import SignalGenerationService
from tradingagents.quant.data import aggregate_ohlcv, last_candle_time
from tradingagents.quant.types import Timeframe
from tradingagents.reflection.engine import ReflectionEngine

logger = logging.getLogger(__name__)

SEED_PLAYBOOK = Path(__file__).resolve().parent / "seed_playbook.json"
DEFAULT_WARMUP = 250
DEFAULT_LOOKBACK = 800  # rolling window size for feature computation

_STRATEGY_ALIASES: dict[str, str] = {
    "tp": "trend_pullback",
    "trend_pullback": "trend_pullback",
    "ls": "liquidity_sweep",
    "liquidity_sweep": "liquidity_sweep",
    "mr": "range_mean_reversion",
    "range_mean_reversion": "range_mean_reversion",
    "bo": "breakout",
    "breakout": "breakout",
    "ve": "volatility_expansion",
    "volatility_expansion": "volatility_expansion",
}


def parse_enable_strategies(raw: str | None) -> list[str] | None:
    if raw is None or not str(raw).strip():
        return None
    out: list[str] = []
    for part in str(raw).replace(" ", "").split(","):
        if not part:
            continue
        key = part.lower()
        name = _STRATEGY_ALIASES.get(key)
        if name is None:
            raise ValueError(
                f"Unknown strategy {part!r}. Use tp,ls,mr,bo,ve "
                f"or full names ({', '.join(sorted(set(_STRATEGY_ALIASES.values())))})"
            )
        if name not in out:
            out.append(name)
    return out


def _code_revision() -> str:
    try:
        root = Path(__file__).resolve().parents[1]
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(root),
                timeout=8,
            )
            .decode()
            .strip()
        )
    except Exception:  # noqa: BLE001
        return "unknown"


def _bars_fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(str(len(df)).encode())
    if df is None or df.empty:
        return h.hexdigest()[:16]
    h.update(str(df["Date"].iloc[0]).encode())
    h.update(str(df["Date"].iloc[-1]).encode())
    tail = df["Close"].astype(float).tail(20)
    h.update(",".join(f"{x:.6f}" for x in tail.tolist()).encode())
    return h.hexdigest()[:16]


def _resolved_params_manifest(
    manager: Any, symbol_pairs: list[tuple[str, str]]
) -> dict[str, Any]:
    out: dict[str, Any] = {"profile": getattr(manager, "profile", None)}
    for ticker, asset_class in symbol_pairs:
        sym = ticker.strip().upper().replace("/", "-")
        try:
            params = manager.load(asset_class, symbol=sym)
        except Exception:  # noqa: BLE001
            continue
        strats = params.get("strategies") or {}
        out[sym] = {
            "asset_class": asset_class,
            "quant_profile": params.get("quant_profile"),
            "risk": params.get("risk"),
            "scoring_reject_below": (params.get("scoring") or {}).get("reject_below"),
            "strategies": {
                name: {
                    "enabled": bool((cfg or {}).get("enabled", True)),
                    "reject_below": (cfg or {}).get("reject_below"),
                    "require_htf_ltf_aligned": (cfg or {}).get("require_htf_ltf_aligned"),
                    "require_ltf_aligned": (cfg or {}).get("require_ltf_aligned"),
                    "require_structural_aligned": (cfg or {}).get("require_structural_aligned"),
                    "family_mode": (cfg or {}).get("family_mode"),
                    "target_policy": (cfg or {}).get("target_policy"),
                    "require_geometry_ready": (cfg or {}).get("require_geometry_ready"),
                }
                for name, cfg in strats.items()
                if isinstance(cfg, dict)
            },
        }
    return out


def _detect_asset_class(ticker: str) -> str:
    t = ticker.upper()
    if any(x in t for x in ("EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF")):
        return "forex"
    if "PAXG" in t or "XAU" in t or t in ("GC=F", "GOLD"):
        return "gold"
    return "crypto"


def _runtime_symbol(ticker: str) -> str:
    """Broker/research id for AssetRuntime — not Yahoo (GC=F / EURUSD=X)."""
    return ticker.strip().upper().replace("/", "-")


def _is_15m_boundary(ts: pd.Timestamp) -> bool:
    total = int(ts.hour) * 60 + int(ts.minute) + 5
    return total % 15 == 0


def _to_utc_dt(ts: pd.Timestamp) -> datetime:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        return t.to_pydatetime().replace(tzinfo=timezone.utc)
    return t.tz_convert("UTC").to_pydatetime()


@dataclass
class BacktestResult:
    run_dir: Path
    summary: dict[str, Any] = field(default_factory=dict)
    n_bars: int = 0
    n_15m: int = 0
    n_reflections: int = 0


class BacktestRunner:
    """Isolated end-to-end backtest: live services + daily reflection."""

    def __init__(
        self,
        *,
        symbols: list[str] | None = None,
        months: float = 6.0,
        use_llm: bool = True,
        reflect_every: int = 1,
        out_dir: Path | None = None,
        run_id: str | None = None,
        seed_playbook: Path | None = None,
        warmup: int = DEFAULT_WARMUP,
        lookback: int = DEFAULT_LOOKBACK,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        equity_usd: float = EQUITY_USD,
        base_risk_pct: float = BASE_RISK_PCT,
        leverage_enabled: bool = LEVERAGE_ENABLED,
        max_leverage: float = MAX_LEVERAGE,
        meta_model_path: str | Path | None = None,
        pwin_threshold: float | None = None,
        pwin_enforce: bool = False,
        retrain_every: int | None = None,
        exchange_profile: str = "frictionless",
        max_concurrent_positions: int = MAX_CONCURRENT_POSITIONS,
        max_portfolio_heat_pct: float = MAX_PORTFOLIO_HEAT_PCT,
        prop_mode: bool = False,
        bt_ohlc: bool = False,
        prefer_mt5: bool | None = None,
        enable_strategies: list[str] | None = None,
        quant_profile: str | None = None,
    ) -> None:
        self.months = float(months)
        self.days = max(1, int(round(self.months * 30.4375)))
        self.use_llm = use_llm
        self.reflect_every = max(1, int(reflect_every))
        self.warmup = warmup
        self.lookback = max(lookback, warmup + 50)
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.seed_playbook = Path(seed_playbook) if seed_playbook else SEED_PLAYBOOK
        self.prop_mode = bool(prop_mode)
        self.bt_ohlc = bool(bt_ohlc)
        self.prefer_mt5 = prefer_mt5
        self.enable_strategies = (
            list(enable_strategies) if enable_strategies is not None else None
        )
        self.quant_profile = (quant_profile or "").strip() or None
        self._data_fingerprint: dict[str, Any] = {}
        if self.prop_mode and float(equity_usd) == float(EQUITY_USD):
            equity_usd = float(PROP_ACCOUNT_SIZE)
        self.starting_equity = float(equity_usd)
        self.base_risk_pct = float(base_risk_pct)
        self.equity_usd = float(equity_usd)
        self.leverage_enabled = bool(leverage_enabled)
        self.max_leverage = float(max_leverage)
        self.fee_model = fee_model_for_profile(exchange_profile)
        self.exchange_profile = str(exchange_profile)
        self.meta_model_path = meta_model_path
        self.pwin_threshold = pwin_threshold
        self.pwin_enforce = bool(pwin_enforce)
        self.max_concurrent_positions = max(1, int(max_concurrent_positions))
        self.max_portfolio_heat_pct = max(0.0, float(max_portfolio_heat_pct))
        # Weekly model retrain when meta-model is active (default = reflect_every)
        if retrain_every is None:
            self.retrain_every = self.reflect_every if meta_model_path else 0
        else:
            self.retrain_every = max(0, int(retrain_every))

        if symbols:
            self.symbol_pairs = [
                (s, _detect_asset_class(s)) for s in symbols
            ]
        else:
            self.symbol_pairs = expand_live_universe(LIVE_UNIVERSE)

        self.run_id = run_id or datetime.now(timezone.utc).strftime("bt-%Y%m%d-%H%M%S")
        self.run_dir = Path(out_dir) if out_dir else (BACKTEST_ROOT / self.run_id)

    def run(self) -> BacktestResult:
        self._setup_sandbox()
        set_console_echo(False)  # mute per-signal gate spam; keep our progress prints
        bars_by_sym = self._load_bars()
        if not bars_by_sym:
            raise RuntimeError("No bars loaded — aborting backtest")

        # Shared memory across symbols (like live book)
        ledger = TradeLedger(self.run_dir / "ledger")
        index = LedgerIndex(self.run_dir / "ledger")
        index.load()
        playbook = Playbook.load(self.run_dir / "playbook.json")
        breakers = CircuitBreakers()
        gate = MemoryGateEngine(
            index=index,
            playbook=playbook,
            breakers=breakers,
            log_only=False,  # enforce like live
        )

        shadow = ShadowTracker(
            ledger,
            max_hold_bars=MAX_HOLD_BARS_5M,
            ledger_index=index,
            breakers=breakers,
        )

        runtimes: dict[str, AssetRuntime] = {}
        cursors: dict[str, int] = {}
        for ticker, asset_class in self.symbol_pairs:
            # Keep broker/research tickers (XAUUSD) — do not Yahoo-map to GC=F
            # or symbol YAML overrides (symbols/XAUUSD.yaml) never apply.
            sym = _runtime_symbol(ticker)
            if sym not in bars_by_sym:
                continue
            rt = AssetRuntime(sym, asset_class=asset_class)
            rt.journal.persist = False  # journals stay in memory unless we opt in
            rt.ls_m5_max = int(self.lookback)
            runtimes[sym] = rt
            cursors[sym] = self.warmup

        assets = dict(runtimes)

        meta_model = None
        pwin_threshold = 0.55
        if self.meta_model_path is not None:
            from tradingagents.live.config import PWIN_THRESHOLD
            from tradingagents.ml.model import MetaModel

            meta_model = MetaModel.load(self.meta_model_path)
            pwin_threshold = (
                float(self.pwin_threshold)
                if self.pwin_threshold is not None
                else float(meta_model.threshold or PWIN_THRESHOLD)
            )
            print(
                f"  MetaModel: {meta_model.path} "
                f"threshold={pwin_threshold:.2f} enforce={self.pwin_enforce}"
            )

        prop_gate = None
        if self.prop_mode:
            from tradingagents.ledger.prop_gates import PropRiskGate

            prop_gate = PropRiskGate(
                enabled=True,
                account_size=float(self.starting_equity),
            )
            print(
                f"  PropRiskGate ON account=${self.starting_equity:,.0f} "
                f"profile={self.exchange_profile}"
            )

        from tradingagents.quant.parameters.manager import ParameterManager

        params_mgr = ParameterManager(
            enable_strategies=self.enable_strategies,
            profile=self.quant_profile,
        )
        signal_svc = SignalGenerationService(
            assets,
            params=params_mgr,
            ledger=ledger,
            shadow_tracker=shadow,
            memory_gate=gate,
            ledger_index=index,
            open_on_approve=True,
            source="backtest",
            equity_usd=self.equity_usd,
            base_risk_pct=self.base_risk_pct,
            leverage_enabled=self.leverage_enabled,
            max_leverage=self.max_leverage,
            meta_model=meta_model,
            pwin_threshold=pwin_threshold,
            pwin_enforce=self.pwin_enforce,
            fee_model=self.fee_model,
            max_concurrent_positions=self.max_concurrent_positions,
            max_portfolio_heat_pct=self.max_portfolio_heat_pct,
            prop_risk_gate=prop_gate,
            soak_log_enabled=False,
            occurrence_log_path=self.run_dir / "ls_occurrences.jsonl",
        )
        position_svc = PositionManagementService(
            assets,
            ledger=ledger,
            ledger_index=index,
            breakers=breakers,
            equity_account=signal_svc,
            fee_model=self.fee_model,
        )
        position_svc.prop_risk_gate = prop_gate

        reflection = ReflectionEngine(
            ledger_dir=self.run_dir / "ledger",
            playbook_path=self.run_dir / "playbook.json",
            learnings_path=self.run_dir / "LEARNINGS.md",
            digests_dir=self.run_dir / "digests",
            window_days=self.reflect_every,
            llm_provider=self.llm_provider,
            llm_model=self.llm_model,
        )

        # Build interleaved timeline of (timestamp, symbol, bar_index)
        events: list[tuple[pd.Timestamp, str, int]] = []
        for sym, df in bars_by_sym.items():
            if sym not in runtimes:
                continue
            for i in range(self.warmup, len(df)):
                events.append((pd.Timestamp(df["Date"].iloc[i]), sym, i))
        events.sort(key=lambda x: (x[0], x[1]))

        n_15m = 0
        n_reflections = 0
        n_retrains = 0
        current_day: str | None = None
        days_since_reflect = 0
        days_since_retrain = 0
        pending_reflect_day: str | None = None
        start_ts = events[0][0] if events else None
        end_ts = events[-1][0] if events else None

        print(
            f"\n=== Backtest {self.run_id} ===\n"
            f"  out: {self.run_dir}\n"
            f"  symbols: {list(runtimes)}\n"
            f"  days~{self.days}  bars_events={len(events)}  "
            f"llm={self.use_llm}  reflect_every={self.reflect_every}  "
            f"retrain_every={self.retrain_every}\n"
            f"  playbook seed: {self.seed_playbook.name} "
            f"({playbook.n_active} active / {playbook.n_probation} probation)\n"
            f"  equity=${self.starting_equity:,.0f}  alloc={self.base_risk_pct:.0%}"
            f"  leverage={'ON×' + str(self.max_leverage) if self.leverage_enabled else 'OFF'}\n"
            f"  heat: max_concurrent={self.max_concurrent_positions} "
            f"max_heat={self.max_portfolio_heat_pct:.0%}\n"
            f"  costs: {self.fee_model.name} taker={self.fee_model.taker_bps}bps "
            f"slippage={self.fee_model.slippage_bps}bps\n"
            f"  strategies: "
            f"{self.enable_strategies if self.enable_strategies is not None else 'yaml'}"
        )

        for ts, sym, i in events:
            day = ts.strftime("%Y-%m-%d")
            if current_day is None:
                current_day = day
            elif day != current_day:
                pending_reflect_day = current_day
                days_since_reflect += 1
                days_since_retrain += 1
                if days_since_reflect >= self.reflect_every:
                    n_reflections += self._run_reflection(
                        reflection,
                        gate,
                        ledger,
                        as_of=_end_of_day(pending_reflect_day),
                        day_label=pending_reflect_day,
                    )
                    days_since_reflect = 0
                if (
                    self.retrain_every > 0
                    and days_since_retrain >= self.retrain_every
                    and self.meta_model_path is not None
                ):
                    n_retrains += self._retrain_meta_model(
                        signal_svc,
                        ledger,
                        as_of=_end_of_day(pending_reflect_day),
                        day_label=pending_reflect_day,
                    )
                    days_since_retrain = 0
                current_day = day

            df = bars_by_sym[sym]
            start = max(0, i + 1 - self.lookback)
            window = df.iloc[start : i + 1]
            runtime = runtimes[sym]
            runtime.bars_5m = window
            runtime.last_candle_times["5m"] = last_candle_time(window) or ""
            price = float(window["Close"].iloc[-1])
            as_of = _to_utc_dt(ts)

            # Default: close-only (authority PF). Optional --bt-ohlc for experiments
            # (known to collapse TP+MR PF via intrabar SL — not for floor runs).
            if self.bt_ohlc:
                closed = position_svc.manage_bar_ohlc(
                    runtime,
                    open_=float(window["Open"].iloc[-1]),
                    high=float(window["High"].iloc[-1]),
                    low=float(window["Low"].iloc[-1]),
                    close=price,
                    as_of=as_of,
                )
                shadow.tick_ohlc(
                    runtime.asset,
                    float(window["Open"].iloc[-1]),
                    float(window["High"].iloc[-1]),
                    float(window["Low"].iloc[-1]),
                    price,
                    as_of=as_of,
                )
            else:
                closed = position_svc.manage(
                    runtime, price, as_of=as_of, count_bar=True
                )
                shadow.tick(runtime.asset, price, as_of=as_of, count_bar=True)
            self._apply_closed_pnl(closed, signal_svc)

            if _is_15m_boundary(ts):
                n_15m += 1
                agg15 = aggregate_ohlcv(window, Timeframe.M15)
                runtime.last_candle_times["15m"] = last_candle_time(agg15) or ""
                signal_svc.generate(runtime, as_of=as_of)

        # Final reflection + retrain for the last day
        if current_day is not None:
            n_reflections += self._run_reflection(
                reflection,
                gate,
                ledger,
                as_of=_end_of_day(current_day),
                day_label=current_day,
            )
            if self.retrain_every > 0 and self.meta_model_path is not None:
                n_retrains += self._retrain_meta_model(
                    signal_svc,
                    ledger,
                    as_of=_end_of_day(current_day),
                    day_label=current_day,
                )

        ledger.flush(timeout=8.0)
        ledger.shutdown(timeout=8.0)

        trades_pq, trades_csv = export_trades(
            self.run_dir,
            starting_equity=self.starting_equity,
            base_risk_pct=self.base_risk_pct,
            fee_taker_bps=self.fee_model.taker_bps,
        )
        meta = {
            "run_id": self.run_id,
            "out_dir": str(self.run_dir),
            "symbols": list(runtimes),
            "months": self.months,
            "days": self.days,
            "use_llm": self.use_llm,
            "reflect_every": self.reflect_every,
            "retrain_every": self.retrain_every,
            "start": str(start_ts),
            "end": str(end_ts),
            "n_15m": n_15m,
            "n_reflections": n_reflections,
            "n_retrains": n_retrains,
            "trades_parquet": str(trades_pq),
            "trades_csv": str(trades_csv),
            "seed_playbook": str(self.seed_playbook),
            "starting_equity": self.starting_equity,
            "ending_equity": round(self.equity_usd, 2),
            "overall_pnl_usd": round(self.equity_usd - self.starting_equity, 2),
            "base_risk_pct": self.base_risk_pct,
            "prop_mode": bool(self.prop_mode),
            "leverage_enabled": self.leverage_enabled,
            "max_leverage": self.max_leverage,
            "max_concurrent_positions": self.max_concurrent_positions,
            "max_portfolio_heat_pct": self.max_portfolio_heat_pct,
            "exchange_profile": self.fee_model.name,
            "fee_taker_bps": self.fee_model.taker_bps,
            "slippage_bps": self.fee_model.slippage_bps,
            "lookback": self.lookback,
            "warmup": self.warmup,
            "bt_ohlc": bool(self.bt_ohlc),
            "prefer_mt5": self.prefer_mt5,
            "meta_model": str(self.meta_model_path) if self.meta_model_path else None,
            "pwin_enforce": self.pwin_enforce,
            "pwin_threshold": self.pwin_threshold,
            "enable_strategies": self.enable_strategies,
            "quant_profile": self.quant_profile,
            "code_revision": _code_revision(),
            "data_fingerprint": getattr(self, "_data_fingerprint", {}),
            "resolved_params": _resolved_params_manifest(
                params_mgr, self.symbol_pairs
            ),
            "execution_assumptions": {
                "exchange_profile": self.fee_model.name,
                "fee_taker_bps": self.fee_model.taker_bps,
                "slippage_bps": self.fee_model.slippage_bps,
                "bt_ohlc": bool(self.bt_ohlc),
                "breakeven_mfe_r": 0.5,
                "trail_activate_mfe_r": 1.25,
            },
        }
        (self.run_dir / "run_config.json").write_text(
            json.dumps(meta, indent=2, default=str), encoding="utf-8"
        )
        summary = build_summary(self.run_dir, meta=meta)
        write_summary_files(self.run_dir, summary)
        print_summary(summary)

        return BacktestResult(
            run_dir=self.run_dir,
            summary=summary,
            n_bars=len(events),
            n_15m=n_15m,
            n_reflections=n_reflections,
        )

    def _setup_sandbox(self) -> None:
        if self.run_dir.exists():
            raise FileExistsError(
                f"Backtest run dir already exists: {self.run_dir} "
                f"(pass a new --run-id or delete it)"
            )
        # Safety: never allow writing into live ledger/playbook paths
        live_root = BACKTEST_ROOT.parent
        forbidden = {
            live_root / "ledger",
            live_root / "playbook.json",
            live_root / "LEARNINGS.md",
            live_root / "digests",
            live_root / "journals",
        }
        for p in forbidden:
            try:
                if self.run_dir.resolve() == p.resolve():
                    raise RuntimeError(f"Refusing to use live path as backtest out: {p}")
            except FileNotFoundError:
                pass

        self.run_dir.mkdir(parents=True, exist_ok=False)
        (self.run_dir / "ledger").mkdir()
        (self.run_dir / "digests").mkdir()
        (self.run_dir / "cache").mkdir()
        (self.run_dir / "models").mkdir()
        if not self.seed_playbook.exists():
            raise FileNotFoundError(f"Seed playbook missing: {self.seed_playbook}")
        shutil.copy2(self.seed_playbook, self.run_dir / "playbook.json")
        (self.run_dir / "LEARNINGS.md").write_text(
            "# LEARNINGS — backtest sandbox\n\n"
            "_Auto-generated during walk-forward reflection. Isolated from live._\n\n"
            "## Lesson log\n\n",
            encoding="utf-8",
        )

    def _load_bars(self) -> dict[str, pd.DataFrame]:
        out: dict[str, pd.DataFrame] = {}
        cache = KLINES_CACHE_DIR
        cache.mkdir(parents=True, exist_ok=True)
        print(f"  klines cache: {cache}")
        for ticker, _ in self.symbol_pairs:
            sym = _runtime_symbol(ticker)
            print(f"  loading {ticker} ({self.days}d)...")
            df = fetch_klines_5m(
                ticker,
                days=self.days,
                cache_dir=cache,
                prefer_mt5=self.prefer_mt5,
            )
            print(f"    -> {sym}: {len(df)} bars")
            if len(df) < self.warmup + 50:
                print(f"    SKIP {sym}: insufficient history")
                continue
            out[sym] = df
            self._data_fingerprint = getattr(self, "_data_fingerprint", {})
            self._data_fingerprint[sym] = {
                "n_bars": int(len(df)),
                "hash": _bars_fingerprint(df),
                "first": str(df["Date"].iloc[0]),
                "last": str(df["Date"].iloc[-1]),
            }
        return out

    def _run_reflection(
        self,
        reflection: ReflectionEngine,
        gate: MemoryGateEngine,
        ledger: TradeLedger,
        *,
        as_of: datetime,
        day_label: str,
    ) -> int:
        print(f"  [reflect] {day_label} llm={self.use_llm} ...")
        ledger.flush(timeout=30.0)
        try:
            result = reflection.run(use_llm=self.use_llm, as_of=as_of)
        except Exception:  # noqa: BLE001
            logger.exception("reflection failed for %s", day_label)
            return 0
        # Hot-reload playbook so next day's gates see new/promoted rules
        fresh = Playbook.load(self.run_dir / "playbook.json")
        gate.playbook = fresh
        extra = ""
        if result.accepted_rules:
            extra = f" +rules={result.accepted_rules}"
        if result.lifecycle_changes:
            extra += f" lifecycle={len(result.lifecycle_changes)}"
        if result.llm_error:
            extra += f" llm_err={result.llm_error[:60]}"
        print(
            f"    done lessons={len(result.lessons)} "
            f"pb={fresh.n_active}a/{fresh.n_probation}p{extra}"
        )
        return 1

    def _retrain_meta_model(
        self,
        signal_svc: SignalGenerationService,
        ledger: TradeLedger,
        *,
        as_of: datetime,
        day_label: str,
    ) -> int:
        """Retrain on sandbox ledger so far; hot-reload into signal service."""
        print(f"  [retrain] {day_label} ...")
        ledger.flush(timeout=30.0)
        try:
            from tradingagents.ml.model import MetaModel
            from tradingagents.ml.trainer import walk_forward_train

            result = walk_forward_train(
                run=self.run_dir,
                include_live=False,
                train_days=min(60, max(30, self.days // 2)),
                test_days=7,
                step_days=7,
                compare_gbm=False,
                out_root=self.run_dir / "models",
            )
            fresh = MetaModel.load(result["model_dir"])
            signal_svc.meta_model = fresh
            if self.pwin_threshold is None:
                signal_svc.pwin_threshold = float(fresh.threshold)
            print(
                f"    model={Path(result['model_dir']).name} "
                f"thr={signal_svc.pwin_threshold:.2f} "
                f"rows={result['metadata'].get('n_rows')} "
                f"auc={result['metadata'].get('mean_auc')}"
            )
            return 1
        except Exception as exc:  # noqa: BLE001 — keep prior model
            logger.warning("weekly retrain skipped (%s)", exc)
            print(f"    skipped: {exc}")
            return 0

    def _apply_closed_pnl(
        self,
        closed: list[dict[str, Any]],
        signal_svc: SignalGenerationService,
    ) -> None:
        """Sync runner equity after closes (PnL already applied via equity_account)."""
        del closed  # position_svc updates signal_svc.equity_usd in-place
        self.equity_usd = float(signal_svc.equity_usd)


def _end_of_day(day: str) -> datetime:
    """UTC end-of-day stamp for a YYYY-MM-DD label."""
    return datetime.strptime(day, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, tzinfo=timezone.utc
    )
