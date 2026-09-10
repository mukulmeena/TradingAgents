"""Live runtime configuration (event-driven engine)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

LIVE_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = LIVE_ROOT / "reports"
JOURNALS_DIR = LIVE_ROOT / "journals"

# Default analysts kept only so TradingAgentsGraph can build its classic
# workflow object; hybrid mode never invokes that graph.
DEFAULT_ANALYSTS = ("market", "social", "news")

# Poll interval kept for CLI compatibility; live feed is Binance WebSocket
# (event-driven). Used only as a documentation default / future health-check.
DEFAULT_POLL_SECONDS = 15

# Background scheduler intervals (seconds)
NEWS_REFRESH_SECONDS = 900
ALT_DATA_REFRESH_SECONDS = 1800
REPORT_SECONDS = 3600

# Paper position defaults
DEFAULT_POSITION_SIZE = 1.0  # legacy fallback; live path uses risk-based sizing
# Step C v5: breakeven after +0.5R MFE, trail after +1.0R (protect avg loss)
# Expectancy Lift v1b: revert trail activate 1.25→1.0 (v1 WR 38% regression)
TRAIL_ATR_MULTIPLIER = 1.5
TRAIL_ACTIVATE_MFE_R = 1.0
BREAKEVEN_MFE_R = 0.5  # move stop to entry once MFE reaches this
PARTIAL_EXIT_RR = 2.0
PARTIAL_EXIT_FRACTION = 0.0
MAX_HOLD_BARS_5M = 96  # time-based exit (~8h on 5m)

# Allocation paper sizing (Model A): notional = available_equity × BASE_RISK_PCT
EQUITY_USD = 10_000.0
# Option A (bt-12m-book-risk065): 0.65 PASS (worst day 1.85% < 2%). 0.75 failed on uncapped v1e.
BASE_RISK_PCT = 0.65
BASE_RISK_PCT_SCALE = 0.65

# Leverage scaffold — off by default; no exchange margin wiring yet
LEVERAGE_ENABLED = False
MAX_LEVERAGE = 1.0  # used only when LEVERAGE_ENABLED is True
# Equity / daily DD hard caps for Step D scale validation
MAX_EQUITY_DD_PCT = 0.08
MAX_DAILY_DD_PCT = 0.02

# ---------------------------------------------------------------------------
# Phase 4 — portfolio heat / concurrency
# Prior books allowed unbounded cross-symbol overlap (observed max=6 on
# bt-12m-book-sui). Cap open count + notional heat. When gold is in the
# universe, diversify: at most 1 open per asset class; crypto-only may use
# the full concurrent budget inside crypto.
# ---------------------------------------------------------------------------
MAX_CONCURRENT_POSITIONS = 2
# Total open notional / equity ≤ this (Model A). Default = 2 × BASE_RISK_PCT.
# Locked at 1.30 with BASE_RISK_PCT=0.65 (Option A / bt-12m-book-risk065 PASS).
MAX_PORTFOLIO_HEAT_PCT = 1.30

# ---------------------------------------------------------------------------
# Phase 5 — execution venue + trading costs
# Profiles live in tradingagents/exchange/base.py (EXCHANGE_PROFILES).
#   paper          → internal simulator, costs from EXCHANGE_PROFILE
#   binance-testnet → mirror orders to Binance Spot testnet (needs
#                     BINANCE_TESTNET_API_KEY / BINANCE_TESTNET_API_SECRET)
#   mt5            → FundedNext MT5 (needs running terminal + MetaTrader5 pkg)
#   lighter        → future live venue; order path not wired yet
# Prefer CLI: ``--prop-mode`` / ``--execution mt5`` over flipping PROP_MODE here.
# ---------------------------------------------------------------------------
EXECUTION_MODE = "paper"  # paper | binance-testnet | mt5 | lighter
# Default matches intended live venue (zero fees). Override via bot --exchange-profile.
EXCHANGE_PROFILE = "lighter"  # fee/slippage profile used by paper fills

# Cost-floor gate: veto signals whose stop is too tight for venue friction.
# cost_r = round-trip (fees+slippage) bps / stop-distance bps; a trade paying
# 0.25R just to enter/exit needs >56% win rate at 1R:1R to break even.
# Phase 5 finding (bt-p5-3m-binance): EUR-USDT stops ≈5bps vs Binance 26bps
# round trip → 4.4R fee drag/trade; no reject_below setting can fix that.
MAX_COST_PER_R = 0.25

# ---------------------------------------------------------------------------
# FundedNext Stellar 2-Step $100K prop path (non-US / MT5)
# See .cursor/fundingNext/RULES.md. PROP_MODE=False keeps crypto archive path.
# Firm limits vs internal buffers: bot must trip before firm breach.
# ---------------------------------------------------------------------------
PROP_MODE = False
PROP_ACCOUNT_SIZE = 50_000.0  # 100_000.0 current demo FN account uses 50k
PROP_PHASE = "challenge"  # challenge | funded
# Firm DLL 5% / MLL 10% static — internal caps are the hard bot stops.
PROP_DLL_PCT = 0.05
PROP_DLL_INTERNAL_PCT = 0.04
PROP_MLL_PCT = 0.10
PROP_MLL_INTERNAL_PCT = 0.08
# Funded open-risk 3%; enforce internal in both phases for discipline.
PROP_OPEN_RISK_PCT = 0.03
PROP_OPEN_RISK_INTERNAL_PCT = 0.025
# Per-trade slice of initial balance (challenge discipline); also clipped by
# remaining open-risk budget. Cycle 4: 1.0% — floor-era challenge size so soft
# speed is comparable (trail stays 1.25). $500 on $50k demo / $1000 on $100k BT.
PROP_PER_TRADE_RISK_PCT = 0.01
# Absolute USD ceiling — fail-closed even if pct is raised by mistake.
# Matches 1.0% of $100k challenge BT; demo $50k still sized by pct ($500).
PROP_MAX_RISK_DOLLARS_HARD = 1000.0
# Quick Strike: firm flags ≥30% of profit from ≤30s closes — stay well above.
PROP_MIN_HOLD_SECONDS = 180
# FundedNext CFD server time: GMT+3 DST / GMT+2 otherwise (EET/EEST).
# MCP: help.fundednext.com — DLL resets at 00:00 server time.
PROP_SERVER_TZ = "Europe/Athens"
# Prop XAU hygiene — FN shadow audit bt-6m-prop-xau-bo-tp-fn:
# trend_down__vol_normal vetoes were +72R shadow → unblocked.
# hour 4 vetoes were +17R shadow → unblocked. Keep hours 1/8 + trend_up__vol_high.
# Hours are PROP_SERVER_TZ (Europe/Athens), NOT UTC — gate converts as_of → server hour.
PROP_XAU_BLOCK_HOURS_SERVER: tuple[int, ...] = (1, 8)
# TP-era regime cluster. Applied to non-LS only. LS17 HOLD: do not copy onto
# liquidity_sweep until a later cycle has both-half n>=MIN_HALF_N (LS16 n=6
# both-neg vs LS15 both-pos — reverse, not a freeze).
PROP_XAU_BLOCK_REGIMES: tuple[str, ...] = ("trend_up__vol_high",)
# Prop trail arm (cycle 2): was 0.75 — live winners averaged +0.75R on trail
# vs +1.50R on TP. Arm later so more trades can reach the 1.6R+ target.
# Crypto archive keeps TRAIL_ACTIVATE_MFE_R. ATR mult unchanged this cycle.
PROP_TRAIL_ACTIVATE_MFE_R = 1.25
PROP_TRAIL_ATR_MULTIPLIER = 1.25
# BE/trail-arm research CLOSED. BE=0 (`…-nobe-fn`) and BE=1.25 (`…-be125-fn`)
# are identical (trail already above entry) and lose to floor BE=0.5
# (PF 1.407 vs 1.515). Do not retune. Crypto: BREAKEVEN_MFE_R.
PROP_BREAKEVEN_MFE_R = 0.5
# Live MT5: poll mid/bid/ask for trail/breakeven between M5 closes.
PROP_TRAIL_TICK_SECONDS = 2.0
# Paper / offline DLL buffer approximating overnight swap+fees (gold).
# MT5 live path prefers account equity (already includes swap/fees).
PROP_SWAP_BUFFER_USD = 25.0
# Wed (Europe/Athens) commodity triple-swap: scale paper buffer × this.
PROP_SWAP_WED_MULT = 3.0
# Funded news blackout half-window (minutes) around HI events.
PROP_NEWS_WINDOW_MINUTES = 5
PROP_NEWS_STALE_DAYS = 7.0
PROP_NEWS_CALENDAR_PATH = LIVE_ROOT.parent.parent / ".cursor" / "fundingNext" / "news_calendar.json"
# 30-day inactivity is a warning, not a trade block (blocking would worsen it).
PROP_INACTIVITY_WARN_DAYS = 25.0
PROP_INACTIVITY_CRITICAL_DAYS = 30.0
# Challenge book size for reproduction. Live demo may still be 50k — pass
# --prop-account-size 100000 when the real challenge account is opened.
PROP_CHALLENGE_ACCOUNT_SIZE = 100_000.0
# Ops choice (FN allows weekend hold): flatten Fri before gold close; block
# new opens until Sunday reopen. Times are UTC (XAUUSD.std last Fri bar ~22:00Z).
PROP_FLAT_WEEKEND = True
PROP_FRIDAY_FLAT_UTC_HOUR = 20
PROP_FRIDAY_FLAT_UTC_MINUTE = 0
PROP_SUNDAY_REOPEN_UTC_HOUR = 22
PROP_SUNDAY_REOPEN_UTC_MINUTE = 0

# Prop research universe (FundedNext CFD). Does NOT replace LIVE_UNIVERSE crypto archive.
# Default bars: PAXG-USDT Binance proxy. Flip PROP_PREFER_MT5_HISTORY after
# ``scripts/export_mt5_klines.py`` writes ``klines_XAUUSD_mt5_5m_*.parquet``.
PROP_UNIVERSE: dict[str, list[str]] = {
    "gold": ["XAUUSD"],
    "forex": [],
}
# Live nightly reflection + playbook are gold-only (XAUUSD / GC=F aliases).
REFLECTION_SYMBOLS: tuple[str, ...] = ("XAUUSD", "GC=F")
# Prefer native MT5 CFD cache over PAXG alias when present (P4).
# FundedNext M5 hard-capped ~2026-02-02 (~6m). Prefer flag refuses PAXG fallback.
PROP_PREFER_MT5_HISTORY = True
# Optional MT5 terminal path (Windows). Credentials **only** via env:
# MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, MT5_TERMINAL_PATH (never commit secrets).
MT5_LOGIN = ""
MT5_PASSWORD = ""
MT5_SERVER = ""
MT5_TERMINAL_PATH = ""

# Episodic trade ledger (Parquet) — sibling of journals/
LEDGER_DIR = LIVE_ROOT / "ledger"
PLAYBOOK_PATH = LIVE_ROOT / "playbook.json"

# ---------------------------------------------------------------------------
# Phase 3 nightly reflection (architecture §3.3)
# Offline batch job — never runs in the live loop.
# ---------------------------------------------------------------------------
LEARNINGS_PATH = LIVE_ROOT / "LEARNINGS.md"
DIGESTS_DIR = LIVE_ROOT / "digests"
BACKTEST_ROOT = LIVE_ROOT / "backtest"
# Shared 5m klines across all run_ids (3m/6m/12m buckets). Fetch only on miss.
KLINES_CACHE_DIR = BACKTEST_ROOT / "_klines_cache"
REFLECTION_WINDOW_DAYS = 7  # period summary for LLM/digest; match weekly reflect
RULE_PROMOTE_MIN_HITS = 20  # Step E: n≥20 before promotion (was 10)
RULE_PROMOTE_MAX_EXPECTANCY = -0.08  # clearer lift required to promote (was -0.05)
RULE_RETIRE_MIN_HITS = 10  # resolved fired trades before retirement check
RULE_RETIRE_MIN_EXPECTANCY = 0.05  # fired-trade expectancy >= this => rule blocks winners
REFLECTION_MIN_EVIDENCE = 5  # cited trades required for an LLM rule (else rejected)
REFLECTION_MAX_NEW_RULES = 1  # Step E: max 1 new probation rule per night (was 3)
MAX_PROBATION_RULES = 25  # hard ceiling — retire oldest weak probation over cap

# ---------------------------------------------------------------------------
# Phase 4 meta-model (architecture §3.4 / §3.5)
# Offline train; live stamps p_win. Enforcement off until validated in sandbox.
# ---------------------------------------------------------------------------
MODELS_DIR = LIVE_ROOT / "models"
PWIN_THRESHOLD = 0.55
PWIN_ENFORCE = False  # log-only until you flip after sandbox validation
PWIN_SIZE_LOW = 0.45  # p_win below → size × PWIN_MULT_LOW
PWIN_SIZE_HIGH = 0.65  # p_win above → size × PWIN_MULT_HIGH
PWIN_MULT_LOW = 0.5
PWIN_MULT_MID = 1.0
PWIN_MULT_HIGH = 1.25  # year-ahead plan: narrower than old 1.5 until OOS proves it
# Step F: train/enforce only on cleaned KEEP matrix (exclude PAXG VE / ETH MR).
# M3 soft (bt-12m-y2-meta-soft) FAIL vs p1 — Y2 corr(p_win,win)≈-0.03; allowlist reverted.
META_TRAIN_ALLOWLIST: frozenset[tuple[str, str]] = frozenset(
    {
        ("DOGE-USD", "range_mean_reversion"),
        ("SOL-USD", "range_mean_reversion"),
        ("XRP-USD", "range_mean_reversion"),
        ("AVAX-USD", "range_mean_reversion"),
        ("NEAR-USD", "range_mean_reversion"),
    }
)
# Numeric features used by the meta-model (subset of frozen snapshot — scale-free / stable)
META_FEATURE_KEYS: tuple[str, ...] = (
    "adx",
    "atr_percentile",
    "volatility_percentile",
    "volume_ratio",
    "ema_diff_fast_mid",
    "ema_diff_mid_slow",
    "ema_mid_slope",
    "plus_di",
    "minus_di",
    "bb_squeeze",
    "trend_direction",
    "atr_pct_of_price",
    "dist_to_support",
    "dist_to_resistance",
)

# ---------------------------------------------------------------------------
# Phase 2 memory-gate thresholds (architecture §3.2 / locked decisions)
# Soft veto <40 similar samples; hard veto at 40+.
# Locked with FN sleeve bt-6m-prop-xau-tp-fn-v3 — do not raise soft floor.
GATE_SOFT_MIN_N = 20
GATE_HARD_MIN_N = 40
GATE_SOFT_SIZE_MULT = 0.5
FINGERPRINT_MIN_N = 3
FINGERPRINT_LOSS_RATE = 0.70
FINGERPRINT_REPEAT_BARS_15M = 32  # don't re-enter same bad fp within ~8h
# Live LLM overlay: after Flat / Risk REJECT, block same symbol+strategy+side
# for N subsequent 15m generate ticks (stops flip-flop on identical setups).
LLM_STICKY_VETO_BARS_15M = 0
# When Risk says REDUCE_SIZE without an explicit multiplier, use this fraction.
LLM_REDUCE_SIZE_DEFAULT_MULT = 0.5
# Tuned 2026-07-18: shadow audit showed 3-loss/4h cooldown vetoed +314R and
# the -3R daily stop vetoed +113R over 3 months (allocation-model R is small).
# FN TP-only: daily_stop @ -6R vetoed +96.6R shadow; PropRiskGate covers DLL —
# locked at -12R with strategy_regime -12R (v3).
BREAKER_CONSEC_LOSSES = 5
BREAKER_COOLDOWN_HOURS = 2.0
BREAKER_DAILY_LOSS_R = -12.0
BREAKER_STRATEGY_REGIME_LOSS_R = -12.0
BREAKER_STRATEGY_REGIME_DAYS = 7
GATE_KNN_K = 10
GATE_FEATURE_KEYS: tuple[str, ...] = (
    "adx",
    "atr_percentile",
    "volatility_percentile",
    "volume_ratio",
    "ema_diff_fast_mid",
    "plus_di",
    "minus_di",
    "bb_squeeze",
    "trend_direction",
    "ema_mid_slope",
)

# ---------------------------------------------------------------------------
# Live trading universe — edit this to choose markets + symbols.
#
# Keys must match quant asset YAML names under tradingagents/quant/config/assets/
# (crypto | forex | gold | stocks | indices). Each symbol gets ParameterManager
# params = defaults.yaml merged with assets/{key}.yaml.
#
# Symbols must be Binance-mappable for the live WS feed (e.g. BTC-USDT → BTCUSDT).
# Updated 2026-07-18: drop EUR/GBP (stops too tight vs costs); add liquid crypto
# perps SOL/XRP/BNB/DOGE for trade count. Keep BTC/ETH/PAXG.
# ---------------------------------------------------------------------------
# Expectancy Lift v1c canonical book + Phase 3 SUI (kept).
# LINK failed bt-12m-book-link (sym exp -0.044R) — not included.
# SUI passed symbol edge + 12m book quality + last-6m not-worse-than-v1e
# (absolute last-6m PF>=1.55 is unmet by v1e itself — see plan note).
LIVE_UNIVERSE: dict[str, list[str]] = {
    "crypto": [
        "SOL-USDT",
        "XRP-USDT",
        "DOGE-USDT",
        "AVAX-USDT",
        "NEAR-USDT",
        "SUI-USDT",
    ],
    "gold": [],
}

# Ex-ante regime filter (Frequency v1d).
# MR: hard-block downtrends and chaotic/flat uptrends. Quiet range
# (range__vol_low) is unblocked — textbook MR tape.
# Breakout: allow-list only trend_up__vol_low.
# Crypto archive: these shared blocks are unused on MT5 (no crypto CFDs).
MR_REGIME_BLOCK_PREFIXES: tuple[str, ...] = ("trend_down__",)
MR_REGIME_BLOCK_EXACT: frozenset[str] = frozenset(
    {"trend_up__vol_high", "trend_up__vol_normal"}
)
# Gold / MT5 only — bt-6m-prop-xau-tp-mr-r55-bb1atr-fn: executed MR in
# range__vol_normal was −$3.7k / net −5.6R; shadows net −58R after costs.
# Does not apply to crypto. Forex can add the same tag via symbol YAML
# block_regimes later.
GOLD_MR_REGIME_BLOCK_EXACT: frozenset[str] = frozenset({"range__vol_normal"})
BREAKOUT_REGIME_ALLOW: frozenset[str] = frozenset({"trend_up__vol_low"})
MR_REGIME_SOFT_SIZE: frozenset[str] = frozenset()
MR_REGIME_SOFT_SIZE_MULT = 0.5
# P1: press breakout in its only allowed regime (was blanket ×0.5).
# Revert to BREAKOUT_SOFT_SIZE_MULT=0.5 behavior if bt-12m-book-p1-regime FAIL.
BREAKOUT_SOFT_SIZE_MULT = 0.5  # legacy fallback when regime not in map
BREAKOUT_REGIME_SIZE: dict[str, float] = {
    "trend_up__vol_low": 1.25,
}


def _is_gold_scope(symbol: str = "", asset_class: str = "") -> bool:
    """True for FN gold / MT5 XAU (not crypto, not FX until YAML says so)."""
    if str(asset_class or "").strip().lower() == "gold":
        return True
    from tradingagents.ledger.symbols import is_gold_symbol

    return is_gold_symbol(symbol)


def _mr_yaml_block_regimes(params: dict[str, Any] | None) -> frozenset[str]:
    """Per-symbol ``strategies.range_mean_reversion.block_regimes`` (gold YAML)."""
    if not params:
        return frozenset()
    strat = (params.get("strategies") or {}).get("range_mean_reversion") or {}
    raw = strat.get("block_regimes") or []
    if isinstance(raw, str):
        raw = [raw]
    return frozenset(str(x).strip() for x in raw if str(x).strip())


def strategy_regime_blocked(
    strategy: str,
    regime: str,
    *,
    symbol: str = "",
    asset_class: str = "",
    params: dict[str, Any] | None = None,
) -> bool:
    """True when this strategy is blocked in the given regime tag."""
    tag = str(regime or "")
    if strategy == "range_mean_reversion":
        if tag in MR_REGIME_BLOCK_EXACT:
            return True
        extra: set[str] = set(_mr_yaml_block_regimes(params))
        if _is_gold_scope(symbol, asset_class):
            extra.update(GOLD_MR_REGIME_BLOCK_EXACT)
        if tag in extra:
            return True
        return any(tag.startswith(p) for p in MR_REGIME_BLOCK_PREFIXES)
    if strategy == "breakout":
        return tag not in BREAKOUT_REGIME_ALLOW
    return False


def mr_regime_blocked(
    strategy: str,
    regime: str,
    **kwargs: Any,
) -> bool:
    """Alias for ``strategy_regime_blocked`` (legacy name)."""
    return strategy_regime_blocked(strategy, regime, **kwargs)


def mr_regime_size_mult(strategy: str, regime: str) -> float:
    """Size multiplier by strategy/regime (1.0 = no change)."""
    tag = str(regime or "")
    if strategy == "breakout":
        if tag in BREAKOUT_REGIME_SIZE:
            return float(BREAKOUT_REGIME_SIZE[tag])
        return float(BREAKOUT_SOFT_SIZE_MULT)
    if strategy == "range_mean_reversion":
        if tag in MR_REGIME_SOFT_SIZE:
            return float(MR_REGIME_SOFT_SIZE_MULT)
    return 1.0


# Asset-class keys allowed (must have matching assets/*.yaml, or defaults only).
VALID_LIVE_ASSET_CLASSES: frozenset[str] = frozenset(
    {"crypto", "forex", "gold", "stocks", "indices"}
)


def expand_live_universe(
    universe: dict[str, list[str]] | None = None,
) -> list[tuple[str, str]]:
    """Flatten ``{asset_class: [tickers]}`` → ``[(ticker, asset_class), ...]``.

    Skips empty lists and unknown class keys. Preserves declaration order.
    """
    src = LIVE_UNIVERSE if universe is None else universe
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for asset_class, tickers in src.items():
        cls = str(asset_class).strip().lower()
        if cls not in VALID_LIVE_ASSET_CLASSES:
            continue
        if not tickers:
            continue
        for raw in tickers:
            ticker = str(raw).strip()
            if not ticker:
                continue
            key = ticker.upper()
            if key in seen:
                continue
            seen.add(key)
            pairs.append((ticker, cls))
    return pairs
