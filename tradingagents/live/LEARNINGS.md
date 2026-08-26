# LEARNINGS — gold sleeve memory (XAUUSD only, auto-generated nightly)

_Last reflection: 2026-08-21T12:52:50.217010+00:00 — gold only; do not hand-edit above the lesson log;
this section is regenerated. The lesson log below is append-only._

## Ledger snapshot

- Total rows: 139 | resolved: 107
- Executed: n=27, expectancy=0.053R, total=1.42R
- Vetoed (shadow): n=80, expectancy=-0.242R, total=-19.36R
- Drift flags: none

## Playbook

| rule | status | action | scope | condition |
|---|---|---|---|---|
| R-001 | probation | VETO | `{"symbol": "XAUUSD", "strategy": ["breakout", "volatility_expansion"], "regime": "range__vol_low"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.3}` |
| R-002 | probation | VETO | `{"symbol": "XAUUSD", "strategy": "trend_pullback", "regime": "range__*"}` | `{"feature": "adx", "op": "<", "value": 18}` |
| R-003 | probation | VETO | `{"symbol": "XAUUSD", "strategy": "range_mean_reversion", "regime": "trend_up__vol_high"}` | `{"feature": "adx", "op": ">", "value": 35}` |
| R-004 | retired | SIZE_DOWN_50 | `{"symbol": "XAUUSD", "strategy": "*", "regime": "*"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.15}` |

## Lesson log

### 2026-08-21

- trend_pullback is weakest in trend_down__vol_normal: n=22, expectancy=-0.840R, so that regime is a clear drag on XAUUSD performance.
- trend_pullback also loses in trend_up__vol_normal: n=28, expectancy=-0.310R, showing the setup is not broadly reliable even when trend is up.
- trend_pullback_SHORT is underperforming overall with n=52 and expectancy=-0.241R, worse than the LONG side at n=54 and expectancy=-0.106R.
- The strongest positive pocket is trend_up__vol_low: n=14, expectancy=0.433R, while trend_down__vol_low is also positive at n=23, expectancy=0.144R.
- trend_up__vol_high remains negative at n=5, expectancy=-0.428R, but sample size is just at the minimum threshold.

### 2026-08-21

- XAUUSD trend_pullback is also negative in downtrends: trend_down__vol_normal has n=22, expectancy=-0.840R, and trend_up__vol_normal is still losing at n=28, expectancy=-0.310R.

### 2026-08-12

- XAUUSD trend_pullback is still losing in downside regimes: trend_down__vol_normal n=12, expectancy=-0.920R and trend_down__vol_low n=10, expectancy=-0.842R.
