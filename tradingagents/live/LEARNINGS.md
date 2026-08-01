# LEARNINGS — live bot memory (auto-generated nightly)

_Last reflection: 2026-07-15T15:30:22.494391+00:00 — do not hand-edit above the lesson log;
this section is regenerated. The lesson log below is append-only._

## Ledger snapshot

- Total rows: 183 | resolved: 167
- Executed: n=55, expectancy=0.124R, total=6.81R
- Vetoed (shadow): n=112, expectancy=-0.161R, total=-17.98R
- Drift flags: PAXG-USDT/volatility_expansion: expectancy flipped +0.01R -> -0.27R over last 30 trades

## Playbook

| rule | status | action | scope | condition |
|---|---|---|---|---|
| R-001 | probation | VETO | `{"symbol": "*", "strategy": ["breakout", "volatility_expansion"], "regime": "range__vol_low"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.3}` |
| R-002 | probation | VETO | `{"symbol": "*", "strategy": "trend_pullback", "regime": "range__*"}` | `{"feature": "adx", "op": "<", "value": 18}` |
| R-003 | probation | VETO | `{"symbol": "*", "strategy": "range_mean_reversion", "regime": "trend_up__vol_high"}` | `{"feature": "adx", "op": ">", "value": 35}` |
| R-004 | probation | SIZE_DOWN_50 | `{"symbol": "*", "strategy": "*", "regime": "*"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.15}` |
| R-005 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "SHORT", "regime": "trend_up__*"}` | `{"feature": "minus_di", "op": "<", "value": 20}` |
| R-006 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_down__vol_normal"}` | `{"feature": "adx", "op": "<", "value": 18}` |
| R-007 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_up__vol_high"}` | `{"feature": "minus_di", "op": "<", "value": 20}` |
| R-008 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_up__vol_normal"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.3}` |
| R-009 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_down__vol_normal"}` | `{"feature": "adx", "op": "<", "value": 18}` |
| R-010 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_up__vol_high"}` | `{"feature": "minus_di", "op": "<", "value": 20}` |
| R-011 | probation | VETO | `{"symbol": "PAXG-USDT", "strategy": "volatility_expansion", "side": "*", "regime": "trend_up__vol_normal"}` | `{"feature": "volume_ratio", "op": "<", "value": 0.3}` |

## Lesson log

### 2026-07-15

- PAXG-USDT volatility_expansion is the main drag: trend_down__vol_normal (n=20, expectancy=-0.874R), trend_up__vol_normal (n=6, expectancy=-0.766R), trend_up__vol_high (n=15, expectancy=-0.515R), and trend_down__vol_high (n=38, expectancy=-0.114R) are all negative.
- The strategy-level split shows volatility_expansion is losing on both LONG (n=44, expectancy=-0.317R) and SHORT (n=71, expectancy=-0.217R), so the weakness is broad rather than one-sided.
- trend_pullback remains constructive: SHORT (n=23, expectancy=0.238R) and LONG (n=15, expectancy=0.454R) are both positive, with trend_up__vol_normal (n=13, expectancy=0.384R) and trend_down__vol_normal (n=11, expectancy=0.287R) supporting the edge.
- breakout looks healthy on SHORT (n=11, expectancy=0.674R) and in trend_down__vol_high (n=8, expectancy=0.502R), so that combination should stay available.
- Overall executed performance is positive (n=55, expectancy=0.124R), but shadow-vetoed signals are negative (n=112, expectancy=-0.161R), indicating the filter set is helping but still not excluding enough weak PAXG-USDT volatility_expansion flow.

### 2026-07-14

- PAXG-USDT volatility_expansion is the clearest drag: trend_down__vol_normal (n=20, expectancy=-0.874R), trend_up__vol_normal (n=6, expectancy=-0.766R), trend_up__vol_high (n=15, expectancy=-0.515R), and trend_down__vol_high (n=38, expectancy=-0.114R) are all negative.
- The strategy-level split confirms the same weakness: volatility_expansion is negative on both LONG (n=44, expectancy=-0.317R) and SHORT (n=71, expectancy=-0.217R), so the issue is not just one direction.
- Trend_pullback is the opposite: it is positive on SHORT (n=23, expectancy=0.238R) and LONG (n=15, expectancy=0.454R), with supportive regime pockets like trend_up__vol_normal (n=13, expectancy=0.384R) and trend_down__vol_normal (n=11, expectancy=0.287R).
- Breakout is also healthy on SHORT (n=11, expectancy=0.674R) and in trend_down__vol_high (n=8, expectancy=0.502R), so that side/regime combination deserves continued allowance.
- The bot’s overall executed book is positive (n=55, expectancy=0.124R), but the shadow-veto set is negative (n=112, expectancy=-0.161R), meaning the current filters are helping but still leaving a lot of bad PAXG-USDT volatility_expansion flow unblocked.

