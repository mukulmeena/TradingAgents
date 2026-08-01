# Per-symbol parameter overrides

Files here are deep-merged **last** (after `defaults.yaml` and
`assets/<class>.yaml`) by `ParameterManager.load(asset_class, symbol=...)`.

Name the file after the ledger symbol with hyphens, e.g. `BTC-USDT.yaml`,
`EUR-USDT.yaml`, `PAXG-USDT.yaml`.

Typical use — tune the score gate for one market:

```yaml
# BTC-USDT.yaml
scoring:
  reject_below: 60
```

Only put keys you want to override; everything else inherits from the
asset-class config.
