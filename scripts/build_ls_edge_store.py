#!/usr/bin/env python3
"""Build LS Edge Store JSON from a sandbox trades parquet (offline).

Default source: bt-6m-prop-xau-ls-c5-fn. Key is sweep_kind only
(side is implied by kind). Does not change YAML.

Usage:
    py -3 scripts/build_ls_edge_store.py bt-6m-prop-xau-ls-c5-fn
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tradingagents.quant.structure.research import SWEEP_KIND_CODE  # noqa: E402

BT = ROOT / "tradingagents" / "live" / "backtest"
OUT = ROOT / "tradingagents" / "quant" / "config" / "ls_edge_store.json"
CODE_TO_KIND = {float(v): k for k, v in SWEEP_KIND_CODE.items()}
CODE_TO_KIND[0.0] = "unknown"


def _parse_feat(raw: Any) -> dict[str, Any]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return {}
    if isinstance(raw, dict):
        return raw
    text = str(raw).strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            val = ast.literal_eval(text)
            return val if isinstance(val, dict) else {}
        except (ValueError, SyntaxError):
            return {}


def _kind(feat: dict[str, Any]) -> str:
    code = float(feat.get("sweep_kind_code") or 0.0)
    return CODE_TO_KIND.get(code, "unknown")


def _pf(r: pd.Series) -> float:
    g = float(r[r > 0].sum())
    l = float((-r[r <= 0]).sum())
    if l > 0:
        return round(g / l, 3)
    return 999.0 if g > 0 else 0.0


def build(run_id: str) -> dict[str, Any]:
    run = BT / run_id
    pq, csv = run / "trades.parquet", run / "trades.csv"
    df = pd.read_parquet(pq) if pq.exists() else pd.read_csv(csv)
    ls = df[df["strategy"] == "liquidity_sweep"]
    ex = ls[(ls["decision"] == "EXECUTED") & ls["pnl_r"].notna()].copy()
    ex["pnl_r"] = pd.to_numeric(ex["pnl_r"], errors="coerce")
    feats = ex["features"].map(_parse_feat) if "features" in ex.columns else [{}] * len(ex)
    ex["kind"] = [_kind(f) if isinstance(f, dict) else "unknown" for f in feats]
    edges: list[dict[str, Any]] = []
    for kind, sub in ex.groupby("kind", sort=True):
        r = sub["pnl_r"].dropna()
        n = int(len(r))
        exp = float(r.mean()) if n else 0.0
        edges.append(
            {
                "kind": str(kind),
                "n": n,
                "exp": round(exp, 4),
                "tot_r": round(float(r.sum()), 3),
                "pf": _pf(r),
                "wr": round(float((r > 0).mean()), 4),
            }
        )
    return {
        "source_run": run_id,
        "key": "sweep_kind",
        "note": "Allow if n>=edge_min_n and exp>edge_min_exp (YAML). Fail-closed on missing kind.",
        "n_executed": int(len(ex)),
        "edges": edges,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id", nargs="?", default="bt-6m-prop-xau-ls-c5-fn")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args(argv)
    try:
        payload = build(args.run_id)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
