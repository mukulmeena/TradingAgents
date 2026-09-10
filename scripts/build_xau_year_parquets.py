"""Convert exported MT5 year CSVs (M1, no header) into 5m parquet caches.

Prefers ``XAUUSD_YYYY_all.csv`` when present; otherwise concatenates monthly
``XAUUSD_YYYY_MM.csv`` files. Writes::

  tradingagents/live/backtest/_klines_cache/klines_XAUUSD_mt5_5m_{days}d.parquet

for each year (days = round(span)) plus a combined file for the full span.
Schema matches existing MT5 cache: Date(UTC), Open, High, Low, Close, Volume.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tradingagents" / "live" / "backtest" / "_klines_cache"
YEARS = (2024, 2025, 2026)
COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def _read_mt5_csv(path: Path) -> pd.DataFrame:
    """Headerless MT5 export: date,time,open,high,low,close,volume."""
    raw = path.read_bytes()
    # Strip trailing Ctrl-Z / EOF junk common in MT5 History Center dumps.
    raw = raw.rstrip(b"\x1a \t\r\n")
    df = pd.read_csv(
        io.BytesIO(raw),
        header=None,
        names=["d", "t", "Open", "High", "Low", "Close", "Volume"],
        dtype={
            "d": str,
            "t": str,
            "Open": float,
            "High": float,
            "Low": float,
            "Close": float,
            "Volume": float,
        },
    )
    df = df.dropna(subset=["d", "t", "Open", "High", "Low", "Close"])
    # Drop any residual junk rows (Ctrl-Z became a date cell).
    df = df[df["d"].astype(str).str.match(r"^\d{4}\.\d{2}\.\d{2}$")].copy()
    stamp = pd.to_datetime(
        df["d"].str.replace(".", "-", regex=False) + " " + df["t"].astype(str),
        format="%Y-%m-%d %H:%M",
        utc=True,
    )
    out = pd.DataFrame(
        {
            "Date": stamp,
            "Open": df["Open"].astype(float),
            "High": df["High"].astype(float),
            "Low": df["Low"].astype(float),
            "Close": df["Close"].astype(float),
            "Volume": df["Volume"].astype(float),
        }
    )
    return out.sort_values("Date").drop_duplicates(subset=["Date"], keep="last")


def _load_year(year: int) -> pd.DataFrame:
    folder = CACHE / f"XAUUSD_{year}"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    all_path = folder / f"XAUUSD_{year}_all.csv"
    if all_path.exists():
        print(f"  {year}: using {all_path.name}")
        return _read_mt5_csv(all_path)
    months = sorted(folder.glob(f"XAUUSD_{year}_[0-9][0-9].csv"))
    if not months:
        raise FileNotFoundError(f"no month CSVs in {folder}")
    print(f"  {year}: no _all — concatenating {len(months)} month files")
    parts = [_read_mt5_csv(p) for p in months]
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )


def _aggregate_m1_to_m5(m1: pd.DataFrame) -> pd.DataFrame:
    """Closed 5m bars from M1 — same OHLCV contract as MT5 M5 cache."""
    if m1.empty:
        return pd.DataFrame(columns=COLS)
    df = m1.set_index("Date").sort_index()
    agg = (
        df.resample("5min", label="left", closed="left")
        .agg(
            {
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum",
            }
        )
        .dropna(subset=["Open", "High", "Low", "Close"])
    )
    out = agg.reset_index()
    return out[COLS]


def _span_meta(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0, "first_bar": None, "last_bar": None, "span_days": 0.0}
    first = pd.Timestamp(df["Date"].iloc[0])
    last = pd.Timestamp(df["Date"].iloc[-1])
    span = (last - first).total_seconds() / 86400.0
    return {
        "rows": int(len(df)),
        "first_bar": first.isoformat(),
        "last_bar": last.isoformat(),
        "span_days": round(float(span), 2),
        "named_days": int(round(float(span))),
    }


def _write(path: Path, df: pd.DataFrame, *, note: str) -> None:
    df = df[COLS].copy()
    df.to_parquet(path, index=False)
    meta = {
        "source": "mt5_history_center_csv",
        "symbol": "XAUUSD",
        "timeframe": "5m",
        "source_timeframe": "1m",
        "cache_filename": path.name,
        "note": note,
        **_span_meta(df),
    }
    path.with_suffix(".source.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"  wrote {path.name}: rows={meta['rows']} "
        f"{meta['first_bar']} -> {meta['last_bar']} "
        f"span={meta['span_days']}d"
    )


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    by_year: dict[int, pd.DataFrame] = {}
    print("Loading year CSVs…")
    for year in YEARS:
        m1 = _load_year(year)
        print(f"  {year}: M1 rows={len(m1)}")
        m5 = _aggregate_m1_to_m5(m1)
        by_year[year] = m5
        days = int(round(_span_meta(m5)["span_days"]))
        _write(
            CACHE / f"klines_XAUUSD_mt5_5m_{days}d.parquet",
            m5,
            note=f"Aggregated from XAUUSD_{year} M1 CSV export (_all preferred).",
        )

    combined = (
        pd.concat([by_year[y] for y in YEARS], ignore_index=True)
        .sort_values("Date")
        .drop_duplicates(subset=["Date"], keep="last")
        .reset_index(drop=True)
    )
    days = int(round(_span_meta(combined)["span_days"]))
    _write(
        CACHE / f"klines_XAUUSD_mt5_5m_{days}d.parquet",
        combined,
        note="Combined 2024+2025+2026 M1->5m MT5 History Center export.",
    )
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
