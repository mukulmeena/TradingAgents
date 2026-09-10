"""Parameter manager: load, version, approve, and rollback strategy parameters.

Walk-Forward Optimization (WFO) is intentionally not implemented here — only
the interfaces and versioning hooks exist so an optimizer can plug in later.
Live / hybrid trading always reads the currently approved parameter set.
"""

from __future__ import annotations

import copy
import json
import logging
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_STATUS = ("candidate", "approved", "rejected", "rolled_back")


def _warn_if_atr_rr_impossible(params: dict[str, Any], *, label: str) -> None:
    """Log when ATR stop/target geometry can never satisfy min_risk_reward.

    Crypto historically shipped atr_stop=1.8 + atr_target=3.0 with min_rr=1.8
    (geom RR≈1.67) which silently killed every ATR-based strategy.
    """
    risk = params.get("risk") or {}
    try:
        stop = float(risk.get("atr_stop_multiplier", 0) or 0)
        target = float(risk.get("atr_target_multiplier", 0) or 0)
        min_rr = float(risk.get("min_risk_reward", 0) or 0)
    except (TypeError, ValueError):
        return
    if stop <= 0 or target <= 0 or min_rr <= 0:
        return
    geom = target / stop
    if geom + 1e-9 < min_rr:
        logger.error(
            "ATR RR geometry impossible for %s: "
            "atr_target/atr_stop=%.4f < min_risk_reward=%.4f "
            "(target=%.3f stop=%.3f) — ATR strategies will never pass RR",
            label,
            geom,
            min_rr,
            target,
            stop,
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


@dataclass
class ParameterSet:
    version_id: str
    asset_class: str
    params: dict[str, Any]
    status: str = "candidate"
    created_at: str = ""
    in_sample_metrics: dict[str, float] = field(default_factory=dict)
    oos_metrics: dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParameterSet:
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


class ParameterManager:
    """Centralized parameter loading and versioning for the quant pipeline."""

    def __init__(
        self,
        config_dir: str | Path | None = None,
        *,
        enable_strategies: list[str] | None = None,
        profile: str | None = None,
    ):
        root = Path(config_dir) if config_dir else Path(__file__).resolve().parent.parent / "config"
        self.config_dir = root
        self.defaults_path = self.config_dir / "defaults.yaml"
        self.assets_dir = self.config_dir / "assets"
        self.symbols_dir = self.config_dir / "symbols"
        self.profiles_dir = self.config_dir / "profiles"
        self.versions_dir = self.config_dir / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        self.enable_strategies = (
            list(enable_strategies) if enable_strategies is not None else None
        )
        self.profile = (profile or "").strip() or None

    def _load_yaml(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected mapping in {path}")
        return data

    def _symbol_override_path(self, symbol: str) -> Path:
        # Symbols may contain '/' (EUR/USDT) — normalize to hyphen filenames.
        safe = symbol.strip().upper().replace("/", "-")
        return self.symbols_dir / f"{safe}.yaml"

    def load(
        self,
        asset_class: str = "stocks",
        strategy: str | None = None,
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Merge defaults + asset-class overrides (+ optional per-symbol and
        strategy slices).

        Merge order: defaults + asset YAML, then symbol identity YAML, then
        ``config/profiles/<profile>.yaml`` when ``ParameterManager(profile=…)``
        is set. ``--strategies`` is applied after the profile and can override
        enabled flags. Per-symbol files must not carry sleeve enablement.
        """
        approved = self.get_approved_set(asset_class)
        if approved is not None:
            params = copy.deepcopy(approved.params)
        else:
            cache_key = asset_class
            if cache_key not in self._cache:
                defaults = self._load_yaml(self.defaults_path)
                asset = self._load_yaml(self.assets_dir / f"{asset_class}.yaml")
                self._cache[cache_key] = _deep_merge(defaults, asset)
            params = copy.deepcopy(self._cache[cache_key])

        if symbol:
            cache_key = f"symbol::{symbol.strip().upper()}"
            if cache_key not in self._cache:
                self._cache[cache_key] = self._load_yaml(
                    self._symbol_override_path(symbol)
                )
            override = self._cache[cache_key]
            if override:
                params = _deep_merge(params, override)

        if self.profile:
            profile_path = self.profiles_dir / f"{self.profile}.yaml"
            if not profile_path.exists():
                raise FileNotFoundError(
                    f"Unknown quant profile {self.profile!r} "
                    f"(expected {profile_path})"
                )
            cache_key = f"profile::{self.profile}"
            if cache_key not in self._cache:
                self._cache[cache_key] = self._load_yaml(profile_path)
            overlay = self._cache[cache_key]
            if overlay:
                params = _deep_merge(params, overlay)
                params["quant_profile"] = self.profile

        label = f"{asset_class}:{symbol}" if symbol else asset_class
        _warn_if_atr_rr_impossible(params, label=label)

        if self.enable_strategies is not None:
            allow = set(self.enable_strategies)
            strategies = params.setdefault("strategies", {})
            for name, cfg in list(strategies.items()):
                if not isinstance(cfg, dict):
                    continue
                patched = dict(cfg)
                patched["enabled"] = name in allow
                strategies[name] = patched
            for name in self.enable_strategies:
                if name not in strategies:
                    strategies[name] = {"enabled": True}

        if strategy is None:
            return params
        strategies = params.get("strategies", {})
        strat = strategies.get(strategy, {})
        # Strategy-specific thresholds sit under strategies.<name>; also expose
        # shared indicator/risk/scoring sections for convenience.
        return {
            "indicators": params.get("indicators", {}),
            "regime": params.get("regime", {}),
            "scoring": params.get("scoring", {}),
            "alignment_weights": params.get("alignment_weights", {}),
            "risk": params.get("risk", {}),
            "strategy": strat,
            "timeframes": params.get("timeframes", {}),
            "asset_class": params.get("asset_class", asset_class),
        }

    def get(self, asset_class: str, *keys: str, default: Any = None) -> Any:
        node: Any = self.load(asset_class)
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def _version_path(self, version_id: str) -> Path:
        return self.versions_dir / f"{version_id}.json"

    def _index_path(self, asset_class: str) -> Path:
        return self.versions_dir / f"{asset_class}_index.json"

    def _read_index(self, asset_class: str) -> dict[str, Any]:
        path = self._index_path(asset_class)
        if not path.exists():
            return {"approved_version_id": None, "history": []}
        with path.open(encoding="utf-8") as fh:
            return json.load(fh)

    def _write_index(self, asset_class: str, index: dict[str, Any]) -> None:
        with self._index_path(asset_class).open("w", encoding="utf-8") as fh:
            json.dump(index, fh, indent=2)

    def save_candidate_set(
        self,
        asset_class: str,
        params: dict[str, Any],
        *,
        in_sample_metrics: dict[str, float] | None = None,
        oos_metrics: dict[str, float] | None = None,
        notes: str = "",
    ) -> ParameterSet:
        """Persist a candidate parameter set for later WFO approval."""
        version_id = f"{asset_class}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        ps = ParameterSet(
            version_id=version_id,
            asset_class=asset_class,
            params=copy.deepcopy(params),
            status="candidate",
            created_at=datetime.now(timezone.utc).isoformat(),
            in_sample_metrics=in_sample_metrics or {},
            oos_metrics=oos_metrics or {},
            notes=notes,
        )
        with self._version_path(version_id).open("w", encoding="utf-8") as fh:
            json.dump(ps.to_dict(), fh, indent=2)
        index = self._read_index(asset_class)
        index.setdefault("history", []).append(version_id)
        self._write_index(asset_class, index)
        return ps

    def approve(self, version_id: str) -> ParameterSet:
        """Promote a candidate to the live approved set (after OOS validation)."""
        path = self._version_path(version_id)
        if not path.exists():
            raise FileNotFoundError(f"Unknown parameter version: {version_id}")
        with path.open(encoding="utf-8") as fh:
            ps = ParameterSet.from_dict(json.load(fh))
        if ps.status not in ("candidate", "rolled_back"):
            raise ValueError(f"Cannot approve version in status={ps.status}")
        # Require OOS metrics to be present — WFO gate against in-sample-only.
        if not ps.oos_metrics:
            raise ValueError(
                "Refusing to approve: oos_metrics empty. "
                "Only accept sets that improve out-of-sample performance."
            )
        ps.status = "approved"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(ps.to_dict(), fh, indent=2)
        index = self._read_index(ps.asset_class)
        prev = index.get("approved_version_id")
        if prev and prev != version_id:
            prev_path = self._version_path(prev)
            if prev_path.exists():
                with prev_path.open(encoding="utf-8") as fh:
                    old = ParameterSet.from_dict(json.load(fh))
                old.status = "rolled_back"
                with prev_path.open("w", encoding="utf-8") as fh:
                    json.dump(old.to_dict(), fh, indent=2)
        index["approved_version_id"] = version_id
        self._write_index(ps.asset_class, index)
        self._cache.pop(ps.asset_class, None)
        return ps

    def rollback(self, asset_class: str, version_id: str) -> ParameterSet:
        """Roll live trading back to a previously approved version."""
        path = self._version_path(version_id)
        if not path.exists():
            raise FileNotFoundError(f"Unknown parameter version: {version_id}")
        with path.open(encoding="utf-8") as fh:
            ps = ParameterSet.from_dict(json.load(fh))
        if ps.asset_class != asset_class:
            raise ValueError("version asset_class mismatch")
        ps.status = "approved"
        with path.open("w", encoding="utf-8") as fh:
            json.dump(ps.to_dict(), fh, indent=2)
        index = self._read_index(asset_class)
        current = index.get("approved_version_id")
        if current and current != version_id:
            cur_path = self._version_path(current)
            if cur_path.exists():
                with cur_path.open(encoding="utf-8") as fh:
                    cur = ParameterSet.from_dict(json.load(fh))
                cur.status = "rolled_back"
                with cur_path.open("w", encoding="utf-8") as fh:
                    json.dump(cur.to_dict(), fh, indent=2)
        index["approved_version_id"] = version_id
        self._write_index(asset_class, index)
        self._cache.pop(asset_class, None)
        return ps

    def get_approved_set(self, asset_class: str) -> ParameterSet | None:
        index = self._read_index(asset_class)
        vid = index.get("approved_version_id")
        if not vid:
            return None
        path = self._version_path(vid)
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as fh:
            return ParameterSet.from_dict(json.load(fh))

    def reject(self, version_id: str, reason: str = "") -> ParameterSet:
        path = self._version_path(version_id)
        if not path.exists():
            raise FileNotFoundError(f"Unknown parameter version: {version_id}")
        with path.open(encoding="utf-8") as fh:
            ps = ParameterSet.from_dict(json.load(fh))
        ps.status = "rejected"
        if reason:
            ps.notes = (ps.notes + " | " if ps.notes else "") + reason
        with path.open("w", encoding="utf-8") as fh:
            json.dump(ps.to_dict(), fh, indent=2)
        return ps
