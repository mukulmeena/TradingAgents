"""Parse hybrid LLM final/risk text into approve + size_mult (live overlay)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from tradingagents.live.config import LLM_REDUCE_SIZE_DEFAULT_MULT

_VERDICT_RE = re.compile(
    r"\bVERDICT\s*:\s*\*?\*?\s*(APPROVE|REDUCE_SIZE|REJECT|SUPPORT|NEUTRAL|"
    r"EXECUTE|WAIT|FLAT)\b",
    re.IGNORECASE,
)
_DIRECTION_RE = re.compile(
    r"(?:trade\s+direction|direction)\s*\*?\*?\s*:\s*\*?\*?\s*(long|short|flat)\b",
    re.IGNORECASE,
)
_SIZE_MULT_RE = re.compile(
    r"size[_\s-]*multiplier\s*[:=]\s*([0-9]*\.?[0-9]+)",
    re.IGNORECASE,
)
_SIZE_FRAC_RE = re.compile(
    r"(?:reduce(?:\s+size)?|half[-\s]?size|size\s*[×x])\s*(?:to\s*)?(0?\.\d+|50\s*%)",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    re.IGNORECASE | re.DOTALL,
)
_RISK_VERDICTS = frozenset({"APPROVE", "REDUCE_SIZE", "REJECT"})


@dataclass(frozen=True)
class LlmTradeDecision:
    """Live gate overlay from hybrid agents."""

    approved: bool
    size_mult: float
    risk_verdict: str  # APPROVE | REDUCE_SIZE | REJECT | UNKNOWN
    direction: str  # long | short | flat | unknown
    sticky: bool  # True → apply sticky veto window
    reason: str


def sticky_setup_key(symbol: str, strategy: str, side: str) -> str:
    sym = str(symbol or "").upper().replace("-", "").replace("_", "")
    strat = str(strategy or "").strip().lower()
    direction = str(side or "").strip().lower()
    return f"{sym}|{strat}|{direction}"


def _clamp_size_mult(value: Any, *, default: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return max(0.05, min(1.0, float(default)))
    if v > 1.0 and v <= 100.0:
        v = v / 100.0
    if v <= 0:
        return max(0.05, min(1.0, float(default)))
    return max(0.05, min(1.0, v))


def _normalize_risk_verdict(raw: Any) -> str:
    text = str(raw or "").strip().upper().replace("-", "_").replace(" ", "_")
    aliases = {
        "APPROVED": "APPROVE",
        "PASS": "APPROVE",
        "OK": "APPROVE",
        "REDUCE": "REDUCE_SIZE",
        "SIZE_DOWN": "REDUCE_SIZE",
        "HALF_SIZE": "REDUCE_SIZE",
        "FAIL": "REJECT",
        "BLOCK": "REJECT",
        "VETO": "REJECT",
        "FLAT": "REJECT",
    }
    text = aliases.get(text, text)
    return text if text in _RISK_VERDICTS else "UNKNOWN"


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Pull the first JSON object from raw/fenced model text."""
    raw = str(text or "").strip()
    if not raw:
        return None
    candidates: list[str] = []
    m = _JSON_FENCE_RE.search(raw)
    if m:
        candidates.append(m.group(1))
    if raw.startswith("{") and raw.endswith("}"):
        candidates.append(raw)
    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        candidates.append(raw[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def normalize_risk_gate(
    gate: dict[str, Any] | None,
    *,
    reduce_default: float | None = None,
) -> dict[str, Any] | None:
    """Canonical Risk gate dict used by live sizing / sticky."""
    if not isinstance(gate, dict) or not gate:
        return None
    default_mult = (
        float(LLM_REDUCE_SIZE_DEFAULT_MULT)
        if reduce_default is None
        else float(reduce_default)
    )
    verdict = _normalize_risk_verdict(
        gate.get("verdict") or gate.get("VERDICT") or gate.get("decision")
    )
    if verdict == "UNKNOWN":
        return None
    conf_raw = gate.get("confidence", gate.get("CONFIDENCE"))
    try:
        confidence = float(conf_raw) if conf_raw is not None else None
    except (TypeError, ValueError):
        confidence = None
    if confidence is not None:
        confidence = max(0.0, min(100.0, confidence))

    size_mult: float | None
    if verdict == "REJECT":
        size_mult = 0.0
    elif "size_multiplier" in gate or "size_mult" in gate:
        size_mult = _clamp_size_mult(
            gate.get("size_multiplier", gate.get("size_mult")),
            default=default_mult,
        )
    elif verdict == "REDUCE_SIZE":
        size_mult = _clamp_size_mult(default_mult, default=default_mult)
    else:
        size_mult = 1.0

    return {
        "verdict": verdict,
        "confidence": confidence,
        "size_multiplier": size_mult,
        "rr_assessment": str(
            gate.get("rr_assessment") or gate.get("rr") or ""
        ).strip(),
        "conflicts": str(gate.get("conflicts") or "").strip(),
        "invalidation": str(
            gate.get("invalidation") or gate.get("hard_invalidation") or ""
        ).strip(),
        "notes": str(gate.get("notes") or gate.get("rationale") or "").strip(),
    }


def parse_risk_gate_from_text(
    text: str,
    *,
    reduce_default: float | None = None,
) -> dict[str, Any] | None:
    """Parse Risk agent JSON (preferred) or fall back to first VERDICT line."""
    obj = extract_json_object(text)
    if obj is not None:
        if "verdict" not in obj and isinstance(obj.get("risk_gate"), dict):
            obj = obj["risk_gate"]
        gate = normalize_risk_gate(obj, reduce_default=reduce_default)
        if gate is not None:
            return gate
    verdict = _first_verdict(text)
    if verdict in _RISK_VERDICTS:
        default_mult = (
            float(LLM_REDUCE_SIZE_DEFAULT_MULT)
            if reduce_default is None
            else float(reduce_default)
        )
        size_mult = 1.0
        if verdict == "REJECT":
            size_mult = 0.0
        elif verdict == "REDUCE_SIZE":
            size_mult = _parse_size_mult(text, default=default_mult)
        return {
            "verdict": verdict,
            "confidence": None,
            "size_multiplier": size_mult,
            "rr_assessment": "",
            "conflicts": "",
            "invalidation": "",
            "notes": "",
            "source": "prose_fallback",
        }
    return None


def format_risk_gate_markdown(gate: dict[str, Any]) -> str:
    """Human-readable risk report for journals / 04_risk.md."""
    verdict = gate.get("verdict") or "UNKNOWN"
    conf = gate.get("confidence")
    conf_s = f"{conf:.0f}" if isinstance(conf, (int, float)) else "n/a"
    mult = gate.get("size_multiplier")
    mult_s = f"{float(mult):.2f}" if isinstance(mult, (int, float)) else "n/a"
    lines = [
        f"1) **VERDICT: {verdict}**",
        f"2) **CONFIDENCE: {conf_s}**",
        f"3) **SIZE_MULTIPLIER: {mult_s}**",
    ]
    if gate.get("rr_assessment"):
        lines.append(f"4) **RR ASSESSMENT**\n{gate['rr_assessment']}")
    if gate.get("conflicts"):
        lines.append(f"5) **CONFLICTS ACROSS AGENTS**\n{gate['conflicts']}")
    if gate.get("invalidation"):
        lines.append(f"6) **HARD INVALIDATION**\n{gate['invalidation']}")
    if gate.get("notes"):
        lines.append(f"7) **NOTES**\n{gate['notes']}")
    lines.append("")
    lines.append("```json")
    lines.append(
        json.dumps(
            {
                "verdict": gate.get("verdict"),
                "confidence": gate.get("confidence"),
                "size_multiplier": gate.get("size_multiplier"),
                "rr_assessment": gate.get("rr_assessment") or "",
                "conflicts": gate.get("conflicts") or "",
                "invalidation": gate.get("invalidation") or "",
                "notes": gate.get("notes") or "",
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    lines.append("```")
    return "\n".join(lines)


def _first_verdict(text: str) -> str:
    m = _VERDICT_RE.search(text or "")
    if not m:
        return "UNKNOWN"
    return _normalize_risk_verdict(m.group(1))


def _direction(text: str) -> str:
    m = _DIRECTION_RE.search(text or "")
    if not m:
        return "unknown"
    return str(m.group(1) or "").lower()


def _parse_size_mult(text: str, *, default: float) -> float:
    m = _SIZE_MULT_RE.search(text or "")
    if m:
        return _clamp_size_mult(m.group(1), default=default)
    m2 = _SIZE_FRAC_RE.search(text or "")
    if m2:
        raw = str(m2.group(1) or "").strip().replace("%", "")
        return _clamp_size_mult(raw, default=default)
    return _clamp_size_mult(default, default=default)


def resolve_risk_gate(
    final_state: dict[str, Any] | None,
    *,
    reduce_default: float | None = None,
) -> dict[str, Any] | None:
    """Prefer structured ``risk_gate``, else parse ``risk_validation`` text/JSON."""
    if not final_state:
        return None
    gate = final_state.get("risk_gate")
    if isinstance(gate, dict):
        norm = normalize_risk_gate(gate, reduce_default=reduce_default)
        if norm is not None:
            return norm
    return parse_risk_gate_from_text(
        str(final_state.get("risk_validation") or ""),
        reduce_default=reduce_default,
    )


def parse_llm_trade_decision(
    final_state: dict[str, Any] | None,
    *,
    reduce_default: float | None = None,
) -> LlmTradeDecision:
    """Map hybrid ``final_state`` → approve / size_mult / sticky.

    Rules:
    - Risk ``REJECT`` → Flat (sticky), even if synthesizer soft-promotes.
    - Final direction Flat / WAIT → Flat (sticky).
    - Risk ``REDUCE_SIZE`` → approve with size_mult (default 0.5).
    - Else Long/Short → approve at full size.
    """
    if not final_state:
        # Fail-closed: callers that expected an LLM overlay must not open
        # at full size when the model returned nothing. Quant-only path
        # never calls this with a missing state (see SignalService).
        return LlmTradeDecision(
            approved=False,
            size_mult=1.0,
            risk_verdict="UNKNOWN",
            direction="unknown",
            sticky=False,
            reason="no_llm",
        )

    default_mult = (
        float(LLM_REDUCE_SIZE_DEFAULT_MULT)
        if reduce_default is None
        else float(reduce_default)
    )
    risk_gate = resolve_risk_gate(final_state, reduce_default=default_mult)
    risk_text = str(final_state.get("risk_validation") or "")
    final_text = str(final_state.get("final_trade_decision") or "")
    risk_verdict = (
        str(risk_gate.get("verdict") or "UNKNOWN")
        if risk_gate
        else _first_verdict(risk_text)
    )
    direction = _direction(final_text)
    combined = f"{final_text}\n{risk_text}"

    if risk_verdict == "REJECT":
        return LlmTradeDecision(
            approved=False,
            size_mult=0.0,
            risk_verdict=risk_verdict,
            direction=direction if direction != "unknown" else "flat",
            sticky=True,
            reason="llm_risk_reject",
        )

    flat_markers = (
        "trade direction**: flat",
        "trade direction: flat",
        "direction: flat",
        "**flat**",
        "no trade",
        "do not trade",
    )
    final_l = final_text.lower()
    if direction == "flat" or any(m in final_l for m in flat_markers):
        return LlmTradeDecision(
            approved=False,
            size_mult=0.0,
            risk_verdict=risk_verdict,
            direction="flat",
            sticky=True,
            reason="llm_flat",
        )
    if re.search(r"\bVERDICT\s*:\s*\*?\*?\s*(WAIT|FLAT)\b", final_text, re.I):
        return LlmTradeDecision(
            approved=False,
            size_mult=0.0,
            risk_verdict=risk_verdict,
            direction="flat",
            sticky=True,
            reason="llm_wait_or_flat",
        )

    if risk_verdict == "REDUCE_SIZE":
        if risk_gate and risk_gate.get("size_multiplier") is not None:
            mult = _clamp_size_mult(
                risk_gate.get("size_multiplier"), default=default_mult
            )
        else:
            mult = _parse_size_mult(combined, default=default_mult)
        return LlmTradeDecision(
            approved=True,
            size_mult=mult,
            risk_verdict=risk_verdict,
            direction=direction if direction in ("long", "short") else "unknown",
            sticky=False,
            reason=f"llm_reduce_size×{mult:.2f}",
        )

    if direction in ("long", "short"):
        mult = 1.0
        if risk_gate and risk_gate.get("size_multiplier") is not None:
            mult = _clamp_size_mult(risk_gate.get("size_multiplier"), default=1.0)
        return LlmTradeDecision(
            approved=True,
            size_mult=mult,
            risk_verdict=risk_verdict or "UNKNOWN",
            direction=direction,
            sticky=False,
            reason="llm_approve" if mult >= 0.999 else f"llm_approve×{mult:.2f}",
        )

    if re.search(r"trade\s+direction[^*\n]*flat", final_l):
        return LlmTradeDecision(
            approved=False,
            size_mult=0.0,
            risk_verdict=risk_verdict,
            direction="flat",
            sticky=True,
            reason="llm_flat_ambiguous",
        )

    return LlmTradeDecision(
        approved=True,
        size_mult=1.0,
        risk_verdict=risk_verdict or "UNKNOWN",
        direction=direction,
        sticky=False,
        reason="llm_approve_default",
    )
