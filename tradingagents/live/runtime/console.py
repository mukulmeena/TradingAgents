"""Always-visible console output for important live-bot events (stdout)."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone

_echo = True


def set_console_echo(enabled: bool) -> None:
    global _echo
    _echo = enabled


def console(msg: str) -> None:
    """Print important status to stdout (visible in Cursor/PowerShell)."""
    if not _echo:
        return
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{stamp}Z] {msg}", flush=True, file=sys.stdout)


def configure_live_logging(level: int) -> None:
    """Configure logging. User-facing status uses ``console()``; library noise stays quiet."""
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:  # noqa: BLE001
            pass

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(handler)

    # Keep package chatter off the terminal unless -v/DEBUG.
    pkg_level = level if level <= logging.DEBUG else logging.WARNING
    logging.getLogger("tradingagents").setLevel(pkg_level)
    logging.getLogger("tradingagents.live").setLevel(pkg_level)
    logging.getLogger("websocket").setLevel(logging.WARNING)

    set_console_echo(level <= logging.INFO)
