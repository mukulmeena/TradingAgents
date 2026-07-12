"""Allow ``python -m tradingagents.live.bot``."""

from tradingagents.live.bot import main

if __name__ == "__main__":
    raise SystemExit(main())
