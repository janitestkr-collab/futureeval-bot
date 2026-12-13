"""Zero-HITL CLI entrypoint for the Metaculus FutureEval autonomous forecasting bot.

Defaults strictly to `--mode dry-run` (never submits live forecasts unless explicitly
invoked with `--mode bot-testing-area` or `--mode live-tournament`).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futureeval.bot_runner import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
