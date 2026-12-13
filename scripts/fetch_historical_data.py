"""CLI to fetch historical resolved Metaculus + ForecastBench datasets into a local directory."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futureeval.data_fetch import (  # noqa: E402
    fetch_forecastbench_resolved_history,
    fetch_metaculus_resolved_corpus,
    sanitize_env,
    save_json,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch resolved-only Metaculus metadata and ForecastBench/FRED datasets locally."
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data"),
        help="Target directory for locally cached JSON files (ignored by git under data/*.json).",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sanitize_env()
    data_dir = Path(args.out_dir)

    print("[1/2] Fetching resolved-only Metaculus historical questions...")
    meta = fetch_metaculus_resolved_corpus(min_total=160)
    meta_path = data_dir / "metaculus_resolved_questions.json"
    save_json(meta_path, meta)
    print("Metaculus summary:", meta["summary"])

    print("[2/2] Fetching ForecastBench & FRED historical outcomes...")
    fb = fetch_forecastbench_resolved_history()
    fb_path = data_dir / "forecastbench_resolved_history.json"
    save_json(fb_path, fb)
    print("ForecastBench summary:", fb["summary"])


if __name__ == "__main__":
    main()
