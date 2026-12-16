"""Optional local CLI to run chronological backtests against locally fetched historical datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futureeval.backtest import run_full_backtest, run_synthetic_benchmark  # noqa: E402
from futureeval.data_fetch import sanitize_env, save_json  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run offline chronological backtest on locally cached historical datasets."
    )
    parser.add_argument(
        "--data-dir",
        default=str(ROOT / "data"),
        help="Directory containing locally fetched metaculus_resolved_questions.json & forecastbench_resolved_history.json.",
    )
    parser.add_argument("--synthetic", action="store_true", help="Paired offline benchmark, no data files.")
    parser.add_argument("--seed", type=int, default=2027, help="Deterministic synthetic benchmark seed.")
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sanitize_env()
    if args.synthetic:
        print(json.dumps(run_synthetic_benchmark(seed=args.seed), indent=2, allow_nan=False))
        return
    data_dir = Path(args.data_dir)
    results = run_full_backtest(data_dir)
    out_path = data_dir / "backtest_results.json"
    save_json(out_path, results)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
