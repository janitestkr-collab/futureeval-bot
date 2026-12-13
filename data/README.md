# Local Historical Data Cache (Not Redistributed)

Third-party historical datasets and locally generated backtest artifacts (`data/*.json`) are intentionally excluded from this MIT-licensed repository via `.gitignore` so that third-party copyrights and ShareAlike licenses are not mixed with MIT-licensed source code.

## Upstream Data Sources & Licensing

If you choose to fetch historical datasets locally for offline backtesting, review and comply with each upstream source's terms:

1. **ForecastBench Datasets** (`forecastingresearch/forecastbench-datasets`)
   - **License:** Creative Commons Attribution-ShareAlike 4.0 International (**CC BY-SA 4.0**).
   - **Used for:** Resolved binary historical questions and pre-resolution freeze probabilities.
2. **FRED Macro Time Series** (`fred.stlouisfed.org`, e.g., `DGS10`, `DEXUSEU`, `DCOILWTICO`, `DTWEXBGS`, `VIXCLS`)
   - **License:** Mixed per-series copyright terms — **NOT** uniformly public domain.
   - **Important:** `VIXCLS` (CBOE Volatility Index) is **Copyright (c) Chicago Board Options Exchange (CBOE)**, reprinted on FRED with permission; redistribution requires permission from the copyright holder. Verify each series' individual copyright notice on FRED before caching or redistributing.
3. **Metaculus Resolved Question Metadata** (`www.metaculus.com/api/posts/?statuses=resolved`)
   - **Terms:** Subject to Metaculus Terms of Use. Only `statuses=resolved` metadata is queried for offline schema verification.
4. **Polymarket Gamma API & Kalshi Trade API v2**
   - **Terms:** Read-only public market metadata snapshots; subject to each venue's respective terms.

## Local Regeneration (Optional)

All unit and mock-E2E tests in `tests/` are 100% self-contained using synthetic fixtures and require **zero** external data files.

To optionally regenerate local historical caches outside the repository (or into the ignored `data/` directory) for offline backtesting:

```bash
python -I -B -X utf8 scripts/fetch_historical_data.py --out-dir /path/to/local-data
python -I -B -X utf8 scripts/run_backtest.py --data-dir /path/to/local-data
python -I -B -X utf8 scripts/run_market_smoke.py --out-dir /path/to/local-data
```

## Transformations Applied Locally During Backtesting

- Metaculus question records strip large `continuous_range` arrays, keeping only compact scaling contracts (`range_min`, `range_max`, `zero_point`, `open_lower_bound`, `open_upper_bound`, `inbound_outcome_count`).
- FRED daily close series are converted into non-overlapping forward episodes (`horizon_obs = 21` trading days with a 1-observation separation gap so consecutive episodes do not share boundary dates) and evaluated strictly chronologically in UTC (`prev_resolution_utc < target_freeze_utc`).
- Continuous backtests explicitly report any extreme relative moves (`|rel_move| > 5.0`) excluded from evaluation in `excluded_extreme_move_count`.
