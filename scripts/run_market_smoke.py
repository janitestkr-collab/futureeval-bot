"""Zero-cost read-only smoke test for Polymarket Gamma API, Kalshi Trade API v2 & Diff Gate."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futureeval.data_fetch import sanitize_env, save_json  # noqa: E402
from futureeval.markets import (  # noqa: E402
    KalshiPublicClient,
    PolymarketGammaClient,
    evaluate_resolution_criteria_diff,
)
from futureeval.models import MarketQuote  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run read-only Polymarket/Kalshi & Resolution-Criteria Diff Gate smoke check."
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data"),
        help="Directory to write optional market_smoke_results.json (ignored by git under data/*.json).",
    )
    args = parser.parse_args()

    sys.stdout.reconfigure(encoding="utf-8")
    sanitize_env()
    pm = PolymarketGammaClient()
    ks = KalshiPublicClient()

    pm_active = pm.fetch_active_markets(limit=5)
    pm_search = pm.search_markets("Federal Reserve", limit=5)
    ks_events = ks.fetch_open_events(limit=5)

    diff_audit = []
    if pm_active:
        q0 = pm_active[0]
        exact_res = evaluate_resolution_criteria_diff(
            metaculus_title=q0.title,
            metaculus_close_iso=q0.close_time_iso,
            metaculus_criteria=q0.resolution_criteria,
            market=q0,
        )
        shifted_title = q0.title.replace("2027", "2028").replace("2026", "2028")
        if shifted_title == q0.title:
            shifted_title = f"{q0.title} before 2029"
        date_trap_res = evaluate_resolution_criteria_diff(
            metaculus_title=shifted_title,
            metaculus_close_iso="2029-12-31T00:00:00Z",
            metaculus_criteria=q0.resolution_criteria,
            market=q0,
        )
        diff_audit.append(
            {
                "case": "live_polymarket_exact_match",
                "market_title": q0.title,
                "prob_yes": q0.probability_yes,
                "result": asdict(exact_res),
            }
        )
        diff_audit.append(
            {
                "case": "live_polymarket_date_year_trap",
                "metaculus_title": shifted_title,
                "market_title": q0.title,
                "result": asdict(date_trap_res),
            }
        )

    if ks_events:
        k0 = ks_events[0]
        exact_ks = evaluate_resolution_criteria_diff(
            metaculus_title=k0.title,
            metaculus_close_iso=k0.close_time_iso,
            metaculus_criteria=k0.resolution_criteria,
            market=k0,
        )
        neg_ks = evaluate_resolution_criteria_diff(
            metaculus_title=f"Will it NOT happen: {k0.title}",
            metaculus_close_iso=k0.close_time_iso,
            metaculus_criteria=k0.resolution_criteria,
            market=k0,
        )
        diff_audit.append(
            {
                "case": "live_kalshi_exact_match",
                "market_title": k0.title,
                "prob_yes": k0.probability_yes,
                "result": asdict(exact_ks),
            }
        )
        diff_audit.append(
            {
                "case": "live_kalshi_polarity_trap",
                "market_title": k0.title,
                "result": asdict(neg_ks),
            }
        )

    btc_mkt = MarketQuote(
        venue="polymarket",
        market_id="offline-btc-1",
        title="Will Bitcoin reach $120,000 before December 31, 2026?",
        probability_yes=0.31,
        close_time_iso="2026-12-31T23:59:00Z",
        resolution_criteria="Resolves Yes if BTC/USD intraday price touches $120,000 on Coinbase.",
    )
    diff_audit.append(
        {
            "case": "offline_threshold_and_intraday_vs_close_trap",
            "result": asdict(
                evaluate_resolution_criteria_diff(
                    metaculus_title="Will Bitcoin close above $100,000 on December 31, 2026?",
                    metaculus_close_iso="2026-12-31T23:59:00Z",
                    metaculus_criteria="Resolves Yes based on daily closing settlement price.",
                    market=btc_mkt,
                )
            ),
        }
    )

    out = {
        "tested_at_utc": datetime.now(timezone.utc).isoformat(),
        "endpoints_verified_http_200": {
            "polymarket_markets": f"{pm.base_url}/markets?active=true&closed=false",
            "polymarket_search": f"{pm.base_url}/public-search?q=Federal+Reserve",
            "kalshi_events": f"{ks.base_url}/events?status=open&with_nested_markets=true",
        },
        "counts": {
            "polymarket_active": len(pm_active),
            "polymarket_search_fed": len(pm_search),
            "kalshi_open_non_mve": len(ks_events),
        },
        "samples": {
            "polymarket_active": [asdict(x) for x in pm_active[:3]],
            "polymarket_search_fed": [asdict(x) for x in pm_search[:2]],
            "kalshi_open_non_mve": [asdict(x) for x in ks_events[:3]],
        },
        "diff_gate_audit": diff_audit,
    }

    save_json(Path(args.out_dir) / "market_smoke_results.json", out)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
