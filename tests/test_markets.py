"""Unit tests for Polymarket/Kalshi parsers & Resolution-Criteria Diff Gate."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.markets import (
    _parse_kalshi_market,
    _parse_polymarket_market,
    evaluate_resolution_criteria_diff,
    parse_iso_datetime,
)
from futureeval.models import MarketQuote


class TestMarketMatchersAndDiffGate(unittest.TestCase):
    def test_polymarket_and_kalshi_parsers(self) -> None:
        pm = _parse_polymarket_market(
            {
                "id": "559651",
                "question": "Xi Jinping out before 2027?",
                "slug": "xi-jinping-out-before-2027",
                "endDate": "2027-01-01T04:59:00Z",
                "outcomes": '["Yes", "No"]',
                "outcomePrices": '["0.0035", "0.9965"]',
                "description": "Resolves Yes if removed before Dec 31, 2026.",
                "volumeNum": 18710896.5,
            }
        )
        self.assertIsNotNone(pm)
        assert pm is not None
        self.assertAlmostEqual(pm.probability_yes, 0.0035, places=6)
        self.assertEqual(pm.venue, "polymarket")

        ks = _parse_kalshi_market(
            {
                "ticker": "KXFED-26DEC",
                "title": "Will the Federal Reserve cut interest rates in December 2026?",
                "yes_bid_dollars": "0.6200",
                "yes_ask_dollars": "0.6600",
                "last_price_dollars": "0.6500",
                "close_time": "2026-12-18T19:00:00Z",
                "rules_primary": "Resolves Yes if FOMC lowers the federal funds target range.",
                "volume_fp": "12000.0",
            }
        )
        self.assertIsNotNone(ks)
        assert ks is not None
        self.assertAlmostEqual(ks.probability_yes, 0.64, places=6)
        self.assertEqual(ks.venue, "kalshi")

    def test_diff_gate_accepts_aligned_market(self) -> None:
        mkt = MarketQuote(
            venue="polymarket",
            market_id="m1",
            title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            probability_yes=0.64,
            close_time_iso="2026-12-18T19:00:00Z",
            resolution_criteria="Resolves Yes if FOMC cuts target federal funds rate at Dec 2026 meeting.",
        )
        res = evaluate_resolution_criteria_diff(
            metaculus_title="Will the Federal Reserve cut interest rates at the December 2026 FOMC meeting?",
            metaculus_close_iso="2026-12-18T18:00:00Z",
            metaculus_criteria="Resolves Yes if the FOMC cuts the federal funds rate at the Dec 2026 meeting.",
            market=mkt,
        )
        self.assertTrue(res.accepted)
        self.assertEqual(res.rejection_reasons, ())
        self.assertGreater(res.confidence_score, 0.7)

    def test_l2_diff_gate_rejects_missing_close_dates(self) -> None:
        mkt_no_close = MarketQuote(
            venue="polymarket",
            market_id="m-noclose",
            title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            probability_yes=0.64,
            close_time_iso=None,
            resolution_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
        )
        r1 = evaluate_resolution_criteria_diff(
            metaculus_title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            metaculus_close_iso="2026-12-18T18:00:00Z",
            metaculus_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
            market=mkt_no_close,
        )
        self.assertFalse(r1.accepted)
        self.assertIn("missing_close_timestamp", r1.rejection_reasons)

        mkt_with_close = MarketQuote(
            venue="polymarket",
            market_id="m-close",
            title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            probability_yes=0.64,
            close_time_iso="2026-12-18T19:00:00Z",
            resolution_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
        )
        r2 = evaluate_resolution_criteria_diff(
            metaculus_title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            metaculus_close_iso=None,
            metaculus_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
            market=mkt_with_close,
        )
        self.assertFalse(r2.accepted)
        self.assertIn("missing_close_timestamp", r2.rejection_reasons)

        # L2 regression: trailing garbage like "2026-01-01junk" MUST be rejected (no prefix slicing)
        self.assertIsNone(parse_iso_datetime("2026-01-01junk"))
        self.assertIsNone(parse_iso_datetime("2026-01-01T12:00:00Zjunk"))
        self.assertIsNotNone(parse_iso_datetime("2026-01-01"))
        self.assertIsNotNone(parse_iso_datetime("2026-01-01T12:00:00Z"))
        mkt_junk_date = MarketQuote(
            venue="polymarket",
            market_id="m-junk",
            title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            probability_yes=0.64,
            close_time_iso="2026-01-01junk",
            resolution_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
        )
        r3 = evaluate_resolution_criteria_diff(
            metaculus_title="Will the Federal Reserve cut interest rates at its December 2026 FOMC meeting?",
            metaculus_close_iso="2026-01-01T00:00:00Z",
            metaculus_criteria="Resolves Yes if FOMC cuts target federal funds rate.",
            market=mkt_junk_date,
        )
        self.assertFalse(r3.accepted)
        self.assertIn("missing_close_timestamp", r3.rejection_reasons)

    def test_diff_gate_rejects_date_year_polarity_threshold_scope_and_entity_traps(self) -> None:
        mkt_year = MarketQuote(
            venue="polymarket",
            market_id="m2",
            title="Xi Jinping out before 2027?",
            probability_yes=0.01,
            close_time_iso="2027-01-01T04:59:00Z",
            resolution_criteria="Before Dec 31, 2026.",
        )
        r_year = evaluate_resolution_criteria_diff(
            "Xi Jinping out before 2028?",
            "2028-01-01T04:59:00Z",
            "Before Dec 31, 2027.",
            mkt_year,
        )
        self.assertFalse(r_year.accepted)
        self.assertTrue(any("target_year_mismatch" in x for x in r_year.rejection_reasons))
        self.assertTrue(any("close_date_mismatch" in x for x in r_year.rejection_reasons))

        r_neg = evaluate_resolution_criteria_diff(
            "Will Xi Jinping NOT be out before 2027?",
            "2027-01-01T04:59:00Z",
            "Before Dec 31, 2026.",
            mkt_year,
        )
        self.assertFalse(r_neg.accepted)
        self.assertIn("polarity_negation_mismatch", r_neg.rejection_reasons)

        mkt_btc = MarketQuote(
            venue="polymarket",
            market_id="m3",
            title="Will Bitcoin reach $120,000 before December 31, 2026?",
            probability_yes=0.30,
            close_time_iso="2026-12-31T23:59:00Z",
            resolution_criteria="Resolves Yes if intraday spot price touches $120,000.",
        )
        r_btc = evaluate_resolution_criteria_diff(
            "Will Bitcoin close above $100,000 on December 31, 2026?",
            "2026-12-31T23:59:00Z",
            "Resolves Yes based on daily closing settlement price.",
            mkt_btc,
        )
        self.assertFalse(r_btc.accepted)
        self.assertTrue(any("threshold_mismatch" in x for x in r_btc.rejection_reasons))
        self.assertTrue(any("price_observation_conflict" in x for x in r_btc.rejection_reasons))

        mkt_fed = MarketQuote(
            venue="polymarket",
            market_id="m4",
            title="Will Senate confirm Kevin Warsh as Fed Chair in 2026?",
            probability_yes=0.72,
            close_time_iso="2026-06-30T23:59:00Z",
            resolution_criteria="Senate confirmation vote.",
        )
        r_ent = evaluate_resolution_criteria_diff(
            "Will Senate confirm Jerome Powell as Fed Chair in 2026?",
            "2026-06-30T23:59:00Z",
            "Senate confirmation vote.",
            mkt_fed,
        )
        self.assertFalse(r_ent.accepted)
        self.assertTrue(any("entity" in x and "mismatch" in x for x in r_ent.rejection_reasons))

        mkt_vote = MarketQuote(
            venue="kalshi",
            market_id="m5",
            title="Will Democrats win the 2028 US Presidential Election?",
            probability_yes=0.51,
            close_time_iso="2028-11-08T00:00:00Z",
            resolution_criteria="Resolves based on Electoral College winner.",
        )
        r_vote = evaluate_resolution_criteria_diff(
            "Will Democrats win the 2028 US Presidential Election?",
            "2028-11-08T00:00:00Z",
            "Resolves based on national popular vote winner.",
            mkt_vote,
        )
        self.assertFalse(r_vote.accepted)
        self.assertTrue(any("vote_scope_conflict" in x for x in r_vote.rejection_reasons))


if __name__ == "__main__":
    unittest.main()
