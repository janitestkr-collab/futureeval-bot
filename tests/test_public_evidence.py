"""All evidence is synthetic, with transport replaced before any request."""
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futureeval import research
from futureeval.markets import _parse_polymarket_market, _parse_kalshi_market
from futureeval.models import QuestionSpec


class EvidenceTests(unittest.TestCase):
    now = datetime(2026, 5, 5, 13, tzinfo=timezone.utc)

    def setUp(self):
        self.q = QuestionSpec(1, 2, "binary", "Will the Federal Reserve raise interest rates?",
                              open_time="2026-05-05T12:00:00Z")
        self.calls = []

    def transport(self, method, url, headers, body, timeout):
        self.calls.append(url)
        self.assertNotIn("Authorization", headers)
        self.assertLessEqual(timeout, 5)
        if "gdeltproject" in url:
            return 200, json.dumps({"articles": [
                {"title": "Federal Reserve minutes", "seendate": "20260505T115959Z"},
                {"title": "after", "seendate": "20260505T120000Z"},
                {"title": "old", "seendate": "20260503T115959Z"}]}).encode(), {}
        if "wikipedia" in url:
            return 200, json.dumps({"query": {"pages": [{"revisions": [{
                "timestamp": "2026-05-04T14:00:00Z", "slots": {"main": {"content": "Policy history"}}}]}]}}).encode(), {}
        if "fred.stlouisfed" in url:
            return 200, b"Observations 2026-05-04: 4.25 Updated: May 4, 2026 3:16 PM CDT", {}
        return 200, (b"<rss><channel><item><title>Federal Reserve policy</title>"
                     b"<pubDate>Mon, 04 May 2026 23:00:00 GMT</pubDate></item></channel></rss>"), {}

    def build(self, transport=None, ask=None, question=None, now=None, outside_view_fn=None):
        pipeline = research.DivergentResearchPipeline(
            asknews_client=ask or research.AskNewsClient(api_key=""),
            public_sources=research.PublicEvidenceClient(transport=transport or self.transport),
            outside_view_fn=outside_view_fn,
        )
        return pipeline.build_briefing(question or self.q, now_utc=now or self.now)

    def test_quota_exhaustion_falls_back_to_timestamped_public_sources(self):
        ask = research.AskNewsClient(api_key="unit", transport=lambda *a: (429, b"", {}))
        brief = self.build(ask=ask)
        self.assertEqual(len(self.calls), 4)
        text = brief.lens1_news_and_primary
        for expected in ("Federal Reserve minutes", "Policy history", "Federal Reserve policy", "4.25"):
            self.assertIn(expected, text)
        self.assertNotIn("after", text)
        self.assertNotIn("old", text)
        self.assertTrue(brief.built_before_market_anchor)

    def test_invalid_offset_and_revised_release_never_enter_briefing(self):
        window = research.EvidenceWindow.at_open(self.q, self.now)
        self.assertFalse(window.permits("2026-05-05T12:01:00+00:99"))
        self.assertFalse(window.permits("2026-05-05T08:00:00-00:00"))
        self.assertTrue(window.permits("2026-05-03T13:00:00Z"))
        self.assertFalse(window.permits("2026-05-05T04:00:00-08:00"))
        def published_late(method, url, headers, body, timeout):
            if "fred.stlouisfed" in url:
                return 200, b"2026-05-04: 7.77 Updated: May 5, 2026 7:00 AM CDT", {}
            return self.transport(method, url, headers, body, timeout)
        brief = self.build(transport=published_late)
        self.assertNotIn("7.77", brief.format_for_forecaster())
        self.assertIn("Federal Reserve minutes", brief.format_for_forecaster())

    def test_fred_base_rate_counts_unique_dates_and_uses_release_time(self):
        data = (b"2026-05-04: 4.25 Updated: May 4, 2026 3:16 PM CDT "
                b"2026-05-04: 4.25 2026-05-03: 4.15 2026-05-02: 4.30")
        item, = research._fred_snapshot(data, "DGS10")
        self.assertIn("1/2", item.summary)
        self.assertEqual(item.pub_date, "2026-05-04T15:16:59.999999-05:00")

    def test_fixed_clock_48h_exact_boundaries_and_skip_outside_view(self):
        ov_calls: list[int] = []

        def fake_ov(question, criteria):
            ov_calls.append(question.question_id)
            return "Outside view text"

        self.calls.clear()
        ov_calls.clear()
        q_inside = replace(self.q, open_time="2026-05-03T13:00:01Z")
        b_in = self.build(question=q_inside, outside_view_fn=fake_ov)
        self.assertNotIn("NO_WINDOW", b_in.warnings)
        self.assertGreater(len(self.calls), 0)
        self.assertEqual(ov_calls, [self.q.question_id])

        w_now = research.EvidenceWindow.at_open(replace(self.q, open_time="2026-05-05T13:00:00Z"), self.now)
        self.assertIsNotNone(w_now)
        self.assertFalse(w_now.permits("2026-05-05T13:00:00Z"))
        self.assertTrue(w_now.permits("2026-05-05T12:59:59Z"))

        for bad_open in ("2026-05-03T13:00:00Z", "2026-05-03T12:59:59Z", None, "2026-05-06T00:00:00Z"):
            self.calls.clear()
            ov_calls.clear()
            b_out = self.build(question=replace(self.q, open_time=bad_open), outside_view_fn=fake_ov)
            self.assertIn("NO_WINDOW", b_out.warnings)
            self.assertEqual(b_out.asknews_status, "no_valid_window")
            self.assertEqual(self.calls, [])
            self.assertEqual(ov_calls, [])
            self.assertEqual(b_out.articles, ())


    def test_missing_or_ambiguous_open_disables_external_evidence(self):
        for stamp in (None, "2026-05-05", "2026-05-05T12:00:00", "2026-05-06T00:00:00Z"):
            self.assertFalse(self.build(question=replace(self.q, open_time=stamp)).articles)
        self.assertFalse(self.calls)

    def test_asknews_opaque_and_out_of_window_text_is_not_in_prompt(self):
        data = {"as_string": "LEAK", "as_dicts": [
            {"title": "valid report", "pub_date": "2026-05-05T10:59:59Z"},
            {"title": "LEAK", "pub_date": "2026-05-05T14:00:00+02:00"},
            {"title": "LEAK", "pub_date": "2026-05-03T12:59:59Z"},
            {"title": "LEAK", "pub_date": "2026-05-05"}]}
        ask = research.AskNewsClient(api_key="unit", transport=lambda *a: (200, json.dumps(data).encode(), {}))
        brief = self.build(ask=ask)
        self.assertIn("valid report", brief.format_for_forecaster())
        self.assertNotIn("LEAK", brief.format_for_forecaster())
        self.assertFalse(self.calls)

    def test_reject_redirect_oversize_xml_entities_and_timeout(self):
        for response in [(302, b"", {"location": "https://invalid.example"}),
                         (200, b"x" * 600000, {}), (200, b'<!DOCTYPE a [<!ENTITY a "data">]><rss/>', {})]:
            self.assertFalse(self.build(lambda *a: response).articles)
        def unavailable(*args):
            raise TimeoutError("sensitive")
        brief = self.build(unavailable)
        self.assertFalse(brief.articles)
        self.assertNotIn("sensitive", str(brief.warnings))
        with patch("futureeval.research.socket.getaddrinfo", return_value=[(0,0,0,"",("127.0.0.1",443))]), \
                patch("futureeval.research._pinned_http_fetch") as fetch:
            pipeline = research.DivergentResearchPipeline(asknews_client=research.AskNewsClient(api_key=""),
                                                          public_sources=research.PublicEvidenceClient())
            self.assertFalse(pipeline.build_briefing(self.q, now_utc=self.now).articles)
            fetch.assert_not_called()

    def test_market_timestamp_must_precede_open_and_survive_criteria_gate(self):
        stamp = "2026-05-05T11:00:00Z"
        quote = _parse_polymarket_market(dict(question=self.q.title, id="market", outcomes=["Yes","No"],
                                              outcomePrices=[.4,.6], updatedAt=stamp))
        self.assertEqual(quote.observed_at, stamp)
        kalshi = _parse_kalshi_market(dict(ticker="fixture", yes_bid_dollars=".4", yes_ask_dollars=".5",
                                           updated_time=stamp))
        self.assertEqual(kalshi.observed_at, stamp)
        pipeline = research.DivergentResearchPipeline(asknews_client=research.AskNewsClient(api_key=""))
        quotes = [replace(quote, observed_at=t) for t in (None, self.q.open_time, "2026-05-02T00:00:00Z", stamp)]
        with patch("futureeval.research.evaluate_resolution_criteria_diff", wraps=research.evaluate_resolution_criteria_diff) as gate:
            result = pipeline.build_briefing(self.q, candidate_markets=quotes, now_utc=self.now)
        self.assertEqual(gate.call_count, 1)
        self.assertFalse(result.accepted_markets)
