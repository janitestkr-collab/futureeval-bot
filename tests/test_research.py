"""Unit tests for Divergent Research, SSRF/redirect/robots hardening & AskNews budget guards."""
from __future__ import annotations

import inspect
from datetime import datetime, timezone
import io
import json
import socket
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.models import MarketQuote, QuestionSpec
from futureeval.research import (
    AskNewsClient,
    DivergentResearchPipeline,
    HttpStatusError,
    PrimarySourceExtractor,
    _NoRedirectHandler,
    _read_bounded_stream,
    html_to_clean_text,
)


class TestResearchModule(unittest.TestCase):
    def test_asknews_48h_guard_no_archive_bypass_and_call_budget(self) -> None:
        calls: list[tuple[str, str, dict[str, str], bytes | None]] = []

        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            calls.append((method, url, headers, body))
            if "/v1/news/search" in url:
                payload = {
                    "as_string": "Headline summary from AskNews 48h",
                    "as_dicts": [
                        {
                            "eng_title": "Fed signals steady policy",
                            "summary": "Officials emphasized data dependence.",
                            "source_id": "reuters.com",
                            "pub_date": "2026-12-12T10:00:00Z",
                            "article_url": "https://example.org/fed-note",
                            "sentiment": 0.1,
                        }
                    ],
                }
                return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}
            if "/v1/chat/deepnews" in url:
                payload = {"choices": [{"message": {"content": "DeepNews synthesized evidence."}}]}
                return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}
            return 404, b"{}", {}

        # allow_archive bypass MUST NOT exist
        sig = inspect.signature(AskNewsClient.search_news_48h)
        self.assertNotIn("allow_archive", sig.parameters)

        client = AskNewsClient(api_key="test-asknews-key", transport=mock_transport, max_calls=2)
        self.assertTrue(client.is_configured)

        with self.assertRaises(ValueError):
            client.search_news_48h("Federal Reserve rates", hours_back=72)

        articles, text = client.search_news_48h("Federal Reserve rates", hours_back=48, n_articles=5)
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].title, "Fed signals steady policy")
        self.assertIn("AskNews 48h", text)
        self.assertEqual(calls[0][0], "GET")
        self.assertEqual(calls[0][2]["Authorization"], "Bearer test-asknews-key")
        self.assertIn("hours_back=48", calls[0][1])

        deep = client.deepnews("Analyze Fed rate hold probability")
        self.assertEqual(deep, "DeepNews synthesized evidence.")
        self.assertEqual(calls[1][0], "POST")

        # Cumulative session call budget enforced
        with self.assertRaises(RuntimeError):
            client.search_news_48h("Third call blocked", hours_back=24)

        unconf = AskNewsClient(api_key="", transport=mock_transport)
        self.assertFalse(unconf.is_configured)

    def test_ssrf_cgnat_dns_fail_closed_robots_503_redirects_and_streaming(self) -> None:
        title, text, truncated = html_to_clean_text(
            "<html><head><title>Official Release</title><style>body{color:red}</style></head>"
            "<body><nav>Menu</nav><script>alert(1)</script><article><h1>CPI Report</h1>"
            "<p>Inflation rose 2.4% year-over-year.</p></article><footer>Footer</footer></body></html>"
        )
        self.assertEqual(title, "Official Release")
        self.assertIn("CPI Report", text)
        self.assertIn("2.4% year-over-year", text)
        self.assertNotIn("alert(1)", text)
        self.assertNotIn("Menu", text)
        self.assertNotIn("Footer", text)
        self.assertFalse(truncated)

        # HttpStatusError MUST strip raw URLs and response bodies
        err = HttpStatusError(503, "https://api.asknews.app/v1/news/search?query=SECRET_QUERY", "SECRET_BODY")
        self.assertEqual(err.status_code, 503)
        self.assertEqual(err.url, "")
        self.assertEqual(err.body_excerpt, "")
        self.assertNotIn("SECRET_QUERY", str(err))
        self.assertNotIn("SECRET_BODY", str(err))

        # _NoRedirectHandler MUST block 302 redirects (never forward Authorization)
        handler = _NoRedirectHandler()
        self.assertIsNone(handler.redirect_request(None, None, 302, "Found", {}, "https://evil.example/steal"))

        # Streaming byte cap and per-chunk wall-clock timeout (including post-read clock re-check + settimeout)
        stream = io.BytesIO(b"X" * 5000)
        capped = _read_bounded_stream(stream, max_bytes=1024, deadline=time.monotonic() + 5.0)
        self.assertEqual(len(capped), 1025)
        with self.assertRaises(TimeoutError):
            _read_bounded_stream(io.BytesIO(b"X" * 100), max_bytes=1024, deadline=time.monotonic() - 0.1)

        from futureeval.data_fetch import _read_bounded as df_read_bounded
        from futureeval.markets import _read_stream_bounded as mkt_read_bounded

        class _SlowSingleChunkResp:
            def __init__(self, clock_state: list[float], payload: bytes) -> None:
                self._clock = clock_state
                self._payload = payload
                self.timeouts_seen: list[float] = []

            def settimeout(self, t: float) -> None:
                self.timeouts_seen.append(t)

            def read(self, n: int = -1) -> bytes:
                self._clock[0] += 5.0  # Simulate slow chunk exceeding 1s deadline
                return self._payload[:n] if n >= 0 else self._payload

        for label, fn in (
            ("research", lambda r, d: _read_bounded_stream(r, max_bytes=5, deadline=d)),
            ("markets", lambda r, d: mkt_read_bounded(r, max_bytes=5, deadline=d)),
            ("data_fetch", lambda r, d: df_read_bounded(r, max_bytes=5, deadline=d)),
        ):
            clk = [100.0]
            slow_resp = _SlowSingleChunkResp(clk, b"ABCDEF")
            with mock.patch("time.monotonic", side_effect=lambda: clk[0]):
                with self.assertRaises(TimeoutError, msg=f"{label} failed post-read deadline check"):
                    fn(slow_resp, 101.0)
            self.assertEqual(len(slow_resp.timeouts_seen), 1)
            self.assertAlmostEqual(slow_resp.timeouts_seen[0], 1.0, places=3)

        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if "robots503.example" in url and url.endswith("/robots.txt"):
                return 503, b"Service Unavailable", {}
            if "robots302.example" in url and url.endswith("/robots.txt"):
                return 302, b"", {"location": "http://127.0.0.1/secret"}
            if url.endswith("/robots.txt"):
                return 200, b"User-agent: *\nDisallow: /private/\nAllow: /public/\n", {"content-type": "text/plain"}
            if "/public/big" in url:
                html = "<html><body><p>" + ("A" * 5000) + "</p></body></html>"
                return 200, html.encode("utf-8"), {"content-type": "text/html"}
            return 200, b"<html><title>Doc</title><body><p>Primary fact.</p></body></html>", {"content-type": "text/html"}

        extractor = PrimarySourceExtractor(
            transport=mock_transport,
            max_bytes=2048,
            max_chars=500,
            respect_robots=True,
            resolve_dns_check=False,
        )

        # SSRF guards including RFC 6598 (100.64.0.0/10) and IPv4-mapped IPv6
        for bad_url in (
            "file:///etc/passwd",
            "http://127.0.0.1/admin",
            "http://localhost:8080/metrics",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://100.64.0.1/cgnat",
            "http://100.127.255.254/cgnat-top",
            "http://[::ffff:100.64.0.1]/mapped-cgnat",
            "http://[::ffff:127.0.0.1]/mapped-loopback",
            "http://[fc00::1]/ula",
            "http://user:pass@example.org/auth",
        ):
            with self.assertRaises(ValueError, msg=f"Should block {bad_url}"):
                extractor.fetch_and_extract(bad_url)

        # DNS resolution failure MUST fail closed (never pass silently)
        dns_extractor = PrimarySourceExtractor(transport=mock_transport, resolve_dns_check=True)
        with mock.patch("futureeval.research.socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with self.assertRaises(ValueError):
                dns_extractor.validate_url("https://unresolvable.example/article")

        # DNS resolving to RFC 6598 CGNAT IP MUST be blocked
        cgnat_info = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.1.5", 443))]
        with mock.patch("futureeval.research.socket.getaddrinfo", return_value=cgnat_info):
            with self.assertRaises(ValueError):
                dns_extractor.validate_url("https://cgnat-host.example/article")

        # robots.txt HTTP 503 and 302 MUST fail closed (never fetch body)
        with self.assertRaises(PermissionError):
            extractor.fetch_and_extract("https://robots503.example/article")
        with self.assertRaises(PermissionError):
            extractor.fetch_and_extract("https://robots302.example/article")

        # robots.txt Disallow respected
        with self.assertRaises(PermissionError):
            extractor.fetch_and_extract("https://example.org/private/secret.html")

        # Allowed URL extracted & byte-capped cleanly
        doc = extractor.fetch_and_extract("https://example.org/public/big")
        self.assertEqual(doc.bytes_read, 2048)
        self.assertTrue(doc.truncated)
        self.assertLessEqual(len(doc.text), 500)

    def test_url_fetch_disabled_by_default_and_anti_blind_cp_guard(self) -> None:
        event_order: list[str] = []
        url_fetch_attempted: list[str] = []

        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if "/v1/news/search" in url:
                event_order.append("asknews")
                return (
                    200,
                    json.dumps(
                        {
                            "as_string": "Recent ECB update",
                            "as_dicts": [
                                {
                                    "eng_title": "ECB Note",
                                    "summary": "Summary",
                                    "source_id": "reuters",
                                    "pub_date": "2026-12-12",
                                    "article_url": "https://example.org/should-not-fetch",
                                }
                            ],
                        }
                    ).encode("utf-8"),
                    {},
                )
            url_fetch_attempted.append(url)
            return 200, b"<html><body>Fetched</body></html>", {"content-type": "text/html"}

        def mock_outside_view(question: QuestionSpec, criteria: str) -> str:
            event_order.append("outside_view")
            return "Historical ECB rate cut base rate is ~35% per meeting during easing cycles."

        q = QuestionSpec(
            question_id=50001,
            post_id=60001,
            question_type="binary",
            title="Will Bitcoin close above $100,000 on December 31, 2026?",
            open_time="2026-12-12T12:00:00Z",
            actual_close_time="2026-12-31T23:59:00Z",
        )
        aligned_market = MarketQuote(
            venue="polymarket",
            market_id="pm-aligned",
            title="Will Bitcoin close above $100,000 on December 31, 2026?",
            observed_at="2026-12-12T11:00:00Z",
            probability_yes=0.64,
            close_time_iso="2026-12-31T23:59:00Z",
            resolution_criteria="Resolves Yes if Bitcoin closing price exceeds $100,000.",
        )
        mismatched_market = MarketQuote(
            venue="polymarket",
            market_id="pm-trap",
            title="Will Bitcoin touch $120,000 intraday before December 31, 2027?",
            observed_at="2026-12-12T11:00:00Z",
            probability_yes=0.88,
            close_time_iso="2027-12-31T23:59:00Z",
            resolution_criteria="Resolves Yes if intraday price touches $120,000.",
        )

        # Default enable_url_fetch=False must NOT fetch URLs from criteria or articles
        pipeline = DivergentResearchPipeline(
            asknews_client=AskNewsClient(api_key="k", transport=mock_transport),
            primary_extractor=PrimarySourceExtractor(transport=mock_transport, resolve_dns_check=False),
            outside_view_fn=mock_outside_view,
        )
        self.assertFalse(pipeline.enable_url_fetch)
        briefing = pipeline.build_briefing(
            q,
            now_utc=datetime(2026, 12, 12, 13, tzinfo=timezone.utc),
            resolution_criteria="Check https://example.org/official-rule for closing price > $100,000.",
            candidate_markets=[mismatched_market, aligned_market],
            enable_market_lookup=True,
        )
        self.assertEqual(url_fetch_attempted, [])
        self.assertEqual(event_order, ["asknews", "outside_view"])
        self.assertTrue(briefing.built_before_market_anchor)
        self.assertIsNotNone(briefing.market_lookup_at_utc)
        assert briefing.market_lookup_at_utc is not None
        self.assertLessEqual(briefing.independent_briefing_built_at_utc, briefing.market_lookup_at_utc)

        self.assertEqual(len(briefing.accepted_markets), 1)
        self.assertEqual(briefing.accepted_markets[0].quote.market_id, "pm-aligned")
        self.assertEqual(len(briefing.rejected_markets), 1)
        self.assertEqual(briefing.rejected_markets[0].market_id, "pm-trap")

        independent_prompt = briefing.format_for_forecaster(reversed_order=False)
        self.assertNotIn("0.640", independent_prompt)
        self.assertNotIn("pm-aligned", independent_prompt)

        reversed_prompt = briefing.format_for_forecaster(reversed_order=True)
        self.assertLess(reversed_prompt.index("Lens 2"), reversed_prompt.index("Lens 1"))

    def test_no_window_old_question_skips_feeds_markets_and_outside_view(self) -> None:
        network_calls: list[str] = []
        ov_calls: list[int] = []

        def fail_if_called(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            network_calls.append(url)
            raise AssertionError(f"Unexpected network call for NO_WINDOW question: {url}")

        def ov_fn(question: QuestionSpec, criteria: str) -> str:
            ov_calls.append(question.question_id)
            return "Should not run"

        old_q = QuestionSpec(
            question_id=50002,
            post_id=60002,
            question_type="binary",
            title="Will the US 10-year Treasury yield exceed 4.50% on May 15, 2026?",
            unit="%",
            open_time="2026-12-10T12:00:00Z",  # exactly 48h before now -> NO_WINDOW
            actual_close_time="2026-12-31T23:59:00Z",
        )
        pipeline = DivergentResearchPipeline(
            asknews_client=AskNewsClient(api_key="k", transport=fail_if_called),
            primary_extractor=PrimarySourceExtractor(transport=fail_if_called, resolve_dns_check=False),
            outside_view_fn=ov_fn,
        )
        brief = pipeline.build_briefing(
            old_q,
            now_utc=datetime(2026, 12, 12, 12, 0, 0, tzinfo=timezone.utc),
            background="Background context only.",
            resolution_criteria="Official criteria.",
            enable_market_lookup=True,
        )
        self.assertIn("NO_WINDOW", brief.warnings)
        self.assertEqual(brief.asknews_status, "no_valid_window")
        self.assertEqual(network_calls, [])
        self.assertEqual(ov_calls, [])
        self.assertIn("Background context only.", brief.lens1_news_and_primary)
        self.assertIsNone(brief.market_lookup_at_utc)


if __name__ == "__main__":
    unittest.main()
