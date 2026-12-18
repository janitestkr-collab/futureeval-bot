"""Comprehensive Mock-Transport E2E & Regression Tests (Blind Firewall)."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.bot_runner import (
    BLIND_TELEMETRY_ALLOWED_KEYS,
    SMOKE_REQUIRED_TYPES,
    AutonomousBotRunner,
    ForecastLedger,
    MetaculusBotClient,
    OpenQuestionEnvelope,
    build_arg_parser,
    main as bot_main,
    validate_mode_and_tournament,
)
from futureeval.llm_committee import DEFAULT_COMMITTEE_MODELS, MultiModelCommittee, OpenRouterClient
from futureeval.models import QuestionSpec
from futureeval.research import AskNewsClient, DivergentResearchPipeline, PrimarySourceExtractor


def _sample_4_type_api_posts(*, tournament_slug: str = "minibench-sim", tournament_id: int = 99999) -> dict:
    """Mock Metaculus `/api/posts/?statuses=open` payload with full metadata across all 4 types."""
    projects = {"tournament": [{"id": tournament_id, "slug": tournament_slug}]}
    return {
        "next": None,
        "results": [
            {
                "id": 91001,
                "status": "open",
                "title": "SECRET_TITLE_BIN Will solar output exceed 500 GW?",
                "projects": projects,
                "question": {
                    "id": 90101,
                    "post_id": 91001,
                    "status": "open",
                    "type": "binary",
                    "title": "SECRET_TITLE_BIN Will solar output exceed 500 GW?",
                    "resolution_criteria": "Resolves Yes per official annual report.",
                    "scheduled_close_time": "2099-12-30T12:00:00Z",
                    "my_forecasts": {"history": [], "latest": None},
                },
            },
            {
                "id": 91002,
                "status": "open",
                "title": "SECRET_TITLE_MC Which launch vehicle flies first?",
                "projects": projects,
                "question": {
                    "id": 90102,
                    "post_id": 91002,
                    "status": "open",
                    "type": "multiple_choice",
                    "title": "SECRET_TITLE_MC Which launch vehicle flies first?",
                    "options": ["SECRET_OPT_FALCON", "SECRET_OPT_VULCAN", "SECRET_OPT_ARIANE"],
                    "resolution_criteria": "First orbital launch after Jan 1.",
                    "scheduled_close_time": "2099-12-30T12:00:00Z",
                    "my_forecasts": {"history": [], "latest": None},
                },
            },
            {
                "id": 91003,
                "status": "open",
                "title": "SECRET_TITLE_NUM What will Brent crude close at?",
                "projects": projects,
                "question": {
                    "id": 90103,
                    "post_id": 91003,
                    "status": "open",
                    "type": "numeric",
                    "title": "SECRET_TITLE_NUM What will Brent crude close at?",
                    "unit": "USD/bbl",
                    "scaling": {
                        "range_min": 40.0,
                        "range_max": 120.0,
                        "open_lower_bound": True,
                        "open_upper_bound": True,
                        "inbound_outcome_count": 200,
                    },
                    "resolution_criteria": "Official Brent settlement price.",
                    "scheduled_close_time": "2099-12-30T12:00:00Z",
                    "my_forecasts": {"history": [], "latest": None},
                },
            },
            {
                "id": 91004,
                "status": "open",
                "title": "SECRET_TITLE_DISC How many tropical storms form?",
                "projects": projects,
                "question": {
                    "id": 90104,
                    "post_id": 91004,
                    "status": "open",
                    "type": "discrete",
                    "title": "SECRET_TITLE_DISC How many tropical storms form?",
                    "unit": "storms",
                    "scaling": {
                        "range_min": 0.0,
                        "range_max": 15.0,
                        "open_lower_bound": False,
                        "open_upper_bound": True,
                        "inbound_outcome_count": 15,
                    },
                    "resolution_criteria": "Official meteorological count.",
                    "scheduled_close_time": "2099-12-30T12:00:00Z",
                    "my_forecasts": {"history": [], "latest": None},
                },
            },
        ],
    }


class _MockEcosystem:
    """In-memory deterministic HTTP mock covering Metaculus, OpenRouter (incl. 429), and AskNews."""

    def __init__(
        self,
        credits_sequence: list[object] | None = None,
        fail_google_429: bool = True,
        posts_pages: list[dict] | None = None,
        comment_status_sequence: list[int] | None = None,
        comment_attached: bool = True,
        key_status_code: int = 200,
        key_fail_on_calls: dict[int, int] | None = None,
        forecast_status_sequence: list[int] | None = None,
        post_detail_by_id: dict[int, dict] | None = None,
        existing_comments_by_post: dict[int, list[dict]] | None = None,
        comments_pages_by_post: dict[int, list[dict]] | None = None,
        comments_get_status_by_post: dict[int, int] | None = None,
        custom_comment_response: dict | None = None,
        forecast_serializer_values_only: bool = True,
        on_transport_event: object = None,
    ) -> None:
        self.credits_sequence = list(credits_sequence if credits_sequence is not None else [85.0])
        self.credits_idx = 0
        self.fail_google_429 = fail_google_429
        self.posts_pages = posts_pages
        self.comment_status_sequence = list(comment_status_sequence) if comment_status_sequence else []
        self.comment_attached = comment_attached
        self.key_status_code = key_status_code
        self.key_fail_on_calls = dict(key_fail_on_calls or {})
        self.forecast_status_sequence = list(forecast_status_sequence) if forecast_status_sequence else []
        self.post_detail_by_id = dict(post_detail_by_id or {})
        self.existing_comments_by_post: dict[int, list[dict]] = {
            k: list(v) for k, v in (existing_comments_by_post or {}).items()
        }
        self.comments_pages_by_post: dict[int, list[dict]] = {
            k: list(v) for k, v in (comments_pages_by_post or {}).items()
        }
        self.comments_get_status_by_post: dict[int, int] = dict(comments_get_status_by_post or {})
        self.custom_comment_response = custom_comment_response
        self.forecast_serializer_values_only = forecast_serializer_values_only
        self.on_transport_event = on_transport_event
        self.submitted_forecasts: list[list[dict]] = []
        self.submitted_comments: list[dict] = []
        self.atomic_submissions: list[dict] = []
        self.get_posts_calls: int = 0
        self.get_comments_calls: int = 0
        self.openrouter_calls: int = 0
        self.key_calls: int = 0
        self._post_to_qid: dict[int, int] = {91001: 90101, 91002: 90102, 91003: 90103, 91004: 90104}
        self._qid_to_post: dict[int, int] = {90101: 91001, 90102: 91002, 90103: 91003, 90104: 91004}
        self._post_templates: dict[int, dict] = {
            p["id"]: json.loads(json.dumps(p)) for p in _sample_4_type_api_posts()["results"]
        }
        self._latest_forecast_by_post: dict[int, dict] = {}
        self._author_id: int = 4242

    def _serialize_real_forecast(self, post_id: int, fc_entry: dict) -> dict:
        """Build a real Metaculus `ForecastSerializer`-shaped dict (NO `question_id`, NO `question`)."""
        post_tmpl = self._post_templates.get(post_id, {})
        q_tmpl = post_tmpl.get("question", {})
        ts = 1765600000.0 + len(self.submitted_forecasts)
        out: dict = {
            "start_time": ts,
            "end_time": None,
            "author_id": self._author_id,
            "method": "api",
        }
        if "probability_yes" in fc_entry:
            p = float(fc_entry["probability_yes"])
            out["forecast_values"] = [round(1.0 - p, 10), round(p, 10)]
            if not self.forecast_serializer_values_only:
                out["probability_yes"] = p
        elif "probability_yes_per_category" in fc_entry:
            opts = q_tmpl.get("options") or list(fc_entry["probability_yes_per_category"].keys())
            cat_map = fc_entry["probability_yes_per_category"]
            out["forecast_values"] = [float(cat_map[o]) for o in opts]
            if not self.forecast_serializer_values_only:
                out["probability_yes_per_category"] = dict(cat_map)
        elif "continuous_cdf" in fc_entry:
            cdf = list(fc_entry["continuous_cdf"])
            out["forecast_values"] = cdf
            if not self.forecast_serializer_values_only:
                out["continuous_cdf"] = cdf
        return out

    def _next_credit(self) -> object:
        val = self.credits_sequence[min(self.credits_idx, len(self.credits_sequence) - 1)]
        if self.credits_idx < len(self.credits_sequence) - 1:
            self.credits_idx += 1
        return val

    def transport(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
        if callable(self.on_transport_event):
            self.on_transport_event(method, url)
        # 1) Metaculus API
        if "metaculus.com/api/posts/?" in url and method == "GET":
            page_idx = self.get_posts_calls
            self.get_posts_calls += 1
            if self.posts_pages is not None:
                payload = self.posts_pages[min(page_idx, len(self.posts_pages) - 1)]
            else:
                payload = _sample_4_type_api_posts()
            for post in payload.get("results", []):
                if isinstance(post, dict) and isinstance(post.get("question"), dict):
                    pid = post.get("id")
                    qid = post["question"].get("id")
                    if isinstance(pid, int) and isinstance(qid, int):
                        self._post_to_qid[pid] = qid
                        self._qid_to_post[qid] = pid
                        self._post_templates[pid] = json.loads(json.dumps(post))
            return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}

        if "metaculus.com/api/posts/" in url and method == "GET":
            tail = url.rstrip("/").rsplit("/", 1)[-1]
            if tail.isdigit():
                pid = int(tail)
                if pid in self.post_detail_by_id:
                    return 200, json.dumps(self.post_detail_by_id[pid]).encode("utf-8"), {"content-type": "application/json"}
                if pid in self._latest_forecast_by_post and pid in self._post_templates:
                    post_copy = json.loads(json.dumps(self._post_templates[pid]))
                    fc_ser = dict(self._latest_forecast_by_post[pid])
                    post_copy["question"]["my_forecasts"] = {"latest": fc_ser, "history": [fc_ser]}
                    return 200, json.dumps(post_copy).encode("utf-8"), {"content-type": "application/json"}
            return 404, b'{"detail":"not found"}', {"content-type": "application/json"}

        if "metaculus.com/api/comments/?" in url and method == "GET":
            import urllib.parse as _up

            self.get_comments_calls += 1
            qs = _up.parse_qs(_up.urlparse(url).query)
            pid = int(qs.get("post", ["0"])[0])
            if pid in self.comments_get_status_by_post:
                st = self.comments_get_status_by_post[pid]
                if st != 200:
                    return st, b'{"detail":"comments lookup error"}', {"content-type": "application/json"}
            if pid in self.comments_pages_by_post:
                page_no = int(qs.get("page", ["1"])[0])
                pages = self.comments_pages_by_post[pid]
                page_obj = pages[min(max(page_no - 1, 0), len(pages) - 1)]
                return 200, json.dumps(page_obj).encode("utf-8"), {"content-type": "application/json"}
            items = self.existing_comments_by_post.get(pid, [])
            return 200, json.dumps({"next": None, "results": items}).encode("utf-8"), {"content-type": "application/json"}

        if "metaculus.com/api/questions/bulk-forecast-comment/" in url and method == "POST":
            payload = json.loads(body.decode("utf-8"))
            self.atomic_submissions.append(payload)
            return 201, b'{"ok": true}', {"content-type": "application/json"}

        if "metaculus.com/api/questions/forecast/" in url and method == "POST":
            payload = json.loads(body.decode("utf-8"))
            st = self.forecast_status_sequence.pop(0) if self.forecast_status_sequence else 201
            if st != 201:
                return st, b'{"detail":"forecast error"}', {"content-type": "application/json"}
            self.submitted_forecasts.append(payload)
            if payload and isinstance(payload[0], dict) and "question" in payload[0]:
                qid = int(payload[0]["question"])
                pid = self._qid_to_post.get(qid)
                if pid is not None:
                    self._latest_forecast_by_post[pid] = self._serialize_real_forecast(pid, payload[0])
            return 201, b'{"ok": true}', {"content-type": "application/json"}

        if "metaculus.com/api/comments/create/" in url and method == "POST":
            payload = json.loads(body.decode("utf-8"))
            self.submitted_comments.append(payload)
            st = self.comment_status_sequence.pop(0) if self.comment_status_sequence else 201
            if st != 201:
                return st, b'{"detail":"upstream unavailable"}', {"content-type": "application/json"}
            if self.custom_comment_response is not None:
                resp_val = (
                    self.custom_comment_response(int(payload["on_post"]), self.submitted_forecasts[-1][0])
                    if callable(self.custom_comment_response)
                    else self.custom_comment_response
                )
                return 201, json.dumps(resp_val).encode("utf-8"), {"content-type": "application/json"}
            on_post = int(payload["on_post"])
            fc_ser = self._latest_forecast_by_post.get(on_post)
            if fc_ser is None:
                fc_ser = {"start_time": 1765600000.0, "end_time": None, "author_id": self._author_id, "forecast_values": [0.42, 0.58]}
            resp_obj = {
                "id": 555 + len(self.submitted_comments),
                "on_post": on_post,
                "author": {"id": self._author_id},
                "is_private": True,
                "included_forecast": (dict(fc_ser) if self.comment_attached else None),
            }
            self.existing_comments_by_post.setdefault(on_post, []).append(resp_obj)
            return 201, json.dumps(resp_obj).encode("utf-8"), {"content-type": "application/json"}

        # 2) OpenRouter Key Budget API
        if "openrouter.ai/api/v1/key" in url and method == "GET":
            self.key_calls += 1
            if self.key_calls in self.key_fail_on_calls:
                return self.key_fail_on_calls[self.key_calls], b'{"error":"mid_run_key_down"}', {}
            if self.key_status_code != 200:
                return self.key_status_code, b'{"error":"key_service_down"}', {}
            rem = self._next_credit()
            return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": rem}}).encode("utf-8"), {}

        # 3) OpenRouter Chat Completions
        if "openrouter.ai/api/v1/chat/completions" in url and method == "POST":
            self.openrouter_calls += 1
            req = json.loads(body.decode("utf-8"))
            model = req["model"]
            if self.fail_google_429 and model.startswith("google/"):
                return 429, b'{"error":"google_rpm_exceeded"}', {"retry-after": "0.001"}

            user_msg = req["messages"][1]["content"]
            if "Question Type: binary" in user_msg:
                p = 0.62 if model.startswith("openai/") else 0.54
                resp_obj = {
                    "base_rate_summary": "Historical solar capacity growth averages 22% annually.",
                    "key_drivers": ["Grid interconnects", "Polysilicon pricing"],
                    "premortem": "SECRET_PREMORTEM_BIN Supply bottleneck could cap installations sharply.",
                    "probability_yes": p,
                }
            elif "Question Type: multiple_choice" in user_msg:
                probs = (
                    {"SECRET_OPT_FALCON": 0.60, "SECRET_OPT_VULCAN": 0.25, "SECRET_OPT_ARIANE": 0.15}
                    if model.startswith("openai/")
                    else {"SECRET_OPT_FALCON": 0.50, "SECRET_OPT_VULCAN": 0.30, "SECRET_OPT_ARIANE": 0.20}
                )
                resp_obj = {
                    "base_rate_summary": "Historical cadence favors high-flight-rate booster.",
                    "key_drivers": ["Pad readiness"],
                    "premortem": "SECRET_PREMORTEM_MC Anomaly stand-down could reorder launch manifest.",
                    "probabilities": probs,
                }
            elif "inbound_outcome_count=15" in user_msg:
                qs = {"p05": 2, "p10": 3, "p25": 5, "p50": 8, "p75": 10, "p90": 12, "p95": 14}
                resp_obj = {
                    "base_rate_summary": "Climatological average is 8 named storms.",
                    "key_drivers": ["SST anomaly"],
                    "premortem": "SECRET_PREMORTEM_DISC Wind shear spike could suppress cyclogenesis.",
                    "quantiles": qs,
                }
            else:
                qs = {"p05": 55, "p10": 62, "p25": 70, "p50": 78, "p75": 86, "p90": 95, "p95": 104}
                resp_obj = {
                    "base_rate_summary": "Brent 5-year median hovers near $78/bbl.",
                    "key_drivers": ["OPEC+ quota"],
                    "premortem": "SECRET_PREMORTEM_NUM Demand shock could send crude below $50.",
                    "quantiles": qs,
                }
            return (
                200,
                json.dumps({"choices": [{"message": {"content": json.dumps(resp_obj)}}]}).encode("utf-8"),
                {},
            )

        # 4) AskNews 48h API
        if "api.asknews.app/v1/news/search" in url and method == "GET":
            return (
                200,
                json.dumps({"as_string": "Latest 48h wire bulletin.", "as_dicts": []}).encode("utf-8"),
                {},
            )

        return 404, b"{}", {}


class TestBotRunnerE2E(unittest.TestCase):
    def _build_runner(
        self,
        eco: _MockEcosystem,
        ledger_path: Path | str,
        *,
        mode: str = "live-tournament",
        tournament: str | None = "minibench-sim",
        min_credits: float = 5.0,
        max_questions: int = 10,
        stream: io.StringIO | None = None,
        use_atomic: bool = False,
        run_timeout_seconds: float = 600.0,
        enable_outside_view: bool = False,
        hmac_key: str | None = "unit-test-hmac-secret",
    ) -> AutonomousBotRunner:
        or_client = OpenRouterClient(
            api_key="test-or-key",
            transport=eco.transport,
            max_429_retries=1,
            sleep_fn=lambda _: None,
            allow_online_search=False,
            min_credits_usd=min_credits,
        )
        committee = MultiModelCommittee(or_client, models=DEFAULT_COMMITTEE_MODELS)
        outside_fn = None
        if enable_outside_view:
            from futureeval.bot_runner import _make_outside_view_researcher

            outside_fn = _make_outside_view_researcher(or_client, min_credits_usd=min_credits)
        research = DivergentResearchPipeline(
            asknews_client=AskNewsClient(api_key="test-an-key", transport=eco.transport),
            primary_extractor=PrimarySourceExtractor(transport=eco.transport, resolve_dns_check=False),
            outside_view_fn=outside_fn,
            enable_url_fetch=False,
        )
        metaculus = MetaculusBotClient(token="test-mc-token", transport=eco.transport)
        ledger = ForecastLedger(ledger_path, hmac_key=hmac_key)
        return AutonomousBotRunner(
            mode=mode,
            tournament=tournament,
            metaculus_client=metaculus,
            research_pipeline=research,
            committee=committee,
            ledger=ledger,
            min_credits_usd=min_credits,
            max_questions_per_run=max_questions,
            run_timeout_seconds=run_timeout_seconds,
            use_atomic_endpoint=use_atomic,
            telemetry_stream=stream,
            enable_market_lookup=False,
        )

    def test_e2e_all_4_question_types_429_fallback_hashed_ledger_and_blind_firewall(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "ledger.sqlite3"
            eco = _MockEcosystem(credits_sequence=[85.0, 84.5, 84.0, 83.5, 83.0, 82.5], fail_google_429=True)
            out_stream = io.StringIO()

            runner = self._build_runner(eco, ledger_path, mode="live-tournament", tournament="minibench-sim", stream=out_stream)
            summary = runner.run()

            self.assertEqual(summary["attempted"], 4)
            self.assertEqual(summary["submitted"], 4)
            self.assertEqual(summary["skipped_duplicate"], 0)
            self.assertEqual(summary["http_200"], 8)
            self.assertEqual(summary["errors"], 0)
            self.assertFalse(summary["budget_halted"])

            # Verify exact POST payloads (exclusive keys, no undeclared source)
            self.assertEqual(len(eco.submitted_forecasts), 4)
            fc_by_qid = {p[0]["question"]: p[0] for p in eco.submitted_forecasts}
            self.assertEqual(set(fc_by_qid[90101].keys()), {"question", "probability_yes"})
            self.assertAlmostEqual(fc_by_qid[90101]["probability_yes"], 0.58, places=6)
            mc_map = fc_by_qid[90102]["probability_yes_per_category"]
            self.assertAlmostEqual(sum(mc_map.values()), 1.0, places=6)
            self.assertEqual(len(fc_by_qid[90103]["continuous_cdf"]), 201)
            self.assertEqual(len(fc_by_qid[90104]["continuous_cdf"]), 16)
            self.assertEqual(fc_by_qid[90104]["continuous_cdf"][0], 0.0)

            # SQLite ledger MUST NOT contain plaintext question IDs or post IDs!
            raw_db = ledger_path.read_bytes()
            for qid_str in (b"90101", b"90102", b"90103", b"90104", b"91001", b"91002", b"minibench-sim"):
                self.assertNotIn(qid_str, raw_db)

            # Blind Telemetry Firewall zero-leak assertion
            raw_stdout = out_stream.getvalue()
            emitted_obj = json.loads(raw_stdout.strip())
            self.assertEqual(set(emitted_obj.keys()), BLIND_TELEMETRY_ALLOWED_KEYS)
            for leak in ("SECRET_TITLE_BIN", "SECRET_OPT_FALCON", "SECRET_PREMORTEM_BIN", "0.58", "90101", "continuous_cdf"):
                self.assertNotIn(leak, raw_stdout)

            # Re-run skips 100% of duplicates
            out_stream_2 = io.StringIO()
            runner_2 = self._build_runner(eco, ledger_path, mode="live-tournament", tournament="minibench-sim", stream=out_stream_2)
            summary_2 = runner_2.run()
            self.assertEqual(summary_2["attempted"], 0)
            self.assertEqual(summary_2["submitted"], 0)
            self.assertEqual(summary_2["skipped_duplicate"], 4)
            self.assertEqual(len(eco.submitted_forecasts), 4)

    def test_two_phase_comment_503_never_duplicates_forecast_and_recovers_comment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "crash.sqlite3"
            single_bin_page = {
                "next": None,
                "results": [_sample_4_type_api_posts()["results"][0]],
            }
            # Comment fails with 503 twice, then succeeds on 3rd attempt
            eco = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[single_bin_page],
                comment_status_sequence=[503, 503, 201],
            )

            # Run 1: forecast 201 persisted BEFORE comment 503
            r1 = self._build_runner(eco, ledger_path, stream=io.StringIO())
            s1 = r1.run()
            self.assertEqual(len(eco.submitted_forecasts), 1)
            self.assertEqual(len(eco.submitted_comments), 1)
            self.assertEqual(s1["submitted"], 0)
            self.assertEqual(s1["errors"], 1)
            self.assertEqual(ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"), "forecast_posted")

            # Run 2: comment 503 again -> ZERO duplicate forecast POST!
            r2 = self._build_runner(eco, ledger_path, stream=io.StringIO())
            s2 = r2.run()
            self.assertEqual(len(eco.submitted_forecasts), 1)  # STILL 1!
            self.assertEqual(len(eco.submitted_comments), 2)
            self.assertEqual(s2["submitted"], 0)
            self.assertEqual(s2["errors"], 1)

            # Run 3: comment succeeds (201) -> recovers missing comment with ZERO duplicate forecast POST!
            r3 = self._build_runner(eco, ledger_path, stream=io.StringIO())
            s3 = r3.run()
            self.assertEqual(len(eco.submitted_forecasts), 1)  # STILL 1!
            self.assertEqual(len(eco.submitted_comments), 3)
            self.assertEqual(s3["submitted"], 1)
            self.assertEqual(s3["errors"], 0)
            self.assertEqual(ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"), "submitted")

            # Run 4: fully submitted -> skipped_duplicate=1, 0 forecast POSTs, 0 comment POSTs
            r4 = self._build_runner(eco, ledger_path, stream=io.StringIO())
            s4 = r4.run()
            self.assertEqual(s4["skipped_duplicate"], 1)
            self.assertEqual(len(eco.submitted_forecasts), 1)
            self.assertEqual(len(eco.submitted_comments), 3)

    def test_json_ledger_hashes_ids_and_optional_atomic_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_ledger = Path(tmpdir) / "ledger.json"
            eco = _MockEcosystem(credits_sequence=[50.0])
            r1 = self._build_runner(eco, json_ledger, stream=io.StringIO(), use_atomic=True)
            res1 = r1.run()
            self.assertEqual(res1["submitted"], 4)
            # atomic endpoint counts single HTTP 201 ONCE per question (4, NOT 8!)
            self.assertEqual(res1["http_200"], 4)
            self.assertEqual(len(eco.atomic_submissions), 4)

            ledger_text = json_ledger.read_text(encoding="utf-8")
            for forbidden in ("90101", "90102", "91001", "0.58", "SECRET_PREMORTEM", "continuous_cdf"):
                self.assertNotIn(forbidden, ledger_text)

    def test_balance_api_error_and_unknown_balance_halt_immediately(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Key API HTTP 500 -> counts as error AND budget_halted, 0 LLM calls, 0 forecasts
            eco_err = _MockEcosystem(key_status_code=500)
            r_err = self._build_runner(eco_err, Path(tmpdir) / "b1.sqlite3", stream=io.StringIO())
            s_err = r_err.run()
            self.assertTrue(s_err["budget_halted"])
            self.assertEqual(s_err["errors"], 1)
            self.assertEqual(eco_err.openrouter_calls, 0)
            self.assertEqual(len(eco_err.submitted_forecasts), 0)

            # Key API returns null limit_remaining -> fail-closed halt, 0 LLM calls, 0 forecasts
            eco_null = _MockEcosystem(credits_sequence=[None])
            r_null = self._build_runner(eco_null, Path(tmpdir) / "b2.sqlite3", stream=io.StringIO())
            s_null = r_null.run()
            self.assertTrue(s_null["budget_halted"])
            self.assertEqual(eco_null.openrouter_calls, 0)
            self.assertEqual(len(eco_null.submitted_forecasts), 0)

    def test_ban_override_target_verification_and_paginated_4type_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eco = _MockEcosystem(credits_sequence=[90.0])
            runner = self._build_runner(
                eco, Path(tmpdir) / "smoke.sqlite3", mode="bot-testing-area", tournament="32977", stream=io.StringIO()
            )
            # questions_override MUST raise ValueError in write modes
            envs = [OpenQuestionEnvelope.from_api_post(p) for p in _sample_4_type_api_posts()["results"]]
            with self.assertRaises(ValueError):
                runner.run(questions_override=[e for e in envs if e is not None])

            # Strict target filtering rejects wrong project, resolved status, past close, non-empty my_forecasts
            good_32977 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            wrong_project = json.loads(json.dumps(good_32977[0]))
            wrong_project["id"] = 99001
            wrong_project["question"]["id"] = 99101
            wrong_project["question"]["post_id"] = 99001
            wrong_project["projects"] = {"tournament": [{"id": 33228, "slug": "minibench"}]}

            resolved_post = json.loads(json.dumps(good_32977[0]))
            resolved_post["id"] = 99002
            resolved_post["status"] = "resolved"
            resolved_post["question"]["id"] = 99102
            resolved_post["question"]["post_id"] = 99002
            resolved_post["question"]["status"] = "resolved"

            already_fc = json.loads(json.dumps(good_32977[0]))
            already_fc["id"] = 99003
            already_fc["question"]["id"] = 99103
            already_fc["question"]["post_id"] = 99003
            already_fc["question"]["my_forecasts"] = {"history": [{"start_time": 1}], "latest": {"id": 1}}

            # Paginate across 2 pages to gather all 4 distinct types for #32977
            page1 = {
                "next": "https://www.metaculus.com/api/posts/?offset=5",
                "results": [wrong_project, resolved_post, already_fc, good_32977[0], good_32977[1]],
            }
            page2 = {
                "next": None,
                "results": [good_32977[2], good_32977[3]],
            }
            eco_smoke = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page1, page2])
            r_smoke = self._build_runner(
                eco_smoke,
                Path(tmpdir) / "smoke4.sqlite3",
                mode="bot-testing-area",
                tournament="32977",
                max_questions=4,
                stream=io.StringIO(),
            )
            s_smoke = r_smoke.run()
            self.assertEqual(eco_smoke.get_posts_calls, 2)
            self.assertEqual(s_smoke["submitted"], 4)
            self.assertEqual(s_smoke["errors"], 0)
            self.assertTrue(r_smoke.last_run_complete)
            self.assertEqual(r_smoke.smoke_types_completed, set(SMOKE_REQUIRED_TYPES))
            # Wrong project (99101) & resolved (99102) & already forecasted (99103) were NEVER submitted
            submitted_qids = {p[0]["question"] for p in eco_smoke.submitted_forecasts}
            self.assertEqual(submitted_qids, {90101, 90102, 90103, 90104})

            # Missing comment attachment (`included_forecast: null`) MUST fail submission!
            eco_no_attach = _MockEcosystem(
                credits_sequence=[90.0],
                posts_pages=[{"next": None, "results": [good_32977[0]]}],
                comment_attached=False,
            )
            r_no_attach = self._build_runner(
                eco_no_attach,
                Path(tmpdir) / "no_attach.sqlite3",
                mode="bot-testing-area",
                tournament="32977",
                stream=io.StringIO(),
            )
            s_no_attach = r_no_attach.run()
            self.assertEqual(s_no_attach["submitted"], 0)
            self.assertGreaterEqual(s_no_attach["errors"], 1)
            self.assertFalse(r_no_attach.last_run_complete)

    def test_strict_zero_network_dry_run_and_corrupt_ledger_containment(self) -> None:
        self.assertEqual(build_arg_parser().parse_args([]).mode, "dry-run")
        self.assertEqual(validate_mode_and_tournament("bot-testing-area", None), "32977")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("bot-testing-area", "minibench")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", None)

        with tempfile.TemporaryDirectory() as tmpdir:
            prod_ledger = Path(tmpdir) / "prod_ledger.json"
            eco = _MockEcosystem(credits_sequence=[90.0])
            # Dry-run with fixture makes ZERO OpenRouter/key/Metaculus calls & NEVER writes prod_ledger
            runner = self._build_runner(
                eco, prod_ledger, mode="dry-run", tournament=None, stream=io.StringIO()
            )
            envs = [OpenQuestionEnvelope.from_api_post(p) for p in _sample_4_type_api_posts()["results"]]
            summary = runner.run(questions_override=[e for e in envs if e is not None])
            self.assertEqual(summary["mode"], "dry-run")
            self.assertEqual(summary["attempted"], 4)
            self.assertEqual(summary["submitted"], 0)
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(eco.key_calls, 0)
            self.assertEqual(eco.openrouter_calls, 0)
            self.assertEqual(eco.get_posts_calls, 0)
            self.assertEqual(len(eco.submitted_forecasts), 0)
            # Production ledger file stays untouched (0 records written to prod_ledger)
            self.assertEqual(ForecastLedger(prod_ledger, hmac_key="unit-test-hmac-secret").count(), 0)

            # Corrupt JSON ledger caught cleanly inside runner without raw traceback
            corrupt_path = Path(tmpdir) / "corrupt.json"
            corrupt_path.write_text("{not valid json", encoding="utf-8")
            bad_ledger = ForecastLedger.__new__(ForecastLedger)
            bad_ledger._is_memory = False
            bad_ledger.path = corrupt_path
            bad_ledger._namespace = "futureeval-ledger-v2"
            bad_ledger._is_json = True
            bad_ledger._mem_conn = None

            eco2 = _MockEcosystem(credits_sequence=[90.0])
            r_corrupt = AutonomousBotRunner(
                mode="live-tournament",
                tournament="minibench-sim",
                metaculus_client=MetaculusBotClient(token="tok", transport=eco2.transport),
                research_pipeline=DivergentResearchPipeline(
                    asknews_client=AskNewsClient(api_key="", transport=eco2.transport),
                    enable_url_fetch=False,
                ),
                committee=MultiModelCommittee(OpenRouterClient(api_key="k", transport=eco2.transport)),
                ledger=bad_ledger,
                telemetry_stream=io.StringIO(),
                enable_market_lookup=False,
            )
            s_corrupt = r_corrupt.run()
            self.assertEqual(s_corrupt["errors"], 1)
            self.assertFalse(r_corrupt.last_run_complete)

            # CLI dry-run with env keys set makes 0 network calls and exits 0
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake-key", "METACULUS_TOKEN": "fake-tok"}):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = bot_main(["--mode", "dry-run"])
                self.assertEqual(rc, 0)
                parsed_out = json.loads(buf.getvalue().strip())
                self.assertEqual(set(parsed_out.keys()), BLIND_TELEMETRY_ALLOWED_KEYS)

            # CLI invalid config emits fixed opaque error code (no raw message/traceback)
            buf_err = io.StringIO()
            with mock.patch("sys.stdout", buf_err):
                rc_err = bot_main(["--mode", "live-tournament"])
            self.assertEqual(rc_err, 2)
            self.assertEqual(json.loads(buf_err.getvalue().strip()), {"error_code": "ERR_INVALID_CONFIG"})

        # Private comment enforcement rejects public comments or missing included_forecast
        q = QuestionSpec(question_id=1, post_id=2, question_type="binary", title="Test")
        client = MetaculusBotClient(
            token="tok",
            transport=lambda *a: (
                201,
                b'{"id":1,"on_post":2,"is_private":true,"included_forecast":{"start_time":1765600000.0,"forecast_values":[0.5,0.5]}}',
                {},
            ),
        )
        with self.assertRaises(ValueError):
            client.submit_private_comment(
                q, {"on_post": 2, "text": "Reason", "is_private": False, "included_forecast": True}
            )
        with self.assertRaises(ValueError):
            client.submit_private_comment(
                q, {"on_post": 2, "text": "Reason", "is_private": True, "included_forecast": False}
            )

    def test_comment_503_recovers_even_when_server_returns_populated_my_forecasts_and_keyed_hmac(self) -> None:
        """populated server my_forecasts on re-run MUST NOT block forecast_posted comment recovery."""
        import hashlib
        import warnings as _warnings

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) live-tournament: Run 1 forecast 201 + comment 503; Run 2 server returns populated my_forecasts
            ledger_live = Path(tmpdir) / "live_pop.sqlite3"
            page_empty = {"next": None, "results": [_sample_4_type_api_posts()["results"][0]]}
            page_populated = json.loads(json.dumps(page_empty))
            page_populated["results"][0]["question"]["my_forecasts"] = {
                "latest": {"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]},
                "history": [{"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]}],
            }
            eco_live = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[page_empty, page_populated],
                comment_status_sequence=[503, 201],
            )
            r1 = self._build_runner(eco_live, ledger_live, stream=io.StringIO())
            s1 = r1.run()
            self.assertEqual(len(eco_live.submitted_forecasts), 1)
            self.assertEqual(len(eco_live.submitted_comments), 1)
            self.assertEqual(s1["errors"], 1)

            r2 = self._build_runner(eco_live, ledger_live, stream=io.StringIO())
            s2 = r2.run()
            self.assertEqual(len(eco_live.submitted_forecasts), 1)  # ZERO duplicate forecast POST!
            self.assertEqual(len(eco_live.submitted_comments), 2)   # Missing comment recovered!
            self.assertEqual(s2["submitted"], 1)
            self.assertEqual(s2["skipped_duplicate"], 0)
            self.assertEqual(s2["errors"], 0)
            self.assertEqual(
                ForecastLedger(ledger_live, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "submitted",
            )

            # 2) bot-testing-area: same populated my_forecasts recovery across smoke selector!
            ledger_smoke = Path(tmpdir) / "smoke_pop.sqlite3"
            smoke_posts = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)
            smoke_pop = json.loads(json.dumps(smoke_posts))
            smoke_pop["results"][0]["question"]["my_forecasts"] = {
                "latest": {"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]},
                "history": [{"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]}],
            }
            eco_smoke = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[smoke_posts, smoke_pop],
                comment_status_sequence=[503, 201, 201, 201, 201],
            )
            rs1 = self._build_runner(
                eco_smoke, ledger_smoke, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            ss1 = rs1.run()
            self.assertEqual(len(eco_smoke.submitted_forecasts), 4)
            self.assertEqual(ss1["submitted"], 3)
            self.assertEqual(ss1["errors"], 1)

            rs2 = self._build_runner(
                eco_smoke, ledger_smoke, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            ss2 = rs2.run()
            self.assertEqual(len(eco_smoke.submitted_forecasts), 4)  # ZERO duplicate forecast!
            self.assertEqual(ss2["submitted"], 1)                    # Recovered Q1 comment!
            self.assertEqual(ss2["skipped_duplicate"], 3)
            self.assertEqual(ss2["errors"], 0)

            # 3) If server ALREADY has the private comment during recovery -> 0 duplicate comment POST!
            ledger_dup_cm = Path(tmpdir) / "dup_cm.sqlite3"
            ForecastLedger(ledger_dup_cm, hmac_key="unit-test-hmac-secret").record_forecast_posted(
                question_id=90101, post_id=91001, mode="live-tournament", tournament="minibench-sim", forecast_http_status=201
            )
            eco_existing_cm = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[page_populated],
                existing_comments_by_post={
                    91001: [
                        {
                            "id": 999,
                            "on_post": 91001,
                            "author": {"id": 4242},
                            "is_private": True,
                            "included_forecast": {
                                "start_time": 1765600001.0,
                                "end_time": None,
                                "author_id": 4242,
                                "forecast_values": [0.42, 0.58],
                            },
                        }
                    ]
                },
            )
            rcm = self._build_runner(eco_existing_cm, ledger_dup_cm, stream=io.StringIO())
            scm = rcm.run()
            self.assertEqual(len(eco_existing_cm.submitted_forecasts), 0)
            self.assertEqual(len(eco_existing_cm.submitted_comments), 0)
            self.assertEqual(scm["submitted"], 1)
            self.assertEqual(
                ForecastLedger(ledger_dup_cm, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "submitted",
            )

            # 4) Forecast POST 500 + my_forecasts lookup cleanly False -> MUST NOT mark ambiguous!
            ledger_5xx = Path(tmpdir) / "fc5xx.sqlite3"
            eco_5xx_false = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[page_empty],
                forecast_status_sequence=[500],
                post_detail_by_id={91001: page_empty["results"][0]},
            )
            r5 = self._build_runner(eco_5xx_false, ledger_5xx, stream=io.StringIO())
            r5.run()
            self.assertIsNone(
                ForecastLedger(ledger_5xx, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament")
            )

            # Forecast POST 500 + my_forecasts lookup fails (404 -> None) -> MUST mark ambiguous!
            ledger_5xx_amb = Path(tmpdir) / "fc5xx_amb.sqlite3"
            eco_5xx_amb = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[page_empty],
                forecast_status_sequence=[500],
                post_detail_by_id={},
            )
            r5a = self._build_runner(eco_5xx_amb, ledger_5xx_amb, stream=io.StringIO())
            r5a.run()
            self.assertEqual(
                ForecastLedger(ledger_5xx_amb, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "ambiguous",
            )

            # 5) Keyed HMAC-SHA256 prevents brute-force using public constant namespace; warns when unset
            keyed_path = Path(tmpdir) / "hmac.json"
            keyed = ForecastLedger(keyed_path, hmac_key="super-secret-ledger-key")
            self.assertTrue(keyed.uses_secret_hmac_key)
            keyed.record_forecast_posted(
                question_id=90101, post_id=91001, mode="live-tournament", tournament="minibench-sim", forecast_http_status=201
            )
            public_sha256 = hashlib.sha256(b"futureeval-ledger-v2:q:live-tournament:90101").hexdigest()
            self.assertNotIn(public_sha256, keyed_path.read_text(encoding="utf-8"))

            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("LEDGER_HMAC_KEY", None)
                os.environ.pop("METACULUS_TOKEN", None)
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always")
                    unkeyed = ForecastLedger(Path(tmpdir) / "unkeyed.json", hmac_key=None)
                    self.assertFalse(unkeyed.uses_secret_hmac_key)
                    self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_mid_run_3rd_and_4th_key_check_503_immediately_aborts_run(self) -> None:
        """3rd or 4th mid-run /key 503 MUST NOT be swallowed; aborts entire run with exit!=0."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for enable_ov in (True, False):
                for fail_idx in (3, 4):
                    eco = _MockEcosystem(
                        credits_sequence=[80.0],
                        key_fail_on_calls={fail_idx: 503},
                    )
                    runner = self._build_runner(
                        eco,
                        Path(tmpdir) / f"mid503_{int(enable_ov)}_{fail_idx}.sqlite3",
                        stream=io.StringIO(),
                        enable_outside_view=enable_ov,
                    )
                    summary = runner.run()
                    self.assertTrue(summary["budget_halted"], f"ov={enable_ov} fail_idx={fail_idx} did not halt!")
                    self.assertGreaterEqual(summary["errors"], 1, f"ov={enable_ov} fail_idx={fail_idx} hid error!")
                    self.assertEqual(summary["submitted"], 0, f"ov={enable_ov} fail_idx={fail_idx} continued submitting!")
                    self.assertFalse(runner.last_run_complete)

    def test_target_conflict_unknown_mf_bad_comment_cli_stderr_and_timeout(self) -> None:
        """Regressions for live-32977 ban, ID conflicts/unknown my_forecasts/comment response, CLI stderr, timeout."""
        # live-tournament MUST reject 32977 and bot-testing-area
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", "32977")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", "bot-testing-area")

        # Reject numeric ID conflict with testing slug, category-only match, and conflicting top-level ID
        base_post = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"][0]

        conflict_slug_id = json.loads(json.dumps(base_post))
        conflict_slug_id["projects"] = {"tournament": [{"id": 99999, "slug": "bot-testing-area"}]}
        self.assertIsNone(
            OpenQuestionEnvelope.from_api_post(conflict_slug_id, expected_tournament="32977", strict_write_checks=True)
        )
        self.assertIsNone(
            OpenQuestionEnvelope.from_api_post(
                conflict_slug_id, expected_tournament="bot-testing-area", strict_write_checks=True
            )
        )

        category_only = json.loads(json.dumps(base_post))
        category_only["projects"] = {"category": [{"id": 32977, "slug": "bot-testing-area"}]}
        self.assertIsNone(
            OpenQuestionEnvelope.from_api_post(category_only, expected_tournament="32977", strict_write_checks=True)
        )

        top_conflict = json.loads(json.dumps(base_post))
        top_conflict["tournament_id"] = 33228
        self.assertIsNone(
            OpenQuestionEnvelope.from_api_post(top_conflict, expected_tournament="32977", strict_write_checks=True)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            # Missing / None / {} my_forecasts refused when per-question lookup cannot confirm empty
            for label, mf_val in (("missing", "__OMIT__"), ("null", None), ("empty_dict", {})):
                p = json.loads(json.dumps(_sample_4_type_api_posts()["results"][0]))
                if mf_val == "__OMIT__":
                    p["question"].pop("my_forecasts", None)
                else:
                    p["question"]["my_forecasts"] = mf_val
                eco_unk = _MockEcosystem(credits_sequence=[80.0], posts_pages=[{"next": None, "results": [p]}])
                r_unk = self._build_runner(eco_unk, Path(tmpdir) / f"unk_{label}.sqlite3", stream=io.StringIO())
                s_unk = r_unk.run()
                self.assertEqual(len(eco_unk.submitted_forecasts), 0, f"Should refuse {label} my_forecasts")
                self.assertGreaterEqual(s_unk["errors"], 1)
                self.assertFalse(r_unk.last_run_complete)

            # When authenticated per-question lookup confirms latest=None & history=[], forecasting proceeds
            p_omitted = json.loads(json.dumps(_sample_4_type_api_posts()["results"][0]))
            p_omitted["question"].pop("my_forecasts", None)
            p_verified = json.loads(json.dumps(_sample_4_type_api_posts()["results"][0]))
            eco_ver = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": [p_omitted]}],
                post_detail_by_id={91001: p_verified},
            )
            r_ver = self._build_runner(eco_ver, Path(tmpdir) / "verified_mf.sqlite3", stream=io.StringIO())
            s_ver = r_ver.run()
            self.assertEqual(s_ver["submitted"], 1)
            self.assertEqual(s_ver["errors"], 0)

            # Bad comment HTTP 201 responses (missing is_private, wrong on_post, wrong question_id, wrong value/type/author) rejected!
            bad_comment_responses = (
                {"id": 10, "on_post": 91001, "included_forecast": {"start_time": 1765600001.0, "forecast_values": [0.42, 0.58]}},  # missing is_private
                {"id": 11, "on_post": 99999, "is_private": True, "included_forecast": {"start_time": 1765600001.0, "forecast_values": [0.42, 0.58]}},  # wrong on_post
                {"id": 12, "on_post": 91001, "is_private": True, "included_forecast": {"start_time": 1765600001.0, "question_id": 99999, "forecast_values": [0.42, 0.58]}},  # wrong question_id
                {"id": 13, "on_post": 91001, "is_private": True, "included_forecast": {"start_time": 1765600001.0, "forecast_values": [0.90, 0.10]}},  # mismatched probability
                {"id": 14, "on_post": 91001, "is_private": True, "included_forecast": {"start_time": 1765600001.0, "forecast_values": [0.5, 0.3, 0.2]}},  # wrong type length
                {"id": 15, "on_post": 91001, "is_private": True, "author": {"id": 9999}, "included_forecast": {"start_time": 1765600001.0, "author_id": 4242, "forecast_values": [0.42, 0.58]}},  # mismatched author
            )
            single_page = {"next": None, "results": [_sample_4_type_api_posts()["results"][0]]}
            for idx, bad_resp in enumerate(bad_comment_responses):
                eco_bad_cm = _MockEcosystem(
                    credits_sequence=[80.0],
                    posts_pages=[single_page],
                    custom_comment_response=bad_resp,
                )
                r_bad = self._build_runner(eco_bad_cm, Path(tmpdir) / f"bad_cm_{idx}.sqlite3", stream=io.StringIO())
                s_bad = r_bad.run()
                self.assertEqual(s_bad["submitted"], 0, f"bad_resp[{idx}] should NOT count as submitted")
                self.assertGreaterEqual(s_bad["errors"], 1)
                self.assertFalse(r_bad.last_run_complete)

            # Wall-clock timeout stopping live run early MUST set last_run_complete=False (non-zero exit)
            eco_to = _MockEcosystem(credits_sequence=[80.0], posts_pages=[single_page])
            r_to = self._build_runner(
                eco_to, Path(tmpdir) / "timeout.sqlite3", run_timeout_seconds=10.0, stream=io.StringIO()
            )
            s_to = r_to.run()
            self.assertEqual(s_to["attempted"], 0)
            self.assertFalse(r_to.last_run_complete)

        # Invalid CLI --mode emits ONLY ERR_INVALID_CONFIG on stdout, ZERO bytes on stderr, exit 2
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with mock.patch("sys.stdout", buf_out), mock.patch("sys.stderr", buf_err):
            rc_bad_mode = bot_main(["--mode", "SUPER_SECRET_INVALID_MODE"])
        self.assertEqual(rc_bad_mode, 2)
        self.assertEqual(buf_err.getvalue(), "")
        self.assertEqual(json.loads(buf_out.getvalue().strip()), {"error_code": "ERR_INVALID_CONFIG"})
        self.assertNotIn("SUPER_SECRET_INVALID_MODE", buf_out.getvalue())

    def test_real_forecast_serializer_no_question_id_4types_and_idempotent_rerun(self) -> None:
        """real Metaculus ForecastSerializer (NO question_id/question) succeeds on all 4 types & re-run = 0 POSTs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "real_fc_ser.sqlite3"
            posts_32977 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)
            eco = _MockEcosystem(
                credits_sequence=[90.0],
                posts_pages=[posts_32977],
                forecast_serializer_values_only=True,
            )

            # Run 1: all 4 types submit forecast + private comment with ForecastSerializer-shaped included_forecast (no question_id)
            r1 = self._build_runner(
                eco, ledger_path, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            s1 = r1.run()
            self.assertEqual(len(eco.submitted_forecasts), 4)
            self.assertEqual(len(eco.submitted_comments), 4)
            self.assertEqual(s1["submitted"], 4)
            self.assertEqual(s1["errors"], 0)
            self.assertTrue(r1.last_run_complete)
            self.assertEqual(r1.smoke_types_completed, set(SMOKE_REQUIRED_TYPES))
            # Confirm stored server comments genuinely omit question_id and question
            for pid in (91001, 91002, 91003, 91004):
                inc = eco.existing_comments_by_post[pid][0]["included_forecast"]
                self.assertNotIn("question_id", inc)
                self.assertNotIn("question", inc)
                self.assertIn("forecast_values", inc)
                self.assertIn("start_time", inc)

            # Run 2: same ledger + server returns populated my_forecasts & existing comments -> 0 extra POSTs!
            populated_posts = json.loads(json.dumps(posts_32977))
            for post in populated_posts["results"]:
                pid = post["id"]
                fc_ser = dict(eco._latest_forecast_by_post[pid])
                post["question"]["my_forecasts"] = {"latest": fc_ser, "history": [fc_ser]}
            eco.posts_pages = [populated_posts]
            eco.get_posts_calls = 0

            r2 = self._build_runner(
                eco, ledger_path, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            s2 = r2.run()
            self.assertEqual(len(eco.submitted_forecasts), 4)  # 0 extra forecast POSTs
            self.assertEqual(len(eco.submitted_comments), 4)   # 0 extra comment POSTs
            self.assertEqual(s2["submitted"], 0)
            self.assertEqual(s2["skipped_duplicate"], 4)
            self.assertEqual(s2["errors"], 0)

            # Run 3: Crash-recovery ledger (all 4 `forecast_posted` while server already saved all 4 ForecastSerializer comments)
            recovery_ledger = Path(tmpdir) / "real_fc_ser_recov.sqlite3"
            led = ForecastLedger(recovery_ledger, hmac_key="unit-test-hmac-secret")
            for pid, qid in ((91001, 90101), (91002, 90102), (91003, 90103), (91004, 90104)):
                led.record_forecast_posted(
                    question_id=qid, post_id=pid, mode="bot-testing-area", tournament="32977", forecast_http_status=201
                )
            eco.get_posts_calls = 0
            r3 = self._build_runner(
                eco, recovery_ledger, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            s3 = r3.run()
            self.assertEqual(len(eco.submitted_forecasts), 4)  # 0 extra forecast POSTs
            self.assertEqual(len(eco.submitted_comments), 4)   # 0 extra comment POSTs (matched existing ForecastSerializer comments!)
            self.assertEqual(s3["submitted"], 4)
            self.assertEqual(s3["errors"], 0)
            self.assertTrue(r3.last_run_complete)

    def test_comment_404_truncation_pagination_and_smoke_recovery_priority(self) -> None:
        """comment 404/truncation halt (0 duplicate POSTs), multi-page match, and recovery priority over new page-1 question."""
        with tempfile.TemporaryDirectory() as tmpdir:
            base_posts = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)
            fc_bin = {"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]}
            pop_bin_post = json.loads(json.dumps(base_posts["results"][0]))
            pop_bin_post["question"]["my_forecasts"] = {"latest": fc_bin, "history": [fc_bin]}

            # 1) GET /api/comments/ returns 404 -> UNKNOWN/ambiguous -> error & 0 duplicate comment POSTs!
            led_404 = Path(tmpdir) / "cm404.sqlite3"
            ForecastLedger(led_404, hmac_key="unit-test-hmac-secret").record_forecast_posted(
                question_id=90101, post_id=91001, mode="live-tournament", tournament="minibench-sim", forecast_http_status=201
            )
            live_pop_bin = json.loads(json.dumps(_sample_4_type_api_posts()["results"][0]))
            live_pop_bin["question"]["my_forecasts"] = {"latest": fc_bin, "history": [fc_bin]}
            eco_404 = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": [live_pop_bin]}],
                post_detail_by_id={91001: live_pop_bin},
                comments_get_status_by_post={91001: 404},
            )
            r404 = self._build_runner(eco_404, led_404, stream=io.StringIO())
            s404 = r404.run()
            self.assertEqual(len(eco_404.submitted_comments), 0)
            self.assertEqual(s404["submitted"], 0)
            self.assertGreaterEqual(s404["errors"], 1)
            self.assertFalse(r404.last_run_complete)
            self.assertEqual(
                ForecastLedger(led_404, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "forecast_posted",
            )

            # 2) Multi-page GET /api/comments/: matching comment is on page 2 -> follows `next`, 0 duplicate POSTs!
            led_p2 = Path(tmpdir) / "cmp2.sqlite3"
            ForecastLedger(led_p2, hmac_key="unit-test-hmac-secret").record_forecast_posted(
                question_id=90101, post_id=91001, mode="live-tournament", tournament="minibench-sim", forecast_http_status=201
            )
            unrelated_cm = {"id": 101, "on_post": 91001, "author": {"id": 4242}, "is_private": True, "included_forecast": None}
            matching_cm = {"id": 102, "on_post": 91001, "author": {"id": 4242}, "is_private": True, "included_forecast": fc_bin}
            eco_p2 = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": [live_pop_bin]}],
                post_detail_by_id={91001: live_pop_bin},
                comments_pages_by_post={
                    91001: [
                        {"next": "https://www.metaculus.com/api/comments/?post=91001&is_private=true&page=2", "results": [unrelated_cm]},
                        {"next": None, "results": [matching_cm]},
                    ]
                },
            )
            rp2 = self._build_runner(eco_p2, led_p2, stream=io.StringIO())
            sp2 = rp2.run()
            self.assertEqual(eco_p2.get_comments_calls, 2)
            self.assertEqual(len(eco_p2.submitted_comments), 0)
            self.assertEqual(sp2["submitted"], 1)
            self.assertEqual(sp2["errors"], 0)
            self.assertEqual(
                ForecastLedger(led_p2, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "submitted",
            )

            # 3) Truncated pagination (`next` still non-empty after safety page cap) -> UNKNOWN -> 0 duplicate POSTs!
            led_trunc = Path(tmpdir) / "cmtrunc.sqlite3"
            ForecastLedger(led_trunc, hmac_key="unit-test-hmac-secret").record_forecast_posted(
                question_id=90101, post_id=91001, mode="live-tournament", tournament="minibench-sim", forecast_http_status=201
            )
            endless_pages = [
                {
                    "next": f"https://www.metaculus.com/api/comments/?post=91001&is_private=true&page={i + 2}",
                    "results": [unrelated_cm],
                }
                for i in range(25)
            ]
            eco_trunc = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": [live_pop_bin]}],
                post_detail_by_id={91001: live_pop_bin},
                comments_pages_by_post={91001: endless_pages},
            )
            rtrunc = self._build_runner(eco_trunc, led_trunc, stream=io.StringIO())
            strunc = rtrunc.run()
            self.assertEqual(eco_trunc.get_comments_calls, 20)
            self.assertEqual(len(eco_trunc.submitted_comments), 0)
            self.assertEqual(strunc["submitted"], 0)
            self.assertGreaterEqual(strunc["errors"], 1)
            self.assertFalse(rtrunc.last_run_complete)

            # 4) bot-testing-area recovery priority: new binary question on page 1 MUST NOT strand Q1 (`forecast_posted`) or create a 5th forecast!
            led_prio = Path(tmpdir) / "smoke_prio.sqlite3"
            eco_prio = _MockEcosystem(
                credits_sequence=[90.0],
                posts_pages=[base_posts],
                comment_status_sequence=[503, 201, 201, 201, 201],
            )
            rp_run1 = self._build_runner(
                eco_prio, led_prio, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            sp_run1 = rp_run1.run()
            self.assertEqual(len(eco_prio.submitted_forecasts), 4)
            self.assertEqual(sp_run1["submitted"], 3)
            self.assertEqual(sp_run1["errors"], 1)
            self.assertEqual(
                ForecastLedger(led_prio, hmac_key="unit-test-hmac-secret").get_status(90101, mode="bot-testing-area"),
                "forecast_posted",
            )

            # Construct Run 2 page 1 with a BRAND NEW open binary question prepended BEFORE Q1!
            new_bin_post = json.loads(json.dumps(base_posts["results"][0]))
            new_bin_post["id"] = 91099
            new_bin_post["question"]["id"] = 90199
            new_bin_post["question"]["post_id"] = 91099
            new_bin_post["question"]["my_forecasts"] = {"latest": None, "history": []}

            pop_all = json.loads(json.dumps(base_posts["results"]))
            for p in pop_all:
                fc_s = dict(eco_prio._latest_forecast_by_post[p["id"]])
                p["question"]["my_forecasts"] = {"latest": fc_s, "history": [fc_s]}
            eco_prio.posts_pages = [{"next": None, "results": [new_bin_post] + pop_all}]
            eco_prio.get_posts_calls = 0

            rp_run2 = self._build_runner(
                eco_prio, led_prio, mode="bot-testing-area", tournament="32977", max_questions=4, stream=io.StringIO()
            )
            sp_run2 = rp_run2.run()
            # CRITICAL: Still ONLY 4 total forecasts (no 5th forecast on 90199!), and Q1 recovered to `submitted`!
            self.assertEqual(len(eco_prio.submitted_forecasts), 4)
            self.assertNotIn(90199, {p[0]["question"] for p in eco_prio.submitted_forecasts})
            self.assertEqual(sp_run2["submitted"], 1)
            self.assertEqual(sp_run2["errors"], 0)
            self.assertEqual(
                ForecastLedger(led_prio, hmac_key="unit-test-hmac-secret").get_status(90101, mode="bot-testing-area"),
                "submitted",
            )

    def test_mid_inference_final_page_and_post_forecast_deadline_enforcement(self) -> None:
        """clock overshoot mid-inference, on final empty page, or after forecast 201 sets last_run_complete=False & exit 1."""
        with tempfile.TemporaryDirectory() as tmpdir:
            single_bin = {"next": None, "results": [_sample_4_type_api_posts()["results"][0]]}

            # 1) Clock jumps 0 -> 100s (timeout=30s) DURING committee inference on last/only item -> 0 forecasts, 0 comments, exit 1!
            clock_state = {"t": 0.0}

            def _jump_on_chat(method: str, url: str) -> None:
                if "openrouter.ai/api/v1/chat/completions" in url and method == "POST":
                    clock_state["t"] = 100.0

            eco_inf = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[single_bin],
                on_transport_event=_jump_on_chat,
            )
            with mock.patch("futureeval.bot_runner.time.monotonic", side_effect=lambda: clock_state["t"]):
                r_inf = self._build_runner(
                    eco_inf,
                    Path(tmpdir) / "fixture_inf.sqlite3",
                    run_timeout_seconds=30.0,
                    stream=io.StringIO(),
                )
                s_inf = r_inf.run()
            self.assertEqual(len(eco_inf.submitted_forecasts), 0)
            self.assertEqual(len(eco_inf.submitted_comments), 0)
            self.assertEqual(s_inf["submitted"], 0)
            self.assertFalse(r_inf.last_run_complete)

            # Verify CLI main() exits 1 on mid-inference overshoot
            clock_cli = {"t": 0.0}

            def _jump_cli_empty(method: str, url: str) -> None:
                if "metaculus.com/api/posts/?" in url and method == "GET":
                    clock_cli["t"] = 100.0

            # 2) Clock jumps 0 -> 100s DURING receipt of the last empty page -> last_fetch_timed_out=True, last_run_complete=False, CLI exit 1!
            eco_empty = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": []}],
                on_transport_event=_jump_cli_empty,
            )
            with mock.patch("futureeval.bot_runner.time.monotonic", side_effect=lambda: clock_cli["t"]):
                r_empty = self._build_runner(
                    eco_empty,
                    Path(tmpdir) / "fixture_empty.sqlite3",
                    run_timeout_seconds=30.0,
                    stream=io.StringIO(),
                )
                s_empty = r_empty.run()
            self.assertTrue(r_empty.metaculus.last_fetch_timed_out)
            self.assertFalse(r_empty.last_run_complete)
            self.assertEqual(s_empty["errors"], 0)

            # Verify CLI main() returns exit code 1 for the same final-empty-page clock overshoot
            clock_cli["t"] = 0.0
            eco_empty_cli = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[{"next": None, "results": []}],
                on_transport_event=_jump_cli_empty,
            )
            buf_cli = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ,
                    {"METACULUS_TOKEN": "tok", "OPENROUTER_API_KEY": "key", "LEDGER_HMAC_KEY": "hmac"},
                    clear=False,
                ),
                mock.patch("futureeval.bot_runner.time.monotonic", side_effect=lambda: clock_cli["t"]),
                mock.patch("futureeval.bot_runner.urllib_transport", side_effect=eco_empty_cli.transport),
                mock.patch("futureeval.llm_committee.urllib_transport", side_effect=eco_empty_cli.transport),
                mock.patch("futureeval.bot_runner.__file__", str(Path(tmpdir) / "app/src/futureeval/bot_runner.py")),
                mock.patch("sys.stdout", buf_cli),
            ):
                self.assertEqual(bot_main(["--init-ledger", "--ledger-path",
                                           str(Path(tmpdir) / "fixture_empty_cli.sqlite3")]), 0)
                rc_empty = bot_main(
                    [
                        "--mode",
                        "live-tournament",
                        "--tournament",
                        "minibench-sim",
                        "--ledger-path",
                        str(Path(tmpdir) / "fixture_empty_cli.sqlite3"),
                        "--timeout-seconds",
                        "30",
                        "--disable-markets",
                    ]
                )
            self.assertEqual(rc_empty, 1)
            self.assertEqual(clock_cli["t"], 100.0)

            # 3) Clock jumps 0 -> 100s right AFTER forecast POST 201 (before comment POST) -> preserves `forecast_posted` recovery state & exit 1!
            clock_fc = {"t": 0.0}

            def _jump_on_forecast(method: str, url: str) -> None:
                if "metaculus.com/api/questions/forecast/" in url and method == "POST":
                    clock_fc["t"] = 100.0

            led_fc = Path(tmpdir) / "fixture_fc_pres.sqlite3"
            eco_fc = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[single_bin],
                on_transport_event=_jump_on_forecast,
            )
            with mock.patch("futureeval.bot_runner.time.monotonic", side_effect=lambda: clock_fc["t"]):
                r_fc = self._build_runner(
                    eco_fc, led_fc, run_timeout_seconds=30.0, stream=io.StringIO()
                )
                s_fc = r_fc.run()
            self.assertEqual(len(eco_fc.submitted_forecasts), 1)
            self.assertEqual(len(eco_fc.submitted_comments), 0)
            self.assertEqual(s_fc["submitted"], 0)
            self.assertFalse(r_fc.last_run_complete)
            self.assertEqual(
                ForecastLedger(led_fc, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "forecast_posted",
            )

            # Next run with normal clock cleanly recovers ONLY the missing comment with 0 extra forecast POSTs!
            eco_fc.on_transport_event = None
            eco_fc.get_posts_calls = 0
            r_fc_rec = self._build_runner(eco_fc, led_fc, run_timeout_seconds=600.0, stream=io.StringIO())
            s_fc_rec = r_fc_rec.run()
            self.assertEqual(len(eco_fc.submitted_forecasts), 1)
            self.assertEqual(len(eco_fc.submitted_comments), 1)
            self.assertEqual(s_fc_rec["submitted"], 1)
            self.assertEqual(s_fc_rec["errors"], 0)
            self.assertTrue(r_fc_rec.last_run_complete)
            self.assertEqual(
                ForecastLedger(led_fc, hmac_key="unit-test-hmac-secret").get_status(90101, mode="live-tournament"),
                "submitted",
            )

    def test_mc_options_permutation_alignment_and_ambiguous_existing_attachment(self) -> None:
        """align MC probability lists by `options` label and halt on ambiguous existing attachment."""
        mc_only_post = json.loads(json.dumps(_sample_4_type_api_posts()["results"][1]))
        mc_page = {"results": [mc_only_post], "next": None}

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) Options & probabilities BOTH reversed -> same meaning -> ACCEPTED (1+1)
            orig_opts = list(mc_only_post["question"]["options"])
            rev_opts = list(reversed(orig_opts))

            def _mc_both_reversed(post_id: int, fc_entry: dict) -> dict:
                cat_map = fc_entry["probability_yes_per_category"]
                return {
                    "id": 99101,
                    "on_post": post_id,
                    "is_private": True,
                    "author_id": 4242,
                    "included_forecast": {
                        "start_time": "2026-12-13T12:00:00Z",
                        "question_type": "multiple_choice",
                        "options": rev_opts,
                        "probability_yes_per_category": [float(cat_map[o]) for o in rev_opts],
                    },
                }

            led_ok = Path(tmpdir) / "mc_perm_ok.sqlite3"
            eco_ok = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[mc_page],
                custom_comment_response=_mc_both_reversed,
            )
            r_ok = self._build_runner(eco_ok, led_ok, stream=io.StringIO())
            s_ok = r_ok.run()
            self.assertEqual(len(eco_ok.submitted_forecasts), 1)
            self.assertEqual(len(eco_ok.submitted_comments), 1)
            self.assertEqual(s_ok["submitted"], 1)
            self.assertEqual(s_ok["errors"], 0)
            self.assertTrue(r_ok.last_run_complete)

            # 2) ONLY options reversed (["C","B","A"] with un-reordered [0.55,0.275,0.175]) -> different meaning -> REJECTED!
            #    AND on re-run when that existing private comment appears in GET /api/comments/, halt with 0 duplicate comment POSTs!
            stored_bad_comments: list[dict] = []

            def _mc_only_options_reversed(post_id: int, fc_entry: dict) -> dict:
                cat_map = fc_entry["probability_yes_per_category"]
                orig_probs = [float(cat_map[o]) for o in orig_opts]
                cm = {
                    "id": 99102,
                    "on_post": post_id,
                    "is_private": True,
                    "author_id": 4242,
                    "included_forecast": {
                        "start_time": "2026-12-13T12:00:00Z",
                        "question_type": "multiple_choice",
                        "options": rev_opts,
                        "probability_yes_per_category": orig_probs,
                    },
                }
                stored_bad_comments.append(cm)
                return cm

            led_bad = Path(tmpdir) / "mc_perm_bad.sqlite3"
            eco_bad = _MockEcosystem(
                credits_sequence=[80.0],
                posts_pages=[mc_page],
                custom_comment_response=_mc_only_options_reversed,
            )
            r_bad1 = self._build_runner(eco_bad, led_bad, stream=io.StringIO())
            s_bad1 = r_bad1.run()
            self.assertEqual(len(eco_bad.submitted_forecasts), 1)
            self.assertEqual(len(eco_bad.submitted_comments), 1)
            self.assertEqual(s_bad1["submitted"], 0)
            self.assertEqual(s_bad1["errors"], 1)
            self.assertEqual(
                ForecastLedger(led_bad, hmac_key="unit-test-hmac-secret").get_status(90102, mode="live-tournament"),
                "forecast_posted",
            )

            # Re-run with the ambiguous existing attachment present -> MUST halt with 0 duplicate comment POSTs!
            eco_bad.get_posts_calls = 0
            eco_bad.comments_pages_by_post = {91002: [{"results": list(stored_bad_comments), "next": None}]}
            r_bad2 = self._build_runner(eco_bad, led_bad, stream=io.StringIO())
            s_bad2 = r_bad2.run()
            self.assertEqual(len(eco_bad.submitted_forecasts), 1)
            self.assertEqual(len(eco_bad.submitted_comments), 1)  # ZERO duplicate comment POSTs!
            self.assertEqual(s_bad2["submitted"], 0)
            self.assertEqual(s_bad2["errors"], 1)
            self.assertFalse(r_bad2.last_run_complete)

    def test_two_question_recovery_halts_all_remaining_writes_on_404_or_20page_truncation(self) -> None:
        """404 or >20-page comment truncation on Q1 MUST halt all remaining writes (Q2 = 0 POSTs)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for scenario in ("404", "20pages"):
                led = Path(tmpdir) / f"fixture_halt_{scenario}.sqlite3"
                # Seed 2 questions with forecast 201 + comment 503 -> both `forecast_posted`
                two_posts = {
                    "results": json.loads(
                        json.dumps(
                            _sample_4_type_api_posts(
                                tournament_slug="bot-testing-area", tournament_id=32977
                            )["results"][:2]
                        )
                    ),
                    "next": None,
                }
                eco = _MockEcosystem(
                    credits_sequence=[80.0],
                    posts_pages=[two_posts],
                    comment_status_sequence=[503, 503],
                )
                r1 = self._build_runner(
                    eco, led, mode="bot-testing-area", tournament="32977", stream=io.StringIO()
                )
                r1.run()
                self.assertEqual(len(eco.submitted_forecasts), 2)
                self.assertEqual(len(eco.submitted_comments), 2)

                # Now re-run with comment POST restored (201), but Q1 (post 91001) GET /api/comments/ ambiguous!
                eco.comment_status_sequence = []
                eco.get_posts_calls = 0
                if scenario == "404":
                    eco.comments_get_status_by_post = {91001: 404, 91002: 200}
                    eco.comments_pages_by_post = {91002: [{"results": [], "next": None}]}
                else:
                    eco.comments_get_status_by_post = {91001: 200, 91002: 200}
                    eco.comments_pages_by_post = {
                        91001: [
                            {
                                "results": [],
                                "next": f"https://www.metaculus.com/api/comments/?post=91001&is_private=true&page={i + 2}",
                            }
                            for i in range(25)
                        ],
                        91002: [{"results": [], "next": None}],
                    }

                r2 = self._build_runner(
                    eco, led, mode="bot-testing-area", tournament="32977", stream=io.StringIO()
                )
                s2 = r2.run()
                self.assertEqual(len(eco.submitted_forecasts), 2, f"{scenario}: 0 new forecast POSTs")
                self.assertEqual(len(eco.submitted_comments), 2, f"{scenario}: 0 comment POSTs on Q1 OR Q2")
                self.assertEqual(s2["submitted"], 0)
                self.assertEqual(s2["errors"], 1)
                self.assertFalse(r2.last_run_complete)

    def test_smoke_32977_freshness_first_recovery_priority_and_no_window_isolation(self) -> None:
        """#32977 keeps forecast_posted recovery #1, prefers <48h open_time for remaining types, marks old-only NO_WINDOW."""
        from datetime import datetime, timezone
        from futureeval.research import PublicEvidenceClient

        fixed_now = datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)
        base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]

        # Binary: Q1 old (90101, forecast_posted recovery!) + Q1b fresh (90201) -> MUST recover 90101, ignore 90201!
        p_bin_rec = json.loads(json.dumps(base_4[0]))
        p_bin_rec["question"]["open_time"] = "2026-05-01T00:00:00Z"  # old
        p_bin_rec["question"]["my_forecasts"] = {
            "latest": {"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]},
            "history": [{"start_time": 1765600001.0, "end_time": None, "author_id": 4242, "forecast_values": [0.42, 0.58]}],
        }
        p_bin_fresh = json.loads(json.dumps(base_4[0]))
        p_bin_fresh["id"] = 92001
        p_bin_fresh["question"]["id"] = 90201
        p_bin_fresh["question"]["post_id"] = 92001
        p_bin_fresh["question"]["open_time"] = "2026-05-05T10:00:00Z"  # fresh (3h old)

        # MC: old (90102) appears BEFORE fresh1 (90202) and fresh2 (90302) -> MUST pick fresh1 (90202) in existing order!
        p_mc_old = json.loads(json.dumps(base_4[1]))
        p_mc_old["question"]["open_time"] = "2026-05-03T13:00:00Z"  # exact 48h -> NO_WINDOW
        p_mc_fresh1 = json.loads(json.dumps(base_4[1]))
        p_mc_fresh1["id"] = 92002
        p_mc_fresh1["question"]["id"] = 90202
        p_mc_fresh1["question"]["post_id"] = 92002
        p_mc_fresh1["question"]["open_time"] = "2026-05-05T11:00:00Z"  # fresh #1
        p_mc_fresh2 = json.loads(json.dumps(base_4[1]))
        p_mc_fresh2["id"] = 93002
        p_mc_fresh2["question"]["id"] = 90302
        p_mc_fresh2["question"]["post_id"] = 93002
        p_mc_fresh2["question"]["open_time"] = "2026-05-05T12:00:00Z"  # fresh #2

        # Numeric: old-only (90103, 50h old) -> MUST record NO_WINDOW, 0 feed/market calls, skip outside_view_fn!
        p_num_old = json.loads(json.dumps(base_4[2]))
        p_num_old["question"]["open_time"] = "2026-05-03T11:00:00Z"  # 50h old

        # Discrete: fresh (90104, 1h old) -> VALID_WINDOW
        p_disc_fresh = json.loads(json.dumps(base_4[3]))
        p_disc_fresh["question"]["open_time"] = "2026-05-05T12:00:00Z"

        page = {
            "next": None,
            "results": [p_bin_fresh, p_bin_rec, p_mc_old, p_mc_fresh1, p_mc_fresh2, p_num_old, p_disc_fresh],
        }

        feed_calls_by_qid: list[str] = []
        ov_qids: list[int] = []

        def public_transport(method, url, headers, body, timeout):
            feed_calls_by_qid.append(url)
            return 200, json.dumps({"articles": []}).encode("utf-8"), {}

        def fake_ov(question: QuestionSpec, criteria: str) -> str:
            ov_qids.append(question.question_id)
            return "Fixed clock outside view"

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "smoke_fresh.sqlite3"
            led = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
            led.record_forecast_posted(
                question_id=90101,
                post_id=91001,
                mode="bot-testing-area",
                tournament="32977",
                forecast_http_status=201,
            )
            led.close()

            eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])
            or_client = OpenRouterClient(
                api_key="or-key",
                transport=eco.transport,
                max_429_retries=1,
                sleep_fn=lambda _: None,
            )
            stream = io.StringIO()
            runner = AutonomousBotRunner(
                mode="bot-testing-area",
                tournament="32977",
                metaculus_client=MetaculusBotClient(token="tok", transport=eco.transport),
                research_pipeline=DivergentResearchPipeline(
                    asknews_client=AskNewsClient(api_key="", transport=eco.transport),
                    public_sources=PublicEvidenceClient(transport=public_transport),
                    outside_view_fn=fake_ov,
                    enable_url_fetch=False,
                ),
                committee=MultiModelCommittee(or_client, models=DEFAULT_COMMITTEE_MODELS),
                ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                max_questions_per_run=4,
                telemetry_stream=stream,
                enable_market_lookup=False,
                now_fn=lambda: fixed_now,
            )
            summary = runner.run()
            self.assertEqual(set(json.loads(stream.getvalue().strip()).keys()), BLIND_TELEMETRY_ALLOWED_KEYS)
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(summary["submitted"], 4)
            self.assertTrue(runner.last_run_complete)
            self.assertEqual(runner.smoke_types_completed, set(SMOKE_REQUIRED_TYPES))

            # Recovery Q 90101 had 0 new forecast POST; new forecasts were MC fresh1 (90202), Num old (90103), Disc fresh (90104)
            submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
            self.assertEqual(submitted_qids, [90202, 90103, 90104])
            # Window status recorded cleanly without stdout leakage
            self.assertEqual(runner.smoke_window_status["multiple_choice"], "VALID_WINDOW")
            self.assertEqual(runner.smoke_window_status["numeric"], "NO_WINDOW")
            self.assertEqual(runner.smoke_window_status["discrete"], "VALID_WINDOW")
            self.assertEqual(runner.smoke_no_window_types, {"numeric"})
            self.assertIn(90103, runner.no_window_question_ids)
            # outside_view_fn ran ONLY on VALID_WINDOW questions (90202, 90104), skipped on NO_WINDOW (90103)
            self.assertEqual(ov_qids, [90202, 90104])

    def test_advancing_clock_refreshes_write_eligibility_on_page_receipt_and_pre_post(self) -> None:
        """Write eligibility uses fresh clock at page receipt, selection, and pre-POST, separate from run-start window."""
        from datetime import datetime, timezone

        # 1) Smoke #32977: page arrives after 90101 closes (both scheduled and actual_close_time) -> skip 90101, pick 90201 (4/4)
        for close_field in ("scheduled_close_time", "actual_close_time"):
            clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
            base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["question"]["actual_close_time"] = None
                p["actual_close_time"] = None

            p_exp = json.loads(json.dumps(base_4[0]))
            p_exp["question"][close_field] = "2026-05-05T13:00:01Z"
            p_exp[close_field] = "2026-05-05T13:00:01Z"

            p_alt = json.loads(json.dumps(base_4[0]))
            p_alt["id"] = 92001
            p_alt["question"]["id"] = 90201
            p_alt["question"]["post_id"] = 92001
            page = {"next": None, "results": [p_exp, p_alt, base_4[1], base_4[2], base_4[3]]}

            with tempfile.TemporaryDirectory() as tmpdir:
                ledger_path = Path(tmpdir) / f"smoke_{close_field}.sqlite3"
                eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])

                def advancing_mc_transport(method, url, headers, body, timeout):
                    if "/posts/?" in url:
                        clock["now"] = datetime(2026, 5, 5, 13, 0, 2, tzinfo=timezone.utc)
                    return eco.transport(method, url, headers, body, timeout)

                runner = AutonomousBotRunner(
                    mode="bot-testing-area",
                    tournament="32977",
                    metaculus_client=MetaculusBotClient(token="tok", transport=advancing_mc_transport),
                    research_pipeline=DivergentResearchPipeline(
                        asknews_client=AskNewsClient(api_key="", transport=eco.transport),
                        enable_url_fetch=False,
                    ),
                    committee=MultiModelCommittee(
                        OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                        models=DEFAULT_COMMITTEE_MODELS,
                    ),
                    ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                    max_questions_per_run=4,
                    telemetry_stream=io.StringIO(),
                    enable_market_lookup=False,
                    now_fn=lambda: clock["now"],
                )
                summary = runner.run()
                submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
                self.assertEqual(summary["errors"], 0, close_field)
                self.assertEqual(summary["submitted"], 4, close_field)
                self.assertTrue(runner.last_run_complete, close_field)
                self.assertNotIn(90101, submitted_qids, close_field)
                self.assertIn(90201, submitted_qids, close_field)
                chk = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
                self.assertIsNone(chk.get_status(90101, mode="bot-testing-area"), close_field)
                chk.close()

        # 2) Live-tournament: 90101 is open at page receipt, closes (actual_close_time) during inference -> skip POST, no reserve;
        #    90102 arrives after close on page receipt -> skip; 90103 stays open -> submitted cleanly.
        clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
        base_4 = _sample_4_type_api_posts(tournament_slug="spring-2027-ai", tournament_id=99999)["results"]
        for p in base_4:
            p["question"]["open_time"] = "2026-05-05T11:00:00Z"
            p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
            p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
            p["question"]["actual_close_time"] = None
            p["actual_close_time"] = None
        base_4[0]["question"]["actual_close_time"] = "2026-05-05T13:00:05Z"
        base_4[0]["actual_close_time"] = "2026-05-05T13:00:05Z"
        base_4[1]["question"]["scheduled_close_time"] = "2026-05-05T13:00:01Z"
        base_4[1]["scheduled_close_time"] = "2026-05-05T13:00:01Z"
        page = {"next": None, "results": [base_4[0], base_4[1], base_4[2]]}

        with tempfile.TemporaryDirectory() as tmpdir:
            ledger_path = Path(tmpdir) / "live_clock.sqlite3"
            eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])

            def live_mc_transport(method, url, headers, body, timeout):
                if "/posts/?" in url:
                    clock["now"] = datetime(2026, 5, 5, 13, 0, 2, tzinfo=timezone.utc)
                return eco.transport(method, url, headers, body, timeout)

            def live_or_transport(method, url, headers, body, timeout):
                res = eco.transport(method, url, headers, body, timeout)
                if "/chat/completions" in url and clock["now"] < datetime(2026, 5, 5, 13, 0, 6, tzinfo=timezone.utc):
                    clock["now"] = datetime(2026, 5, 5, 13, 0, 6, tzinfo=timezone.utc)
                return res

            runner = AutonomousBotRunner(
                mode="live-tournament",
                tournament="99999",
                metaculus_client=MetaculusBotClient(token="tok", transport=live_mc_transport),
                research_pipeline=DivergentResearchPipeline(
                    asknews_client=AskNewsClient(api_key="", transport=eco.transport),
                    enable_url_fetch=False,
                ),
                committee=MultiModelCommittee(
                    OpenRouterClient(api_key="or-key", transport=live_or_transport, max_429_retries=1, sleep_fn=lambda _: None),
                    models=DEFAULT_COMMITTEE_MODELS,
                ),
                ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                max_questions_per_run=4,
                telemetry_stream=io.StringIO(),
                enable_market_lookup=False,
                now_fn=lambda: clock["now"],
            )
            summary = runner.run()
            submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(submitted_qids, [90103])
            chk = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
            self.assertIsNone(chk.get_status(90101, mode="live-tournament"))
            self.assertIsNone(chk.get_status(90102, mode="live-tournament"))
            self.assertEqual(chk.get_status(90103, mode="live-tournament"), "submitted")
            chk.close()

    def test_expiry_during_reservation_and_detail_lookup_closure_never_post(self) -> None:
        """Expiry during payload/reservation releases unsent reservation; detail closure/tightened bounds drop candidate."""
        from datetime import datetime, timezone

        # 1) Expiry during SQLite reservation across both modes and both endpoints (two-phase & atomic)
        for mode, tourney in (("bot-testing-area", "32977"), ("live-tournament", "99999")):
            for use_atomic in (False, True):
                for close_field in ("scheduled_close_time", "actual_close_time"):
                    clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
                    slug = "bot-testing-area" if mode == "bot-testing-area" else "spring-2027-ai"
                    base_4 = _sample_4_type_api_posts(tournament_slug=slug, tournament_id=int(tourney))["results"]
                    for p in base_4:
                        p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                        p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                        p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                        p["question"]["actual_close_time"] = None
                        p["actual_close_time"] = None
                    base_4[0]["question"][close_field] = "2026-05-05T13:00:01Z"
                    base_4[0][close_field] = "2026-05-05T13:00:01Z"
                    page = {"next": None, "results": base_4}
                    with tempfile.TemporaryDirectory() as tmpdir:
                        ledger_path = Path(tmpdir) / "res_exp.sqlite3"
                        eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])
                        led = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
                        orig_rec = led.record_forecast

                        def advancing_rec(*args, **kwargs):
                            out = orig_rec(*args, **kwargs)
                            if kwargs.get("question_id") == 90101 and kwargs.get("status") == "reserved":
                                clock["now"] = datetime(2026, 5, 5, 13, 0, 2, tzinfo=timezone.utc)
                            return out

                        led.record_forecast = advancing_rec  # type: ignore[method-assign]
                        runner = AutonomousBotRunner(
                            mode=mode,
                            tournament=tourney,
                            metaculus_client=MetaculusBotClient(token="tok", transport=eco.transport),
                            research_pipeline=DivergentResearchPipeline(
                                asknews_client=AskNewsClient(api_key="", transport=eco.transport),
                                enable_url_fetch=False,
                            ),
                            committee=MultiModelCommittee(
                                OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                                models=DEFAULT_COMMITTEE_MODELS,
                            ),
                            ledger=led,
                            max_questions_per_run=4,
                            use_atomic_endpoint=use_atomic,
                            telemetry_stream=io.StringIO(),
                            enable_market_lookup=False,
                            now_fn=lambda: clock["now"],
                        )
                        summary = runner.run()
                        submitted_qids = (
                            [p["forecasts"][0]["question"] for p in eco.atomic_submissions]
                            if use_atomic
                            else [fc[0]["question"] for fc in eco.submitted_forecasts]
                        )
                        ctx = (mode, use_atomic, close_field)
                        self.assertEqual(summary["errors"], 0, ctx)
                        self.assertNotIn(90101, submitted_qids, ctx)
                        self.assertEqual(len(submitted_qids), 3, ctx)
                        chk = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
                        self.assertIsNone(chk.get_status(90101, mode=mode), ctx)
                        chk.close()
                        if mode == "bot-testing-area":
                            self.assertFalse(runner.last_run_complete, ctx)

        # 2) Detail lookup returning closed status or tightened actual_close_time drops 90101 before selection (4/4 in smoke)
        for mode, tourney in (("bot-testing-area", "32977"), ("live-tournament", "99999")):
            clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
            slug = "bot-testing-area" if mode == "bot-testing-area" else "spring-2027-ai"
            base_4 = _sample_4_type_api_posts(tournament_slug=slug, tournament_id=int(tourney))["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["question"]["actual_close_time"] = None
                p["actual_close_time"] = None
            p_closed = json.loads(json.dumps(base_4[0]))
            p_closed["question"]["my_forecasts"] = None  # force detail lookup
            p_alt = json.loads(json.dumps(base_4[0]))
            p_alt["id"] = 92001
            p_alt["question"]["id"] = 90201
            p_alt["question"]["post_id"] = 92001
            page = {"next": None, "results": [p_closed, p_alt, base_4[1], base_4[2], base_4[3]]}
            with tempfile.TemporaryDirectory() as tmpdir:
                ledger_path = Path(tmpdir) / "detail_closed.sqlite3"
                eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])

                def detail_transport(method, url, headers, body, timeout):
                    if method == "GET" and url.endswith(f"/posts/{p_closed['id']}/"):
                        clock["now"] = datetime(2026, 5, 5, 13, 0, 2, tzinfo=timezone.utc)
                        detail = {
                            "id": p_closed["id"],
                            "status": "closed",
                            "question": {
                                "id": 90101,
                                "status": "closed",
                                "actual_close_time": "2026-05-05T13:00:01Z",
                                "my_forecasts": {"latest": None, "history": []},
                            },
                        }
                        return 200, json.dumps(detail).encode("utf-8"), {}
                    return eco.transport(method, url, headers, body, timeout)

                runner = AutonomousBotRunner(
                    mode=mode,
                    tournament=tourney,
                    metaculus_client=MetaculusBotClient(token="tok", transport=detail_transport),
                    research_pipeline=DivergentResearchPipeline(
                        asknews_client=AskNewsClient(api_key="", transport=eco.transport),
                        enable_url_fetch=False,
                    ),
                    committee=MultiModelCommittee(
                        OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                        models=DEFAULT_COMMITTEE_MODELS,
                    ),
                    ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                    max_questions_per_run=4,
                    telemetry_stream=io.StringIO(),
                    enable_market_lookup=False,
                    now_fn=lambda: clock["now"],
                )
                summary = runner.run()
                submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
                self.assertEqual(summary["errors"], 0, mode)
                self.assertEqual(summary["submitted"], 4, mode)
                self.assertTrue(runner.last_run_complete, mode)
                self.assertNotIn(90101, submitted_qids, mode)
                self.assertIn(90201, submitted_qids, mode)
                chk = ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret")
                self.assertIsNone(chk.get_status(90101, mode=mode), mode)
                chk.close()

    def test_pagination_rejection_persists_and_strictest_post_question_bounds_win(self) -> None:
        """Rejected IDs stay excluded across pages (zero repeat lookups); stricter post/question bounds win at both levels."""
        from datetime import datetime, timezone

        # 1) Page 1 rejects 90101 via detail closure; page 2 repeats 90101 as open (empty or None forecasts) -> 1 lookup, 0 POST
        for page2_mf in ({"latest": None, "history": []}, None):
            clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
            base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["question"]["actual_close_time"] = None
                p["actual_close_time"] = None
            p1_item = json.loads(json.dumps(base_4[0]))
            p1_item["question"]["my_forecasts"] = None
            p2_dup = json.loads(json.dumps(base_4[0]))
            p2_dup["question"]["my_forecasts"] = page2_mf
            p_alt = json.loads(json.dumps(base_4[0]))
            p_alt["id"] = 92001
            p_alt["question"]["id"] = 90201
            p_alt["question"]["post_id"] = 92001
            pages = [
                {"next": "https://www.metaculus.com/api/posts/?offset=1", "results": [p1_item]},
                {"next": None, "results": [p2_dup, p_alt, base_4[1], base_4[2], base_4[3]]},
            ]
            detail_calls = 0
            with tempfile.TemporaryDirectory() as tmpdir:
                ledger_path = Path(tmpdir) / "pag_rej.sqlite3"
                eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=pages)

                def transport(method, url, headers, body, timeout):
                    nonlocal detail_calls
                    if method == "GET" and url.endswith(f"/posts/{p1_item['id']}/"):
                        detail_calls += 1
                        return 200, json.dumps({
                            "id": p1_item["id"],
                            "status": "closed",
                            "question": {"id": 90101, "status": "open", "my_forecasts": {"latest": None, "history": []}},
                        }).encode("utf-8"), {}
                    return eco.transport(method, url, headers, body, timeout)

                runner = AutonomousBotRunner(
                    mode="bot-testing-area",
                    tournament="32977",
                    metaculus_client=MetaculusBotClient(token="tok", transport=transport),
                    research_pipeline=DivergentResearchPipeline(asknews_client=AskNewsClient(api_key=""), enable_url_fetch=False),
                    committee=MultiModelCommittee(
                        OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                        models=DEFAULT_COMMITTEE_MODELS,
                    ),
                    ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                    max_questions_per_run=4,
                    telemetry_stream=io.StringIO(),
                    enable_market_lookup=False,
                    now_fn=lambda: clock["now"],
                )
                summary = runner.run()
                self.assertEqual(detail_calls, 1, page2_mf)
                self.assertEqual(summary["errors"], 0, page2_mf)
                self.assertEqual(summary["submitted"], 4, page2_mf)
                submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
                self.assertNotIn(90101, submitted_qids, page2_mf)
                self.assertIn(90201, submitted_qids, page2_mf)

        # 2) Detail lookup where stricter post-level bound conflicts with looser nested question-level bound -> drop 90101
        cases = [
            ("actual_close_time", "2026-05-05T13:00:01Z", "2026-06-01T00:00:00Z"),
            ("scheduled_close_time", "2026-05-05T13:00:01Z", "2026-06-01T00:00:00Z"),
            ("open_time", "2026-05-05T14:00:00Z", "2026-05-05T11:00:00Z"),
        ]
        for field, post_val, q_val in cases:
            clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
            base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["question"]["actual_close_time"] = None
                p["actual_close_time"] = None
            p_chk = json.loads(json.dumps(base_4[0]))
            p_chk["question"]["my_forecasts"] = None
            p_alt = json.loads(json.dumps(base_4[0]))
            p_alt["id"] = 92001
            p_alt["question"]["id"] = 90201
            p_alt["question"]["post_id"] = 92001
            page = {"next": None, "results": [p_chk, p_alt, base_4[1], base_4[2], base_4[3]]}
            with tempfile.TemporaryDirectory() as tmpdir:
                ledger_path = Path(tmpdir) / f"bound_{field}.sqlite3"
                eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=[page])

                def transport(method, url, headers, body, timeout):
                    if method == "GET" and url.endswith(f"/posts/{p_chk['id']}/"):
                        clock["now"] = datetime(2026, 5, 5, 13, 0, 2, tzinfo=timezone.utc)
                        return 200, json.dumps({
                            "id": p_chk["id"],
                            "status": "open",
                            field: post_val,
                            "question": {
                                "id": 90101,
                                "status": "open",
                                field: q_val,
                                "my_forecasts": {"latest": None, "history": []},
                            },
                        }).encode("utf-8"), {}
                    return eco.transport(method, url, headers, body, timeout)

                runner = AutonomousBotRunner(
                    mode="bot-testing-area",
                    tournament="32977",
                    metaculus_client=MetaculusBotClient(token="tok", transport=transport),
                    research_pipeline=DivergentResearchPipeline(asknews_client=AskNewsClient(api_key=""), enable_url_fetch=False),
                    committee=MultiModelCommittee(
                        OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                        models=DEFAULT_COMMITTEE_MODELS,
                    ),
                    ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                    max_questions_per_run=4,
                    telemetry_stream=io.StringIO(),
                    enable_market_lookup=False,
                    now_fn=lambda: clock["now"],
                )
                summary = runner.run()
                self.assertEqual(summary["errors"], 0, field)
                self.assertEqual(summary["submitted"], 4, field)
                submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
                self.assertNotIn(90101, submitted_qids, field)
                self.assertIn(90201, submitted_qids, field)

    def test_inconclusive_detail_preserved_on_duplicate_and_utc_overflow_isolated(self) -> None:
        """Duplicate list entry cannot clear unknown (`None`) forecast status; UTC OverflowError rejects only that ID."""
        from datetime import datetime, timezone

        # 1) Page 1 detail returns 503 or {}; page 2 repeats 90101 with empty my_forecasts -> MUST stay None, 0 POST
        for detail_resp in ((503, b"{}"), (200, None)):
            clock = {"now": datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)}
            base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["question"]["actual_close_time"] = None
                p["actual_close_time"] = None
            p1_unk = json.loads(json.dumps(base_4[0]))
            p1_unk["question"]["my_forecasts"] = None
            p2_empty = json.loads(json.dumps(base_4[0]))
            p2_empty["question"]["my_forecasts"] = {"latest": None, "history": []}
            pages = [
                {"next": "https://www.metaculus.com/api/posts/?offset=1", "results": [p1_unk]},
                {"next": None, "results": [p2_empty, base_4[1], base_4[2], base_4[3]]},
            ]
            with tempfile.TemporaryDirectory() as tmpdir:
                ledger_path = Path(tmpdir) / f"unk_{detail_resp[0]}.sqlite3"
                eco = _MockEcosystem(credits_sequence=[90.0], posts_pages=pages)

                def transport(method, url, headers, body, timeout):
                    if method == "GET" and url.endswith(f"/posts/{p1_unk['id']}/"):
                        if detail_resp[0] == 503:
                            return 503, b"{}", {}
                        return 200, json.dumps({
                            "id": p1_unk["id"],
                            "status": "open",
                            "question": {"id": 90101, "status": "open", "my_forecasts": {}},
                        }).encode("utf-8"), {}
                    return eco.transport(method, url, headers, body, timeout)

                runner = AutonomousBotRunner(
                    mode="bot-testing-area",
                    tournament="32977",
                    metaculus_client=MetaculusBotClient(token="tok", transport=transport),
                    research_pipeline=DivergentResearchPipeline(asknews_client=AskNewsClient(api_key=""), enable_url_fetch=False),
                    committee=MultiModelCommittee(
                        OpenRouterClient(api_key="or-key", transport=eco.transport, max_429_retries=1, sleep_fn=lambda _: None),
                        models=DEFAULT_COMMITTEE_MODELS,
                    ),
                    ledger=ForecastLedger(ledger_path, hmac_key="unit-test-hmac-secret"),
                    max_questions_per_run=4,
                    telemetry_stream=io.StringIO(),
                    enable_market_lookup=False,
                    now_fn=lambda: clock["now"],
                )
                summary = runner.run()
                submitted_qids = [fc[0]["question"] for fc in eco.submitted_forecasts]
                self.assertNotIn(90101, submitted_qids, detail_resp[0])
                self.assertEqual(summary["errors"], 1, detail_resp[0])
                self.assertFalse(runner.last_run_complete, detail_resp[0])

        # 2) Post-level UTC OverflowError on list or detail drops only 90101, preserving 90102
        for stage in ("list", "detail"):
            fixed_now = datetime(2026, 5, 5, 13, 0, 0, tzinfo=timezone.utc)
            base_4 = _sample_4_type_api_posts(tournament_slug="bot-testing-area", tournament_id=32977)["results"]
            for p in base_4:
                p["question"]["open_time"] = "2026-05-05T11:00:00Z"
                p["question"]["scheduled_close_time"] = "2026-06-01T00:00:00Z"
                p["scheduled_close_time"] = "2026-06-01T00:00:00Z"
            p_bad = json.loads(json.dumps(base_4[0]))
            if stage == "list":
                p_bad["open_time"] = "0001-01-01T00:00:00+09:00"
            else:
                p_bad["question"]["my_forecasts"] = None
            eco = _MockEcosystem(posts_pages=[{"next": None, "results": [p_bad, base_4[1]]}])

            def transport(method, url, headers, body, timeout):
                if stage == "detail" and method == "GET" and url.endswith(f"/posts/{p_bad['id']}/"):
                    return 200, json.dumps({
                        "id": p_bad["id"],
                        "status": "open",
                        "open_time": "0001-01-01T00:00:00+09:00",
                        "question": {"id": 90101, "status": "open", "my_forecasts": {"latest": None, "history": []}},
                    }).encode("utf-8"), {}
                return eco.transport(method, url, headers, body, timeout)

            mc = MetaculusBotClient(token="tok", transport=transport)
            envs = mc.fetch_open_questions("32977", now_fn=lambda: fixed_now)
            self.assertEqual([e.question.question_id for e in envs], [90102], stage)


if __name__ == "__main__":
    unittest.main()
