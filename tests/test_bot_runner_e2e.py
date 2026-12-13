"""Comprehensive Mock-Transport E2E & Regression Tests (C1, C2, H2, M1, M2, Blind Firewall)."""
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
        custom_comment_response: dict | None = None,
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
        self.custom_comment_response = custom_comment_response
        self.submitted_forecasts: list[list[dict]] = []
        self.submitted_comments: list[dict] = []
        self.atomic_submissions: list[dict] = []
        self.get_posts_calls: int = 0
        self.openrouter_calls: int = 0
        self.key_calls: int = 0
        self._post_to_qid: dict[int, int] = {91001: 90101, 91002: 90102, 91003: 90103, 91004: 90104}

    def _next_credit(self) -> object:
        val = self.credits_sequence[min(self.credits_idx, len(self.credits_sequence) - 1)]
        if self.credits_idx < len(self.credits_sequence) - 1:
            self.credits_idx += 1
        return val

    def transport(self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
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
            return 200, json.dumps(payload).encode("utf-8"), {"content-type": "application/json"}

        if "metaculus.com/api/posts/" in url and method == "GET":
            tail = url.rstrip("/").rsplit("/", 1)[-1]
            if tail.isdigit() and int(tail) in self.post_detail_by_id:
                return 200, json.dumps(self.post_detail_by_id[int(tail)]).encode("utf-8"), {"content-type": "application/json"}
            return 404, b'{"detail":"not found"}', {"content-type": "application/json"}

        if "metaculus.com/api/comments/?" in url and method == "GET":
            import urllib.parse as _up

            qs = _up.parse_qs(_up.urlparse(url).query)
            pid = int(qs.get("post", ["0"])[0])
            items = self.existing_comments_by_post.get(pid, [])
            return 200, json.dumps({"results": items}).encode("utf-8"), {"content-type": "application/json"}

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
            return 201, b'{"ok": true}', {"content-type": "application/json"}

        if "metaculus.com/api/comments/create/" in url and method == "POST":
            payload = json.loads(body.decode("utf-8"))
            self.submitted_comments.append(payload)
            st = self.comment_status_sequence.pop(0) if self.comment_status_sequence else 201
            if st != 201:
                return st, b'{"detail":"upstream unavailable"}', {"content-type": "application/json"}
            if self.custom_comment_response is not None:
                return 201, json.dumps(self.custom_comment_response).encode("utf-8"), {"content-type": "application/json"}
            on_post = int(payload["on_post"])
            qid = self._post_to_qid.get(on_post, 90101)
            resp_obj = {
                "id": 555 + len(self.submitted_comments),
                "on_post": on_post,
                "is_private": True,
                "included_forecast": (
                    {"id": 900 + len(self.submitted_comments), "question_id": qid}
                    if self.comment_attached
                    else None
                ),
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

            # C1: SQLite ledger MUST NOT contain plaintext question IDs or post IDs!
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

    def test_c1_two_phase_comment_503_never_duplicates_forecast_and_recovers_comment(self) -> None:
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

    def test_c1_json_ledger_hashes_ids_and_optional_atomic_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_ledger = Path(tmpdir) / "ledger.json"
            eco = _MockEcosystem(credits_sequence=[50.0])
            r1 = self._build_runner(eco, json_ledger, stream=io.StringIO(), use_atomic=True)
            res1 = r1.run()
            self.assertEqual(res1["submitted"], 4)
            # C1 regression: atomic endpoint counts single HTTP 201 ONCE per question (4, NOT 8!)
            self.assertEqual(res1["http_200"], 4)
            self.assertEqual(len(eco.atomic_submissions), 4)

            ledger_text = json_ledger.read_text(encoding="utf-8")
            for forbidden in ("90101", "90102", "91001", "0.58", "SECRET_PREMORTEM", "continuous_cdf"):
                self.assertNotIn(forbidden, ledger_text)

    def test_c2_balance_api_error_and_unknown_balance_halt_immediately(self) -> None:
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

    def test_h2_ban_override_target_verification_and_paginated_4type_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            eco = _MockEcosystem(credits_sequence=[90.0])
            runner = self._build_runner(
                eco, Path(tmpdir) / "smoke.sqlite3", mode="bot-testing-area", tournament="32977", stream=io.StringIO()
            )
            # H2: questions_override MUST raise ValueError in write modes
            envs = [OpenQuestionEnvelope.from_api_post(p) for p in _sample_4_type_api_posts()["results"]]
            with self.assertRaises(ValueError):
                runner.run(questions_override=[e for e in envs if e is not None])

            # H2: Strict target filtering rejects wrong project, resolved status, past close, non-empty my_forecasts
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

            # H2: Missing comment attachment (`included_forecast: null`) MUST fail submission!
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

    def test_m1_m2_strict_zero_network_dry_run_and_corrupt_ledger_containment(self) -> None:
        self.assertEqual(build_arg_parser().parse_args([]).mode, "dry-run")
        self.assertEqual(validate_mode_and_tournament("bot-testing-area", None), "32977")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("bot-testing-area", "minibench")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", None)

        with tempfile.TemporaryDirectory() as tmpdir:
            prod_ledger = Path(tmpdir) / "prod_ledger.json"
            eco = _MockEcosystem(credits_sequence=[90.0])
            # M2: Dry-run with fixture makes ZERO OpenRouter/key/Metaculus calls & NEVER writes prod_ledger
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

            # M1: Corrupt JSON ledger caught cleanly inside runner without raw traceback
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

            # M2 + M1 CLI dry-run with env keys set makes 0 network calls and exits 0
            with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "fake-key", "METACULUS_TOKEN": "fake-tok"}):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = bot_main(["--mode", "dry-run"])
                self.assertEqual(rc, 0)
                parsed_out = json.loads(buf.getvalue().strip())
                self.assertEqual(set(parsed_out.keys()), BLIND_TELEMETRY_ALLOWED_KEYS)

            # M1: CLI invalid config emits fixed opaque error code (no raw message/traceback)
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
                b'{"id":1,"on_post":2,"is_private":true,"included_forecast":{"id":1,"question_id":1}}',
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

    def test_c1_comment_503_recovers_even_when_server_returns_populated_my_forecasts_and_keyed_hmac(self) -> None:
        """C1 regression: populated server my_forecasts on re-run MUST NOT block forecast_posted comment recovery."""
        import hashlib
        import warnings as _warnings

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1) live-tournament: Run 1 forecast 201 + comment 503; Run 2 server returns populated my_forecasts
            ledger_live = Path(tmpdir) / "live_pop.sqlite3"
            page_empty = {"next": None, "results": [_sample_4_type_api_posts()["results"][0]]}
            page_populated = json.loads(json.dumps(page_empty))
            page_populated["results"][0]["question"]["my_forecasts"] = {
                "latest": {"id": 777, "probability_yes": 0.58},
                "history": [{"id": 777, "start_time": 1700000000}],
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
                "latest": {"id": 888},
                "history": [{"id": 888}],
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
                    91001: [{"id": 999, "on_post": 91001, "is_private": True, "included_forecast": {"id": 1, "question_id": 90101}}]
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

    def test_c2_mid_run_3rd_and_4th_key_check_503_immediately_aborts_run(self) -> None:
        """C2 regression: 3rd or 4th mid-run /key 503 MUST NOT be swallowed; aborts entire run with exit!=0."""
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

    def test_h1_h2_m1_l1_target_conflict_unknown_mf_bad_comment_cli_stderr_and_timeout(self) -> None:
        """Regressions for H1 live-32977 ban, H2 ID conflicts/unknown my_forecasts/comment response, M1 CLI stderr, L1 timeout."""
        # H1: live-tournament MUST reject 32977 and bot-testing-area
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", "32977")
        with self.assertRaises(ValueError):
            validate_mode_and_tournament("live-tournament", "bot-testing-area")

        # H2: Reject numeric ID conflict with testing slug, category-only match, and conflicting top-level ID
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
            # H2: Missing / None / {} my_forecasts refused when per-question lookup cannot confirm empty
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

            # H2: When authenticated per-question lookup confirms latest=None & history=[], forecasting proceeds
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

            # H2: Bad comment HTTP 201 responses (missing is_private, wrong on_post, wrong question_id) rejected!
            bad_comment_responses = (
                {"id": 10, "on_post": 91001, "included_forecast": {"id": 1, "question_id": 90101}},  # missing is_private
                {"id": 11, "on_post": 99999, "is_private": True, "included_forecast": {"id": 1, "question_id": 90101}},  # wrong on_post
                {"id": 12, "on_post": 91001, "is_private": True, "included_forecast": {"id": 1, "question_id": 99999}},  # wrong question_id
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

            # L1: Wall-clock timeout stopping live run early MUST set last_run_complete=False (non-zero exit)
            eco_to = _MockEcosystem(credits_sequence=[80.0], posts_pages=[single_page])
            r_to = self._build_runner(
                eco_to, Path(tmpdir) / "timeout.sqlite3", run_timeout_seconds=10.0, stream=io.StringIO()
            )
            s_to = r_to.run()
            self.assertEqual(s_to["attempted"], 0)
            self.assertFalse(r_to.last_run_complete)

        # M1: Invalid CLI --mode emits ONLY ERR_INVALID_CONFIG on stdout, ZERO bytes on stderr, exit 2
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with mock.patch("sys.stdout", buf_out), mock.patch("sys.stderr", buf_err):
            rc_bad_mode = bot_main(["--mode", "SUPER_SECRET_INVALID_MODE"])
        self.assertEqual(rc_bad_mode, 2)
        self.assertEqual(buf_err.getvalue(), "")
        self.assertEqual(json.loads(buf_out.getvalue().strip()), {"error_code": "ERR_INVALID_CONFIG"})
        self.assertNotIn("SUPER_SECRET_INVALID_MODE", buf_out.getvalue())


if __name__ == "__main__":
    unittest.main()
