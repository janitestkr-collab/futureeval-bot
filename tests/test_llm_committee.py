"""Unit tests for OpenRouter fail-closed budget guard, recursive Exa block, 429 fallback & Committee."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.calibration import PlattModel
from futureeval.llm_committee import (
    DEFAULT_COMMITTEE_MODELS,
    BudgetExhaustedError,
    CommitteeModelSpec,
    MultiModelCommittee,
    OpenRouterClient,
    assert_no_exa_in_request,
    validate_openrouter_request_payload,
)
from futureeval.models import QuestionSpec, ScalingSpec
from futureeval.payloads import build_forecast_payload
from futureeval.research import EvidenceBriefing


def _make_briefing(qid: int) -> EvidenceBriefing:
    return EvidenceBriefing(
        question_id=qid,
        lens1_news_and_primary="LENS_ONE_NEWS_MARKER: Recent official release shows steady trajectory.",
        lens2_outside_view="LENS_TWO_OUTSIDE_MARKER: Historical base rate across 20 cycles is 40%.",
        independent_briefing_built_at_utc="2026-12-13T10:00:00+00:00",
        built_before_market_anchor=True,
    )


class TestLLMCommittee(unittest.TestCase):
    def test_h3_recursive_exa_block_override_protection_and_default_web_off(self) -> None:
        # Direct Exa & nested tools[].parameters.engine="exa" & unprotected overrides MUST all fail
        with self.assertRaises(ValueError):
            assert_no_exa_in_request("openai/gpt-5.2", plugins=[{"id": "web", "engine": "exa"}])
        with self.assertRaises(ValueError):
            assert_no_exa_in_request("google/gemini-2.5-pro", tools=[{"type": "openrouter:web_search", "engine": "exa"}])
        with self.assertRaises(ValueError):
            assert_no_exa_in_request(
                "openai/gpt-5.2",
                tools=[{"type": "function", "parameters": {"engine": "exa"}}],
            )
        with self.assertRaises(ValueError):
            assert_no_exa_in_request("exa/search-model")
        with self.assertRaises(ValueError):
            assert_no_exa_in_request("openai/gpt-5.2", extra_body={"plugins": [{"id": "web"}]})
        with self.assertRaises(ValueError):
            validate_openrouter_request_payload(
                {"model": "openai/gpt-5.2", "messages": [], "plugins": [{"id": "web"}]},
                allow_online_search=True,
            )

        captured_bodies: list[dict] = []

        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 50.0}}).encode("utf-8"), {}
            if url.endswith("/chat/completions") and body is not None:
                captured_bodies.append(json.loads(body.decode("utf-8")))
                return (
                    200,
                    json.dumps({"choices": [{"message": {"content": "Native search summary"}}]}).encode("utf-8"),
                    {},
                )
            return 404, b"{}", {}

        # H3: Default OpenRouterClient disables web search until account Exa-exclusion is verified
        default_client = OpenRouterClient(api_key="or-key", transport=mock_transport, sleep_fn=lambda _: None)
        self.assertFalse(default_client.allow_online_search)
        with self.assertRaises(ValueError):
            default_client.chat_completion(
                "google/gemini-2.5-pro",
                [{"role": "user", "content": "Check base rate"}],
                enable_online=True,
            )
        with self.assertRaises(ValueError):
            default_client.chat_completion(
                "google/gemini-2.5-pro:online",
                [{"role": "user", "content": "Check base rate"}],
            )
        with self.assertRaises(ValueError):
            default_client.chat_completion(
                "openai/gpt-5.2",
                [{"role": "user", "content": "Check"}],
                extra_body={"plugins": [{"id": "web"}]},
            )
        self.assertEqual(len(captured_bodies), 0)

        # Explicit opt-in with allow_online_search=True pins engine="native" while still blocking Exa
        opted_in = OpenRouterClient(
            api_key="or-key",
            transport=mock_transport,
            sleep_fn=lambda _: None,
            allow_online_search=True,
        )
        out = opted_in.chat_completion(
            "google/gemini-2.5-pro",
            [{"role": "user", "content": "Check base rate"}],
            enable_online=True,
        )
        self.assertEqual(out, "Native search summary")
        self.assertEqual(captured_bodies[0]["model"], "google/gemini-2.5-pro:online")
        self.assertEqual(captured_bodies[0]["plugins"][0]["id"], "web")
        self.assertEqual(captured_bodies[0]["plugins"][0]["engine"], "native")

        # H3 regression: nested engine='exa' inside plugins[].max_results, bool max_results, or out-of-range blocked!
        with self.assertRaises(ValueError):
            opted_in.chat_completion(
                "google/gemini-2.5-pro",
                [{"role": "user", "content": "Check"}],
                enable_online=True,
                plugins=[{"id": "web", "engine": "native", "max_results": {"engine": "exa"}}],
            )
        with self.assertRaises(ValueError):
            validate_openrouter_request_payload(
                {
                    "model": "google/gemini-2.5-pro:online",
                    "messages": [],
                    "plugins": [{"id": "web", "engine": "native", "max_results": {"nested": ["exa"]}}],
                },
                allow_online_search=True,
            )
        for bad_mr in (True, False, 0, 11, -1, 3.5, "5"):
            with self.assertRaises(ValueError, msg=f"Should reject max_results={bad_mr!r}"):
                validate_openrouter_request_payload(
                    {
                        "model": "google/gemini-2.5-pro:online",
                        "messages": [],
                        "plugins": [{"id": "web", "engine": "native", "max_results": bad_mr}],
                    },
                    allow_online_search=True,
                )
        self.assertEqual(len(captured_bodies), 1)

    def test_c2_openrouter_budget_guard_fails_closed_on_unknown_nan_inf_zero_and_reservation(self) -> None:
        bad_balances: list[object] = [None, "", "not-a-number", "NaN", "Infinity", "-Infinity", 0.0, -2.5, True]
        for raw_val in bad_balances:
            def _make_transport(v):
                def _t(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
                    if url.endswith("/key"):
                        return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": v}}).encode("utf-8"), {}
                    raise AssertionError("Chat completion must NEVER be called on invalid balance!")
                return _t

            client = OpenRouterClient(api_key="or-key", transport=_make_transport(raw_val), min_credits_usd=5.0)
            with self.assertRaises(BudgetExhaustedError, msg=f"Failed to reject balance={raw_val!r}"):
                client.enforce_budget_guard(min_credits_usd=5.0)
            with self.assertRaises(BudgetExhaustedError, msg=f"Chat proceeded on balance={raw_val!r}"):
                client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "hi"}])

        # Reservation check: remaining=5.10 >= min=5.00, but with estimated_call_cost=0.25 -> 5.10 < 5.25 -> HALT!
        def _tight_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 5.10}}).encode("utf-8"), {}
            raise AssertionError("Should halt before chat POST when reservation exceeds remaining!")

        tight_client = OpenRouterClient(
            api_key="or-key",
            transport=_tight_transport,
            min_credits_usd=5.0,
            estimated_max_call_cost_usd=0.25,
        )
        with self.assertRaises(BudgetExhaustedError):
            tight_client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "hi"}])

        # C2 regression: explicit min_credits_usd=None MUST be rejected (0 POSTs)
        post_count = 0

        def _count_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            nonlocal post_count
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 5.25}}).encode("utf-8"), {}
            post_count += 1
            return 200, json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8"), {}

        none_client = OpenRouterClient(api_key="or-key", transport=_count_transport, min_credits_usd=None)
        with self.assertRaises(BudgetExhaustedError):
            none_client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "hi"}], min_credits_usd=None)
        self.assertEqual(post_count, 0)

        # C2 regression: cumulative spend reservation against (limit_remaining - min_credits) when /key lags!
        # Remaining=5.25, min=5.0, est=0.25 -> 1st billable HTTP 200 succeeds, 2nd call halts (effective 5.00 < 5.25)
        cum_client = OpenRouterClient(
            api_key="or-key",
            transport=_count_transport,
            min_credits_usd=5.0,
            estimated_max_call_cost_usd=0.25,
        )
        self.assertEqual(cum_client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "c1"}]), "ok")
        self.assertEqual(post_count, 1)
        with self.assertRaises(BudgetExhaustedError):
            cum_client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "c2"}])
        self.assertEqual(post_count, 1)

        # C2 regression: unbilled HTTP 429 releases reservation so 5.25 allows GET->POST retry; 5.26 halts before POST
        retry_events: list[str] = []

        def _retry_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                retry_events.append("GET")
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 5.25}}).encode("utf-8"), {}
            retry_events.append("POST")
            if retry_events.count("POST") == 1:
                return 429, b'{"error":"rl"}', {"retry-after": "0.001"}
            return 200, json.dumps({"choices": [{"message": {"content": "recovered"}}]}).encode("utf-8"), {}

        retry_client = OpenRouterClient(
            api_key="or-key",
            transport=_retry_transport,
            min_credits_usd=5.0,
            estimated_max_call_cost_usd=0.25,
            max_429_retries=1,
            sleep_fn=lambda _: None,
        )
        self.assertEqual(retry_client.chat_completion("openai/gpt-5.2", [{"role": "user", "content": "r"}]), "recovered")
        self.assertEqual(retry_events, ["GET", "POST", "GET", "POST"])

    def test_l2_market_weight_capped_at_20_percent(self) -> None:
        client = OpenRouterClient(api_key="or-key", transport=lambda *a: (200, b"{}", {}))
        with self.assertRaises(ValueError):
            MultiModelCommittee(client, max_market_weight=0.25)
        with self.assertRaises(ValueError):
            MultiModelCommittee(client, max_market_weight=0.35)
        c = MultiModelCommittee(client, max_market_weight=0.20)
        self.assertEqual(c.max_market_weight, 0.20)

    def test_reversed_briefing_429_fallback_plain_mean_and_platt(self) -> None:
        seen_orders: list[tuple[str, bool]] = []

        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 75.0}}).encode("utf-8"), {}
            payload = json.loads(body.decode("utf-8"))
            model = payload["model"]
            user_msg = payload["messages"][1]["content"]
            lens2_first = user_msg.index("LENS_TWO_OUTSIDE_MARKER") < user_msg.index("LENS_ONE_NEWS_MARKER")
            seen_orders.append((model, lens2_first))

            if model.startswith("google/"):
                return 429, b'{"error":"rate_limited"}', {"retry-after": "0.01"}

            prob = 0.30 if model.startswith("openai/") else 0.70
            content = json.dumps(
                {
                    "base_rate_summary": "Historical reference class frequency is around 45%.",
                    "key_drivers": ["Driver A", "Driver B"],
                    "premortem": "If an unexpected regulatory freeze hits next week, this estimate fails.",
                    "probability_yes": prob,
                }
            )
            return 200, json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"), {}

        client = OpenRouterClient(
            api_key="or-key",
            transport=mock_transport,
            max_429_retries=1,
            sleep_fn=lambda _: None,
        )
        committee = MultiModelCommittee(client, models=DEFAULT_COMMITTEE_MODELS)
        q = QuestionSpec(question_id=701, post_id=801, question_type="binary", title="Test binary Q")
        res = committee.forecast(q, _make_briefing(701), min_credits_usd=5.0)

        self.assertEqual(seen_orders[0], ("openai/gpt-5.2", False))
        self.assertEqual(seen_orders[1], ("anthropic/claude-sonnet-4.5", True))
        self.assertEqual(seen_orders[2][0], "google/gemini-2.5-pro")
        self.assertFalse(seen_orders[2][1])

        self.assertEqual(len(res.models_succeeded), 2)
        self.assertEqual(res.models_degraded, ("google/gemini-2.5-pro:HTTP_429",))
        self.assertAlmostEqual(res.probability_yes or 0.0, 0.50, places=6)
        self.assertFalse(res.platt_applied)

        fitted_platt = PlattModel(slope=0.75, intercept=-0.40, n_train=120, is_identity_fallback=False)
        platt_committee = MultiModelCommittee(client, models=DEFAULT_COMMITTEE_MODELS, platt_model=fitted_platt)
        res_platt = platt_committee.forecast(q, _make_briefing(701))
        self.assertTrue(res_platt.platt_applied)
        self.assertAlmostEqual(res_platt.probability_yes or 0.0, fitted_platt.predict_binary(0.50), places=6)

    def test_m6_duplicate_quantiles_rejected_per_model_so_committee_still_succeeds(self) -> None:
        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 50.0}}).encode("utf-8"), {}
            payload = json.loads(body.decode("utf-8"))
            model = payload["model"]
            if model.startswith("openai/"):
                # Duplicate quantile probability (0.50 twice!) -> rejected at per-model parse time
                content = json.dumps(
                    {
                        "base_rate_summary": "Historical index median near 50.",
                        "key_drivers": ["Macro trend"],
                        "premortem": "Sudden macro shock could move index far outside range.",
                        "quantiles": [[0.10, 20], [0.25, 35], [0.50, 50], [0.50, 55], [0.90, 80]],
                    }
                )
            else:
                content = json.dumps(
                    {
                        "base_rate_summary": "Historical index median near 52.",
                        "key_drivers": ["Macro trend"],
                        "premortem": "Sudden macro shock could move index far outside range.",
                        "quantiles": {"p05": 15, "p10": 25, "p25": 40, "p50": 52, "p75": 65, "p90": 78, "p95": 88},
                    }
                )
            return 200, json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"), {}

        client = OpenRouterClient(api_key="or-key", transport=mock_transport, sleep_fn=lambda _: None)
        models = (
            CommitteeModelSpec(family="openai", model_id="openai/gpt-5.2"),
            CommitteeModelSpec(family="anthropic", model_id="anthropic/claude-sonnet-4.5"),
        )
        committee = MultiModelCommittee(client, models=models, min_successful_models=1)
        q_num = QuestionSpec(
            question_id=715,
            post_id=815,
            question_type="numeric",
            title="Index level?",
            scaling=ScalingSpec(0.0, 100.0, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=200),
        )
        res = committee.forecast(q_num, _make_briefing(715))
        self.assertEqual(res.models_succeeded, ("anthropic/claude-sonnet-4.5",))
        self.assertEqual(res.models_degraded, ("openai/gpt-5.2:ValueError",))
        assert res.continuous_cdf is not None
        self.assertEqual(len(res.continuous_cdf), 201)

        # M6 regression: duplicate JSON key {"p50":999,"p50":78} MUST be rejected before dict construction!
        from futureeval.llm_committee import parse_committee_member_response

        dup_key_raw = (
            '{"base_rate_summary": "Historical index median near 78.", '
            '"key_drivers": ["Macro trend"], '
            '"premortem": "Sudden macro shock could move index far outside range.", '
            '"quantiles": {"p05": 55, "p10": 62, "p25": 70, "p50": 999, "p50": 78, "p75": 86, "p90": 95, "p95": 104}}'
        )
        with self.assertRaises(ValueError):
            parse_committee_member_response(dup_key_raw, q_num, models[0], reversed_briefing=False)

    def test_mc_numeric_201_and_discrete_m_plus_1_committee_synthesis(self) -> None:
        def mock_transport(method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float):
            if url.endswith("/key"):
                return 200, json.dumps({"data": {"limit": 100.0, "limit_remaining": 50.0}}).encode("utf-8"), {}
            payload = json.loads(body.decode("utf-8"))
            user_msg = payload["messages"][1]["content"]
            model = payload["model"]
            if "Question Type: multiple_choice" in user_msg:
                probs = {"Alpha": 0.995, "Beta": 0.002, "Gamma": 0.003}
                content = json.dumps(
                    {
                        "base_rate_summary": "Incumbent wins ~60% historically.",
                        "key_drivers": ["Polling lead"],
                        "premortem": "Late scandal could flip undecided voters rapidly.",
                        "probabilities": probs,
                    }
                )
            elif "inbound_outcome_count=12" in user_msg:
                qs = (
                    {"p05": 1, "p10": 2, "p25": 4, "p50": 6, "p75": 8, "p90": 10, "p95": 11}
                    if model.startswith("openai/")
                    else {"p05": 2, "p10": 3, "p25": 5, "p50": 7, "p75": 9, "p90": 10.5, "p95": 11.5}
                )
                content = json.dumps(
                    {
                        "base_rate_summary": "Historical annual count averages 6.5.",
                        "key_drivers": ["Pipeline schedule"],
                        "premortem": "Supply chain delays could push count to near zero.",
                        "quantiles": qs,
                    }
                )
            else:
                qs = (
                    {"p05": 20, "p10": 30, "p25": 45, "p50": 55, "p75": 68, "p90": 80, "p95": 88}
                    if model.startswith("openai/")
                    else {"p05": 18, "p10": 28, "p25": 42, "p50": 52, "p75": 65, "p90": 78, "p95": 86}
                )
                content = json.dumps(
                    {
                        "base_rate_summary": "Historical index median near 53.",
                        "key_drivers": ["Macro trend"],
                        "premortem": "Macro shock could drive index outside [0, 100] bounds.",
                        "quantiles": qs,
                    }
                )
            return 200, json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8"), {}

        client = OpenRouterClient(api_key="or-key", transport=mock_transport, sleep_fn=lambda _: None)
        models = (
            CommitteeModelSpec(family="openai", model_id="openai/gpt-5.2"),
            CommitteeModelSpec(family="anthropic", model_id="anthropic/claude-sonnet-4.5"),
        )
        committee = MultiModelCommittee(client, models=models)

        q_mc = QuestionSpec(
            question_id=710,
            post_id=810,
            question_type="multiple_choice",
            title="Which option wins?",
            options=("Alpha", "Beta", "Gamma"),
        )
        res_mc = committee.forecast(q_mc, _make_briefing(710))
        assert res_mc.probability_yes_per_category is not None
        for val in res_mc.probability_yes_per_category.values():
            self.assertGreaterEqual(val, 0.005)
        self.assertAlmostEqual(sum(res_mc.probability_yes_per_category.values()), 1.0, places=6)
        build_forecast_payload(q_mc, probability_yes_per_category=res_mc.probability_yes_per_category)

        q_num = QuestionSpec(
            question_id=711,
            post_id=811,
            question_type="numeric",
            title="Index level?",
            scaling=ScalingSpec(0.0, 100.0, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=200),
        )
        res_num = committee.forecast(q_num, _make_briefing(711))
        assert res_num.continuous_cdf is not None
        self.assertEqual(len(res_num.continuous_cdf), 201)
        build_forecast_payload(q_num, continuous_cdf=res_num.continuous_cdf, auto_standardize_cdf=False)

        q_disc = QuestionSpec(
            question_id=712,
            post_id=812,
            question_type="discrete",
            title="Launches count?",
            scaling=ScalingSpec(0.0, 12.0, open_lower_bound=False, open_upper_bound=True, inbound_outcome_count=12),
        )
        res_disc = committee.forecast(q_disc, _make_briefing(712))
        assert res_disc.continuous_cdf is not None
        self.assertEqual(len(res_disc.continuous_cdf), 13)
        build_forecast_payload(q_disc, continuous_cdf=res_disc.continuous_cdf, auto_standardize_cdf=False)


if __name__ == "__main__":
    unittest.main()
