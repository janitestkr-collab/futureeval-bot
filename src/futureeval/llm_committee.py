"""Multi-Model Forecasting Committee & OpenRouter Client (pure Python 3.12 stdlib).

Provides:
1. `OpenRouterClient`: Pure-stdlib client for OpenRouter `/api/v1/chat/completions` and
   `/api/v1/key` with fail-closed balance validation (`None`/non-numeric/`NaN`/`Inf`/`<=0` raise
   `BudgetExhaustedError`), pre-call max-cost reservation, pre-serialization recursive Exa/override
   allowlist validation, OpenRouter web search disabled by default until account Exa-exclusion is
   verified, and HTTP `429` graceful degradation.
2. Structured JSON + Mandatory Red-Team Premortem parser with per-model quantile & MC validation
   before aggregation.
3. `MultiModelCommittee`: Runs 2–3 distinct frontier model families (`openai`, `anthropic`, optional
   `google`) with reversed briefing order, family-balanced pooling, `[0.02, 0.98]` binary clamping,
   floor-first MC normalization, chronological Platt hook, post-independent Diff-Gate market blend
   strictly capped at `<= 20%`, and Fat-Tail CDF synthesis with server-exact standardization.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from futureeval.calibration import CalibrationHistory, PlattModel, pool_binary
from futureeval.cdf import standardize_cdf, synthesize_fat_tail_cdf
from futureeval.data_fetch import sanitize_env
from futureeval.models import BudgetExhaustedError, CONTINUOUS_QUESTION_TYPES, QuestionSpec, ScalingSpec
from futureeval.payloads import MC_SERVER_MIN_PROB, normalize_mc_probabilities
from futureeval.research import (
    DEFAULT_USER_AGENT,
    EvidenceBriefing,
    HttpStatusError,
    HttpTransport,
    urllib_transport,
)
from futureeval.scoring import unscaled_to_scaled

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
BINARY_CLAMP_LOW = 0.02
BINARY_CLAMP_HIGH = 0.98
MC_FLOOR_PROB = 0.005
MAX_ALLOWED_MARKET_WEIGHT = 0.20

_EXA_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])exa(?:[^a-z0-9]|$)", re.IGNORECASE)
_OPENROUTER_ALLOWED_TOP_KEYS = frozenset(
    {
        "model",
        "messages",
        "temperature",
        "max_tokens",
        "response_format",
        "plugins",
        "tools",
        "seed",
        "top_p",
        "stop",
    }
)
_OPENROUTER_PROTECTED_EXTRA_KEYS = frozenset(
    {
        "model",
        "messages",
        "plugins",
        "tools",
        "tool_choice",
        "web_search_options",
        "provider",
        "route",
        "models",
    }
)
_OPENROUTER_ALLOWED_PLUGIN_KEYS = frozenset({"id", "engine", "max_results"})


class RateLimitError(HttpStatusError):
    """Raised on HTTP 429 from OpenRouter so the committee can degrade gracefully."""


@dataclass(frozen=True)
class OpenRouterKeyStatus:
    """Normalized response from `GET https://openrouter.ai/api/v1/key`."""

    limit: float | None
    limit_remaining: float | None
    usage: float | None = None
    is_free_tier: bool = False


@dataclass(frozen=True)
class CommitteeModelSpec:
    """Single frontier model seat in the forecasting committee."""

    family: str  # "openai", "anthropic", "google"
    model_id: str
    optional: bool = False
    enable_online: bool = False
    temperature: float = 0.2


DEFAULT_COMMITTEE_MODELS: tuple[CommitteeModelSpec, ...] = (
    CommitteeModelSpec(family="openai", model_id="openai/gpt-5.2", optional=False),
    CommitteeModelSpec(family="anthropic", model_id="anthropic/claude-sonnet-4.5", optional=False),
    CommitteeModelSpec(family="google", model_id="google/gemini-2.5-pro", optional=True),
)


@dataclass(frozen=True)
class IndividualModelForecast:
    """Validated structured output from a single frontier committee member."""

    family: str
    model_id: str
    reversed_briefing: bool
    base_rate_summary: str
    key_drivers: tuple[str, ...]
    premortem: str
    probability_yes: float | None = None
    probabilities_mc: dict[str, float] | None = None
    quantiles: tuple[tuple[float, float], ...] | None = None


@dataclass(frozen=True)
class CommitteeForecastResult:
    """Final aggregated, calibrated, payload-ready forecast + private reasoning comment."""

    question: QuestionSpec
    models_succeeded: tuple[str, ...]
    models_degraded: tuple[str, ...]
    individual_forecasts: tuple[IndividualModelForecast, ...]
    probability_yes: float | None = None
    probability_yes_per_category: dict[str, float] | None = None
    continuous_cdf: tuple[float, ...] | None = None
    independent_raw_binary: float | None = None
    market_blended: bool = False
    market_divergence_note: str = ""
    platt_applied: bool = False
    reasoning_summary: str = ""
    forecast_display: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _contains_exa_token(value: str) -> bool:
    s = value.strip().lower()
    if not s:
        return False
    return bool(_EXA_TOKEN_RE.search(s))


def _scan_recursive_for_exa_and_engines(
    obj: Any,
    *,
    path: str,
    inside_web_tool: bool = False,
    allow_online_search: bool = False,
) -> None:
    if isinstance(obj, str):
        if _contains_exa_token(obj):
            raise ValueError(f"Exa token detected and blocked at {path}")
        return
    if isinstance(obj, dict):
        # Detect whether this dict represents a web-search tool or nested config
        t_val = str(obj.get("type") or "").strip().lower()
        name_val = str(obj.get("name") or obj.get("id") or "").strip().lower()
        is_web_here = inside_web_tool or ("web_search" in t_val) or (t_val == "web") or ("web_search" in name_val)
        if is_web_here and not allow_online_search:
            raise ValueError(
                f"Web search configuration at {path} is disabled by default until account Exa-exclusion is verified"
            )
        for k, v in obj.items():
            ks = str(k).strip().lower()
            if _contains_exa_token(ks) or "exa" in ks:
                raise ValueError(f"Exa key detected and blocked at {path}.{k}")
            if ks == "engine":
                if not isinstance(v, str) or v.strip().lower() != "native":
                    raise ValueError(
                        f"Only engine='native' is permitted at {path}.engine, got {v!r}"
                    )
            _scan_recursive_for_exa_and_engines(
                v,
                path=f"{path}.{k}",
                inside_web_tool=is_web_here,
                allow_online_search=allow_online_search,
            )
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _scan_recursive_for_exa_and_engines(
                item,
                path=f"{path}[{idx}]",
                inside_web_tool=inside_web_tool,
                allow_online_search=allow_online_search,
            )


def validate_openrouter_request_payload(
    body_obj: dict[str, Any],
    *,
    allow_online_search: bool = False,
) -> None:
    """Pre-serialization recursive allowlist validator blocking Exa & unprotected overrides."""
    if not isinstance(body_obj, dict):
        raise ValueError("OpenRouter request body must be a dict")

    extra_top = set(body_obj.keys()) - _OPENROUTER_ALLOWED_TOP_KEYS
    if extra_top:
        raise ValueError(f"Disallowed OpenRouter top-level request fields: {sorted(extra_top)}")

    model = str(body_obj.get("model") or "").strip()
    if not model:
        raise ValueError("OpenRouter request missing 'model'")
    if _contains_exa_token(model) or "exa" in model.lower():
        raise ValueError(f"Exa model is explicitly blocked: {model!r}")

    has_online_suffix = ":online" in model.lower()
    if has_online_suffix and not allow_online_search:
        raise ValueError(
            "OpenRouter ':online' web search is disabled by default until account Exa-exclusion is verified"
        )

    plugins = body_obj.get("plugins")
    has_native_web_plugin = False
    if plugins is not None:
        if not isinstance(plugins, list):
            raise ValueError("OpenRouter 'plugins' must be a list")
        for idx, plugin in enumerate(plugins):
            if not isinstance(plugin, dict):
                raise ValueError(f"OpenRouter plugin[{idx}] must be a dict")
            bad_keys = set(plugin.keys()) - _OPENROUTER_ALLOWED_PLUGIN_KEYS
            if bad_keys:
                raise ValueError(f"Disallowed plugin[{idx}] keys: {sorted(bad_keys)}")
            raw_pid = plugin.get("id")
            raw_eng = plugin.get("engine")
            if not isinstance(raw_pid, str):
                raise ValueError(f"OpenRouter plugin[{idx}].id must be a string")
            if not isinstance(raw_eng, str):
                raise ValueError(f"OpenRouter plugin[{idx}].engine must be a string")
            pid = raw_pid.strip().lower()
            eng = raw_eng.strip().lower()
            if _contains_exa_token(pid) or "exa" in pid or _contains_exa_token(eng) or "exa" in eng:
                raise ValueError("Exa search plugin is explicitly blocked")
            if pid != "web":
                raise ValueError(f"Only allowlisted plugin id='web' is permitted, got {pid!r}")
            if not allow_online_search:
                raise ValueError("OpenRouter web plugin is disabled by default until account Exa-exclusion is verified")
            if eng != "native":
                raise ValueError(f"OpenRouter web plugin requires explicit engine='native', got {eng!r}")
            if "max_results" in plugin:
                mr = plugin["max_results"]
                if isinstance(mr, bool) or not isinstance(mr, int) or not (1 <= mr <= 10):
                    raise ValueError(
                        f"OpenRouter plugin[{idx}].max_results must be an int in [1, 10], got {mr!r}"
                    )
            has_native_web_plugin = True
        # Always recursively scan every nested value inside plugins for any Exa / non-native engine
        _scan_recursive_for_exa_and_engines(
            plugins,
            path="plugins",
            inside_web_tool=True,
            allow_online_search=allow_online_search,
        )

    if has_online_suffix and not has_native_web_plugin:
        raise ValueError("Model ':online' requires explicit web plugin with engine='native'")

    tools = body_obj.get("tools")
    if tools is not None:
        if not isinstance(tools, list):
            raise ValueError("OpenRouter 'tools' must be a list")
        _scan_recursive_for_exa_and_engines(
            tools,
            path="tools",
            inside_web_tool=False,
            allow_online_search=allow_online_search,
        )

    # Scan all remaining non-message control fields recursively for Exa references
    for key, val in body_obj.items():
        if key in {"messages", "plugins", "tools"}:
            continue
        _scan_recursive_for_exa_and_engines(
            val,
            path=key,
            inside_web_tool=False,
            allow_online_search=allow_online_search,
        )


def assert_no_exa_in_request(
    model: str,
    plugins: Sequence[dict[str, Any]] | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    *,
    allow_online_search: bool = True,
) -> None:
    """Hard compliance guardrail blocking Exa tokens and unprotected overrides across all fields."""
    if _contains_exa_token(model) or "exa" in model.lower():
        raise ValueError(f"Exa engine/model is explicitly blocked: {model!r}")

    if extra_body is not None:
        if not isinstance(extra_body, dict):
            raise ValueError("extra_body must be a dict")
        protected = set(extra_body.keys()) & _OPENROUTER_PROTECTED_EXTRA_KEYS
        if protected:
            raise ValueError(f"extra_body cannot override protected request keys: {sorted(protected)}")
        _scan_recursive_for_exa_and_engines(
            extra_body,
            path="extra_body",
            inside_web_tool=False,
            allow_online_search=allow_online_search,
        )

    body_preview: dict[str, Any] = {"model": model, "messages": []}
    if plugins:
        body_preview["plugins"] = [dict(p) for p in plugins]
    if tools:
        body_preview["tools"] = list(tools)
    if extra_body:
        body_preview.update(extra_body)
    validate_openrouter_request_payload(body_preview, allow_online_search=allow_online_search)


class OpenRouterClient:
    """Zero-dependency OpenRouter client with fail-closed budget guard, Exa block, and 429 handling."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OPENROUTER_BASE_URL,
        transport: HttpTransport | None = None,
        timeout: float = 60.0,
        max_429_retries: int = 1,
        sleep_fn: Callable[[float], None] = time.sleep,
        allow_online_search: bool = False,
        min_credits_usd: float | None = 5.0,
        estimated_max_call_cost_usd: float = 0.25,
        user_agent: str = DEFAULT_USER_AGENT,
        app_title: str = "FutureEval-CleanRoom-Bot",
        app_referer: str = "",
    ) -> None:
        sanitize_env()
        self.api_key = (api_key if api_key is not None else os.environ.get("OPENROUTER_API_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._transport = transport or urllib_transport
        self.timeout = timeout
        self.max_429_retries = max_429_retries
        self._sleep = sleep_fn
        self.allow_online_search = bool(allow_online_search)
        self.min_credits_usd = min_credits_usd
        self.estimated_max_call_cost_usd = float(estimated_max_call_cost_usd)
        self.user_agent = user_agent
        self.app_title = app_title
        self.app_referer = app_referer
        # Cumulative client-side spend reservation state against (limit_remaining - min_credits)
        self._baseline_remaining: float | None = None
        self._cumulative_reserved_usd: float = 0.0
        self._question_reserved_usd: float = 0.0
        self._max_question_budget_usd: float | None = None

    def begin_run_budget(self) -> None:
        """Reset run-level cumulative spend reservation tracking."""
        self._baseline_remaining = None
        self._cumulative_reserved_usd = 0.0
        self._question_reserved_usd = 0.0
        self._max_question_budget_usd = None

    def begin_question_budget(self, max_question_budget_usd: float | None) -> None:
        """Start cumulative per-question spend reservation tracking with an optional cap."""
        self._question_reserved_usd = 0.0
        self._max_question_budget_usd = (
            float(max_question_budget_usd) if max_question_budget_usd is not None else None
        )

    def end_question_budget(self) -> None:
        """Clear active per-question cap after question completion."""
        self._question_reserved_usd = 0.0
        self._max_question_budget_usd = None

    def _release_reservation(self, amount: float) -> None:
        self._cumulative_reserved_usd = max(0.0, self._cumulative_reserved_usd - float(amount))
        self._question_reserved_usd = max(0.0, self._question_reserved_usd - float(amount))

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self, content_json: bool = False) -> dict[str, str]:
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not configured")
        hdrs = {
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
            "X-Title": self.app_title,
        }
        if self.app_referer:
            hdrs["HTTP-Referer"] = self.app_referer
        if content_json:
            hdrs["Content-Type"] = "application/json"
        return hdrs

    def get_key_status(self) -> OpenRouterKeyStatus:
        """Query `GET /api/v1/key` and strictly parse finite numeric balance fields."""
        url = f"{self.base_url}/key"
        status, raw, _hdrs = self._transport("GET", url, self._headers(), None, min(self.timeout, 15.0))
        if status == 429:
            raise RateLimitError(status)
        if status < 200 or status >= 300:
            raise HttpStatusError(status)

        payload = json.loads(raw.decode("utf-8"))
        data = payload.get("data") if isinstance(payload, dict) and isinstance(payload.get("data"), dict) else payload
        if not isinstance(data, dict):
            return OpenRouterKeyStatus(limit=None, limit_remaining=None)

        def _strict_opt_float(key: str) -> float | None:
            val = data.get(key)
            if val is None or val == "" or isinstance(val, bool):
                return None
            try:
                f = float(val)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(f):
                return None
            return f

        return OpenRouterKeyStatus(
            limit=_strict_opt_float("limit"),
            limit_remaining=_strict_opt_float("limit_remaining"),
            usage=_strict_opt_float("usage"),
            is_free_tier=bool(data.get("is_free_tier", False)),
        )

    def enforce_budget_guard(
        self,
        min_credits_usd: float | None = 5.0,
        *,
        estimated_call_cost_usd: float = 0.0,
        reserve: bool = False,
    ) -> OpenRouterKeyStatus:
        """Fail-closed balance guard: rejects None, API errors, non-numeric, NaN, Inf, <=0, or insufficient reserve."""
        if min_credits_usd is None:
            raise BudgetExhaustedError(
                None,
                0.0,
                reason="min_credits_required",
                is_api_error=False,
            )
        if isinstance(min_credits_usd, bool) or not math.isfinite(float(min_credits_usd)) or float(min_credits_usd) < 0.0:
            raise ValueError(f"Invalid min_credits_usd: {min_credits_usd!r}")
        if (
            isinstance(estimated_call_cost_usd, bool)
            or not math.isfinite(float(estimated_call_cost_usd))
            or float(estimated_call_cost_usd) < 0.0
        ):
            raise ValueError(f"Invalid estimated_call_cost_usd: {estimated_call_cost_usd!r}")

        min_req = float(min_credits_usd)
        est_cost = float(estimated_call_cost_usd)
        required_total = min_req + est_cost

        try:
            key_status = self.get_key_status()
        except Exception as exc:
            # Balance-API failures MUST propagate as run-aborting BudgetExhaustedError (never swallowed)
            raise BudgetExhaustedError(
                None,
                required_total,
                reason=f"balance_api_error:{type(exc).__name__}",
                is_api_error=True,
            ) from exc

        rem = key_status.limit_remaining
        if rem is None or not math.isfinite(rem) or rem <= 0.0:
            raise BudgetExhaustedError(
                None,
                required_total,
                reason="unknown_or_non_positive_balance",
                is_api_error=False,
            )

        if self._baseline_remaining is None:
            self._baseline_remaining = rem
        observed_spent = max(0.0, self._baseline_remaining - rem)
        unsettled_reserved = max(0.0, self._cumulative_reserved_usd - observed_spent)
        effective_remaining = rem - unsettled_reserved

        if effective_remaining < required_total - 1e-12:
            raise BudgetExhaustedError(
                effective_remaining,
                required_total,
                reason="insufficient_balance_for_reservation",
                is_api_error=False,
            )

        if (
            self._max_question_budget_usd is not None
            and (self._question_reserved_usd + est_cost) > self._max_question_budget_usd + 1e-9
        ):
            raise BudgetExhaustedError(
                effective_remaining,
                self._max_question_budget_usd,
                reason="question_spend_cap_exceeded",
                is_api_error=False,
            )

        if reserve and est_cost > 0.0:
            self._cumulative_reserved_usd += est_cost
            self._question_reserved_usd += est_cost

        return key_status

    def chat_completion(
        self,
        model: str,
        messages: Sequence[dict[str, str]],
        *,
        enable_online: bool = False,
        online_max_results: int = 5,
        plugins: Sequence[dict[str, Any]] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1800,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        min_credits_usd: float | None = None,
        estimated_call_cost_usd: float | None = None,
    ) -> str:
        """Send chat completion with pre-call cost reservation, pre-serialization Exa allowlist, and 429 retry."""
        if extra_body is not None:
            if not isinstance(extra_body, dict):
                raise ValueError("extra_body must be a dict")
            protected = set(extra_body.keys()) & _OPENROUTER_PROTECTED_EXTRA_KEYS
            if protected:
                raise ValueError(f"extra_body cannot override protected request keys: {sorted(protected)}")

        model_str = model.strip()
        effective_plugins: list[dict[str, Any]] = []
        for idx, p in enumerate(plugins or ()):
            if not isinstance(p, dict):
                raise ValueError(f"OpenRouter plugin[{idx}] must be a dict")
            effective_plugins.append(dict(p))

        if enable_online or ":online" in model_str.lower():
            if not self.allow_online_search:
                raise ValueError(
                    "OpenRouter web search is disabled by default until account Exa-exclusion is verified"
                )
            if isinstance(online_max_results, bool) or not isinstance(online_max_results, int) or not (1 <= online_max_results <= 10):
                raise ValueError(
                    f"online_max_results must be an int in [1, 10], got {online_max_results!r}"
                )
            if not model_str.endswith(":online"):
                model_str = f"{model_str}:online"
            has_web = any(isinstance(p.get("id"), str) and p.get("id", "").strip().lower() == "web" for p in effective_plugins)
            if not has_web:
                effective_plugins.append(
                    {"id": "web", "engine": "native", "max_results": online_max_results}
                )
            else:
                for p in effective_plugins:
                    if isinstance(p.get("id"), str) and p.get("id", "").strip().lower() == "web":
                        raw_eng = p.get("engine")
                        if raw_eng is not None:
                            if not isinstance(raw_eng, str) or raw_eng.strip().lower() not in {"", "native"}:
                                raise ValueError(f"Forbidden web plugin engine: {raw_eng!r}")
                        p["engine"] = "native"

        body_obj: dict[str, Any] = {
            "model": model_str,
            "messages": list(messages),
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if effective_plugins:
            body_obj["plugins"] = effective_plugins
        if tools:
            body_obj["tools"] = list(tools)
        if response_format is not None:
            body_obj["response_format"] = response_format
        if extra_body:
            body_obj.update(extra_body)

        # Final pre-serialization recursive allowlist validation AFTER extra_body merge
        validate_openrouter_request_payload(body_obj, allow_online_search=self.allow_online_search)

        url = f"{self.base_url}/chat/completions"
        payload_bytes = json.dumps(body_obj, allow_nan=False).encode("utf-8")

        eff_min_credits = min_credits_usd if min_credits_usd is not None else self.min_credits_usd
        if eff_min_credits is None:
            raise BudgetExhaustedError(
                None,
                0.0,
                reason="min_credits_required",
                is_api_error=False,
            )
        eff_call_cost = (
            float(estimated_call_cost_usd)
            if estimated_call_cost_usd is not None
            else self.estimated_max_call_cost_usd
        )

        for attempt in range(self.max_429_retries + 1):
            # Reserve & verify balance BEFORE every LLM/search attempt (including retries)
            self.enforce_budget_guard(
                min_credits_usd=eff_min_credits,
                estimated_call_cost_usd=eff_call_cost,
                reserve=True,
            )

            status, raw, resp_headers = self._transport(
                "POST", url, self._headers(content_json=True), payload_bytes, self.timeout
            )
            if status == 429:
                # Unbilled HTTP 429: release this attempt's reservation before retry or degradation
                self._release_reservation(eff_call_cost)
                if attempt < self.max_429_retries:
                    retry_after_raw = resp_headers.get("retry-after", "")
                    try:
                        delay = min(float(retry_after_raw), 10.0)
                    except (TypeError, ValueError):
                        delay = 1.5 * (2**attempt) + random.uniform(0.1, 0.6)
                    self._sleep(delay)
                    continue
                raise RateLimitError(status)
            if status < 200 or status >= 300:
                raise HttpStatusError(status)

            resp_data = json.loads(raw.decode("utf-8"))
            choices = resp_data.get("choices") or []
            if not choices:
                raise RuntimeError("OpenRouter response contained no choices")
            msg = choices[0].get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                content = "".join(
                    str(part.get("text", "")) for part in content if isinstance(part, dict)
                )
            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("OpenRouter response message content was empty")
            return content.strip()

        raise RateLimitError(429)


# --- Structured Prompt Builder & Strict Premortem JSON Parser ---


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys at any nesting level before dict construction."""
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key detected: {k!r}")
        out[k] = v
    return out


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM output (supports optional ```json fences; rejects duplicate keys)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output JSON root must be an object")
    return parsed


def _parse_quantiles(raw_q: Any, scaling: ScalingSpec | None = None) -> tuple[tuple[float, float], ...]:
    """Strictly parse and validate per-model quantiles (rejects duplicates, non-finite, bools)."""
    pairs: list[tuple[float, float]] = []

    def _to_finite_num(v: Any, label: str) -> float:
        if isinstance(v, bool):
            raise ValueError(f"Boolean not allowed for {label}")
        f = float(v)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite value for {label}: {v}")
        return f

    if isinstance(raw_q, dict):
        for k, v in raw_q.items():
            ks = str(k).strip().lower()
            if ks.startswith("p") and ks[1:].replace(".", "", 1).isdigit():
                num = float(ks[1:])
                p = num / 100.0 if num > 1.0 else num
            else:
                num = float(ks)
                p = num / 100.0 if num > 1.0 else num
            pairs.append((_to_finite_num(p, "quantile_p"), _to_finite_num(v, "quantile_v")))
    elif isinstance(raw_q, list):
        for item in raw_q:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                p_raw = _to_finite_num(item[0], "quantile_p")
                p = p_raw / 100.0 if p_raw > 1.0 else p_raw
                pairs.append((p, _to_finite_num(item[1], "quantile_v")))
            elif isinstance(item, dict) and "percentile" in item and "value" in item:
                p_raw = _to_finite_num(item["percentile"], "quantile_p")
                p = p_raw / 100.0 if p_raw > 1.0 else p_raw
                pairs.append((p, _to_finite_num(item["value"], "quantile_v")))
            else:
                raise ValueError("Malformed quantile list element")
    else:
        raise ValueError(f"Unsupported quantiles format: {type(raw_q).__name__}")

    pairs.sort(key=lambda t: t[0])
    if len(pairs) < 5:
        raise ValueError(f"At least 5 quantiles required, got {len(pairs)}")
    for idx, (p, val) in enumerate(pairs):
        if not (0.0 < p < 1.0):
            raise ValueError(f"Quantile probability out of (0, 1): {p}")
        if idx > 0 and p <= pairs[idx - 1][0] + 1e-12:
            raise ValueError(f"Duplicate or non-increasing quantile probability: {p}")
        if idx > 0 and val < pairs[idx - 1][1]:
            raise ValueError(
                f"Crossed/decreasing quantile values: q({pairs[idx - 1][0]})={pairs[idx - 1][1]} > q({p})={val}"
            )
    if scaling is not None:
        # Validate that this individual model's quantiles cleanly synthesize a valid CDF
        synthesize_fat_tail_cdf(pairs, scaling)
    return tuple(pairs)


def parse_committee_member_response(
    raw_text: str,
    question: QuestionSpec,
    spec: CommitteeModelSpec,
    reversed_briefing: bool,
) -> IndividualModelForecast:
    """Validate structured JSON output & per-model forecast quality before aggregation."""
    obj = _extract_json_object(raw_text)

    base_rate = str(obj.get("base_rate_summary") or "").strip()
    premortem = str(obj.get("premortem") or "").strip()
    drivers_raw = obj.get("key_drivers")
    if not base_rate or len(base_rate) < 10:
        raise ValueError("Missing or trivial 'base_rate_summary' in LLM JSON response")
    if not premortem or len(premortem) < 15:
        raise ValueError("Missing or trivial mandatory Red-Team 'premortem' in LLM JSON response")
    if not isinstance(drivers_raw, list) or not any(str(d).strip() for d in drivers_raw):
        raise ValueError("Missing non-empty 'key_drivers' list in LLM JSON response")
    key_drivers = tuple(str(d).strip() for d in drivers_raw if str(d).strip())[:6]

    qtype = question.question_type
    if qtype == "binary":
        if "probability_yes" not in obj:
            raise ValueError("Binary response missing 'probability_yes'")
        raw_p = obj["probability_yes"]
        if isinstance(raw_p, bool):
            raise ValueError("Binary probability_yes cannot be bool")
        p = float(raw_p)
        if not math.isfinite(p) or not (0.0 < p < 1.0):
            raise ValueError(f"Binary probability_yes out of (0, 1): {p}")
        return IndividualModelForecast(
            family=spec.family,
            model_id=spec.model_id,
            reversed_briefing=reversed_briefing,
            base_rate_summary=base_rate,
            key_drivers=key_drivers,
            premortem=premortem,
            probability_yes=p,
        )

    if qtype == "multiple_choice":
        raw_probs = obj.get("probabilities")
        if not isinstance(raw_probs, dict):
            raise ValueError("Multiple-choice response missing 'probabilities' object")
        eff_floor = max(MC_SERVER_MIN_PROB, min(MC_FLOOR_PROB, 1.0 / len(question.options)))
        normed = normalize_mc_probabilities(raw_probs, question.options, min_prob=eff_floor)
        return IndividualModelForecast(
            family=spec.family,
            model_id=spec.model_id,
            reversed_briefing=reversed_briefing,
            base_rate_summary=base_rate,
            key_drivers=key_drivers,
            premortem=premortem,
            probabilities_mc=normed,
        )

    if qtype in CONTINUOUS_QUESTION_TYPES:
        raw_q = obj.get("quantiles")
        quantiles = _parse_quantiles(raw_q, scaling=question.scaling)
        return IndividualModelForecast(
            family=spec.family,
            model_id=spec.model_id,
            reversed_briefing=reversed_briefing,
            base_rate_summary=base_rate,
            key_drivers=key_drivers,
            premortem=premortem,
            quantiles=quantiles,
        )

    raise ValueError(f"Unsupported question type: {qtype!r}")


def build_forecaster_messages(
    question: QuestionSpec,
    briefing: EvidenceBriefing,
    *,
    resolution_criteria: str = "",
    reversed_order: bool = False,
) -> list[dict[str, str]]:
    """Build disciplined Superforecaster + mandatory Red-Team Premortem JSON prompt."""
    qtype = question.question_type
    if qtype == "binary":
        schema_hint = (
            '{"base_rate_summary": "...", "key_drivers": ["...", "..."], '
            '"premortem": "Assume my forecast is catastrophically wrong; concrete failure mode...", '
            '"probability_yes": 0.42}'
        )
    elif qtype == "multiple_choice":
        opts_example = ", ".join(f'"{o}": {round(1.0 / len(question.options), 4)}' for o in question.options)
        schema_hint = (
            '{"base_rate_summary": "...", "key_drivers": ["...", "..."], '
            '"premortem": "Assume my top option fails; concrete failure mode...", '
            f'"probabilities": {{{opts_example}}}}}'
        )
    else:
        assert question.scaling is not None
        sc = question.scaling
        schema_hint = (
            '{"base_rate_summary": "...", "key_drivers": ["...", "..."], '
            '"premortem": "Assume the outcome lands far outside my P10-P90 interval; why?", '
            '"quantiles": {"p05": ..., "p10": ..., "p25": ..., "p50": ..., "p75": ..., "p90": ..., "p95": ...}} '
            f"(Nominal range=[{sc.range_min}, {sc.range_max}], unit={question.unit!r}, "
            f"open_lower={sc.open_lower_bound}, open_upper={sc.open_upper_bound}, "
            f"inbound_outcome_count={sc.inbound_outcome_count})"
        )

    system_prompt = (
        "You are an independent quantitative superforecaster competing on Metaculus Spot Peer Score. "
        "Reason from outside-view base rates first, then update carefully on verified evidence. "
        "Before finalizing numbers, you MUST write a substantive Red-Team Premortem explaining how "
        "your forecast could be catastrophically wrong, and widen uncertainty accordingly. "
        "Avoid extreme 0%/100% overconfidence. Return ONLY valid JSON matching the exact schema."
    )

    briefing_text = briefing.format_for_forecaster(
        reversed_order=reversed_order,
        include_market_anchors=False,
    )

    user_prompt = (
        f"Question Title: {question.title}\n"
        f"Question Type: {question.question_type}\n"
        f"Resolution Criteria:\n{resolution_criteria.strip() or '(Use standard official resolution criteria)'}\n\n"
        f"{briefing_text}\n\n"
        f"Return STRICT JSON matching:\n{schema_hint}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class MultiModelCommittee:
    """Multi-Model Forecasting Committee with reversed briefings, 429 fallback & capped market blend."""

    def __init__(
        self,
        openrouter_client: OpenRouterClient,
        *,
        models: Sequence[CommitteeModelSpec] = DEFAULT_COMMITTEE_MODELS,
        platt_model: PlattModel | None = None,
        history: CalibrationHistory | None = None,
        min_successful_models: int = 1,
        binary_clamp: tuple[float, float] = (BINARY_CLAMP_LOW, BINARY_CLAMP_HIGH),
        mc_floor: float = MC_FLOOR_PROB,
        max_market_weight: float = MAX_ALLOWED_MARKET_WEIGHT,
        protective_tail_weight: float = 0.05,
        student_t_df: float = 4.0,
    ) -> None:
        if not models:
            raise ValueError("Committee requires at least 1 model")
        if min_successful_models < 1:
            raise ValueError("min_successful_models must be >= 1")
        if not (0.0 <= max_market_weight <= MAX_ALLOWED_MARKET_WEIGHT):
            raise ValueError(
                f"max_market_weight must be in [0.0, {MAX_ALLOWED_MARKET_WEIGHT:.2f}] to enforce damped post-independent blending"
            )
        self.client = openrouter_client
        self.models = tuple(models)
        if history is not None and platt_model is not None:
            raise ValueError("Choose either frozen history or a pre-fitted model")
        self.history = history
        self.platt_model = platt_model or PlattModel(
            clamp_low=binary_clamp[0],
            clamp_high=binary_clamp[1],
        )
        self.min_successful_models = min_successful_models
        self.binary_clamp = binary_clamp
        self.mc_floor = mc_floor
        self.max_market_weight = max_market_weight
        self.protective_tail_weight = protective_tail_weight
        self.student_t_df = student_t_df

    def forecast(
        self,
        question: QuestionSpec,
        briefing: EvidenceBriefing,
        *,
        resolution_criteria: str = "",
        min_credits_usd: float | None = None,
        estimated_call_cost_usd: float | None = None,
    ) -> CommitteeForecastResult:
        """Execute full committee forecast across frontier families with per-call budget checks & 429 fallback."""
        if not briefing.built_before_market_anchor:
            raise ValueError("Anti-Blind-CP invariant violated: independent briefing must precede market anchor")

        succeeded: list[IndividualModelForecast] = []
        degraded: list[str] = []
        warnings: list[str] = []

        for idx, spec in enumerate(self.models):
            reversed_order = bool(idx % 2 == 1)
            messages = build_forecaster_messages(
                question,
                briefing,
                resolution_criteria=resolution_criteria,
                reversed_order=reversed_order,
            )
            try:
                raw_text = self.client.chat_completion(
                    spec.model_id,
                    messages,
                    enable_online=spec.enable_online,
                    temperature=spec.temperature,
                    min_credits_usd=min_credits_usd,
                    estimated_call_cost_usd=estimated_call_cost_usd,
                )
                parsed = parse_committee_member_response(raw_text, question, spec, reversed_order)
                succeeded.append(parsed)
            except BudgetExhaustedError:
                raise
            except RateLimitError:
                degraded.append(f"{spec.model_id}:HTTP_429")
                warnings.append(f"model_rate_limited:{spec.family}")
            except Exception as exc:
                degraded.append(f"{spec.model_id}:{type(exc).__name__}")
                warnings.append(f"model_failed:{spec.family}:{type(exc).__name__}")

        if len(succeeded) < self.min_successful_models:
            raise RuntimeError(
                f"Committee fell below min_successful_models ({len(succeeded)} < {self.min_successful_models}); "
                f"degraded={degraded}"
            )

        qtype = question.question_type
        if qtype == "binary":
            return self._aggregate_binary(question, briefing, succeeded, degraded, warnings)
        if qtype == "multiple_choice":
            return self._aggregate_mc(question, briefing, succeeded, degraded, warnings)
        if qtype in CONTINUOUS_QUESTION_TYPES:
            return self._aggregate_continuous(question, briefing, succeeded, degraded, warnings)
        raise ValueError(f"Unsupported question_type: {qtype!r}")

    def _aggregate_binary(
        self,
        question: QuestionSpec,
        briefing: EvidenceBriefing,
        forecasts: list[IndividualModelForecast],
        degraded: list[str],
        warnings: list[str],
    ) -> CommitteeForecastResult:
        raw_pool = pool_binary([(f.family, f.probability_yes) for f in forecasts
                                if f.probability_yes is not None])
        model = self.history.before(question.open_time) if self.history is not None else self.platt_model
        independent_mean = model.predict_binary(raw_pool)
        blended = independent_mean
        market_blended = False
        divergence_note = ""
        if briefing.accepted_markets and self.max_market_weight > 0.0:
            top_mkt = briefing.accepted_markets[0]
            mkt_p = min(max(top_mkt.quote.probability_yes, self.binary_clamp[0]), self.binary_clamp[1])
            weight = round(min(self.max_market_weight, self.max_market_weight * top_mkt.diff.confidence_score), 4)
            blended = (1.0 - weight) * independent_mean + weight * mkt_p
            market_blended = True
            delta = independent_mean - mkt_p
            divergence_note = (
                f"Post-independent legal market cross-check ({top_mkt.quote.venue} "
                f"{top_mkt.quote.market_id}, diff_conf={top_mkt.diff.confidence_score:.2f}): "
                f"independent committee pool={independent_mean:.3f} vs market={mkt_p:.3f} "
                f"(delta={delta:+.3f}); applied damped weight={weight:.2f}."
            )

        platt_applied = not model.is_identity_fallback
        final_p = round(min(max(blended, self.binary_clamp[0]), self.binary_clamp[1]), 6)

        reasoning = self._format_private_reasoning(
            question, forecasts, degraded, divergence_note, platt_applied
        )
        return CommitteeForecastResult(
            question=question,
            models_succeeded=tuple(f.model_id for f in forecasts),
            models_degraded=tuple(degraded),
            individual_forecasts=tuple(forecasts),
            probability_yes=final_p,
            independent_raw_binary=round(raw_pool, 6),
            market_blended=market_blended,
            market_divergence_note=divergence_note,
            platt_applied=platt_applied,
            reasoning_summary=reasoning,
            forecast_display=f"{final_p * 100.0:.2f}% Yes",
            warnings=tuple(warnings),
        )

    def _aggregate_mc(
        self,
        question: QuestionSpec,
        briefing: EvidenceBriefing,
        forecasts: list[IndividualModelForecast],
        degraded: list[str],
        warnings: list[str],
    ) -> CommitteeForecastResult:
        pooled = {
            opt: pool_binary([(f.family, f.probabilities_mc[opt]) for f in forecasts
                              if f.probabilities_mc is not None])
            for opt in question.options
        }

        platt_applied = not self.platt_model.is_identity_fallback
        eff_floor = max(MC_SERVER_MIN_PROB, min(self.mc_floor, 1.0 / len(question.options)))
        final_probs = self.platt_model.predict_mc(pooled, question.options, min_prob=eff_floor)

        top_items = sorted(final_probs.items(), key=lambda kv: kv[1], reverse=True)
        disp = ", ".join(f"{opt}: {p * 100.0:.1f}%" for opt, p in top_items)
        reasoning = self._format_private_reasoning(
            question, forecasts, degraded, "", platt_applied
        )
        return CommitteeForecastResult(
            question=question,
            models_succeeded=tuple(f.model_id for f in forecasts),
            models_degraded=tuple(degraded),
            individual_forecasts=tuple(forecasts),
            probability_yes_per_category=final_probs,
            platt_applied=platt_applied,
            reasoning_summary=reasoning,
            forecast_display=disp,
            warnings=tuple(warnings),
        )

    def _aggregate_continuous(
        self,
        question: QuestionSpec,
        briefing: EvidenceBriefing,
        forecasts: list[IndividualModelForecast],
        degraded: list[str],
        warnings: list[str],
    ) -> CommitteeForecastResult:
        assert question.scaling is not None
        sc = question.scaling

        per_model_cdfs: list[list[float]] = []
        for f in forecasts:
            assert f.quantiles is not None
            cdf_i = synthesize_fat_tail_cdf(
                f.quantiles,
                sc,
                protective_weight=self.protective_tail_weight,
                student_t_df=self.student_t_df,
            )
            per_model_cdfs.append(cdf_i)

        n_models = len(per_model_cdfs)
        cdf_len = sc.cdf_size
        mean_cdf = [
            sum(c[i] for c in per_model_cdfs) / n_models
            for i in range(cdf_len)
        ]
        final_cdf = standardize_cdf(
            mean_cdf,
            open_lower_bound=sc.open_lower_bound,
            open_upper_bound=sc.open_upper_bound,
            expected_cdf_size=cdf_len,
            protect_support=True,
        )

        def _cdf_quantile(target_p: float) -> float:
            inbound = sc.inbound_outcome_count
            for i, cval in enumerate(final_cdf):
                if cval >= target_p:
                    u = i / inbound
                    return unscaled_to_scaled(u, sc)
            return sc.range_max

        q25, q50, q75 = _cdf_quantile(0.25), _cdf_quantile(0.50), _cdf_quantile(0.75)
        unit_suffix = f" {question.unit}" if question.unit else ""
        disp = (
            f"P25={q25:.4g}{unit_suffix}, Median={q50:.4g}{unit_suffix}, "
            f"P75={q75:.4g}{unit_suffix} (cdf_size={cdf_len})"
        )
        reasoning = self._format_private_reasoning(question, forecasts, degraded, "", False)
        return CommitteeForecastResult(
            question=question,
            models_succeeded=tuple(f.model_id for f in forecasts),
            models_degraded=tuple(degraded),
            individual_forecasts=tuple(forecasts),
            continuous_cdf=tuple(final_cdf),
            platt_applied=False,
            reasoning_summary=reasoning,
            forecast_display=disp,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _format_private_reasoning(
        question: QuestionSpec,
        forecasts: list[IndividualModelForecast],
        degraded: list[str],
        divergence_note: str,
        platt_applied: bool,
    ) -> str:
        lines: list[str] = [
            f"## Autonomous Multi-Model Committee Forecast ({len(forecasts)} models active)",
            f"- Question ID: {question.question_id} ({question.question_type})",
            f"- Participating Families: {', '.join(f'{f.family} ({f.model_id})' for f in forecasts)}",
        ]
        if degraded:
            lines.append(f"- Graceful Fallbacks: {', '.join(degraded)}")
        if platt_applied:
            lines.append("- Calibration: Chronological out-of-time Platt scaling active.")
        if divergence_note:
            lines.append(f"- Market Cross-Check: {divergence_note}")
        lines.append("\n### Base Rates & Red-Team Premortems")
        for f in forecasts:
            order_tag = "reversed" if f.reversed_briefing else "standard"
            lines.append(f"**{f.family}** (briefing={order_tag}):")
            lines.append(f"- Base rate: {f.base_rate_summary}")
            lines.append(f"- Drivers: {'; '.join(f.key_drivers[:3])}")
            lines.append(f"- Premortem: {f.premortem}")
        return "\n".join(lines)
