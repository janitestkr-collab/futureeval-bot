"""Zero-HITL Autonomous Bot Runner, Crash-Safe Idempotency Ledger & Blind Telemetry Firewall.

Strict Compliance Architecture (`Metaculus post 28751` & `post 38928`):
1. Explicit `--mode dry-run | bot-testing-area | live-tournament` guard (default: `dry-run`).
   - `dry-run`: Strict zero-network offline validation with an isolated in-memory ledger (0 API/key calls).
   - `bot-testing-area`: Hard-locked to unscored `#32977` / `"bot-testing-area"`, paginated to guarantee
     1 verified submission (HTTP 201 forecast + HTTP 201 attached private comment) across all 4 types.
   - `live-tournament`: Enforces the Blind Telemetry Firewall and strict tournament/status/close/my_forecasts checks.
2. Crash-Safe Two-Phase Idempotency Ledger (SQLite or JSON):
   - Uses keyed HMAC-SHA256 for identifiers and stores no probabilities or reasoning.
   - Persists `forecast_posted` immediately after HTTP 201 forecast receipt and BEFORE comment POST so a
     comment 503 never triggers a duplicate forecast POST; re-runs recover only the missing private comment
     or halt on ambiguous state.
   - Supports optional atomic `POST /api/questions/bulk-forecast-comment/` endpoint.
3. Blind Telemetry Firewall: Emits ONLY strict allowlisted aggregate counters (`BLIND_TELEMETRY_ALLOWED_KEYS`).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import math
import os
import sqlite3
import sys
import threading
import time
import urllib.parse
import warnings
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

from futureeval.calibration import CalibrationHistory, parse_utc_timestamp
from futureeval.cdf import synthesize_uniform_cdf
from futureeval.data_fetch import sanitize_env
from futureeval.llm_committee import (
    BudgetExhaustedError,
    CommitteeForecastResult,
    MultiModelCommittee,
    OpenRouterClient,
)
from futureeval.markets import KalshiPublicClient, PolymarketGammaClient
from futureeval.models import CONTINUOUS_QUESTION_TYPES, QuestionSpec, ScalingSpec
from futureeval.payloads import (
    build_forecast_payload,
    build_private_comment_payload,
    serialize_json_strict,
    validate_forecast_payload,
)
from futureeval.research import (
    AskNewsClient,
    DEFAULT_USER_AGENT,
    DivergentResearchPipeline,
    EvidenceWindow,
    HttpStatusError,
    HttpTransport,
    PublicEvidenceClient,
    PrimarySourceExtractor,
    urllib_transport,
)

METACULUS_API_BASE = "https://www.metaculus.com/api"
VALID_MODES = frozenset({"dry-run", "bot-testing-area", "live-tournament"})
BOT_TESTING_AREA_IDENTIFIERS = frozenset({"32977", "bot-testing-area"})
SMOKE_REQUIRED_TYPES: tuple[str, ...] = ("binary", "multiple_choice", "numeric", "discrete")
LEDGER_BLOCKING_STATUSES = frozenset({"reserved", "forecast_posted", "submitted", "ambiguous"})

# Exact strict allowlist of top-level keys permitted out of the Blind Telemetry Firewall.
BLIND_TELEMETRY_ALLOWED_KEYS = frozenset(
    {
        "mode",
        "tournament",
        "attempted",
        "submitted",
        "skipped_duplicate",
        "http_200",
        "errors",
        "credits_remaining",
        "budget_halted",
        "finished_at_utc",
    }
)


def _blocked_dry_run_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
) -> tuple[int, bytes, dict[str, str]]:
    del method, url, headers, body, timeout
    raise RuntimeError("Network transport is strictly disabled in dry-run mode")


class _RunDeadlineExceeded(Exception):
    """Internal control-flow signal when the soft wall-clock run deadline is reached."""


class _WriteEligibilityExpired(Exception):
    """Internal signal raised strictly before HTTP POST dispatch when close/open bounds expire."""


class _RecoveryLookupAmbiguous(RuntimeError):
    """Internal control-flow signal to halt remaining writes when crash-recovery verification is ambiguous."""


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _strictest_timestamp(candidates: Sequence[Any], *, pick: str) -> tuple[bool, str | None]:
    """Validate every non-empty timestamp candidate and return `(ok, earliest|latest)`."""
    best_dt: datetime | None = None
    best_raw: str | None = None
    for raw in candidates:
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if not isinstance(raw, str):
            return False, None
        try:
            dt = parse_utc_timestamp(raw, date_only_end_of_day=False).astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            return False, None
        if best_dt is None or (pick == "earliest" and dt < best_dt) or (pick == "latest" and dt > best_dt):
            best_dt = dt
            best_raw = raw
    return True, best_raw


def _parse_forecast_start_time(obj: dict[str, Any]) -> float | None:
    """Parse optional `start_time` (epoch float or ISO-8601 string) from ForecastSerializer."""
    raw = obj.get("start_time")
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("Invalid boolean start_time")
    if isinstance(raw, (int, float)):
        ts = float(raw)
        if not math.isfinite(ts) or ts <= 0.0:
            raise ValueError("Invalid numeric start_time")
        return ts
    if isinstance(raw, str) and raw.strip():
        return parse_utc_timestamp(raw.strip(), date_only_end_of_day=False).timestamp()
    raise ValueError("Invalid start_time type")


def _extract_author_id(obj: dict[str, Any]) -> int | None:
    """Extract optional integer author ID from a comment or forecast serializer dict."""
    if "author_id" in obj and obj.get("author_id") is not None:
        raw = obj.get("author_id")
        if isinstance(raw, bool):
            raise ValueError("Invalid boolean author_id")
        return int(raw)
    if "author" in obj and obj.get("author") is not None:
        raw_author = obj.get("author")
        if isinstance(raw_author, dict):
            aid = raw_author.get("id")
            if aid is None:
                return None
            if isinstance(aid, bool):
                raise ValueError("Invalid boolean author.id")
            return int(aid)
        if isinstance(raw_author, bool):
            raise ValueError("Invalid boolean author")
        if isinstance(raw_author, int) or (isinstance(raw_author, str) and raw_author.strip().isdigit()):
            return int(raw_author)
        raise ValueError("Invalid author field")
    return None


def _extract_canonical_forecast_vector(
    question: QuestionSpec,
    forecast_obj: dict[str, Any],
    *,
    tol: float = 1e-4,
) -> list[float] | None:
    """Extract and type-check canonical forecast values from ForecastSerializer or request payload.

    Supports real Metaculus `ForecastSerializer` payloads (which provide `forecast_values` and
    `start_time` without `question_id`/`question`) as well as explicit request fields
    (`probability_yes`, `probability_yes_per_category`, `continuous_cdf`).
    """
    if not isinstance(forecast_obj, dict) or not forecast_obj:
        return None

    qtype = question.question_type
    raw_py = forecast_obj.get("probability_yes")
    raw_mc = forecast_obj.get("probability_yes_per_category")
    raw_cdf = forecast_obj.get("continuous_cdf")
    raw_fv = forecast_obj.get("forecast_values")

    if qtype == "binary":
        if raw_mc is not None or raw_cdf is not None:
            return None
        vec_py: list[float] | None = None
        if raw_py is not None:
            if not _is_finite_number(raw_py):
                return None
            p = float(raw_py)
            if not (0.0 <= p <= 1.0):
                return None
            vec_py = [1.0 - p, p]

        vec_fv: list[float] | None = None
        if raw_fv is not None:
            if not isinstance(raw_fv, list) or len(raw_fv) != 2:
                return None
            if not all(_is_finite_number(x) for x in raw_fv):
                return None
            v0, v1 = float(raw_fv[0]), float(raw_fv[1])
            if not (0.0 <= v0 <= 1.0 and 0.0 <= v1 <= 1.0):
                return None
            if abs((v0 + v1) - 1.0) > 1e-3:
                return None
            vec_fv = [v0, v1]

        if vec_py is not None and vec_fv is not None:
            if max(abs(a - b) for a, b in zip(vec_py, vec_fv)) > tol:
                return None
        return vec_py if vec_py is not None else vec_fv

    if qtype == "multiple_choice":
        if raw_py is not None or raw_cdf is not None:
            return None
        opts = question.options
        k = len(opts)
        if k < 2:
            return None

        raw_opts = forecast_obj.get("options")
        if raw_opts is not None:
            if (
                not isinstance(raw_opts, list)
                or len(raw_opts) != k
                or not all(isinstance(o, str) for o in raw_opts)
                or len(set(raw_opts)) != k
                or set(raw_opts) != set(opts)
            ):
                return None

        def _align_mc_list(vals: list[float]) -> list[float]:
            if raw_opts is None:
                return vals
            by_opt = dict(zip(raw_opts, vals))
            return [by_opt[opt] for opt in opts]

        vec_mc: list[float] | None = None
        if raw_mc is not None:
            if isinstance(raw_mc, dict):
                if set(raw_mc.keys()) != set(opts):
                    return None
                vals: list[float] = []
                for opt in opts:
                    v = raw_mc.get(opt)
                    if not _is_finite_number(v):
                        return None
                    fv = float(v)
                    if not (0.0 <= fv <= 1.0):
                        return None
                    vals.append(fv)
                if abs(sum(vals) - 1.0) > 1e-2:
                    return None
                vec_mc = vals
            elif isinstance(raw_mc, list):
                if len(raw_mc) != k or not all(_is_finite_number(x) for x in raw_mc):
                    return None
                vals = [float(x) for x in raw_mc]
                if any(not (0.0 <= fv <= 1.0) for fv in vals) or abs(sum(vals) - 1.0) > 1e-2:
                    return None
                vec_mc = _align_mc_list(vals)
            else:
                return None

        vec_fv = None
        if raw_fv is not None:
            if not isinstance(raw_fv, list) or len(raw_fv) != k:
                return None
            if not all(_is_finite_number(x) for x in raw_fv):
                return None
            vals = [float(x) for x in raw_fv]
            if any(not (0.0 <= fv <= 1.0) for fv in vals) or abs(sum(vals) - 1.0) > 1e-2:
                return None
            vec_fv = _align_mc_list(vals)

        if vec_mc is not None and vec_fv is not None:
            if max(abs(a - b) for a, b in zip(vec_mc, vec_fv)) > tol:
                return None
        return vec_mc if vec_mc is not None else vec_fv

    if qtype in CONTINUOUS_QUESTION_TYPES:
        if raw_py is not None or raw_mc is not None:
            return None
        if question.scaling is None:
            return None
        expected_len = question.scaling.cdf_size

        def _parse_cdf_list(raw_list: Any) -> list[float] | None:
            if not isinstance(raw_list, list) or len(raw_list) != expected_len:
                return None
            if not all(_is_finite_number(x) for x in raw_list):
                return None
            vals = [float(x) for x in raw_list]
            if any(not (0.0 <= fv <= 1.0) for fv in vals):
                return None
            for i in range(len(vals) - 1):
                if vals[i] > vals[i + 1] + 1e-9:
                    return None
            return vals

        vec_cdf = _parse_cdf_list(raw_cdf) if raw_cdf is not None else None
        if raw_cdf is not None and vec_cdf is None:
            return None
        vec_fv = _parse_cdf_list(raw_fv) if raw_fv is not None else None
        if raw_fv is not None and vec_fv is None:
            return None

        if vec_cdf is not None and vec_fv is not None:
            if max(abs(a - b) for a, b in zip(vec_cdf, vec_fv)) > tol:
                return None
        return vec_cdf if vec_cdf is not None else vec_fv

    return None


def _extract_project_refs(post: dict[str, Any]) -> tuple[list[tuple[str | None, str | None]], set[str]]:
    """Extract paired `(numeric_id, slug)` project references and top-level numeric IDs.

    Deliberately excludes non-tournament containers like `category` / `categories`.
    """
    refs: list[tuple[str | None, str | None]] = []
    top_level_numeric_ids: set[str] = set()

    def _norm_id(val: Any) -> str | None:
        if val is None or isinstance(val, bool):
            return None
        s = str(val).strip().lower()
        return s if s else None

    def _norm_slug(val: Any) -> str | None:
        if isinstance(val, str) and val.strip():
            return val.strip().lower()
        return None

    def _add_proj(obj: Any, *, is_top_level: bool = False) -> None:
        if isinstance(obj, dict):
            pid = _norm_id(obj.get("id"))
            slug = _norm_slug(obj.get("slug"))
            if pid is not None or slug is not None:
                refs.append((pid, slug))
                if is_top_level and pid is not None and pid.isdigit():
                    top_level_numeric_ids.add(pid)
        elif isinstance(obj, int) and not isinstance(obj, bool):
            pid = str(obj)
            refs.append((pid, None))
            if is_top_level:
                top_level_numeric_ids.add(pid)
        elif isinstance(obj, str) and obj.strip():
            s = obj.strip().lower()
            if s.isdigit():
                refs.append((s, None))
                if is_top_level:
                    top_level_numeric_ids.add(s)
            else:
                refs.append((None, s))

    projects = post.get("projects")
    if isinstance(projects, dict):
        # Strictly exclude "category" / "categories": only inspect tournament/series/default project containers
        for key in ("tournament", "tournaments", "question_series", "default_project"):
            val = projects.get(key)
            if isinstance(val, list):
                for item in val:
                    _add_proj(item)
            elif val is not None:
                _add_proj(val)
    elif isinstance(projects, list):
        for item in projects:
            _add_proj(item)

    for top_key in ("tournament", "tournament_id", "project_id"):
        if post.get(top_key) is not None:
            _add_proj(post.get(top_key), is_top_level=True)

    return refs, top_level_numeric_ids


def _tournament_matches(post: dict[str, Any], expected_tournament: str) -> bool:
    """Strictly verify tournament/project membership and reject ANY numeric ID / slug conflict."""
    expected = expected_tournament.strip().lower()
    if not expected:
        return False

    refs, top_level_numeric_ids = _extract_project_refs(post)
    if not refs:
        return False

    if expected in BOT_TESTING_AREA_IDENTIFIERS:
        exp_id = "32977"
        exp_slug = "bot-testing-area"
        # Reject any top-level numeric ID conflict
        if any(tid != exp_id for tid in top_level_numeric_ids):
            return False
        matched_exact = False
        matched_slug_only = False
        for pid, slug in refs:
            # Reject any project object pairing testing slug with wrong numeric ID or vice versa
            if slug == exp_slug and pid is not None and pid != exp_id:
                return False
            if pid == exp_id and slug is not None and slug != exp_slug:
                return False
            if pid == exp_id:
                matched_exact = True
            elif pid is None and slug == exp_slug:
                matched_slug_only = True
        if matched_exact:
            return True
        if matched_slug_only:
            # Never let a slug-only ref override a different numeric tournament/project ID on the post
            if any(pid is not None and pid.isdigit() and pid != exp_id for pid, _ in refs):
                return False
            return True
        return False

    if expected.isdigit():
        if any(tid != expected for tid in top_level_numeric_ids):
            return False
        return any(pid == expected for pid, _ in refs)

    # Non-testing slug target
    matched_refs = [(pid, slug) for pid, slug in refs if slug == expected]
    if not matched_refs:
        return False
    matched_numeric_ids = {pid for pid, _ in matched_refs if pid is not None and pid.isdigit()}
    if len(matched_numeric_ids) > 1:
        return False
    if top_level_numeric_ids:
        if matched_numeric_ids and any(tid not in matched_numeric_ids for tid in top_level_numeric_ids):
            return False
        if not matched_numeric_ids:
            # Top-level numeric ID present without matching project ID -> reject ambiguous/conflicting target
            other_numeric = {pid for pid, slug in refs if pid is not None and pid.isdigit() and slug != expected}
            if other_numeric & top_level_numeric_ids:
                return False
    return True


def _has_existing_my_forecasts(question_obj: dict[str, Any]) -> bool | None:
    """Inspect `question.my_forecasts`.

    Returns:
      True  -> server reports an existing forecast (`latest` present or non-empty `history`).
      False -> server EXPLICITLY confirms empty (`latest is None` AND `history == []`).
      None  -> UNKNOWN (missing, `None`, `{}`, or incomplete dict — must verify via authenticated lookup).
    """
    if "my_forecasts" not in question_obj:
        return None
    mf = question_obj.get("my_forecasts")
    if mf is None:
        return None
    if isinstance(mf, dict):
        if mf.get("latest") is not None:
            return True
        history = mf.get("history")
        if isinstance(history, list) and len(history) > 0:
            return True
        if "latest" in mf and "history" in mf and mf["latest"] is None and isinstance(history, list) and len(history) == 0:
            return False
        return None
    return None


@dataclass(frozen=True)
class OpenQuestionEnvelope:
    """Normalized open Metaculus question ready for autonomous research & forecasting."""

    question: QuestionSpec
    resolution_criteria: str = ""
    background: str = ""
    scheduled_close_time: str | None = None
    actual_close_time: str | None = None
    write_open_time: str | None = None
    has_existing_server_forecast: bool | None = False
    latest_server_forecast: dict[str, Any] | None = None

    def is_open_for_write(self, now_utc: datetime) -> bool:
        """Re-verify open/close bounds against a fresh UTC-aware clock before write actions."""
        if now_utc.tzinfo is None:
            return False
        try:
            now_u = now_utc.astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            return False
        sched_raw = self.scheduled_close_time
        if not sched_raw:
            return False
        try:
            if parse_utc_timestamp(sched_raw, date_only_end_of_day=False).astimezone(timezone.utc) <= now_u:
                return False
        except (ValueError, TypeError, OverflowError):
            return False
        for close_raw in (self.actual_close_time, self.question.actual_close_time):
            if close_raw:
                try:
                    if parse_utc_timestamp(close_raw, date_only_end_of_day=False).astimezone(timezone.utc) <= now_u:
                        return False
                except (ValueError, TypeError, OverflowError):
                    return False
        for open_raw in (self.question.open_time, self.write_open_time):
            if open_raw:
                try:
                    if parse_utc_timestamp(open_raw, date_only_end_of_day=False).astimezone(timezone.utc) > now_u:
                        return False
                except (ValueError, TypeError, OverflowError):
                    return False
        return True

    @classmethod
    def from_api_post(
        cls,
        post: dict[str, Any],
        *,
        expected_tournament: str | None = None,
        strict_write_checks: bool = False,
        now_utc: datetime | None = None,
    ) -> OpenQuestionEnvelope | None:
        if not isinstance(post, dict):
            return None
        q = post.get("question")
        if not isinstance(q, dict):
            return None
        qtype = str(q.get("type") or "")
        if qtype not in {"binary", "multiple_choice", "numeric", "discrete", "date"}:
            return None

        raw_post_id = post.get("id")
        raw_q_id = q.get("id")
        if (
            isinstance(raw_post_id, bool)
            or isinstance(raw_q_id, bool)
            or raw_post_id is None
            or raw_q_id is None
        ):
            return None
        try:
            post_id = int(raw_post_id)
            question_id = int(raw_q_id)
        except (TypeError, ValueError):
            return None

        # Verify post <-> question link consistency
        if q.get("post_id") is not None:
            if isinstance(q.get("post_id"), bool) or int(q["post_id"]) != post_id:
                return None

        # Reject structurally malformed my_forecasts (non-dict/non-None); preserve None as UNKNOWN
        raw_mf = q.get("my_forecasts")
        if raw_mf is not None and not isinstance(raw_mf, dict):
            return None
        existing_mf = _has_existing_my_forecasts(q)

        if strict_write_checks:
            now = now_utc or datetime.now(timezone.utc)
            post_status = str(post.get("status") or "").strip().lower()
            q_status = str(q.get("status") or "").strip().lower()
            if post_status != "open" or q_status != "open":
                return None

            if expected_tournament is not None and not _tournament_matches(post, expected_tournament):
                return None

            try:
                if now.tzinfo is None:
                    return None
                now_u = now.astimezone(timezone.utc)
            except (ValueError, TypeError, OverflowError):
                return None

            ok_s, sched_close_raw = _strictest_timestamp(
                (q.get("scheduled_close_time"), post.get("scheduled_close_time")), pick="earliest"
            )
            if not ok_s or not sched_close_raw:
                return None
            if parse_utc_timestamp(sched_close_raw, date_only_end_of_day=False).astimezone(timezone.utc) <= now_u:
                return None

            ok_a, actual_close_raw = _strictest_timestamp(
                (q.get("actual_close_time"), post.get("actual_close_time")), pick="earliest"
            )
            if not ok_a:
                return None
            if actual_close_raw and parse_utc_timestamp(actual_close_raw, date_only_end_of_day=False).astimezone(timezone.utc) <= now_u:
                return None

            ok_o_min, open_earliest = _strictest_timestamp(
                (q.get("open_time"), post.get("open_time")), pick="earliest"
            )
            ok_o_max, open_latest = _strictest_timestamp(
                (q.get("open_time"), post.get("open_time")), pick="latest"
            )
            if not ok_o_min or not ok_o_max:
                return None
            if open_latest and parse_utc_timestamp(open_latest, date_only_end_of_day=False).astimezone(timezone.utc) > now_u:
                return None
        else:
            sched_close_raw = q.get("scheduled_close_time") or post.get("scheduled_close_time")
            actual_close_raw = q.get("actual_close_time") or post.get("actual_close_time")
            open_earliest = q.get("open_time") or post.get("open_time")
            open_latest = open_earliest

        scaling_obj = None
        if qtype in CONTINUOUS_QUESTION_TYPES:
            raw_sc = dict(q.get("scaling") or {})
            if "open_lower_bound" not in raw_sc and q.get("open_lower_bound") is not None:
                raw_sc["open_lower_bound"] = q.get("open_lower_bound")
            if "open_upper_bound" not in raw_sc and q.get("open_upper_bound") is not None:
                raw_sc["open_upper_bound"] = q.get("open_upper_bound")
            if "inbound_outcome_count" not in raw_sc and q.get("inbound_outcome_count") is not None:
                raw_sc["inbound_outcome_count"] = q.get("inbound_outcome_count")
            try:
                scaling_obj = ScalingSpec.from_api_dict(raw_sc, question_type=qtype)
            except ValueError:
                return None

        options = tuple(str(o) for o in (q.get("options") or ()))
        close_time = sched_close_raw or actual_close_raw
        try:
            spec = QuestionSpec(
                question_id=question_id,
                post_id=post_id,
                question_type=qtype,
                title=str(q.get("title") or post.get("title") or ""),
                options=options,
                scaling=scaling_obj,
                question_weight=float(q.get("question_weight", 1.0) or 1.0),
                unit=str(q.get("unit") or ""),
                actual_close_time=close_time,
                open_time=open_earliest,
                actual_resolve_time=q.get("scheduled_resolve_time") or post.get("scheduled_resolve_time"),
            )
        except ValueError:
            return None

        criteria_parts = [
            str(q.get("resolution_criteria") or "").strip(),
            str(q.get("fine_print") or "").strip(),
        ]
        criteria = "\n\n".join(p for p in criteria_parts if p)
        background = str(q.get("description") or post.get("description") or "").strip()
        latest_mf: dict[str, Any] | None = None
        if isinstance(raw_mf, dict) and isinstance(raw_mf.get("latest"), dict) and raw_mf["latest"]:
            latest_mf = dict(raw_mf["latest"])

        return cls(
            question=spec,
            resolution_criteria=criteria,
            background=background,
            scheduled_close_time=close_time,
            actual_close_time=actual_close_raw,
            write_open_time=open_latest,
            has_existing_server_forecast=existing_mf,
            latest_server_forecast=latest_mf,
        )


# --- Crash-Safe Two-Phase Idempotency Ledger (SHA-256 Hashed IDs, SQLite + JSON) ---


class ForecastLedger:
    """Crash-safe two-phase 1-forecast-per-question idempotency ledger (SQLite or JSON).
    Privacy and durability:
    - Write modes require keyed HMAC-SHA256 identifiers, with no persisted
      probability vectors, question content or reasoning.
    - An exclusive lock covers the full run. Reserve before the first POST.
        `forecast_posted` -> persisted IMMEDIATELY after HTTP 201 forecast receipt, BEFORE comment POST
        `submitted`       -> persisted after HTTP 201 private comment receipt + attachment verification
        `ambiguous`       -> persisted on uncertain forecast POST timeout/disconnect (blocks blind retry)
    - Separates `dry-run` from write modes and supports pure in-memory SQLite (`":memory:"`).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        require_existing: bool = False,
        create_only: bool = False,
        hash_namespace: str = "futureeval-ledger-v2",
        hmac_key: str | bytes | None = None,
    ) -> None:
        self._is_memory = str(path) == ":memory:"
        self.path = Path(path) if not self._is_memory else Path(":memory:")
        self._namespace = str(hash_namespace)
        self._is_json = (not self._is_memory) and self.path.suffix.lower() == ".json"
        self._mem_conn: sqlite3.Connection | None = None

        resolved_key: bytes | None = None
        if hmac_key is not None:
            if isinstance(hmac_key, bytes) and hmac_key:
                resolved_key = hmac_key
            elif isinstance(hmac_key, str) and hmac_key.strip():
                resolved_key = hmac_key.strip().encode("utf-8")
        if resolved_key is None:
            env_hmac = os.environ.get("LEDGER_HMAC_KEY", "").strip()
            if env_hmac:
                resolved_key = env_hmac.encode("utf-8")
        if resolved_key is None:
            env_tok = os.environ.get("METACULUS_TOKEN", "").strip()
            if env_tok:
                resolved_key = env_tok.encode("utf-8")

        if resolved_key is not None:
            self._hmac_key_bytes = resolved_key
            self.uses_secret_hmac_key = True
        else:
            self._hmac_key_bytes = self._namespace.encode("utf-8")
            self.uses_secret_hmac_key = False
            if not self._is_memory:
                warnings.warn(
                    "ForecastLedger HMAC key is unset (set LEDGER_HMAC_KEY or METACULUS_TOKEN); "
                    "using non-secret namespace fallback.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self._owner: int | None = None
        if self._is_memory:
            self._init_sqlite()
            return
        if self.path.is_symlink():
            raise RuntimeError("Ledger aliases are not allowed")
        self.path = self.path.resolve()
        if not require_existing:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.writer():
            exists = self.path.exists()
            if require_existing and not exists:
                raise FileNotFoundError("Private ledger unavailable")
            if create_only and exists:
                raise FileExistsError("Ledger already exists")
            if exists and (not self.path.is_file() or self.path.stat().st_nlink != 1
                           or not self.path.stat().st_size):
                raise RuntimeError("Invalid ledger file")
            if self._is_json:
                if not exists:
                    self._write_json_atomic({"schema_version": 2, "records": {}})
                self._read_json()
            elif not exists:
                self.path.touch(mode=0o600, exist_ok=False)
                self._init_sqlite()
            else:
                self.check_ready()

    @contextlib.contextmanager
    def writer(self):
        """Exclusive across initialization and each complete run, including HTTP calls.

        No timeout takeover. An interrupted process leaves a lock for manual reconciliation.
        """
        if self._is_memory:
            yield
            return
        lock = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        try:
            self._lock_stat = os.fstat(fd)
        finally:
            os.close(fd)
        self._owner = threading.get_ident()
        interrupted = False
        try:
            yield
        except BaseException as exc:
            interrupted = not isinstance(exc, Exception)
            raise
        finally:
            try:
                if not interrupted:
                    self._check_lock()
                    lock.unlink()
            finally:
                self._owner = None

    def _check_lock(self) -> None:
        lock = self.path.with_name(self.path.name + ".lock")
        if self._owner != threading.get_ident() or not os.path.samestat(self._lock_stat, lock.lstat()):
            raise RuntimeError("Ledger ownership lost")

    def check_ready(self) -> None:
        if self._is_memory or not getattr(self, "uses_secret_hmac_key", False):
            raise RuntimeError("Write mode requires private keyed state")
        self._check_lock()
        if self._is_json:
            self._read_json()
            return
        with self._sqlite_conn() as conn:
            if conn.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
                raise RuntimeError("Ledger integrity check failed")
            statuses = conn.execute("SELECT DISTINCT status FROM forecasted_questions_v2")
            if any(row[0] not in LEDGER_BLOCKING_STATUSES for row in statuses):
                raise RuntimeError("Invalid ledger state")

    def close(self) -> None:
        if self._mem_conn is not None:
            try:
                self._mem_conn.close()
            finally:
                self._mem_conn = None

    @contextlib.contextmanager
    def _sqlite_conn(self, *, initialize: bool = False):
        if self._is_memory:
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:")
            yield self._mem_conn
        else:
            if self._owner is not None:
                self._check_lock()
            conn = sqlite3.connect(self.path.as_uri() + "?mode=rw", uri=True, timeout=0)
            try:
                journal = "PRAGMA journal_mode=WAL" if initialize else "PRAGMA journal_mode"
                if conn.execute(journal).fetchone()[0] != "wal":
                    raise RuntimeError("Persistent WAL required")
                conn.execute("PRAGMA synchronous=FULL")
                if conn.execute("PRAGMA synchronous").fetchone()[0] != 2:
                    raise RuntimeError("Full synchronization required")
                if not initialize:
                    binding = conn.execute("SELECT digest FROM ledger_identity").fetchall()
                    if binding != [(self._hmac_hex("key", "binding"),)]:
                        raise RuntimeError("Unexpected ledger identity")
                yield conn
            finally:
                conn.close()

    def _init_sqlite(self) -> None:
        with self._sqlite_conn(initialize=True) as conn:
            if not self._is_memory:
                conn.execute("CREATE TABLE ledger_identity (digest TEXT NOT NULL)")
                conn.execute("INSERT INTO ledger_identity VALUES (?)", (self._hmac_hex("key", "binding"),))
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS forecasted_questions_v2 (
                    question_hash TEXT PRIMARY KEY,
                    post_hash TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    tournament_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    forecast_http_status INTEGER,
                    comment_http_status INTEGER,
                    recorded_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _hmac_hex(self, domain: str, value: str) -> str:
        key = getattr(self, "_hmac_key_bytes", self._namespace.encode("utf-8"))
        msg = f"{self._namespace}:{domain}:{value}".encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def _hash_question(self, question_id: int, mode: str) -> str:
        return self._hmac_hex("q", f"{mode}:{int(question_id)}")

    def _hash_post(self, post_id: int, mode: str) -> str:
        return self._hmac_hex("p", f"{mode}:{int(post_id)}")

    def _hash_tournament(self, tournament: str) -> str:
        return self._hmac_hex("t", str(tournament).strip().lower())

    def _write_json_atomic(self, data: dict[str, Any]) -> None:
        tmp_path = self.path.with_suffix(".json.tmp")
        data["binding"] = self._hmac_hex("key", "binding")
        serialized = serialize_json_strict(data)
        with open(tmp_path, "x", encoding="utf-8") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(self.path)

    def _read_json(self) -> dict[str, Any]:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("records"), dict):
            raise RuntimeError("Corrupt JSON ledger structure")
        if (data.get("binding") != self._hmac_hex("key", "binding")
                or any(not isinstance(row, dict) or row.get("status") not in LEDGER_BLOCKING_STATUSES
                       for row in data["records"].values())):
            raise RuntimeError("Invalid JSON ledger identity or status")
        return data

    def get_status(self, question_id: int, *, mode: str = "live-tournament") -> str | None:
        qhash = self._hash_question(question_id, mode)
        if self._is_json:
            rec = self._read_json()["records"].get(qhash)
            return str(rec["status"]) if isinstance(rec, dict) and "status" in rec else None
        with self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT status FROM forecasted_questions_v2 WHERE question_hash = ?",
                (qhash,),
            ).fetchone()
            return str(row[0]) if row else None

    def has_forecasted(self, question_id: int, *, mode: str | None = None) -> bool:
        modes_to_check = (mode,) if mode is not None else ("live-tournament", "bot-testing-area")
        for m in modes_to_check:
            st = self.get_status(question_id, mode=m)
            if st in LEDGER_BLOCKING_STATUSES:
                return True
        return False

    def record_forecast_posted(
        self,
        *,
        question_id: int,
        post_id: int,
        mode: str,
        tournament: str,
        forecast_http_status: int,
    ) -> None:
        """Phase 1 durable commit: immediately record `forecast_posted` BEFORE comment POST."""
        self._upsert_state(
            question_id=question_id,
            post_id=post_id,
            mode=mode,
            tournament=tournament,
            status="forecast_posted",
            forecast_http_status=forecast_http_status,
            comment_http_status=None,
            allow_transition_from=frozenset({"reserved"}),
        )

    def mark_comment_submitted(
        self,
        *,
        question_id: int,
        post_id: int,
        mode: str,
        tournament: str,
        forecast_http_status: int | None,
        comment_http_status: int,
    ) -> None:
        """Phase 2 durable commit: transition `forecast_posted` -> `submitted`."""
        self._upsert_state(
            question_id=question_id,
            post_id=post_id,
            mode=mode,
            tournament=tournament,
            status="submitted",
            forecast_http_status=forecast_http_status,
            comment_http_status=comment_http_status,
            allow_transition_from=frozenset({"forecast_posted", "reserved"}),
        )

    def record_ambiguous(
        self,
        *,
        question_id: int,
        post_id: int,
        mode: str,
        tournament: str,
    ) -> None:
        """Persist `ambiguous` state after an uncertain forecast POST failure to prevent blind duplicate POST."""
        self._upsert_state(
            question_id=question_id,
            post_id=post_id,
            mode=mode,
            tournament=tournament,
            status="ambiguous",
            forecast_http_status=None,
            comment_http_status=None,
            allow_transition_from=frozenset({"reserved", "ambiguous"}),
        )

    def record_forecast(
        self,
        *,
        question_id: int,
        post_id: int,
        mode: str,
        tournament: str,
        status: str,
        forecast_http_status: int | None = None,
        comment_http_status: int | None = None,
    ) -> None:
        """Single-step record insert (used for atomic submissions or direct ledger callers)."""
        self._upsert_state(
            question_id=question_id,
            post_id=post_id,
            mode=mode,
            tournament=tournament,
            status=status,
            forecast_http_status=forecast_http_status,
            comment_http_status=comment_http_status,
            allow_transition_from=frozenset({"reserved"}) if status == "submitted" else frozenset(),
        )

    def _upsert_state(self, **values: Any) -> None:
        if self._is_memory or self._owner == threading.get_ident():
            if not self._is_memory:
                self._check_lock()
            self._write_state(**values)
        else:
            with self.writer():
                self._write_state(**values)

    def release_rejected(self, question_id: int, mode: str) -> None:
        """Allow retry only after a confirmed empty server lookup."""
        self._check_lock()
        key = self._hash_question(question_id, mode)
        if self._is_json:
            data = self._read_json()
            if data["records"][key]["status"] != "reserved":
                raise RuntimeError("Reservation missing")
            del data["records"][key]
            self._write_json_atomic(data)
        else:
            with self._sqlite_conn() as conn:
                if conn.execute("DELETE FROM forecasted_questions_v2 WHERE question_hash=? AND status='reserved'",
                                (key,)).rowcount != 1:
                    raise RuntimeError("Reservation missing")
                conn.commit()

    def _write_state(
        self,
        *,
        question_id: int,
        post_id: int,
        mode: str,
        tournament: str,
        status: str,
        forecast_http_status: int | None,
        comment_http_status: int | None,
        allow_transition_from: frozenset[str],
    ) -> None:
        if status not in LEDGER_BLOCKING_STATUSES:
            raise ValueError("Unknown ledger state")
        qhash = self._hash_question(question_id, mode)
        phash = self._hash_post(post_id, mode)
        thash = self._hash_tournament(tournament)
        ts = datetime.now(timezone.utc).isoformat()

        if self._is_json:
            data = self._read_json()
            records = data["records"]
            existing = records.get(qhash)
            if existing is not None:
                prev_status = str(existing.get("status") or "")
                if prev_status not in allow_transition_from:
                    raise RuntimeError("Idempotency violation: duplicate record transition blocked")
                existing["status"] = str(status)
                if forecast_http_status is not None:
                    existing["forecast_http_status"] = int(forecast_http_status)
                if comment_http_status is not None:
                    existing["comment_http_status"] = int(comment_http_status)
                existing["updated_at_utc"] = ts
            else:
                records[qhash] = {
                    "question_hash": qhash,
                    "post_hash": phash,
                    "mode": str(mode),
                    "tournament_hash": thash,
                    "status": str(status),
                    "forecast_http_status": forecast_http_status,
                    "comment_http_status": comment_http_status,
                    "recorded_at_utc": ts,
                    "updated_at_utc": ts,
                }
            self._write_json_atomic(data)
            return

        with self._sqlite_conn() as conn:
            row = conn.execute(
                "SELECT status, forecast_http_status FROM forecasted_questions_v2 WHERE question_hash = ?",
                (qhash,),
            ).fetchone()
            if row is not None:
                prev_status = str(row[0])
                if prev_status not in allow_transition_from:
                    raise RuntimeError("Idempotency violation: duplicate record transition blocked")
                eff_fc_status = forecast_http_status if forecast_http_status is not None else row[1]
                conn.execute(
                    """
                    UPDATE forecasted_questions_v2
                    SET status = ?, forecast_http_status = ?, comment_http_status = ?, updated_at_utc = ?
                    WHERE question_hash = ?
                    """,
                    (str(status), eff_fc_status, comment_http_status, ts, qhash),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO forecasted_questions_v2 (
                        question_hash, post_hash, mode, tournament_hash, status,
                        forecast_http_status, comment_http_status, recorded_at_utc, updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        qhash,
                        phash,
                        str(mode),
                        thash,
                        str(status),
                        forecast_http_status,
                        comment_http_status,
                        ts,
                        ts,
                    ),
                )
            conn.commit()

    def count(self) -> int:
        if self._is_json:
            return len(self._read_json()["records"])
        with self._sqlite_conn() as conn:
            row = conn.execute("SELECT COUNT(*) FROM forecasted_questions_v2").fetchone()
            return int(row[0]) if row else 0


# --- Blind Telemetry Firewall ---


@dataclass
class BlindTelemetrySummary:
    """Strictly allowlisted aggregate counters emitted by the Blind Telemetry Firewall."""

    mode: str
    tournament: str
    attempted: int = 0
    submitted: int = 0
    skipped_duplicate: int = 0
    http_200: int = 0
    errors: int = 0
    credits_remaining: float | None = None
    budget_halted: bool = False
    finished_at_utc: str = ""

    def to_blind_dict(self) -> dict[str, Any]:
        credits_val: float | None = None
        if self.credits_remaining is not None and math.isfinite(float(self.credits_remaining)):
            credits_val = round(float(self.credits_remaining), 4)
        raw = {
            "mode": str(self.mode),
            "tournament": str(self.tournament),
            "attempted": int(self.attempted),
            "submitted": int(self.submitted),
            "skipped_duplicate": int(self.skipped_duplicate),
            "http_200": int(self.http_200),
            "errors": int(self.errors),
            "credits_remaining": credits_val,
            "budget_halted": bool(self.budget_halted),
            "finished_at_utc": str(self.finished_at_utc or datetime.now(timezone.utc).isoformat()),
        }
        assert set(raw.keys()) == BLIND_TELEMETRY_ALLOWED_KEYS
        return raw


class BlindTelemetryFirewall:
    """Enforces zero forecast/reasoning/question leakage on stdout (`post 28751` HITL guard)."""

    def __init__(self, *, mode: str, tournament: str, stream: TextIO | None = None) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode: {mode!r}")
        self.summary = BlindTelemetrySummary(mode=mode, tournament=str(tournament))
        self._stream = stream if stream is not None else sys.stdout

    def record_duplicate_skip(self) -> None:
        self.summary.skipped_duplicate += 1

    def record_attempt(self) -> None:
        self.summary.attempted += 1

    def record_http_success(self, status_code: int) -> None:
        if int(status_code) == 201:
            self.summary.http_200 += 1

    def record_submission(self) -> None:
        self.summary.submitted += 1

    def record_error(self) -> None:
        self.summary.errors += 1

    def update_credits(self, credits_remaining: float | None) -> None:
        if credits_remaining is None or not math.isfinite(float(credits_remaining)):
            self.summary.credits_remaining = None
        else:
            self.summary.credits_remaining = float(credits_remaining)

    def mark_budget_halted(self) -> None:
        self.summary.budget_halted = True

    def emit_summary(self) -> dict[str, Any]:
        """Serialize ONLY strict allowlisted aggregate counters to the output stream."""
        self.summary.finished_at_utc = datetime.now(timezone.utc).isoformat()
        payload = self.summary.to_blind_dict()
        for k, v in payload.items():
            if k not in BLIND_TELEMETRY_ALLOWED_KEYS:
                raise RuntimeError(f"BlindTelemetryFirewall blocked non-allowlisted key: {k!r}")
            if isinstance(v, (list, dict, tuple, set)):
                raise RuntimeError(f"BlindTelemetryFirewall blocked nested collection at key: {k!r}")
        self._stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        self._stream.flush()
        return payload


# --- Metaculus Submission Client ---


class MetaculusBotClient:
    """Pure-stdlib Metaculus API client with strict HTTP 201 & comment attachment verification."""

    def __init__(
        self,
        token: str | None = None,
        *,
        base_url: str = METACULUS_API_BASE,
        transport: HttpTransport | None = None,
        timeout: float = 25.0,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        sanitize_env()
        self.token = (token if token is not None else os.environ.get("METACULUS_TOKEN", "")).strip()
        self.base_url = base_url.rstrip("/")
        self._transport = transport or urllib_transport
        self.timeout = timeout
        self.user_agent = user_agent
        self.last_fetch_timed_out = False
        self._last_detail_post: tuple[int, int, dict[str, Any]] | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.token)

    def _headers(self, content_json: bool = False) -> dict[str, str]:
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN is not configured")
        hdrs = {
            "Authorization": f"Token {self.token}",
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }
        if content_json:
            hdrs["Content-Type"] = "application/json"
        return hdrs

    def fetch_open_questions(
        self,
        tournament: str | int,
        *,
        limit: int = 50,
        max_pages: int = 10,
        deadline: float | None = None,
        now_utc: datetime | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> list[OpenQuestionEnvelope]:
        """Paginate open tournament posts and strictly verify tournament, status, close time, and links."""
        target_str = str(tournament).strip()
        page_size = int(min(max(limit, 1), 100))
        envelopes: list[OpenQuestionEnvelope | None] = []
        accepted_idx: dict[int, int] = {}
        rejected_qids: set[int] = set()
        offset = 0
        self.last_fetch_timed_out = False

        for _page in range(max(int(max_pages), 1)):
            if deadline is not None and time.monotonic() >= deadline:
                self.last_fetch_timed_out = True
                break
            qs = urllib.parse.urlencode(
                {
                    "tournaments": target_str,
                    "statuses": "open",
                    "limit": page_size,
                    "offset": offset,
                }
            )
            url = f"{self.base_url}/posts/?{qs}"
            status, raw, _hdrs = self._transport("GET", url, self._headers(), None, self.timeout)
            # Re-check deadline immediately after EVERY page fetch (including last empty page)
            if deadline is not None and time.monotonic() >= deadline:
                self.last_fetch_timed_out = True
            if status != 200:
                raise HttpStatusError(status)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                break
            posts = data.get("results") or []
            if not isinstance(posts, list) or not posts:
                break

            page_now = now_fn() if now_fn is not None else now_utc
            for post in posts:
                if deadline is not None and time.monotonic() >= deadline:
                    self.last_fetch_timed_out = True
                    break
                if not isinstance(post, dict):
                    continue
                raw_q_obj = post.get("question")
                raw_qid_val = raw_q_obj.get("id") if isinstance(raw_q_obj, dict) else None
                raw_qid: int | None = None
                if raw_qid_val is not None and not isinstance(raw_qid_val, bool):
                    try:
                        raw_qid = int(raw_qid_val)
                    except (TypeError, ValueError):
                        raw_qid = None
                if raw_qid is not None and raw_qid in rejected_qids:
                    continue
                env = OpenQuestionEnvelope.from_api_post(
                    post,
                    expected_tournament=target_str,
                    strict_write_checks=True,
                    now_utc=page_now,
                )
                if env is None:
                    if raw_qid is not None:
                        rejected_qids.add(raw_qid)
                        prior_pos = accepted_idx.pop(raw_qid, None)
                        if prior_pos is not None:
                            envelopes[prior_pos] = None
                    continue
                qid = env.question.question_id
                if qid in rejected_qids:
                    continue
                if qid in accepted_idx:
                    prior_pos = accepted_idx[qid]
                    prev = envelopes[prior_pos]
                    if prev is None:
                        continue
                    ok_s, new_sched = _strictest_timestamp(
                        (prev.scheduled_close_time, env.scheduled_close_time), pick="earliest"
                    )
                    ok_a, new_actual = _strictest_timestamp(
                        (prev.actual_close_time, env.actual_close_time), pick="earliest"
                    )
                    ok_o_min, new_open_min = _strictest_timestamp(
                        (prev.question.open_time, env.question.open_time), pick="earliest"
                    )
                    ok_o_max, new_open_max = _strictest_timestamp(
                        (prev.write_open_time, prev.question.open_time, env.write_open_time, env.question.open_time),
                        pick="latest",
                    )
                    if not (ok_s and ok_a and ok_o_min and ok_o_max) or not new_sched:
                        rejected_qids.add(qid)
                        accepted_idx.pop(qid, None)
                        envelopes[prior_pos] = None
                        continue
                    # Never let a list duplicate downgrade an inconclusive (`None`) lookup to `False`.
                    merged_mf = (
                        True if env.has_existing_server_forecast is True else prev.has_existing_server_forecast
                    )
                    tightened = replace(
                        prev,
                        scheduled_close_time=new_sched,
                        actual_close_time=new_actual,
                        write_open_time=new_open_max,
                        has_existing_server_forecast=merged_mf,
                        question=replace(
                            prev.question,
                            actual_close_time=new_actual or new_sched,
                            open_time=new_open_min,
                        ),
                    )
                    check_now = page_now if page_now is not None else datetime.now(timezone.utc)
                    if not tightened.is_open_for_write(check_now):
                        rejected_qids.add(qid)
                        accepted_idx.pop(qid, None)
                        envelopes[prior_pos] = None
                    else:
                        envelopes[prior_pos] = tightened
                    continue

                if env.has_existing_server_forecast is None:
                    if deadline is not None and time.monotonic() >= deadline:
                        self.last_fetch_timed_out = True
                    else:
                        verified = self.check_server_has_forecast(
                            env.question.post_id, env.question.question_id
                        )
                        cached_detail = getattr(self, "_last_detail_post", None)
                        self._last_detail_post = None
                        if deadline is not None and time.monotonic() >= deadline:
                            self.last_fetch_timed_out = True
                        if (
                            cached_detail is not None
                            and cached_detail[0] == env.question.post_id
                            and cached_detail[1] == env.question.question_id
                        ):
                            dpost = cached_detail[2]
                            dq = dpost.get("question") if isinstance(dpost.get("question"), dict) else {}
                            if dpost.get("status") is not None and str(dpost["status"]).strip().lower() != "open":
                                rejected_qids.add(qid)
                                continue
                            if dq.get("status") is not None and str(dq["status"]).strip().lower() != "open":
                                rejected_qids.add(qid)
                                continue
                            refs, top_ids = _extract_project_refs(dpost)
                            if (refs or top_ids) and not _tournament_matches(dpost, target_str):
                                rejected_qids.add(qid)
                                continue
                            ok_s, new_sched = _strictest_timestamp(
                                (dq.get("scheduled_close_time"), dpost.get("scheduled_close_time"), env.scheduled_close_time),
                                pick="earliest",
                            )
                            ok_a, new_actual = _strictest_timestamp(
                                (dq.get("actual_close_time"), dpost.get("actual_close_time"), env.actual_close_time),
                                pick="earliest",
                            )
                            ok_o_min, new_open_min = _strictest_timestamp(
                                (dq.get("open_time"), dpost.get("open_time"), env.question.open_time),
                                pick="earliest",
                            )
                            ok_o_max, new_open_max = _strictest_timestamp(
                                (dq.get("open_time"), dpost.get("open_time"), env.write_open_time, env.question.open_time),
                                pick="latest",
                            )
                            if not (ok_s and ok_a and ok_o_min and ok_o_max) or not new_sched:
                                rejected_qids.add(qid)
                                continue
                            env = replace(
                                env,
                                scheduled_close_time=new_sched,
                                actual_close_time=new_actual,
                                write_open_time=new_open_max,
                                question=replace(
                                    env.question,
                                    actual_close_time=new_actual or new_sched,
                                    open_time=new_open_min,
                                ),
                            )
                        env = replace(env, has_existing_server_forecast=verified)
                        post_check_now = (
                            now_fn() if now_fn is not None else (now_utc or datetime.now(timezone.utc))
                        )
                        if not env.is_open_for_write(post_check_now):
                            rejected_qids.add(qid)
                            continue
                accepted_idx[qid] = len(envelopes)
                envelopes.append(env)

            if self.last_fetch_timed_out or (deadline is not None and time.monotonic() >= deadline):
                self.last_fetch_timed_out = True
                break

            next_url = data.get("next")
            if not next_url:
                break
            offset += len(posts)
            if len(posts) < page_size and not next_url:
                break

        return [e for e in envelopes if e is not None]

    def fetch_server_latest_forecast(
        self, post_id: int, question_id: int
    ) -> tuple[str, dict[str, Any] | None]:
        """Fetch authenticated `GET /api/posts/{post_id}/` and return `(state, latest_forecast)`.

        Returns:
          ("ok", latest_dict)  -> authenticated server confirmed non-empty `my_forecasts.latest`
          ("empty", None)      -> authenticated server explicitly confirmed empty `my_forecasts`
          ("unavailable", None)-> lookup failed (non-200, malformed, or incomplete `my_forecasts`)
        """
        url = f"{self.base_url}/posts/{int(post_id)}/"
        try:
            status, raw, _hdrs = self._transport("GET", url, self._headers(), None, min(self.timeout, 15.0))
            if status != 200:
                return "unavailable", None
            post = json.loads(raw.decode("utf-8"))
            if not isinstance(post, dict):
                return "unavailable", None
            raw_pid = post.get("id")
            if raw_pid is not None:
                if isinstance(raw_pid, bool) or int(raw_pid) != int(post_id):
                    return "unavailable", None
            q = post.get("question")
            if not isinstance(q, dict):
                return "unavailable", None
            raw_qid = q.get("id")
            if raw_qid is None or isinstance(raw_qid, bool) or int(raw_qid) != int(question_id):
                return "unavailable", None
            mf = q.get("my_forecasts")
            if isinstance(mf, dict) and isinstance(mf.get("latest"), dict) and mf["latest"]:
                return "ok", dict(mf["latest"])
            if _has_existing_my_forecasts(q) is False:
                return "empty", None
            return "unavailable", None
        except Exception:
            return "unavailable", None

    def check_server_has_forecast(self, post_id: int, question_id: int) -> bool | None:
        """Mechanically check `GET /api/posts/{post_id}/` for existing `my_forecasts` after ambiguous error."""
        self._last_detail_post = None
        url = f"{self.base_url}/posts/{int(post_id)}/"
        try:
            status, raw, _hdrs = self._transport("GET", url, self._headers(), None, min(self.timeout, 15.0))
            if status != 200:
                return None
            post = json.loads(raw.decode("utf-8"))
            if not isinstance(post, dict):
                return None
            raw_pid = post.get("id")
            if raw_pid is not None and (isinstance(raw_pid, bool) or int(raw_pid) != int(post_id)):
                return None
            q = post.get("question")
            if not isinstance(q, dict):
                return None
            raw_qid = q.get("id")
            if raw_qid is None or isinstance(raw_qid, bool) or int(raw_qid) != int(question_id):
                return None
            self._last_detail_post = (int(post_id), int(question_id), post)
            return _has_existing_my_forecasts(q)
        except Exception:
            return None

    @staticmethod
    def _validate_private_comment_response(
        resp_obj: Any,
        question: QuestionSpec,
        *,
        expected_forecast: dict[str, Any] | None = None,
        tol: float = 1e-4,
    ) -> bool:
        """Strictly verify Metaculus private comment object (compatible with real `ForecastSerializer`).

        Real Metaculus `POST /api/comments/create/` returns `included_forecast` serialized by
        `ForecastSerializer`, which omits `question_id`/`question` and provides `start_time`,
        `forecast_values`, etc. We enforce:
          1. `id` present, `is_private is True`, `on_post == question.post_id`
          2. `included_forecast` is a non-empty dict
          3. Any explicit `question_id`/`question`/`post_id`/`question_type` MUST NOT conflict
          4. `author`/`author_id` and `start_time` (when present) are valid and consistent
          5. `included_forecast` values & type match `expected_forecast` (or question schema) within tolerance
        """
        if not isinstance(resp_obj, dict):
            return False
        cid = resp_obj.get("id")
        if cid is None or isinstance(cid, bool) or not cid:
            return False
        if resp_obj.get("is_private") is not True:
            return False
        resp_on_post = resp_obj.get("on_post")
        if resp_on_post is None or isinstance(resp_on_post, bool):
            return False
        try:
            if int(resp_on_post) != int(question.post_id):
                return False
        except (TypeError, ValueError):
            return False

        inc = resp_obj.get("included_forecast")
        if not isinstance(inc, dict) or not inc:
            return False

        # Reject any explicit conflicting question_id / question / post_id / question_type
        if "question_id" in inc and inc.get("question_id") is not None:
            inc_qid = inc.get("question_id")
            if isinstance(inc_qid, bool):
                return False
            try:
                if int(inc_qid) != int(question.question_id):
                    return False
            except (TypeError, ValueError):
                return False

        if "question" in inc and inc.get("question") is not None:
            q_field = inc.get("question")
            inc_qid = q_field.get("id") if isinstance(q_field, dict) else q_field
            if inc_qid is None or isinstance(inc_qid, bool):
                return False
            try:
                if int(inc_qid) != int(question.question_id):
                    return False
            except (TypeError, ValueError):
                return False

        if inc.get("post_id") is not None:
            if isinstance(inc.get("post_id"), bool):
                return False
            try:
                if int(inc["post_id"]) != int(question.post_id):
                    return False
            except (TypeError, ValueError):
                return False

        if inc.get("question_type") is not None:
            if str(inc.get("question_type")).strip().lower() != question.question_type:
                return False

        try:
            inc_start_ts = _parse_forecast_start_time(inc)
            exp_start_ts = _parse_forecast_start_time(expected_forecast) if expected_forecast is not None else None
            comment_author_id = _extract_author_id(resp_obj)
            inc_author_id = _extract_author_id(inc)
            exp_author_id = _extract_author_id(expected_forecast) if expected_forecast is not None else None
        except (TypeError, ValueError):
            return False

        if inc_start_ts is not None and exp_start_ts is not None:
            if abs(inc_start_ts - exp_start_ts) > 1.0:
                return False

        if comment_author_id is not None and inc_author_id is not None and comment_author_id != inc_author_id:
            return False
        if exp_author_id is not None:
            if comment_author_id is not None and comment_author_id != exp_author_id:
                return False
            if inc_author_id is not None and inc_author_id != exp_author_id:
                return False

        inc_vec = _extract_canonical_forecast_vector(question, inc, tol=tol)
        if inc_vec is None:
            return False

        if expected_forecast is not None:
            exp_vec = _extract_canonical_forecast_vector(question, expected_forecast, tol=tol)
            if exp_vec is None or len(inc_vec) != len(exp_vec):
                return False
            if max(abs(a - b) for a, b in zip(inc_vec, exp_vec)) > tol:
                return False

        return True

    @staticmethod
    def _is_ambiguous_existing_attachment(
        comment: Any,
        question: QuestionSpec,
        expected_forecast: dict[str, Any] | None = None,
    ) -> bool:
        """Detect an existing private comment on the same post/type with a non-empty `included_forecast`
        whose equivalence cannot be confirmed cleanly (caller must halt rather than send a duplicate comment)."""
        if not isinstance(comment, dict):
            return False
        if comment.get("is_private") is not True:
            return False
        resp_on_post = comment.get("on_post")
        if resp_on_post is None or isinstance(resp_on_post, bool):
            return False
        try:
            if int(resp_on_post) != int(question.post_id):
                return False
        except (TypeError, ValueError):
            return False

        inc = comment.get("included_forecast")
        if not isinstance(inc, dict) or not inc:
            return False

        # If attachment explicitly identifies a different question/post/type/author, it is cleanly distinct.
        if "question_id" in inc and inc.get("question_id") is not None:
            if isinstance(inc.get("question_id"), bool):
                return True
            try:
                if int(inc["question_id"]) != int(question.question_id):
                    return False
            except (TypeError, ValueError):
                return True
        if "question" in inc and inc.get("question") is not None:
            qf = inc.get("question")
            iq = qf.get("id") if isinstance(qf, dict) else qf
            if iq is None or isinstance(iq, bool):
                return True
            try:
                if int(iq) != int(question.question_id):
                    return False
            except (TypeError, ValueError):
                return True
        if inc.get("post_id") is not None:
            if isinstance(inc.get("post_id"), bool):
                return True
            try:
                if int(inc["post_id"]) != int(question.post_id):
                    return False
            except (TypeError, ValueError):
                return True
        if inc.get("question_type") is not None:
            if str(inc.get("question_type")).strip().lower() != question.question_type:
                return False
        try:
            c_auth = _extract_author_id(comment)
            i_auth = _extract_author_id(inc)
            e_auth = _extract_author_id(expected_forecast) if expected_forecast is not None else None
            if e_auth is not None and c_auth is not None and c_auth != e_auth:
                return False
            if e_auth is not None and i_auth is not None and i_auth != e_auth:
                return False
        except (TypeError, ValueError):
            return True
        return True

    def check_server_has_private_comment(
        self,
        question: QuestionSpec,
        *,
        expected_forecast: dict[str, Any] | None = None,
        max_pages: int = 20,
        deadline: float | None = None,
    ) -> bool | None:
        """Paginate ALL `GET /api/comments/?post={post_id}&is_private=true` pages before crash-recovery POST.

        Returns:
          True  -> verified matching private comment exists on server
          False -> ALL pages cleanly exhausted with HTTP 200 and no matching/ambiguous private comment
          None  -> UNKNOWN/ambiguous (HTTP 404/error, truncation at `max_pages` with remaining `next`,
                   cross-origin/cyclic `next`, malformed payload, unverified existing attachment on the
                   same post/type, or deadline reached) — caller MUST halt remaining writes.
        """
        qs = urllib.parse.urlencode({"post": int(question.post_id), "is_private": "true"})
        current_url: str | None = f"{self.base_url}/comments/?{qs}"
        parsed_base = urllib.parse.urlparse(self.base_url)
        visited_urls: set[str] = set()
        saw_ambiguous_attachment = False

        try:
            for _page in range(max(int(max_pages), 1)):
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                if not current_url or current_url in visited_urls:
                    return None
                visited_urls.add(current_url)

                status, raw, _hdrs = self._transport(
                    "GET", current_url, self._headers(), None, min(self.timeout, 15.0)
                )
                # HTTP 404 or any non-200 MUST be treated as UNKNOWN (None), NEVER "confirmed absent"!
                if status != 200:
                    return None

                data = json.loads(raw.decode("utf-8"))
                if isinstance(data, dict):
                    items = data.get("results")
                    next_url = data.get("next")
                elif isinstance(data, list) and _page == 0:
                    items = data
                    next_url = None
                else:
                    return None
                if not isinstance(items, list):
                    return None

                for comment in items:
                    if self._validate_private_comment_response(
                        comment, question, expected_forecast=expected_forecast
                    ):
                        return True
                    if self._is_ambiguous_existing_attachment(
                        comment, question, expected_forecast=expected_forecast
                    ):
                        saw_ambiguous_attachment = True

                if not next_url:
                    return None if saw_ambiguous_attachment else False
                if not isinstance(next_url, str) or not next_url.strip():
                    return None

                resolved_next = urllib.parse.urljoin(current_url, next_url.strip())
                parsed_next = urllib.parse.urlparse(resolved_next)
                if (parsed_next.scheme, parsed_next.netloc) != (parsed_base.scheme, parsed_base.netloc):
                    return None
                current_url = resolved_next

            # Safety page cap reached while `next` still remains -> UNKNOWN (halt, never duplicate POST!)
            return None
        except Exception:
            return None

    def submit_forecast(
        self,
        question: QuestionSpec,
        payload: list[dict[str, Any]],
        *,
        pre_dispatch_check: Callable[[], bool] | None = None,
    ) -> int:
        """Validate server-exact contract and POST forecast array to `/api/questions/forecast/` (HTTP 201)."""
        validate_forecast_payload(payload, question)
        url = f"{self.base_url}/questions/forecast/"
        body = serialize_json_strict(payload).encode("utf-8")
        headers = self._headers(content_json=True)
        if pre_dispatch_check is not None and not pre_dispatch_check():
            raise _WriteEligibilityExpired()
        status, _raw, _hdrs = self._transport(
            "POST", url, headers, body, self.timeout
        )
        if status != 201:
            raise HttpStatusError(status)
        return status

    def submit_private_comment(
        self,
        question: QuestionSpec,
        comment_payload: dict[str, Any],
        *,
        expected_forecast: dict[str, Any] | None = None,
    ) -> int:
        """Validate private comment contract, POST `/api/comments/create/`, and strictly verify HTTP 201 response."""
        if comment_payload.get("is_private") is not True:
            raise ValueError("Mandatory Metaculus rule violated: comment is_private must be True")
        if comment_payload.get("included_forecast") is not True:
            raise ValueError("Mandatory Metaculus rule violated: comment included_forecast must be True")
        if comment_payload.get("on_post") != question.post_id:
            raise ValueError("Comment on_post does not match question.post_id")
        if not str(comment_payload.get("text") or "").strip():
            raise ValueError("Private reasoning comment text must be non-empty")

        url = f"{self.base_url}/comments/create/"
        body = serialize_json_strict(comment_payload).encode("utf-8")
        status, raw, _hdrs = self._transport(
            "POST", url, self._headers(content_json=True), body, self.timeout
        )
        if status != 201:
            raise HttpStatusError(status)

        try:
            resp_obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RuntimeError("Private comment response was not valid JSON") from exc

        if not self._validate_private_comment_response(
            resp_obj, question, expected_forecast=expected_forecast
        ):
            raise RuntimeError(
                "Private comment HTTP 201 response failed strict verification "
                "(requires id, is_private=True, matching on_post, and verified included_forecast values)"
            )
        return status

    def submit_forecast_and_comment_atomic(
        self,
        question: QuestionSpec,
        forecast_payload: list[dict[str, Any]],
        comment_payload: dict[str, Any],
        *,
        pre_dispatch_check: Callable[[], bool] | None = None,
    ) -> int:
        """Submit forecast and private comment atomically via `POST /api/questions/bulk-forecast-comment/`."""
        validate_forecast_payload(forecast_payload, question)
        if comment_payload.get("is_private") is not True or comment_payload.get("included_forecast") is not True:
            raise ValueError("Atomic comment requires is_private=True and included_forecast=True")
        if comment_payload.get("on_post") != question.post_id:
            raise ValueError("Comment on_post does not match question.post_id")

        url = f"{self.base_url}/questions/bulk-forecast-comment/"
        body = serialize_json_strict(
            {"forecasts": forecast_payload, "comments": [comment_payload]}
        ).encode("utf-8")
        headers = self._headers(content_json=True)
        if pre_dispatch_check is not None and not pre_dispatch_check():
            raise _WriteEligibilityExpired()
        status, _raw, _hdrs = self._transport(
            "POST", url, headers, body, self.timeout
        )
        if status != 201:
            raise HttpStatusError(status)
        return status


# --- Zero-HITL Autonomous Bot Runner ---


def validate_mode_and_tournament(mode: str, tournament: str | int | None) -> str:
    """Enforce strict mode + tournament guardrails before any network call."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(VALID_MODES)}")

    if mode == "bot-testing-area":
        target = "32977" if tournament is None or str(tournament).strip() == "" else str(tournament).strip()
        if target.lower() not in BOT_TESTING_AREA_IDENTIFIERS:
            raise ValueError(
                f"Mode 'bot-testing-area' only allows tournament 32977 / 'bot-testing-area', got {target!r}"
            )
        return target

    if mode == "live-tournament":
        if tournament is None or not str(tournament).strip():
            raise ValueError("Mode 'live-tournament' requires an explicit --tournament slug or ID")
        target = str(tournament).strip()
        if target.lower() in BOT_TESTING_AREA_IDENTIFIERS:
            raise ValueError(
                f"Mode 'live-tournament' forbids bot-testing-area target {target!r}; use --mode bot-testing-area"
            )
        return target

    return str(tournament).strip() if tournament is not None and str(tournament).strip() else "dry-run-offline"


def _build_offline_dry_run_payloads(q: QuestionSpec) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic zero-network payload generator used strictly in `--mode dry-run`."""
    if q.question_type == "binary":
        fc = build_forecast_payload(q, probability_yes=0.5)
        disp = "50.00% Yes (offline dry-run)"
    elif q.question_type == "multiple_choice":
        k = len(q.options)
        fc = build_forecast_payload(q, probability_yes_per_category={opt: 1.0 / k for opt in q.options})
        disp = f"Uniform across {k} options (offline dry-run)"
    elif q.question_type in CONTINUOUS_QUESTION_TYPES:
        assert q.scaling is not None
        cdf = synthesize_uniform_cdf(q.scaling)
        fc = build_forecast_payload(q, continuous_cdf=cdf, auto_standardize_cdf=False)
        disp = f"Uniform baseline CDF (cdf_size={len(cdf)}, offline dry-run)"
    else:
        raise ValueError(f"Unsupported question type: {q.question_type!r}")
    cm = build_private_comment_payload(
        q,
        reasoning_summary="Offline zero-network dry-run schema validation (not submitted).",
        forecast_display=disp,
    )
    return fc, cm


class AutonomousBotRunner:
    """Zero-HITL end-to-end autonomous forecasting bot runner."""

    def __init__(
        self,
        *,
        mode: str = "dry-run",
        tournament: str | int | None = None,
        metaculus_client: MetaculusBotClient,
        research_pipeline: DivergentResearchPipeline,
        committee: MultiModelCommittee,
        ledger: ForecastLedger,
        min_credits_usd: float = 5.0,
        max_questions_per_run: int = 10,
        estimated_call_cost_usd: float = 0.25,
        run_timeout_seconds: float = 600.0,
        use_atomic_endpoint: bool = False,
        telemetry_stream: TextIO | None = None,
        enable_market_lookup: bool = True,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        sanitize_env()
        self.mode = mode
        self.tournament = validate_mode_and_tournament(mode, tournament)
        self.metaculus = metaculus_client
        self.research = research_pipeline
        self.committee = committee
        # Dry-run ALWAYS uses an isolated in-memory ledger and never mutates production state
        self.ledger = ForecastLedger(":memory:") if self.mode == "dry-run" else ledger
        self.min_credits_usd = float(min_credits_usd)
        self.max_questions_per_run = int(max_questions_per_run)
        self.estimated_call_cost_usd = float(estimated_call_cost_usd)
        self.run_timeout_seconds = float(run_timeout_seconds)
        self.use_atomic_endpoint = bool(use_atomic_endpoint)
        self.enable_market_lookup = enable_market_lookup
        self._now_fn: Callable[[], datetime] = now_fn or (lambda: datetime.now(timezone.utc))
        self.smoke_types_completed: set[str] = set()
        self.smoke_window_status: dict[str, str] = {}
        self.smoke_no_window_types: set[str] = set()
        self.no_window_question_ids: set[int] = set()
        self.last_run_complete: bool = True
        self.firewall = BlindTelemetryFirewall(
            mode=self.mode,
            tournament=self.tournament,
            stream=telemetry_stream,
        )

    def _build_payloads(
        self,
        result: CommitteeForecastResult,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        q = result.question
        if q.question_type == "binary":
            forecast_payload = build_forecast_payload(q, probability_yes=result.probability_yes)
        elif q.question_type == "multiple_choice":
            forecast_payload = build_forecast_payload(
                q, probability_yes_per_category=result.probability_yes_per_category
            )
        elif q.question_type in CONTINUOUS_QUESTION_TYPES:
            forecast_payload = build_forecast_payload(
                q, continuous_cdf=result.continuous_cdf, auto_standardize_cdf=False
            )
        else:
            raise ValueError(f"Unsupported question type: {q.question_type!r}")

        comment_payload = build_private_comment_payload(
            q,
            reasoning_summary=result.reasoning_summary,
            forecast_display=result.forecast_display,
        )
        return forecast_payload, comment_payload

    def _check_budget_or_halt(self, *, estimated_call_cost_usd: float | None = None) -> bool:
        """Fail-closed OpenRouter balance check + cost reservation. Counts balance errors as halts."""
        if self.mode == "dry-run":
            return True
        if not self.committee.client.is_configured:
            self.firewall.record_error()
            self.firewall.mark_budget_halted()
            return False
        est = (
            float(estimated_call_cost_usd)
            if estimated_call_cost_usd is not None
            else self.estimated_call_cost_usd
        )
        try:
            key_status = self.committee.client.enforce_budget_guard(
                min_credits_usd=self.min_credits_usd,
                estimated_call_cost_usd=est,
            )
            self.firewall.update_credits(key_status.limit_remaining)
            return True
        except BudgetExhaustedError as exc:
            self.firewall.update_credits(exc.remaining)
            if exc.is_api_error:
                self.firewall.record_error()
            self.firewall.mark_budget_halted()
            return False
        except Exception:
            # Count balance errors as halts (fail closed)
            self.firewall.record_error()
            self.firewall.mark_budget_halted()
            return False

    def _select_smoke_candidates(
        self,
        envelopes: list[OpenQuestionEnvelope],
        *,
        now_utc: datetime | None = None,
    ) -> list[OpenQuestionEnvelope]:
        """Select 1 eligible question per each of the 4 distinct types for `#32977` smoke test.

        Two-pass priority:
          1. Prioritize ALL existing `forecast_posted` recovery questions per type FIRST so a new
             question appearing on page 1 never strands an incomplete recovery or creates a 5th forecast.
          2. For remaining uncovered types only, prefer eligible questions with a valid
             `EvidenceWindow.at_open` (`< 48h`) in existing order; fall back to old-only questions
             recorded as `NO_WINDOW` solely to exercise the submission path.
        """
        now = now_utc or self._now_fn()
        write_now = self._now_fn()
        self.smoke_window_status = {}
        self.smoke_no_window_types = set()
        recovery_envs: list[OpenQuestionEnvelope] = []
        covered_types: set[str] = set()
        fresh_candidates: list[OpenQuestionEnvelope] = []

        for env in envelopes:
            q = env.question
            if q.question_type not in SMOKE_REQUIRED_TYPES:
                continue
            try:
                status = self.ledger.get_status(q.question_id, mode=self.mode)
            except Exception:
                self.firewall.record_error()
                self.last_run_complete = False
                return []
            if status == "submitted":
                self.firewall.record_duplicate_skip()
                continue
            if status in {"ambiguous", "reserved"}:
                self.firewall.record_error()
                self.last_run_complete = False
                continue
            if status == "forecast_posted":
                # Prioritize comment-only recovery even when server `my_forecasts` is populated!
                recovery_envs.append(env)
                covered_types.add(q.question_type)
                continue
            if not env.is_open_for_write(write_now):
                continue
            fresh_candidates.append(env)

        in_window_candidates: list[OpenQuestionEnvelope] = []
        no_window_candidates: list[OpenQuestionEnvelope] = []
        for env in fresh_candidates:
            if EvidenceWindow.at_open(env.question, now) is not None:
                in_window_candidates.append(env)
            else:
                no_window_candidates.append(env)

        selected_fresh_by_type: dict[str, OpenQuestionEnvelope] = {}
        for window_tag, bucket in (("VALID_WINDOW", in_window_candidates), ("NO_WINDOW", no_window_candidates)):
            for env in bucket:
                qtype = env.question.question_type
                if qtype in covered_types or qtype in selected_fresh_by_type:
                    continue
                if env.has_existing_server_forecast is True:
                    self.firewall.record_duplicate_skip()
                    continue
                if env.has_existing_server_forecast is None:
                    # Refuse unknown `my_forecasts` unless verified empty via authenticated lookup
                    self.firewall.record_error()
                    self.last_run_complete = False
                    continue
                selected_fresh_by_type[qtype] = env
                self.smoke_window_status[qtype] = window_tag
                if window_tag == "NO_WINDOW":
                    self.smoke_no_window_types.add(qtype)
                    self.no_window_question_ids.add(env.question.question_id)
                if len(covered_types) + len(selected_fresh_by_type) >= len(SMOKE_REQUIRED_TYPES):
                    break
            if len(covered_types) + len(selected_fresh_by_type) >= len(SMOKE_REQUIRED_TYPES):
                break

        ordered_fresh = [selected_fresh_by_type[t] for t in SMOKE_REQUIRED_TYPES if t in selected_fresh_by_type]
        return recovery_envs + ordered_fresh

    def _submit_two_phase_or_atomic(
        self,
        q: QuestionSpec,
        forecast_payload: list[dict[str, Any]],
        comment_payload: dict[str, Any],
        *,
        deadline: float | None = None,
        envelope: OpenQuestionEnvelope | None = None,
    ) -> bool:
        """Execute crash-safe two-phase submission (or optional atomic endpoint)."""
        if deadline is not None and time.monotonic() >= deadline:
            raise _RunDeadlineExceeded()
        if envelope is not None and not envelope.is_open_for_write(self._now_fn()):
            return False
        self.ledger.record_forecast(question_id=q.question_id, post_id=q.post_id,
                                    mode=self.mode, tournament=self.tournament, status="reserved")
        self.ledger._check_lock()
        if deadline is not None and time.monotonic() >= deadline:
            self.ledger.release_rejected(q.question_id, self.mode)
            raise _RunDeadlineExceeded()
        if envelope is not None and not envelope.is_open_for_write(self._now_fn()):
            self.ledger.release_rejected(q.question_id, self.mode)
            return False

        def _pre_dispatch_ok() -> bool:
            if deadline is not None and time.monotonic() >= deadline:
                raise _RunDeadlineExceeded()
            return envelope is None or envelope.is_open_for_write(self._now_fn())

        if self.use_atomic_endpoint:
            try:
                status = self.metaculus.submit_forecast_and_comment_atomic(
                    q, forecast_payload, comment_payload, pre_dispatch_check=_pre_dispatch_ok
                )
            except _WriteEligibilityExpired:
                self.ledger.release_rejected(q.question_id, self.mode)
                return False
            except _RunDeadlineExceeded:
                self.ledger.release_rejected(q.question_id, self.mode)
                raise
            except HttpStatusError as exc:
                if exc.status_code >= 500:
                    has_fc = self.metaculus.check_server_has_forecast(q.post_id, q.question_id)
                    if has_fc is True:
                        self.ledger.record_forecast_posted(
                            question_id=q.question_id,
                            post_id=q.post_id,
                            mode=self.mode,
                            tournament=self.tournament,
                            forecast_http_status=exc.status_code,
                        )
                    elif has_fc is None:
                        self.ledger.record_ambiguous(
                            question_id=q.question_id,
                            post_id=q.post_id,
                            mode=self.mode,
                            tournament=self.tournament,
                        )
                    else:
                        self.ledger.release_rejected(q.question_id, self.mode)
                raise
            except Exception:
                has_fc = self.metaculus.check_server_has_forecast(q.post_id, q.question_id)
                if has_fc is True:
                    self.ledger.record_forecast_posted(
                        question_id=q.question_id,
                        post_id=q.post_id,
                        mode=self.mode,
                        tournament=self.tournament,
                        forecast_http_status=201,
                    )
                elif has_fc is None:
                    self.ledger.record_ambiguous(
                        question_id=q.question_id,
                        post_id=q.post_id,
                        mode=self.mode,
                        tournament=self.tournament,
                    )
                else:
                    self.ledger.release_rejected(q.question_id, self.mode)
                raise
            # Single HTTP 201 atomic request counted ONCE
            self.firewall.record_http_success(status)
            self.ledger.record_forecast(
                question_id=q.question_id,
                post_id=q.post_id,
                mode=self.mode,
                tournament=self.tournament,
                status="submitted",
                forecast_http_status=status,
                comment_http_status=status,
            )
            self.firewall.record_submission()
            return True

        # Phase 1: POST forecast (HTTP 201 required)
        try:
            fc_status = self.metaculus.submit_forecast(
                q, forecast_payload, pre_dispatch_check=_pre_dispatch_ok
            )
        except _WriteEligibilityExpired:
            self.ledger.release_rejected(q.question_id, self.mode)
            return False
        except _RunDeadlineExceeded:
            self.ledger.release_rejected(q.question_id, self.mode)
            raise
        except HttpStatusError as exc:
            if exc.status_code >= 500:
                # Uncertain 5xx: mechanically verify server my_forecasts before deciding
                has_fc = self.metaculus.check_server_has_forecast(q.post_id, q.question_id)
                if has_fc is True:
                    self.ledger.record_forecast_posted(
                        question_id=q.question_id,
                        post_id=q.post_id,
                        mode=self.mode,
                        tournament=self.tournament,
                        forecast_http_status=exc.status_code,
                    )
                elif has_fc is None:
                    self.ledger.record_ambiguous(
                        question_id=q.question_id,
                        post_id=q.post_id,
                        mode=self.mode,
                        tournament=self.tournament,
                    )
                else:
                    self.ledger.release_rejected(q.question_id, self.mode)
            raise
        except Exception:
            # Timeout / connection drop: verify my_forecasts; if uncertain, mark ambiguous so we NEVER duplicate
            has_fc = self.metaculus.check_server_has_forecast(q.post_id, q.question_id)
            if has_fc is True:
                self.ledger.record_forecast_posted(
                    question_id=q.question_id,
                    post_id=q.post_id,
                    mode=self.mode,
                    tournament=self.tournament,
                    forecast_http_status=201,
                )
            elif has_fc is None:
                self.ledger.record_ambiguous(
                    question_id=q.question_id,
                    post_id=q.post_id,
                    mode=self.mode,
                    tournament=self.tournament,
                )
            else:
                self.ledger.release_rejected(q.question_id, self.mode)
            raise

        # Immediately persist `forecast_posted` BEFORE attempting comment POST!
        self.ledger.record_forecast_posted(
            question_id=q.question_id,
            post_id=q.post_id,
            mode=self.mode,
            tournament=self.tournament,
            forecast_http_status=fc_status,
        )
        self.firewall.record_http_success(fc_status)

        # If deadline elapsed after forecast acceptance, stop cleanly while preserving `forecast_posted`!
        if deadline is not None and time.monotonic() >= deadline:
            raise _RunDeadlineExceeded()

        # Phase 2: POST mandatory private comment (HTTP 201 + ForecastSerializer value/type verification)
        self.ledger.check_ready()
        cm_status = self.metaculus.submit_private_comment(
            q, comment_payload, expected_forecast=forecast_payload[0]
        )
        self.firewall.record_http_success(cm_status)
        self.ledger.mark_comment_submitted(
            question_id=q.question_id,
            post_id=q.post_id,
            mode=self.mode,
            tournament=self.tournament,
            forecast_http_status=fc_status,
            comment_http_status=cm_status,
        )
        self.firewall.record_submission()
        return True

    def _recover_missing_comment(
        self,
        q: QuestionSpec,
        *,
        envelope_latest_forecast: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> bool:
        """Recover ONLY the missing private comment for a previously `forecast_posted` question.

        Verifies authenticated server `my_forecasts.latest`, paginates ALL existing private comments
        (halting on 404/error/truncation), and posts only if confirmed absent without re-posting forecast.
        """
        fc_state, latest_fc = self.metaculus.fetch_server_latest_forecast(q.post_id, q.question_id)
        if fc_state == "ok" and latest_fc is not None:
            expected_fc = latest_fc
        elif fc_state == "unavailable" and envelope_latest_forecast is not None:
            expected_fc = envelope_latest_forecast
        else:
            raise _RecoveryLookupAmbiguous("Could not verify authenticated server forecast during crash recovery")

        if _extract_canonical_forecast_vector(q, expected_fc) is None:
            raise _RecoveryLookupAmbiguous("Authenticated server forecast failed type/value validation during recovery")

        if deadline is not None and time.monotonic() >= deadline:
            raise _RunDeadlineExceeded()

        has_comment = self.metaculus.check_server_has_private_comment(
            q, expected_forecast=expected_fc, deadline=deadline
        )
        if has_comment is True:
            self.ledger.mark_comment_submitted(
                question_id=q.question_id,
                post_id=q.post_id,
                mode=self.mode,
                tournament=self.tournament,
                forecast_http_status=201,
                comment_http_status=200,
            )
            self.firewall.record_submission()
            return True
        if deadline is not None and time.monotonic() >= deadline:
            raise _RunDeadlineExceeded()
        if has_comment is None:
            raise _RecoveryLookupAmbiguous("Could not verify existing server private comments during crash recovery")

        recovery_payload = build_private_comment_payload(
            q,
            reasoning_summary=(
                "Automated crash-recovery private comment: the forecast was recorded on a prior run "
                "and is attached via included_forecast=True without re-posting; detailed model rationale "
                "was not persisted in the blind hashed ledger."
            ),
            forecast_display="Attached via included_forecast (crash recovery).",
        )
        self.ledger.check_ready()
        cm_status = self.metaculus.submit_private_comment(
            q, recovery_payload, expected_forecast=expected_fc
        )
        self.firewall.record_http_success(cm_status)
        self.ledger.mark_comment_submitted(
            question_id=q.question_id,
            post_id=q.post_id,
            mode=self.mode,
            tournament=self.tournament,
            forecast_http_status=201,
            comment_http_status=cm_status,
        )
        self.firewall.record_submission()
        return True

    def run(
        self,
        *,
        questions_override: Sequence[OpenQuestionEnvelope] | None = None,
    ) -> dict[str, Any]:
        """Execute one Zero-HITL polling + forecasting cycle and emit strictly blind telemetry."""
        # Ban fixture overrides in ALL write modes
        if questions_override is not None and self.mode != "dry-run":
            raise ValueError("questions_override is strictly forbidden in write modes")

        self.last_run_complete = False
        if self.mode == "dry-run":
            self._run_owned(questions_override)
        else:
            try:
                with self.ledger.writer():
                    self.ledger.check_ready()
                    self._run_owned(None)
            except (OSError, RuntimeError, sqlite3.Error, ValueError):
                self.last_run_complete = False
                self.firewall.record_error()
        return self.firewall.emit_summary()

    def _run_owned(self, questions_override: Sequence[OpenQuestionEnvelope] | None) -> None:
        self.smoke_types_completed = set()
        self.smoke_window_status = {}
        self.smoke_no_window_types = set()
        self.no_window_question_ids = set()
        self.last_run_complete = True
        run_now = self._now_fn()
        deadline = time.monotonic() + max(self.run_timeout_seconds, 1.0)

        if self.mode != "dry-run":
            self.committee.client.begin_run_budget()
            self.ledger._check_lock()

        # Step 1: Pre-flight budget check (skipped with 0 network calls in dry-run)
        if not self._check_budget_or_halt(estimated_call_cost_usd=self.estimated_call_cost_usd):
            self.last_run_complete = False
            return

        # Step 2: Acquire target questions
        if self.mode == "dry-run":
            envelopes = list(questions_override or [])
        else:
            try:
                fetch_limit = 50 if self.mode == "bot-testing-area" else max(self.max_questions_per_run, 20)
                envelopes = self.metaculus.fetch_open_questions(
                    self.tournament,
                    limit=fetch_limit,
                    max_pages=10,
                    deadline=deadline,
                    now_fn=self._now_fn,
                )
                if getattr(self.metaculus, "last_fetch_timed_out", False) or time.monotonic() >= deadline:
                    self.last_run_complete = False
            except Exception:
                self.firewall.record_error()
                self.last_run_complete = False
                return

        if self.mode == "bot-testing-area":
            envelopes = self._select_smoke_candidates(envelopes, now_utc=run_now)
            if len(envelopes) < len(SMOKE_REQUIRED_TYPES):
                # Cannot guarantee all 4 distinct types on #32977 -> incomplete smoke run
                self.last_run_complete = False
        elif self.mode == "live-tournament" and envelopes:
            # Prioritize pending `forecast_posted` recoveries ahead of fresh questions
            recovery_live: list[OpenQuestionEnvelope] = []
            other_live: list[OpenQuestionEnvelope] = []
            for env in envelopes:
                try:
                    st = self.ledger.get_status(env.question.question_id, mode=self.mode)
                except Exception:
                    self.firewall.record_error()
                    self.last_run_complete = False
                    return
                if st == "forecast_posted":
                    recovery_live.append(env)
                else:
                    other_live.append(env)
            envelopes = recovery_live + other_live

        # Step 3: Process questions with strict crash-safe idempotency, budget reservation & deadline guard
        processed = 0
        for env in envelopes:
            if processed >= self.max_questions_per_run:
                break
            if self.mode != "dry-run" and (deadline - time.monotonic()) < 15.0:
                # Stopping early due to wall-clock timeout MUST mark run incomplete (non-zero exit)
                self.last_run_complete = False
                break

            q = env.question

            # Inspect ledger BEFORE server `my_forecasts` skip so `forecast_posted` recovers cleanly!
            try:
                ledger_status = self.ledger.get_status(q.question_id, mode=self.mode)
            except Exception:
                self.firewall.record_error()
                self.last_run_complete = False
                break

            if ledger_status == "submitted":
                self.firewall.record_duplicate_skip()
                continue

            if ledger_status in {"ambiguous", "reserved"}:
                # Halt/error on ambiguous prior state; NEVER duplicate forecast POST
                self.firewall.record_error()
                self.last_run_complete = False
                continue

            if ledger_status == "forecast_posted":
                # Recover ONLY the missing private comment — NEVER re-POST forecast!
                self.firewall.record_attempt()
                processed += 1
                try:
                    self._recover_missing_comment(
                        q,
                        envelope_latest_forecast=env.latest_server_forecast,
                        deadline=deadline,
                    )
                    if self.mode == "bot-testing-area":
                        self.smoke_types_completed.add(q.question_type)
                except _RunDeadlineExceeded:
                    self.last_run_complete = False
                    break
                except (_RecoveryLookupAmbiguous, OSError, sqlite3.Error):
                    # Halt ALL remaining writes in this run when comment/forecast lookup is ambiguous
                    self.firewall.record_error()
                    self.last_run_complete = False
                    break
                except Exception:
                    self.firewall.record_error()
                    self.last_run_complete = False
                continue

            if self.mode != "dry-run":
                if not env.is_open_for_write(self._now_fn()):
                    continue
                if env.has_existing_server_forecast is True:
                    self.firewall.record_duplicate_skip()
                    continue
                if env.has_existing_server_forecast is None:
                    # Refuse to forecast when `my_forecasts` could not be verified empty
                    self.firewall.record_error()
                    self.last_run_complete = False
                    continue

            # Strict zero-network offline validation path for dry-run
            if self.mode == "dry-run":
                self.firewall.record_attempt()
                processed += 1
                try:
                    forecast_payload, comment_payload = _build_offline_dry_run_payloads(q)
                    validate_forecast_payload(forecast_payload, q)
                    assert comment_payload["is_private"] is True
                    assert comment_payload["included_forecast"] is True
                    self.ledger.record_forecast(
                        question_id=q.question_id,
                        post_id=q.post_id,
                        mode=self.mode,
                        tournament=self.tournament,
                        status="submitted",
                        forecast_http_status=None,
                        comment_http_status=None,
                    )
                except Exception:
                    self.firewall.record_error()
                continue

            # Reserve worst-case question budget BEFORE research + committee LLM calls
            question_est_cost = self.estimated_call_cost_usd * (len(self.committee.models) + 1)
            if not self._check_budget_or_halt(estimated_call_cost_usd=question_est_cost):
                self.last_run_complete = False
                break

            self.firewall.record_attempt()
            processed += 1
            self.committee.client.begin_question_budget(question_est_cost)

            try:
                if EvidenceWindow.at_open(q, run_now) is None:
                    self.no_window_question_ids.add(q.question_id)
                briefing = self.research.build_briefing(
                    q,
                    resolution_criteria=env.resolution_criteria,
                    background=env.background,
                    enable_market_lookup=self.enable_market_lookup,
                    now_utc=run_now,
                )
                if time.monotonic() >= deadline:
                    raise _RunDeadlineExceeded()
                result = self.committee.forecast(
                    q,
                    briefing,
                    resolution_criteria=env.resolution_criteria,
                    min_credits_usd=self.min_credits_usd,
                    estimated_call_cost_usd=self.estimated_call_cost_usd,
                )
                # Enforce deadline and fresh write eligibility right after inference BEFORE posting
                if time.monotonic() >= deadline:
                    raise _RunDeadlineExceeded()
                if not env.is_open_for_write(self._now_fn()):
                    continue
                forecast_payload, comment_payload = self._build_payloads(result)
                submitted_ok = self._submit_two_phase_or_atomic(
                    q, forecast_payload, comment_payload, deadline=deadline, envelope=env
                )
                if submitted_ok and self.mode == "bot-testing-area":
                    self.smoke_types_completed.add(q.question_type)
            except _RunDeadlineExceeded:
                self.last_run_complete = False
                break
            except BudgetExhaustedError as exc:
                self.firewall.update_credits(exc.remaining)
                if exc.is_api_error:
                    self.firewall.record_error()
                self.firewall.mark_budget_halted()
                self.last_run_complete = False
                break
            except (OSError, sqlite3.Error):
                self.firewall.record_error()
                self.last_run_complete = False
                break
            except Exception:
                self.firewall.record_error()
                self.last_run_complete = False
            finally:
                self.committee.client.end_question_budget()

        if self.mode == "bot-testing-area" and self.smoke_types_completed != set(SMOKE_REQUIRED_TYPES):
            self.last_run_complete = False

        # Final deadline check BEFORE summary & optional credits refresh
        if self.mode != "dry-run" and time.monotonic() >= deadline:
            self.last_run_complete = False

        # Refresh credits_remaining cleanly ONLY in write modes when not already halted or past deadline
        if (
            self.mode != "dry-run"
            and not self.firewall.summary.budget_halted
            and time.monotonic() < deadline
            and self.committee.client.is_configured
        ):
            try:
                ks = self.committee.client.get_key_status()
                self.firewall.update_credits(ks.limit_remaining)
            except Exception:
                pass
            if time.monotonic() >= deadline:
                self.last_run_complete = False



def _load_fixture_envelopes(path: Path) -> list[OpenQuestionEnvelope]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("questions") if isinstance(data, dict) else data
    out: list[OpenQuestionEnvelope] = []
    for rec in items or []:
        if "question" in rec and isinstance(rec["question"], dict):
            env = OpenQuestionEnvelope.from_api_post(rec)
            if env is not None:
                out.append(env)
        else:
            q = QuestionSpec.from_record(rec)
            out.append(
                OpenQuestionEnvelope(
                    question=q,
                    resolution_criteria=str(rec.get("resolution_criteria") or ""),
                    background=str(rec.get("background") or ""),
                    scheduled_close_time=rec.get("scheduled_close_time") or rec.get("actual_close_time"),
                )
            )
    return out


class _SilentArgumentParser(argparse.ArgumentParser):
    """ArgumentParser subclass that never prints raw CLI arguments or usage errors to stderr."""

    def error(self, message: str) -> None:  # type: ignore[override]
        del message
        raise ValueError("Invalid CLI arguments")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = _SilentArgumentParser(
        description="Zero-HITL Metaculus FutureEval Autonomous Forecasting Bot"
    )
    parser.add_argument(
        "--mode",
        choices=sorted(VALID_MODES),
        default="dry-run",
        help="Execution mode (default: dry-run — strict zero-network offline validation).",
    )
    parser.add_argument(
        "--tournament",
        default=None,
        help="Target Metaculus tournament ID or slug (32977 for bot-testing-area; required for live-tournament).",
    )
    parser.add_argument(
        "--ledger-path",
        default="",
        help="Absolute path to a private local SQLite ledger outside the checkout.",
    )
    parser.add_argument("--init-ledger", action="store_true",
                        help="Create a new private ledger offline, without running the bot.")
    parser.add_argument(
        "--min-credits",
        type=float,
        default=5.0,
        help="Minimum OpenRouter limit_remaining USD required to continue forecasting (default: 5.0).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=10,
        help="Maximum open questions to process in a single run (default: 10).",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
        help="Soft wall-clock runtime budget in seconds for the polling cycle (default: 600).",
    )
    parser.add_argument("--calibration-history", help="Optional private frozen binary pools, outside the checkout.")
    parser.add_argument("--disable-public-feeds", action="store_true", help="Skip keyless news fallbacks.")
    parser.add_argument(
        "--disable-markets",
        action="store_true",
        help="Disable optional Polymarket/Kalshi public market cross-check.",
    )
    parser.add_argument(
        "--fixture",
        default=None,
        help="Optional local JSON question fixture (permitted ONLY in dry-run mode).",
    )
    return parser


def _make_outside_view_researcher(
    or_client: OpenRouterClient,
    *,
    model_id: str = "openai/gpt-5.2",
    min_credits_usd: float | None = None,
    estimated_call_cost_usd: float = 0.25,
) -> Callable[[QuestionSpec, str], str] | None:
    if not or_client.is_configured:
        return None

    def _outside_view(question: QuestionSpec, criteria: str) -> str:
        messages = [
            {
                "role": "system",
                "content": (
                    "Provide a concise outside-view reference-class summary, historical base rate, "
                    "and strongest counter-evidence for this forecasting question. Do not copy any "
                    "Metaculus community prediction."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question.title}\nCriteria: {criteria[:800]}",
            },
        ]
        # OpenRouter web search plugin stays OFF by default until account Exa-exclusion is verified
        return or_client.chat_completion(
            model_id,
            messages,
            enable_online=or_client.allow_online_search,
            temperature=0.2,
            max_tokens=700,
            min_credits_usd=min_credits_usd,
            estimated_call_cost_usd=estimated_call_cost_usd,
        )

    return _outside_view


def _private_ledger(path: str, *, initialize: bool) -> ForecastLedger:
    db = Path(path)
    key = os.environ.get("LEDGER_HMAC_KEY", "").strip()
    if (not key or not db.is_absolute() or db.suffix != ".sqlite3" or db.is_symlink()
            or db.resolve().is_relative_to(Path(__file__).resolve().parents[2])
            or db.as_posix().startswith("//")):
        raise RuntimeError("Use a private local ledger and a dedicated key")
    if initialize:
        db.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    if os.name == "posix":
        for item in (db.parent, db) if db.exists() else (db.parent,):
            if item.stat().st_uid != os.getuid() or item.stat().st_mode & 0o077:
                raise RuntimeError("Ledger and directory must be owner-only")
    return ForecastLedger(db, hmac_key=key, require_existing=not initialize, create_only=initialize)


def main(argv: Sequence[str] | None = None) -> int:
    sanitize_env()
    try:
        args = build_arg_parser().parse_args(argv)
        if args.fixture and args.mode != "dry-run":
            raise ValueError("--fixture is only permitted in --mode dry-run")
        validate_mode_and_tournament(args.mode, args.tournament)
        if args.init_ledger:
            if args.mode != "dry-run" or args.fixture or args.tournament:
                raise ValueError("Ledger initialization is a separate offline action")
            _private_ledger(args.ledger_path, initialize=True).close()
            return 0

        if args.mode == "dry-run":
            # Strict zero-network, isolated in-memory ledger, zero API key lookups
            or_client = OpenRouterClient(api_key="", transport=_blocked_dry_run_transport)
            committee = MultiModelCommittee(or_client)
            research = DivergentResearchPipeline(
                asknews_client=AskNewsClient(api_key="", transport=_blocked_dry_run_transport),
                primary_extractor=PrimarySourceExtractor(transport=_blocked_dry_run_transport),
                polymarket_client=None,
                kalshi_client=None,
                outside_view_fn=None,
                enable_url_fetch=False,
            )
            metaculus = MetaculusBotClient(token="", transport=_blocked_dry_run_transport)
            ledger = ForecastLedger(":memory:")
        else:
            ledger = _private_ledger(args.ledger_path, initialize=False)
            or_client = OpenRouterClient(
                allow_online_search=False,
                min_credits_usd=args.min_credits,
            )
            history = None
            if args.calibration_history:
                source = Path(args.calibration_history)
                if (not source.is_absolute() or source.resolve().is_relative_to(Path(__file__).resolve().parents[2])
                        or not source.is_file() or source.stat().st_size > 2_000_000):
                    raise ValueError("Expected a private calibration file")
                history = CalibrationHistory.from_records(json.loads(source.read_text(encoding="utf-8")))
            committee = MultiModelCommittee(or_client, history=history)
            research = DivergentResearchPipeline(
                public_sources=None if args.disable_public_feeds else PublicEvidenceClient(),
                polymarket_client=None if args.disable_markets else PolymarketGammaClient(),
                kalshi_client=None if args.disable_markets else KalshiPublicClient(),
                outside_view_fn=_make_outside_view_researcher(
                    or_client,
                    min_credits_usd=args.min_credits,
                ),
                enable_url_fetch=False,
            )
            metaculus = MetaculusBotClient()

        runner = AutonomousBotRunner(
            mode=args.mode,
            tournament=args.tournament,
            metaculus_client=metaculus,
            research_pipeline=research,
            committee=committee,
            ledger=ledger,
            min_credits_usd=args.min_credits,
            max_questions_per_run=args.max_questions,
            run_timeout_seconds=args.timeout_seconds,
            enable_market_lookup=(not args.disable_markets) and (args.mode != "dry-run"),
        )
        override = _load_fixture_envelopes(Path(args.fixture)) if args.fixture else None
        summary = runner.run(questions_override=override)
        ledger.close()

        if summary["errors"] != 0 or summary["budget_halted"] or not runner.last_run_complete:
            return 1
        return 0
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 1
    except ValueError:
        sys.stdout.write(json.dumps({"error_code": "ERR_INVALID_CONFIG"}) + "\n")
        sys.stdout.flush()
        return 2
    except Exception:
        # Top-level fixed opaque error code (never emit raw exceptions, URLs, or bodies)
        sys.stdout.write(json.dumps({"error_code": "ERR_RUNTIME_FAILURE"}) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
