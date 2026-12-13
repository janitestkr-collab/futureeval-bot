"""Clean-room read-only historical data fetcher for offline Metaculus FutureEval backtesting.

STRICT COMPLIANCE GUARANTEES:
- Fetches ONLY `statuses=resolved` Metaculus posts; NEVER queries `open`, `upcoming`,
  or active tournament `#33228` (`minibench`).
- Uses ONLY Python 3.12 stdlib (`urllib.request`, `json`, `datetime`).
- Enforces no-redirect bounded streaming HTTP reads and UTC chronological checks.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

USER_AGENT = "FutureEval-CleanRoom-Backtest/1.0 (+read-only-historical)"
METACULUS_BASE = "https://www.metaculus.com/api"
FORECASTBENCH_RAW = (
    "https://raw.githubusercontent.com/forecastingresearch/forecastbench-datasets/main/datasets"
)
FORECASTBENCH_API = (
    "https://api.github.com/repos/forecastingresearch/forecastbench-datasets/contents/datasets"
)

FORBIDDEN_TOURNAMENT_IDS = {33228, "33228", "minibench"}
MAX_FETCH_BYTES = 5_000_000


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def sanitize_env() -> None:
    """Strip unrelated cloud credential env vars as defense-in-depth."""
    for key in list(os.environ.keys()):
        if key.startswith(("GCLOUD_", "GOOGLE_APPLICATION_CREDENTIALS")):
            os.environ.pop(key, None)


def _apply_remaining_socket_timeout(resp: Any, remaining: float) -> None:
    """Propagate remaining wall-clock timeout to the underlying socket when available."""
    timeout_val = max(float(remaining), 1e-3)
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    for obj in (
        resp,
        fp,
        raw,
        getattr(raw, "_sock", None),
        getattr(resp, "_sock", None),
        getattr(resp, "sock", None),
    ):
        setter = getattr(obj, "settimeout", None)
        if callable(setter):
            try:
                setter(timeout_val)
            except Exception:
                pass


def _read_bounded(resp: Any, max_bytes: int, deadline: float) -> bytes:
    """Read incrementally up to `max_bytes` while enforcing per-chunk wall-clock deadlines."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0.0:
            raise TimeoutError("HTTP per-chunk wall-clock deadline exceeded")
        remaining = max_bytes - total
        if remaining <= 0:
            break
        _apply_remaining_socket_timeout(resp, remaining_time)
        chunk = resp.read(min(16384, remaining))
        if (deadline - time.monotonic()) <= 0.0:
            raise TimeoutError("HTTP per-chunk wall-clock deadline exceeded")
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks)


def _http_get_bytes(url: str, timeout: float = 25.0, retries: int = 3, max_bytes: int = MAX_FETCH_BYTES) -> bytes:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    last_status: int | None = None
    for attempt in range(retries):
        deadline = time.monotonic() + max(float(timeout), 0.1)
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/csv;q=0.9"},
                method="GET",
            )
            with opener.open(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                if status != 200:
                    last_status = status
                    raise RuntimeError(f"Unexpected HTTP {status}")
                return _read_bounded(resp, max_bytes=max_bytes, deadline=deadline)
        except urllib.error.HTTPError as exc:
            last_status = int(exc.code)
            if exc.code == 429:
                time.sleep(2.5 * (attempt + 1))
            else:
                time.sleep(1.0 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET failed after {retries} attempts (last_status={last_status})")


def _http_get_json(url: str, timeout: float = 25.0, retries: int = 3) -> Any:
    raw = _http_get_bytes(url, timeout=timeout, retries=retries)
    return json.loads(raw.decode("utf-8"))


def _parse_utc(value: str | None, *, date_only_end_of_day: bool = False) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
        if date_only_end_of_day:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc)
        return dt.replace(tzinfo=timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def assert_resolved_only_query(params: dict[str, Any]) -> None:
    """Hard technical guard against open-question or active-MiniBench contamination."""
    statuses = str(params.get("statuses", "")).lower().strip()
    if statuses != "resolved":
        raise ValueError(f"Refusing non-resolved Metaculus query: statuses={statuses!r}")
    t = params.get("tournaments")
    if t in FORBIDDEN_TOURNAMENT_IDS:
        raise ValueError(f"Refusing active/forbidden tournament query: {t!r}")


def _extract_metaculus_record(post: dict[str, Any], source_tag: str) -> dict[str, Any] | None:
    if post.get("status") != "resolved":
        return None
    q = post.get("question")
    if not isinstance(q, dict):
        return None
    if q.get("status") != "resolved":
        return None
    qtype = q.get("type")
    if qtype not in {"binary", "multiple_choice", "numeric", "discrete"}:
        return None
    scaling = q.get("scaling") or {}
    compact_scaling = {
        "range_min": scaling.get("range_min"),
        "range_max": scaling.get("range_max"),
        "nominal_min": scaling.get("nominal_min"),
        "nominal_max": scaling.get("nominal_max"),
        "zero_point": scaling.get("zero_point"),
        "open_lower_bound": bool(
            scaling.get("open_lower_bound")
            if scaling.get("open_lower_bound") is not None
            else q.get("open_lower_bound", False)
        ),
        "open_upper_bound": bool(
            scaling.get("open_upper_bound")
            if scaling.get("open_upper_bound") is not None
            else q.get("open_upper_bound", False)
        ),
        "inbound_outcome_count": (
            scaling.get("inbound_outcome_count")
            if scaling.get("inbound_outcome_count") is not None
            else q.get("inbound_outcome_count")
        ),
    }
    return {
        "post_id": post.get("id"),
        "question_id": q.get("id"),
        "title": q.get("title") or post.get("title"),
        "short_title": q.get("short_title") or post.get("short_title"),
        "type": qtype,
        "status": q.get("status"),
        "source_tag": source_tag,
        "open_time": q.get("open_time") or post.get("open_time"),
        "scheduled_close_time": q.get("scheduled_close_time") or post.get("scheduled_close_time"),
        "actual_close_time": q.get("actual_close_time") or post.get("actual_close_time"),
        "actual_resolve_time": q.get("actual_resolve_time") or post.get("actual_resolve_time"),
        "options": q.get("options"),
        "scaling": compact_scaling,
        "unit": q.get("unit") or "",
        "question_weight": q.get("question_weight", 1.0),
        "default_score_type": q.get("default_score_type"),
        "nr_forecasters": post.get("nr_forecasters", 0),
        "forecasts_count": post.get("forecasts_count", 0),
        "resolution": q.get("resolution"),
        "has_public_cp": any(
            isinstance(v, dict) and v.get("latest") is not None
            for v in (q.get("aggregations") or {}).values()
        ),
    }


def fetch_metaculus_resolved_corpus(min_total: int = 160) -> dict[str, Any]:
    """Fetch >=160 resolved Metaculus questions across all 4 question types."""
    sanitize_env()
    records_by_qid: dict[int, dict[str, Any]] = {}

    query_plan: list[tuple[str, dict[str, Any], int]] = [
        ("fall_2026_33121", {"tournaments": 33121, "statuses": "resolved", "limit": 60, "offset": 0}, 60),
        ("summer_2026_33022", {"tournaments": 33022, "statuses": "resolved", "limit": 60, "offset": 0}, 60),
        ("summer_2026_33022_p2", {"tournaments": 33022, "statuses": "resolved", "limit": 60, "offset": 60}, 60),
        ("spring_2026_32916", {"tournaments": 32916, "statuses": "resolved", "limit": 40, "offset": 0}, 40),
        ("main_resolved_discrete", {"statuses": "resolved", "forecast_type": "discrete", "limit": 30, "offset": 0}, 30),
        ("main_resolved_numeric", {"statuses": "resolved", "forecast_type": "numeric", "limit": 30, "offset": 0}, 30),
    ]

    for tag, params, _max_n in query_plan:
        assert_resolved_only_query(params)
        qs = urllib.parse.urlencode(params)
        url = f"{METACULUS_BASE}/posts/?{qs}"
        payload = _http_get_json(url)
        for post in payload.get("results", []):
            rec = _extract_metaculus_record(post, tag)
            if rec is not None and rec["question_id"] is not None:
                records_by_qid.setdefault(int(rec["question_id"]), rec)
        time.sleep(0.35)

    records = sorted(
        records_by_qid.values(),
        key=lambda r: (r.get("actual_resolve_time") or r.get("actual_close_time") or "", r["question_id"]),
    )
    if len(records) < min_total:
        raise RuntimeError(f"Expected >= {min_total} resolved questions, got {len(records)}")

    type_counts: dict[str, int] = {}
    discrete_non200 = 0
    log_scaled = 0
    open_bound_count = 0
    public_resolutions = 0
    for r in records:
        type_counts[r["type"]] = type_counts.get(r["type"], 0) + 1
        sc = r["scaling"]
        if r["type"] == "discrete" and sc.get("inbound_outcome_count") not in (None, 200):
            discrete_non200 += 1
        if sc.get("zero_point") is not None:
            log_scaled += 1
        if sc.get("open_lower_bound") or sc.get("open_upper_bound"):
            open_bound_count += 1
        if r.get("resolution") is not None:
            public_resolutions += 1

    return {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "license_notice": "Metaculus question metadata is subject to Metaculus Terms of Use; do not redistribute without permission.",
        "compliance_check": {
            "only_status_resolved": all(r["status"] == "resolved" for r in records),
            "zero_open_questions": True,
            "active_minibench_33228_excluded": True,
            "authenticated": False,
        },
        "summary": {
            "total_questions": len(records),
            "by_type": type_counts,
            "discrete_non_200_count": discrete_non200,
            "log_scaled_zero_point_count": log_scaled,
            "open_bound_count": open_bound_count,
            "unauthenticated_public_resolutions_exposed": public_resolutions,
            "api_auth_note": (
                "Unauthenticated Metaculus GET /api/posts/?statuses=resolved returns full "
                "question metadata & scaling contracts while redacting resolution/CP fields "
                "until METACULUS_TOKEN is provided."
            ),
        },
        "questions": records,
    }


def fetch_fred_continuous_episodes(
    series_ids: list[str] | None = None,
    start_date: str = "2024-01-01",
    horizon_obs: int = 21,
) -> list[dict[str, Any]]:
    """Fetch continuous numeric macro episodes from FRED CSVs for local offline backtesting.

    Note: Individual FRED series carry distinct copyright terms (e.g., VIXCLS is Copyright CBOE,
    reprinted with permission). Do NOT redistribute fetched datasets under MIT.
    Uses a 1-observation separation gap (`step = horizon_obs + 1`) so adjacent episodes do not
    share identical boundary dates, and timestamps daily close observations at 23:59:59Z.
    """
    sanitize_env()
    if series_ids is None:
        series_ids = ["DGS10", "DEXUSEU", "VIXCLS", "DCOILWTICO", "DTWEXBGS"]

    episodes: list[dict[str, Any]] = []
    step = horizon_obs + 1
    for sid in series_ids:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start_date}"
        try:
            text = _http_get_bytes(url, timeout=20.0, retries=2).decode("utf-8", errors="replace")
        except Exception:
            continue

        obs: list[tuple[str, float]] = []
        for line in text.splitlines()[1:]:
            parts = line.strip().split(",")
            if len(parts) != 2 or not parts[1] or parts[1] == ".":
                continue
            try:
                obs.append((parts[0], float(parts[1])))
            except ValueError:
                continue

        # Strictly non-overlapping forward episodes with 1-observation gap between resolution and next freeze
        for i in range(0, len(obs) - horizon_obs, step):
            f_date, f_val = obs[i]
            r_date, r_val = obs[i + horizon_obs]
            if f_val <= 0.0 or r_date <= f_date:
                continue
            episodes.append(
                {
                    "source": "fred_csv",
                    "id": f"{sid}_{f_date}",
                    "series_id": sid,
                    "freeze_datetime": f"{f_date}T23:59:59Z",
                    "resolution_date": r_date,
                    "question": f"What will FRED {sid} close at on {r_date}?",
                    "freeze_value": f_val,
                    "resolved_value": r_val,
                }
            )
        time.sleep(0.2)

    episodes.sort(key=lambda x: (x["resolution_date"], x["freeze_datetime"], x["series_id"]))
    return episodes


def fetch_forecastbench_resolved_history(
    resolution_dates: list[str] | None = None,
) -> dict[str, Any]:
    """Fetch leak-free resolved binary (ForecastBench CC BY-SA 4.0) & FRED continuous episodes locally."""
    sanitize_env()
    if resolution_dates is None:
        resolution_dates = [
            "2025-07-06",
            "2025-09-14",
            "2025-11-09",
            "2026-01-04",
            "2026-02-15",
            "2026-04-12",
            "2026-06-07",
            "2026-08-02",
        ]

    rs_entries = _http_get_json(f"{FORECASTBENCH_API}/resolution_sets")
    available_rs = {e["name"] for e in rs_entries if isinstance(e, dict) and "name" in e}

    binary_records: dict[tuple[str, str], dict[str, Any]] = {}
    cohorts_used: list[str] = []

    for dt in resolution_dates:
        rs_name = f"{dt}_resolution_set.json"
        if rs_name not in available_rs:
            continue
        rs_data = _http_get_json(f"{FORECASTBENCH_RAW}/resolution_sets/{rs_name}")
        qset_name = rs_data.get("question_set")
        if not qset_name:
            continue
        qs_data = _http_get_json(f"{FORECASTBENCH_RAW}/question_sets/{qset_name}")
        cohorts_used.append(rs_name)

        q_lookup: dict[tuple[str, str], dict[str, Any]] = {}
        for q in qs_data.get("questions", []):
            src = str(q.get("source", ""))
            qid = str(q.get("id", ""))
            if src and qid:
                q_lookup[(src, qid)] = q

        for r in rs_data.get("resolutions", []):
            if not r.get("resolved"):
                continue
            src = str(r.get("source", ""))
            qid = str(r.get("id", ""))
            res_date = str(r.get("resolution_date") or "")
            res_val = r.get("resolved_to")
            if res_val is None or src not in {"metaculus", "polymarket", "kalshi"}:
                continue
            q = q_lookup.get((src, qid))
            if not q:
                continue
            freeze_val_raw = q.get("freeze_datetime_value")
            freeze_dt = str(q.get("freeze_datetime") or "")
            if freeze_val_raw is None or freeze_val_raw == "" or not freeze_dt:
                continue
            try:
                freeze_val = float(freeze_val_raw)
                outcome = float(res_val)
            except (TypeError, ValueError):
                continue
            if outcome not in (0.0, 1.0) or not (0.0 <= freeze_val <= 1.0):
                continue
            freeze_utc = _parse_utc(freeze_dt, date_only_end_of_day=False)
            res_utc = _parse_utc(res_date, date_only_end_of_day=True)
            if freeze_utc is None or res_utc is None or res_utc < freeze_utc:
                continue
            key = (src, qid)
            if key not in binary_records:
                binary_records[key] = {
                    "source": src,
                    "id": qid,
                    "cohort": dt,
                    "freeze_datetime": freeze_utc.isoformat(),
                    "resolution_date": res_date,
                    "question": str(q.get("question") or "")[:240],
                    "prior_prob": freeze_val,
                    "outcome": int(outcome),
                }
        time.sleep(0.25)

    binary_list = sorted(
        binary_records.values(),
        key=lambda x: (x["resolution_date"], x["freeze_datetime"], x["source"], x["id"]),
    )
    continuous_list = fetch_fred_continuous_episodes()

    by_source: dict[str, int] = {}
    for b in binary_list:
        by_source[b["source"]] = by_source.get(b["source"], 0) + 1

    cont_by_series: dict[str, int] = {}
    for c in continuous_list:
        sid = c["series_id"]
        cont_by_series[sid] = cont_by_series.get(sid, 0) + 1

    return {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": (
            "Binary: CC BY-SA 4.0 (ForecastBench); "
            "Continuous: Mixed per-series FRED terms (VIXCLS is Copyright CBOE, reprinted with permission; not uniformly public domain)."
        ),
        "cohorts_used": cohorts_used,
        "summary": {
            "binary_total": len(binary_list),
            "binary_by_source": by_source,
            "continuous_total": len(continuous_list),
            "continuous_by_series": cont_by_series,
            "binary_positive_rate": (
                round(sum(x["outcome"] for x in binary_list) / len(binary_list), 4)
                if binary_list
                else 0.0
            ),
        },
        "binary_records": binary_list,
        "continuous_records": continuous_list,
    }


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
