"""Zero-cost read-only Polymarket Gamma & Kalshi Trade API v2 clients + Resolution-Criteria Diff Gate.

- Read-only public endpoints (ZERO auth required, ZERO trading, ZERO market creation).
- Bounded streaming HTTP reads with no redirects and per-chunk wall-clock deadlines.
- Strict Resolution-Criteria Diff Gate requires parseable close dates on BOTH sides and rejects
  mismatched cutoff dates/years, polarity inversions, numeric strike mismatches, scope conflicts,
  and low entity overlap.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

from futureeval.models import CriteriaDiffResult, MarketQuote

USER_AGENT = "FutureEval-CleanRoom-MarketMatcher/1.0 (+read-only)"
POLYMARKET_GAMMA_BASE = "https://gamma-api.polymarket.com"
KALSHI_V2_BASE = "https://api.elections.kalshi.com/trade-api/v2"
MAX_MARKET_RESPONSE_BYTES = 1_000_000

STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "by", "from", "with",
        "will", "be", "is", "are", "was", "were", "have", "has", "had", "do", "does",
        "did", "or", "and", "as", "that", "this", "it", "its", "their", "any", "if",
        "then", "than", "market", "resolves", "resolve", "yes", "no", "question",
        "between", "during", "end", "day", "date", "time", "utc", "et", "est", "edt",
    }
)

NEGATION_TOKENS = frozenset({"not", "never", "fail", "fails", "failed", "without", "avoid", "no longer"})
SCOPE_CONFLICT_PAIRS: tuple[tuple[set[str], set[str], str], ...] = (
    ({"popular"}, {"electoral"}, "vote_scope_conflict(popular_vs_electoral)"),
    ({"intraday", "touch", "reach"}, {"close", "closing", "settlement"}, "price_observation_conflict(intraday_vs_close)"),
    ({"preliminary", "advance", "first"}, {"final", "revised"}, "release_revision_conflict(preliminary_vs_final)"),
    ({"announce", "announced", "propose", "proposed"}, {"enact", "enacted", "signed", "effective"}, "policy_stage_conflict(announced_vs_enacted)"),
    ({"above", "over", "exceed", "exceeds", "greater", "at least"}, {"below", "under", "less", "fewer", "at most"}, "direction_conflict(above_vs_below)"),
)


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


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


def _read_stream_bounded(resp: Any, *, max_bytes: int, deadline: float) -> bytes:
    """Read incrementally up to `max_bytes` while enforcing per-chunk wall-clock deadlines."""
    limit = max(int(max_bytes), 0) + 1
    chunks: list[bytes] = []
    total = 0
    while total < limit:
        remaining_time = deadline - time.monotonic()
        if remaining_time <= 0.0:
            raise TimeoutError("Market HTTP per-chunk wall-clock deadline exceeded")
        _apply_remaining_socket_timeout(resp, remaining_time)
        chunk = resp.read(min(16384, limit - total))
        if (deadline - time.monotonic()) <= 0.0:
            raise TimeoutError("Market HTTP per-chunk wall-clock deadline exceeded")
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > max_bytes:
            raise ValueError("Market HTTP response exceeded byte limit")
    return b"".join(chunks)


def _get_json(
    url: str,
    timeout: float = 15.0,
    retries: int = 2,
    max_bytes: int = MAX_MARKET_RESPONSE_BYTES,
) -> Any:
    opener = urllib.request.build_opener(_NoRedirectHandler())
    last_code: int | None = None
    for attempt in range(retries):
        deadline = time.monotonic() + max(float(timeout), 0.1)
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                method="GET",
            )
            with opener.open(req, timeout=timeout) as resp:
                status = int(getattr(resp, "status", 200))
                if status != 200:
                    last_code = status
                    raise RuntimeError(f"Market HTTP {status}")
                raw = _read_stream_bounded(resp, max_bytes=max_bytes, deadline=deadline)
                if len(raw) > max_bytes:
                    raise RuntimeError("Oversized market response")
                return json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_code = int(exc.code)
            time.sleep(0.5 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError):
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Read-only market GET failed (last_status={last_code})")


def _parse_json_list(val: Any) -> list[Any]:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


_STRICT_ISO_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}"
    r"(?:[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:[Zz]|[+-]\d{2}:\d{2})?)?$"
)


def parse_iso_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if not s or not _STRICT_ISO_DATETIME_RE.fullmatch(s):
        return None
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def evidence_time(value: str | None) -> datetime | None:
    """A date alone or an implicit timezone cannot establish point-in-time availability."""
    if not isinstance(value, str) or not re.search(r"(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)$", value):
        return None
    if value.endswith("-00:00") or re.search(r"\.\d{7,}", value):
        return None
    try:
        return parse_iso_datetime(value)
    except OverflowError:
        return None


def _parse_polymarket_market(m: dict[str, Any]) -> MarketQuote | None:
    outcomes = [str(x) for x in _parse_json_list(m.get("outcomes"))]
    prices_raw = _parse_json_list(m.get("outcomePrices"))
    if len(outcomes) != len(prices_raw) or not outcomes:
        return None
    try:
        prices = [float(p) for p in prices_raw]
    except (TypeError, ValueError):
        return None

    yes_idx = None
    for idx, label in enumerate(outcomes):
        if label.strip().lower() == "yes":
            yes_idx = idx
            break
    if yes_idx is None:
        return None
    prob_yes = prices[yes_idx]
    if not (0.0 <= prob_yes <= 1.0):
        return None

    slug = str(m.get("slug") or "")
    vol_raw = m.get("volumeNum") if m.get("volumeNum") is not None else m.get("volume")
    try:
        vol = float(vol_raw) if vol_raw is not None else None
    except (TypeError, ValueError):
        vol = None

    return MarketQuote(
        venue="polymarket",
        market_id=str(m.get("id") or m.get("conditionId") or ""),
        title=str(m.get("question") or m.get("title") or ""),
        probability_yes=prob_yes,
        close_time_iso=m.get("endDate") or m.get("endDateIso"),
        resolution_criteria=str(m.get("description") or ""),
        resolution_source=str(m.get("resolutionSource") or ""),
        volume=vol,
        url=f"https://polymarket.com/event/{slug}" if slug else "",
        observed_at=m.get("updatedAt"),
        raw_outcomes=tuple(outcomes),
    )


class PolymarketGammaClient:
    """Zero-cost read-only Polymarket Gamma API client."""

    def __init__(self, base_url: str = POLYMARKET_GAMMA_BASE) -> None:
        self.base_url = base_url.rstrip("/")

    def fetch_active_markets(self, limit: int = 10) -> list[MarketQuote]:
        qs = urllib.parse.urlencode({"active": "true", "closed": "false", "limit": int(limit)})
        raw = _get_json(f"{self.base_url}/markets?{qs}")
        if not isinstance(raw, list):
            return []
        quotes = []
        for item in raw:
            q = _parse_polymarket_market(item)
            if q is not None:
                quotes.append(q)
        return quotes

    def search_markets(self, query: str, limit: int = 10) -> list[MarketQuote]:
        qs = urllib.parse.urlencode({"q": query})
        raw = _get_json(f"{self.base_url}/public-search?{qs}", timeout=4., retries=1)
        events = raw.get("events", []) if isinstance(raw, dict) else []
        quotes: list[MarketQuote] = []
        for ev in events:
            for m in ev.get("markets") or []:
                if m.get("closed") or m.get("active") is False:
                    continue
                q = _parse_polymarket_market(m)
                if q is not None:
                    quotes.append(q)
                    if len(quotes) >= limit:
                        return quotes
        return quotes


def _parse_kalshi_float(val: Any, cents_fallback: Any = None) -> float | None:
    if val is not None and val != "":
        try:
            return float(val)
        except (TypeError, ValueError):
            pass
    if cents_fallback is not None and cents_fallback != "":
        try:
            return float(cents_fallback) / 100.0
        except (TypeError, ValueError):
            pass
    return None


def _parse_kalshi_market(m: dict[str, Any]) -> MarketQuote | None:
    bid = _parse_kalshi_float(m.get("yes_bid_dollars"), m.get("yes_bid"))
    ask = _parse_kalshi_float(m.get("yes_ask_dollars"), m.get("yes_ask"))
    last = _parse_kalshi_float(m.get("last_price_dollars"), m.get("last_price"))

    if bid is not None and ask is not None and 0.0 < bid <= ask < 1.0:
        prob_yes = 0.5 * (bid + ask)
    elif last is not None and 0.0 <= last <= 1.0:
        prob_yes = last
    elif ask is not None and 0.0 <= ask <= 1.0:
        prob_yes = ask
    elif bid is not None and 0.0 <= bid <= 1.0:
        prob_yes = bid
    else:
        return None

    rules = " ".join(
        part.strip()
        for part in [str(m.get("rules_primary") or ""), str(m.get("rules_secondary") or "")]
        if part.strip()
    )
    ticker = str(m.get("ticker") or "")
    vol_raw = m.get("volume_fp") if m.get("volume_fp") is not None else m.get("volume")
    try:
        vol = float(vol_raw) if vol_raw is not None else None
    except (TypeError, ValueError):
        vol = None

    return MarketQuote(
        venue="kalshi",
        market_id=ticker,
        title=str(m.get("title") or m.get("yes_sub_title") or ticker),
        probability_yes=round(prob_yes, 6),
        close_time_iso=m.get("close_time") or m.get("expected_expiration_time") or m.get("expiration_time"),
        resolution_criteria=rules,
        resolution_source="kalshi_rules",
        bid_yes=bid,
        ask_yes=ask,
        volume=vol,
        url=f"https://kalshi.com/markets/{ticker}" if ticker else "",
        observed_at=m.get("updated_time"),
        raw_outcomes=("Yes", "No"),
    )


class KalshiPublicClient:
    """Zero-cost read-only Kalshi Trade API v2 public client."""

    def __init__(self, base_url: str = KALSHI_V2_BASE) -> None:
        self.base_url = base_url.rstrip("/")

    def fetch_open_events(self, limit: int = 10) -> list[MarketQuote]:
        qs = urllib.parse.urlencode(
            {"status": "open", "with_nested_markets": "true", "limit": int(limit)}
        )
        raw = _get_json(f"{self.base_url}/events?{qs}")
        events = raw.get("events", []) if isinstance(raw, dict) else []
        quotes: list[MarketQuote] = []
        for ev in events:
            for m in ev.get("markets") or []:
                if m.get("mve_selected_legs"):
                    continue
                q = _parse_kalshi_market(m)
                if q is not None:
                    quotes.append(q)
        return quotes

    def fetch_open_markets(self, limit: int = 10, exclude_mve: bool = True) -> list[MarketQuote]:
        qs = urllib.parse.urlencode({"status": "open", "limit": int(limit)})
        raw = _get_json(f"{self.base_url}/markets?{qs}", timeout=4., retries=1)
        markets = raw.get("markets", []) if isinstance(raw, dict) else []
        quotes: list[MarketQuote] = []
        for m in markets:
            if exclude_mve and m.get("mve_selected_legs"):
                continue
            q = _parse_kalshi_market(m)
            if q is not None:
                quotes.append(q)
        return quotes


# --- Strict Resolution-Criteria Diff Gate ---


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 2 and w not in STOPWORDS}


def _extract_years(text: str) -> set[int]:
    return {int(y) for y in re.findall(r"\b(20\d{2})\b", text)}


def _extract_numeric_thresholds(text: str) -> set[float]:
    """Extract non-year numeric thresholds (e.g. $100,000, 4.5%, 250 bps, 100k)."""
    cleaned = re.sub(r"\b20\d{2}\b", " ", text)
    cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}\b",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )
    nums: set[float] = set()
    for m in re.finditer(r"(?<![a-z0-9])\$?(\d+(?:,\d{3})*(?:\.\d+)?)\s*([kmb%])?(?![a-z0-9])", cleaned, re.IGNORECASE):
        raw_num = m.group(1).replace(",", "")
        suffix = (m.group(2) or "").lower()
        try:
            val = float(raw_num)
        except ValueError:
            continue
        if suffix == "k":
            val *= 1_000.0
        elif suffix == "m":
            val *= 1_000_000.0
        elif suffix == "b":
            val *= 1_000_000_000.0
        nums.add(val)
    return nums


def _extract_proper_entities(text: str) -> set[str]:
    """Extract likely named entities (capitalized multi-char tokens excluding sentence-start boilerplate)."""
    ignore = {
        "Will", "If", "This", "The", "Yes", "No", "Before", "After", "On", "In", "By",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December", "UTC", "ET", "EST", "EDT",
        "PM", "AM", "Market", "Question",
    }
    ents = set()
    for tok in re.findall(r"\b[A-Z][A-Za-z0-9\-]{2,}\b", text):
        if tok not in ignore:
            ents.add(tok.lower())
    return ents


def evaluate_resolution_criteria_diff(
    metaculus_title: str,
    metaculus_close_iso: str | None,
    metaculus_criteria: str,
    market: MarketQuote,
    *,
    max_date_delta_days: float = 7.0,
    min_token_jaccard: float = 0.28,
    require_entity_overlap: bool = True,
) -> CriteriaDiffResult:
    """Strict Resolution-Criteria Diff Gate comparing a Metaculus question vs an external market.

    Rejects any market match with:
    1. Missing or unparseable close timestamps on either side, or divergence > `max_date_delta_days`
    2. Explicit target-year mismatch (e.g. 2026 vs 2027)
    3. Negation / polarity inversion
    4. Conflicting numeric strike / threshold values
    5. Incompatible resolution scope (e.g., intraday vs close, popular vs electoral, announced vs enacted)
    6. Low token similarity (`< min_token_jaccard`) or disjoint named entities
    """
    reasons: list[str] = []
    warnings: list[str] = []

    m_full = f"{metaculus_title} {metaculus_criteria}".strip()
    k_full = f"{market.title} {market.resolution_criteria}".strip()

    # 1. Close / deadline date delta check (fail closed when either timestamp is missing)
    dt_meta = parse_iso_datetime(metaculus_close_iso)
    dt_mkt = parse_iso_datetime(market.close_time_iso)
    date_delta_days: float | None = None
    if dt_meta is not None and dt_mkt is not None:
        date_delta_days = abs((dt_meta - dt_mkt).total_seconds()) / 86400.0
        if date_delta_days > max_date_delta_days:
            reasons.append(
                f"close_date_mismatch({date_delta_days:.1f}d>{max_date_delta_days:.1f}d)"
            )
    else:
        reasons.append("missing_close_timestamp")

    # 2. Explicit target-year mismatch in titles
    meta_years = _extract_years(metaculus_title)
    mkt_years = _extract_years(market.title)
    if meta_years and mkt_years and meta_years != mkt_years:
        reasons.append(f"target_year_mismatch(meta={sorted(meta_years)},mkt={sorted(mkt_years)})")

    # 3. Negation polarity mismatch in titles
    meta_neg = bool(set(re.findall(r"[a-z]+", metaculus_title.lower())) & NEGATION_TOKENS)
    mkt_neg = bool(set(re.findall(r"[a-z]+", market.title.lower())) & NEGATION_TOKENS)
    if meta_neg != mkt_neg:
        reasons.append("polarity_negation_mismatch")

    # 4. Numeric strike / threshold mismatch
    meta_nums = _extract_numeric_thresholds(metaculus_title)
    mkt_nums = _extract_numeric_thresholds(market.title)
    if meta_nums and mkt_nums:
        unmatched = []
        for mn in meta_nums:
            if not any(abs(mn - kn) <= max(1e-6, 0.01 * max(abs(mn), abs(kn))) for kn in mkt_nums):
                unmatched.append(mn)
        if unmatched:
            reasons.append(f"threshold_mismatch(meta={sorted(meta_nums)},mkt={sorted(mkt_nums)})")
    elif bool(meta_nums) != bool(mkt_nums):
        reasons.append(f"threshold_presence_mismatch(meta={sorted(meta_nums)},mkt={sorted(mkt_nums)})")

    # 5. Resolution scope / definition conflict pairs
    meta_words = set(re.findall(r"[a-z]+", m_full.lower()))
    mkt_words = set(re.findall(r"[a-z]+", k_full.lower()))
    for left_set, right_set, label in SCOPE_CONFLICT_PAIRS:
        meta_l = bool(meta_words & left_set)
        meta_r = bool(meta_words & right_set)
        mkt_l = bool(mkt_words & left_set)
        mkt_r = bool(mkt_words & right_set)
        if (meta_l and not meta_r and mkt_r and not mkt_l) or (
            meta_r and not meta_l and mkt_l and not mkt_r
        ):
            reasons.append(label)

    # 6. Content token Jaccard & named entity overlap
    meta_toks = _content_tokens(metaculus_title)
    mkt_toks = _content_tokens(market.title)
    union = meta_toks | mkt_toks
    jaccard = (len(meta_toks & mkt_toks) / len(union)) if union else 0.0
    if jaccard < min_token_jaccard:
        reasons.append(f"low_title_similarity({jaccard:.3f}<{min_token_jaccard:.3f})")

    if require_entity_overlap:
        meta_ents = _extract_proper_entities(metaculus_title)
        mkt_ents = _extract_proper_entities(market.title)
        if meta_ents and mkt_ents:
            overlap = meta_ents & mkt_ents
            meta_only = meta_ents - mkt_ents
            mkt_only = mkt_ents - meta_ents
            if not overlap:
                reasons.append(f"disjoint_entities(meta={sorted(meta_ents)},mkt={sorted(mkt_ents)})")
            elif meta_only and mkt_only:
                reasons.append(
                    f"entity_substitution_mismatch(meta_only={sorted(meta_only)},mkt_only={sorted(mkt_only)})"
                )
            elif len(overlap) / max(len(meta_ents), len(mkt_ents)) < 0.5:
                diff_ents = meta_ents ^ mkt_ents
                reasons.append(f"partial_entity_mismatch(overlap={sorted(overlap)},diff={sorted(diff_ents)})")

    # 7. Market liquidity/spread hygiene warning
    if market.bid_yes is not None and market.ask_yes is not None:
        spread = market.ask_yes - market.bid_yes
        if spread > 0.15:
            warnings.append(f"wide_bid_ask_spread({spread:.3f})")

    accepted = len(reasons) == 0
    date_bonus = 1.0 if (date_delta_days is not None and date_delta_days <= 2.0) else 0.5
    confidence = round(min(1.0, max(0.0, jaccard * 0.75 + 0.25 * date_bonus)) if accepted else 0.0, 4)

    return CriteriaDiffResult(
        accepted=accepted,
        confidence_score=confidence,
        date_delta_days=round(date_delta_days, 3) if date_delta_days is not None else None,
        token_jaccard=round(jaccard, 4),
        rejection_reasons=tuple(reasons),
        warnings=tuple(warnings),
    )
