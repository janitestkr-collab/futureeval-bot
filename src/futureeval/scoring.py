"""Exact official Metaculus scoring engine & scaling math (pure Python 3.12 stdlib).

Verified directly against `Metaculus/metaculus` (`scoring/score_math.py`,
`scoring/utils.py`, and `utils/the_math/formulas.py`).

Supports ALL 4 FutureEval question types (`binary`, `multiple_choice`, `numeric`,
`discrete`) plus `date`:
- Exact Baseline Spot Score & Time-Averaged Baseline Score
- Exact Spot Peer Score & Time-Averaged Peer Score (with N/(N-1) leave-one-out
  properness correction and continuous/discrete divide-by-2 scaling)
- Exact linear & logarithmic (`zero_point`, including inverted log scales) scaling transforms
- Exact tournament quadratic Take = max(sum_peer, 0)^2 with reverse 1-by-1 min-prize exclusion
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from futureeval.models import (
    CONTINUOUS_QUESTION_TYPES,
    ForecastScore,
    QuestionSpec,
    ScalingSpec,
    TimedForecast,
)

UNSUCCESSFUL_RESOLUTIONS = frozenset({"ambiguous", "annulled"})


def binary_prob_to_pmf(probability_yes: float) -> tuple[float, float]:
    """Metaculus binary PMF convention: [P(No), P(Yes)] so bucket 0=no, 1=yes."""
    if not math.isfinite(probability_yes) or not (0.0 < probability_yes < 1.0):
        raise ValueError(f"probability_yes must lie strictly in (0, 1), got {probability_yes}")
    return (1.0 - probability_yes, probability_yes)


def mc_probs_to_pmf(
    probs_by_option: dict[str, float],
    options: Sequence[str],
) -> tuple[float, ...]:
    """Convert option-keyed probability dict to ordered PMF tuple."""
    if not options:
        raise ValueError("options must be non-empty")
    pmf = []
    for opt in options:
        if opt not in probs_by_option:
            pmf.append(float("nan"))
        else:
            p = float(probs_by_option[opt])
            if not math.isnan(p) and (not math.isfinite(p) or p <= 0.0):
                raise ValueError(f"Option {opt!r} probability must be > 0, got {p}")
            pmf.append(p)
    valid = [p for p in pmf if not math.isnan(p)]
    if not valid:
        raise ValueError("Multiple-choice PMF has no non-NaN entries")
    total = sum(valid)
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"Multiple-choice probabilities must sum to 1.0, got {total:.6f}")
    return tuple(pmf)


def cdf_to_pmf(cdf: Sequence[float]) -> tuple[float, ...]:
    """Convert a length-(M+1) CDF into a length-(M+2) PMF."""
    if len(cdf) < 2:
        raise ValueError(f"CDF must have length >= 2, got {len(cdf)}")
    pmf = [float(cdf[0])]
    for i in range(1, len(cdf)):
        pmf.append(float(cdf[i]) - float(cdf[i - 1]))
    pmf.append(1.0 - float(cdf[-1]))
    return tuple(pmf)


def unscaled_to_scaled(unscaled: float, scaling: ScalingSpec) -> float:
    """Map unscaled coordinate u in [0, 1] to nominal/scaled real value."""
    rmin, rmax, zp = scaling.range_min, scaling.range_max, scaling.zero_point
    if zp is not None:
        deriv_ratio = (rmax - zp) / (rmin - zp)
        return rmin + (rmax - rmin) * ((deriv_ratio ** unscaled) - 1.0) / (deriv_ratio - 1.0)
    return rmin + (rmax - rmin) * unscaled


def scaled_to_unscaled(scaled: float, scaling: ScalingSpec) -> float:
    """Map real/nominal value to unscaled coordinate u (may be <0 or >1 if out-of-bounds).

    Handles both standard log scales (`zero_point < range_min`) and inverted log scales
    (`zero_point > range_max`) without flipping out-of-range values to the wrong side.
    """
    if isinstance(scaled, bool) or not math.isfinite(float(scaled)):
        raise ValueError(f"scaled value must be finite, got {scaled!r}")
    val = float(scaled)
    rmin, rmax, zp = scaling.range_min, scaling.range_max, scaling.zero_point
    if zp is not None:
        # Check log asymptote side before taking logarithms
        if zp < rmin and val <= zp:
            return -1.0
        if zp > rmax and val >= zp:
            return 2.0
        deriv_ratio = (rmax - zp) / (rmin - zp)
        inner = (val - rmin) * (deriv_ratio - 1.0) + (rmax - rmin)
        if inner <= 0.0:
            return 2.0 if zp > rmax else -1.0
        return (math.log(inner) - math.log(rmax - rmin)) / math.log(deriv_ratio)
    return (val - rmin) / (rmax - rmin)


def unscaled_to_bucket_index(unscaled: float, inbound_outcome_count: int) -> int:
    """Exact Metaculus `unscaled_location_to_bucket_index` for continuous/discrete questions.

    Bucket 0 = strictly below lower bound.
    Buckets 1..M = inbound buckets (exact range_min lands in bucket 1; exact range_max in M).
    Bucket M+1 = strictly above upper bound.
    """
    if unscaled < 0.0:
        return 0
    if unscaled > 1.0:
        return inbound_outcome_count + 1
    if unscaled == 1.0:
        return inbound_outcome_count
    return max(int(unscaled * inbound_outcome_count + 1 - 1e-10), 1)


def resolution_to_bucket_index(resolution: str | float | int, question: QuestionSpec) -> int:
    """Map an official Metaculus resolution value to its exact PMF bucket index."""
    if isinstance(resolution, bool):
        raise ValueError(f"Invalid boolean resolution: {resolution!r}")
    if isinstance(resolution, str):
        res_clean = resolution.strip()
        if res_clean.lower() in UNSUCCESSFUL_RESOLUTIONS:
            raise ValueError(f"Unsuccessful resolution cannot be scored: {resolution!r}")
    else:
        res_clean = str(resolution)

    qtype = question.question_type
    if qtype == "binary":
        low = res_clean.lower()
        if low in {"yes", "1", "1.0", "true"}:
            return 1
        if low in {"no", "0", "0.0", "false"}:
            return 0
        raise ValueError(f"Invalid binary resolution: {resolution!r}")

    if qtype == "multiple_choice":
        if res_clean in question.options:
            return question.options.index(res_clean)
        raise ValueError(f"Resolution {resolution!r} not in options {question.options!r}")

    assert question.scaling is not None
    sc = question.scaling
    M = sc.inbound_outcome_count
    low = res_clean.lower()
    if low == "below_lower_bound":
        return 0
    if low == "above_upper_bound":
        return M + 1
    val = float(res_clean)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite resolution value: {resolution!r}")
    # Check nominal bounds directly BEFORE log/linear transform so inverted log scales
    # (zero_point > range_max) never wrap values above range_max into bucket 0.
    if val < sc.range_min:
        return 0
    if val > sc.range_max:
        return M + 1
    if val == sc.range_min:
        return 1
    if val == sc.range_max:
        return M
    u = scaled_to_unscaled(val, sc)
    return unscaled_to_bucket_index(u, M)


def _effective_prob(pmf: Sequence[float], resolution_bucket: int) -> float:
    p = pmf[resolution_bucket]
    if math.isnan(p):
        p = pmf[-1]
    if p <= 0.0 or not math.isfinite(p):
        raise ValueError(f"Non-positive or non-finite probability at resolved bucket {resolution_bucket}: {p}")
    return float(p)


def score_baseline_spot(
    pmf: Sequence[float],
    resolution_bucket: int,
    question_type: str,
    open_bounds_count: int = 0,
) -> float:
    """Exact Metaculus `evaluate_forecasts_baseline_spot_forecast` for a single PMF."""
    p = _effective_prob(pmf, resolution_bucket)
    if question_type in {"binary", "multiple_choice"}:
        options_at_time = sum(1 for x in pmf if not math.isnan(x))
        if options_at_time < 2:
            raise ValueError(f"Need >= 2 active options, got {options_at_time}")
        return 100.0 * math.log(p * options_at_time) / math.log(options_at_time)

    if question_type in CONTINUOUS_QUESTION_TYPES:
        inbound_count = len(pmf) - 2
        if inbound_count < 1:
            raise ValueError(f"Continuous PMF must have length >= 3, got {len(pmf)}")
        if resolution_bucket in (0, len(pmf) - 1):
            baseline = 0.05
        else:
            baseline = (1.0 - 0.05 * open_bounds_count) / inbound_count
        return 100.0 * math.log(p / baseline) / 2.0

    raise ValueError(f"Unknown question_type: {question_type!r}")


def score_peer_spot(
    all_pmfs: Sequence[Sequence[float]],
    resolution_bucket: int,
    question_type: str,
) -> list[float]:
    """Exact Metaculus Spot Peer Score for N >= 2 active forecasters at spot timestamp."""
    n = len(all_pmfs)
    if n < 2:
        return [0.0] * n
    probs = [_effective_prob(pmf, resolution_bucket) for pmf in all_pmfs]
    mean_log_p = sum(math.log(p) for p in probs) / n
    scale = 50.0 if question_type in CONTINUOUS_QUESTION_TYPES else 100.0
    factor = scale * (n / (n - 1))
    return [factor * (math.log(p) - mean_log_p) for p in probs]


def score_peer_spot_against_peers(
    self_pmf: Sequence[float],
    other_pmfs: Sequence[Sequence[float]],
    resolution_bucket: int,
    question_type: str,
) -> float:
    """Convenience wrapper returning the Spot Peer Score of `self_pmf` against `other_pmfs`."""
    if not other_pmfs:
        return 0.0
    scores = score_peer_spot([self_pmf, *other_pmfs], resolution_bucket, question_type)
    return scores[0]


def evaluate_baseline_time_averaged(
    forecasts: Sequence[TimedForecast],
    resolution_bucket: int,
    forecast_horizon_start: float,
    actual_close_time: float,
    forecast_horizon_end: float,
    question_type: str,
    open_bounds_count: int = 0,
) -> list[ForecastScore]:
    """Exact time-averaged Metaculus Baseline Score across forecast intervals."""
    total_duration = forecast_horizon_end - forecast_horizon_start
    if total_duration <= 0:
        raise ValueError("forecast_horizon_end must exceed forecast_horizon_start")
    out: list[ForecastScore] = []
    for fc in forecasts:
        f_start = max(fc.start_time, forecast_horizon_start)
        f_end = actual_close_time if fc.end_time is None else min(fc.end_time, actual_close_time)
        dur = f_end - f_start
        if dur <= 0:
            out.append(ForecastScore(0.0, 0.0))
            continue
        cov = dur / total_duration
        s = score_baseline_spot(fc.pmf, resolution_bucket, question_type, open_bounds_count)
        out.append(ForecastScore(s * cov, cov))
    return out


def evaluate_peer_time_averaged(
    forecasts: Sequence[TimedForecast],
    resolution_bucket: int,
    forecast_horizon_start: float,
    actual_close_time: float,
    forecast_horizon_end: float,
    question_type: str,
) -> list[ForecastScore]:
    """Exact time-averaged Metaculus Peer Score across interval boundaries."""
    total_duration = forecast_horizon_end - forecast_horizon_start
    if total_duration <= 0:
        raise ValueError("forecast_horizon_end must exceed forecast_horizon_start")

    raw_ts: set[float] = {forecast_horizon_start, actual_close_time}
    for fc in forecasts:
        s = max(fc.start_time, forecast_horizon_start)
        e = actual_close_time if fc.end_time is None else min(fc.end_time, actual_close_time)
        if s < actual_close_time:
            raw_ts.add(s)
        if forecast_horizon_start < e <= actual_close_time:
            raw_ts.add(e)
    times = sorted(t for t in raw_ts if forecast_horizon_start <= t <= actual_close_time)

    intervals: list[tuple[float, float, float, int]] = []
    for i in range(len(times) - 1):
        t0, t1 = times[i], times[i + 1]
        if t1 <= t0:
            continue
        active = [
            fc for fc in forecasts
            if fc.start_time <= t0 and (fc.end_time is None or fc.end_time > t0)
        ]
        n = len(active)
        if n >= 2:
            mean_log_p = sum(math.log(_effective_prob(fc.pmf, resolution_bucket)) for fc in active) / n
            intervals.append((t0, t1, mean_log_p, n))

    scale = 50.0 if question_type in CONTINUOUS_QUESTION_TYPES else 100.0
    out: list[ForecastScore] = []
    for fc in forecasts:
        f_start = max(fc.start_time, forecast_horizon_start)
        f_end = actual_close_time if fc.end_time is None else min(fc.end_time, actual_close_time)
        if f_end <= f_start:
            out.append(ForecastScore(0.0, 0.0))
            continue
        log_p = math.log(_effective_prob(fc.pmf, resolution_bucket))
        score_acc = 0.0
        cov_acc = 0.0
        for t0, t1, mean_log_p, n in intervals:
            if f_start <= t0 and t1 <= f_end:
                dur = t1 - t0
                interval_score = scale * (n / (n - 1)) * (log_p - mean_log_p)
                score_acc += interval_score * (dur / total_duration)
                cov_acc += dur / total_duration
        out.append(ForecastScore(score_acc, cov_acc))
    return out


def brier_score_binary(probability_yes: float, outcome: int) -> float:
    """Proper binary Brier score (lower is better; 0.25 at p=0.5)."""
    return (probability_yes - float(outcome)) ** 2


def log_loss_binary(probability_yes: float, outcome: int, eps: float = 1e-12) -> float:
    """Binary cross-entropy / log loss (lower is better)."""
    p = min(max(probability_yes, eps), 1.0 - eps)
    return -math.log(p if outcome == 1 else (1.0 - p))


def compute_tournament_payouts(
    scores_by_bot: dict[str, float],
    prize_pool: float,
    minimum_prize_amount: float = 50.0,
    excluded_bots: Iterable[str] = (),
) -> dict[str, float]:
    """Exact Metaculus tournament payout allocation (`scoring/utils.py:assign_prize_percentages_`).

    Computes `Take = max(S, 0)^2`, ranks eligible bots highest-to-lowest, and iterates in
    **reverse** (lowest take first), excluding bots 1-by-1 whose share falls below
    `minimum_prize_amount / prize_pool` and subtracting their take from `scoring_take`
    before evaluating higher-ranked entries, then normalizes remaining prize percentages.
    """
    if prize_pool <= 0.0:
        return {bot: 0.0 for bot in scores_by_bot}

    minimum_prize_percent = max(0.0, minimum_prize_amount / prize_pool)
    excluded = set(excluded_bots)
    ranked = sorted(
        (
            (bot, max(float(score), 0.0) ** 2)
            for bot, score in scores_by_bot.items()
            if bot not in excluded and float(score) > 0.0
        ),
        key=lambda item: (-item[1], item[0]),
    )
    if not ranked:
        return {bot: 0.0 for bot in scores_by_bot}

    scoring_take = sum(take for _, take in ranked)
    percent_prizes: dict[str, float] = {bot: 0.0 for bot in scores_by_bot}

    # Iterate in reverse (lowest rank / lowest take first) exactly like Metaculus assign_prize_percentages_
    for bot, take in reversed(ranked):
        if scoring_take <= 0.0 or take <= 0.0:
            percent_prizes[bot] = 0.0
            continue
        pct = take / scoring_take
        if pct < minimum_prize_percent:
            scoring_take -= take
            percent_prizes[bot] = 0.0
        else:
            percent_prizes[bot] = pct

    pct_sum = sum(percent_prizes.values())
    if pct_sum <= 0.0:
        return {bot: 0.0 for bot in scores_by_bot}

    return {
        bot: round(prize_pool * (percent_prizes[bot] / pct_sum), 2)
        for bot in scores_by_bot
    }
