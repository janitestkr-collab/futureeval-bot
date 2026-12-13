"""Chronological Platt scaling & calibration guardrails (pure Python 3.12 stdlib).

Implements Metaculus `post 43356` logistic recalibration:
    p_cal = sigmoid(slope * logit(p_raw) + intercept)
with strict safety fallbacks:
- Cold-start guard (`n < min_samples`) -> identity fallback
- Single-class outcome guard -> identity fallback
- Non-positive slope guard (`slope <= min_slope`) -> identity fallback
- Extreme-probability clamping (`[0.02, 0.98]` default)
- Strict UTC-aware out-of-time chronological walk-forward (`prev.resolution_utc < target.freeze_utc`),
  rejecting records with missing or unparseable `freeze_datetime`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from futureeval.payloads import MC_SERVER_MIN_PROB, normalize_mc_probabilities


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def parse_utc_timestamp(value: object, *, date_only_end_of_day: bool = False) -> datetime:
    """Strictly parse an ISO-8601 date or datetime into a UTC-aware `datetime`.

    For date-only strings (`YYYY-MM-DD`):
    - When `date_only_end_of_day=True` (used for resolution dates without a time-of-day),
      resolves to `23:59:59.999999+00:00` so same-day forecasts can never leak future outcomes.
    - When `date_only_end_of_day=False`, resolves to `00:00:00+00:00`.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty timestamp: {value!r}")
    s = value.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.fromisoformat(s)
        if date_only_end_of_day:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc)
        return dt.replace(tzinfo=timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class PlattModel:
    """Fitted 2-parameter Platt logistic recalibrator."""

    slope: float = 1.0
    intercept: float = 0.0
    n_train: int = 0
    is_identity_fallback: bool = True
    fallback_reason: str = "unfitted"
    clamp_low: float = 0.02
    clamp_high: float = 0.98

    @property
    def confidence(self) -> float:
        return (1.0 / self.slope) if self.slope > 0 else float("inf")

    @property
    def bias(self) -> float:
        return (-self.intercept / self.slope) if self.slope > 0 else 0.0

    def predict_binary(self, raw_prob: float, apply_clamp: bool = True) -> float:
        if self.is_identity_fallback:
            p = float(raw_prob)
        else:
            p = sigmoid(self.slope * logit(raw_prob) + self.intercept)
        if apply_clamp:
            p = min(max(p, self.clamp_low), self.clamp_high)
        return p

    def predict_mc(
        self,
        raw_probs: dict[str, float],
        options: Sequence[str],
        min_prob: float = 0.005,
    ) -> dict[str, float]:
        # Respect server active-option floor [0.001, 0.999] while adapting bot target floor on large option sets
        effective_min = min(float(min_prob), 1.0 / len(options)) if options else float(min_prob)
        effective_min = max(effective_min, MC_SERVER_MIN_PROB)
        if self.is_identity_fallback:
            return normalize_mc_probabilities(raw_probs, options, min_prob=effective_min)
        adjusted = {
            opt: sigmoid(self.slope * logit(raw_probs[opt]) + self.intercept)
            for opt in options
        }
        return normalize_mc_probabilities(adjusted, options, min_prob=effective_min)


def fit_platt_scaler(
    raw_probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    min_samples: int = 80,
    min_slope: float = 0.05,
    max_slope: float = 3.0,
    l2_prior_strength: float = 0.25,
    clamp_low: float = 0.02,
    clamp_high: float = 0.98,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> PlattModel:
    """Fit 2-parameter Platt scaling via damped Newton-Raphson with identity-centered L2 prior."""
    n = len(raw_probs)
    if n != len(outcomes):
        raise ValueError(f"Length mismatch: raw_probs={n}, outcomes={len(outcomes)}")

    if n < min_samples:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason=f"cold_start(n={n}<{min_samples})",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    ys = [int(y) for y in outcomes]
    if any(y not in (0, 1) for y in ys):
        raise ValueError("Platt outcomes must be binary 0 or 1")

    positives = sum(ys)
    if positives == 0 or positives == n:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason="single_class",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    xs = [logit(p) for p in raw_probs]
    if max(xs) - min(xs) < 1e-9:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason="zero_variance_features",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    def loss_fn(a: float, b: float) -> float:
        total = 0.5 * l2_prior_strength * ((a - 1.0) ** 2 + b * b)
        for x, y in zip(xs, ys):
            z = a * x + b
            if z >= 0.0:
                total += z + math.log1p(math.exp(-z)) - y * z
            else:
                total += math.log1p(math.exp(z)) - y * z
        return total

    a, b = 1.0, 0.0
    cur_loss = loss_fn(a, b)

    for _ in range(max_iter):
        g_a = l2_prior_strength * (a - 1.0)
        g_b = l2_prior_strength * b
        h_aa = l2_prior_strength
        h_ab = 0.0
        h_bb = l2_prior_strength

        for x, y in zip(xs, ys):
            p = sigmoid(a * x + b)
            diff = p - y
            w = max(p * (1.0 - p), 1e-9)
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w

        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-15:
            break

        step_a = -(h_bb * g_a - h_ab * g_b) / det
        step_b = -(-h_ab * g_a + h_aa * g_b) / det

        alpha = 1.0
        accepted = False
        while alpha >= 1e-6:
            na = a + alpha * step_a
            nb = b + alpha * step_b
            nl = loss_fn(na, nb)
            if nl <= cur_loss + 1e-12:
                a, b, cur_loss = na, nb, nl
                accepted = True
                break
            alpha *= 0.5
        if not accepted or (abs(alpha * step_a) < tol and abs(alpha * step_b) < tol):
            break

    if math.isnan(a) or math.isnan(b) or a <= min_slope:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason=f"non_positive_slope(a={a:.4f})",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    a = min(a, max_slope)
    return PlattModel(
        slope=round(a, 6),
        intercept=round(b, 6),
        n_train=n,
        is_identity_fallback=False,
        fallback_reason="ok",
        clamp_low=clamp_low,
        clamp_high=clamp_high,
    )


def chronological_platt_walkforward(
    records: Sequence[dict],
    *,
    prob_key: str = "raw_prob",
    outcome_key: str = "outcome",
    freeze_date_key: str = "freeze_datetime",
    resolution_date_key: str = "resolution_date",
    min_samples: int = 80,
    l2_prior_strength: float = 0.25,
    clamp_low: float = 0.02,
    clamp_high: float = 0.98,
) -> list[dict]:
    """Strict leak-free UTC-aware out-of-time chronological walk-forward Platt recalibration.

    Requirements:
    - Every record MUST have a valid `freeze_date_key` AND `resolution_date_key` (missing or
      unparseable timestamps raise `ValueError` instead of falling back to resolution time).
    - Converts all timezone-offset timestamps to UTC before comparison.
    - Trains on historical question `j` ONLY when `j.resolution_utc < i.freeze_utc` (strict `<`).
    """
    parsed_items: list[tuple[datetime, datetime, dict]] = []
    for idx, rec in enumerate(records):
        raw_freeze = rec.get(freeze_date_key)
        raw_res = rec.get(resolution_date_key)
        if raw_freeze is None or str(raw_freeze).strip() == "":
            raise ValueError(f"Record index {idx} (id={rec.get('id')!r}) missing required {freeze_date_key!r}")
        if raw_res is None or str(raw_res).strip() == "":
            raise ValueError(f"Record index {idx} (id={rec.get('id')!r}) missing required {resolution_date_key!r}")
        freeze_utc = parse_utc_timestamp(raw_freeze, date_only_end_of_day=False)
        res_utc = parse_utc_timestamp(raw_res, date_only_end_of_day=True)
        if res_utc < freeze_utc:
            raise ValueError(
                f"Record index {idx} (id={rec.get('id')!r}) has inverted timestamps: "
                f"resolution_utc ({res_utc.isoformat()}) < freeze_utc ({freeze_utc.isoformat()})"
            )
        parsed_items.append((freeze_utc, res_utc, rec))

    parsed_items.sort(key=lambda item: (item[0], item[1], str(item[2].get("id") or "")))

    results: list[dict] = []
    for idx, (target_freeze_utc, target_res_utc, rec) in enumerate(parsed_items):
        train_probs: list[float] = []
        train_outcomes: list[int] = []
        for prev_freeze_utc, prev_res_utc, prev in parsed_items:
            if prev is rec:
                continue
            # Strictly resolved BEFORE the target forecast freeze instant in UTC
            if prev_res_utc < target_freeze_utc:
                train_probs.append(float(prev[prob_key]))
                train_outcomes.append(int(prev[outcome_key]))

        model = fit_platt_scaler(
            train_probs,
            train_outcomes,
            min_samples=min_samples,
            l2_prior_strength=l2_prior_strength,
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )
        raw_p = float(rec[prob_key])
        cal_p = model.predict_binary(raw_p, apply_clamp=True)
        clamped_p = min(max(raw_p, clamp_low), clamp_high)
        results.append(
            {
                "id": rec.get("id"),
                "source": rec.get("source"),
                "freeze_date": target_freeze_utc.isoformat(),
                "resolution_date": target_res_utc.isoformat(),
                "outcome": int(rec[outcome_key]),
                "raw_prob": raw_p,
                "clamped_prob": clamped_p,
                "platt_prob": cal_p,
                "train_n": len(train_probs),
                "slope": model.slope,
                "intercept": model.intercept,
                "fallback_reason": model.fallback_reason,
                "used_platt": not model.is_identity_fallback,
            }
        )
    return results
